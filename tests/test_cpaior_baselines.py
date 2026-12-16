"""Checks for prefix-only baseline construction, solver policy and replay."""

import json
from pathlib import Path
from shutil import which
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch

from srl.cpaior.baseline_fixture import fixture_traces
from srl.cpaior.baselines import CP_DET, CP_LEX, FrozenCOAML, build_cp_baseline, optimization_bank
from srl.cpaior.fixtures import diamond_fixture
from srl.cpaior.history import EmpiricalHistory
from srl.cpaior.manifest import CPSettings, load_manifest
from srl.cpaior.protocol import RevealedObservation


class BaselineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        threads = torch.get_num_threads()
        cls.addClassCleanup(torch.set_num_threads, threads)
        torch.set_num_threads(1)

    def fixture_history(self):
        fixture = diamond_fixture()
        return fixture, EmpiricalHistory.from_prefix(fixture.project, fixture.prefix)

    def test_frozen_reproducibility_tie_and_prefix_refresh(self):
        fixture, history = self.fixture_history()
        baseline = FrozenCOAML()
        fingerprints = baseline.weight_fingerprints()
        initial = baseline.build(fixture.project, history)
        self.assertEqual(initial.plan.plan_hash, baseline.build(fixture.project, history).plan.plan_hash)
        self.assertEqual(initial.details["weights"], fingerprints)
        self.assertEqual(initial.plan.nominal_durations, history.nominal_durations)
        from rl.actor import _score_and_value

        observed = []

        def capture(model, graph):
            observed.append(graph.x.detach().clone())
            return _score_and_value(model, graph)

        with patch("rl.actor._score_and_value", side_effect=capture):
            baseline.build(fixture.project, history)
            before = observed[0]
            observed.clear()
            history.advance(RevealedObservation(fixture.prefix.series_id, 2, fixture.held_out_rows[1]))
            updated = baseline.build(fixture.project, history)
        self.assertFalse(torch.equal(before, observed[0]))
        self.assertEqual(updated.plan.nominal_durations[1], 4)
        self.assertNotEqual(initial.plan.plan_hash, updated.plan.plan_hash)
        self.assertEqual(baseline.weight_fingerprints(), fingerprints)

        def ties(model, graph):
            scores, predictions = _score_and_value(model, graph)
            return scores, torch.full_like(predictions, 0.5)

        with patch("rl.actor._score_and_value", side_effect=ties):
            self.assertEqual(sum(baseline.build(fixture.project, history).plan.buffers), 0)

    def test_cp_cadence_scenarios_and_fallback(self):
        fixture, history = self.fixture_history()
        config = load_manifest().cp
        self.assertEqual((config.refresh_interval, config.optimization_scenarios, config.workers,
                          config.seed, config.time_limit_seconds), (32, 29, 2, 0, 7200))
        self.assertTrue(config.due(1, 1023))
        self.assertFalse(config.due(3, 1023))
        self.assertTrue(config.due(33, 1023))
        self.assertTrue(config.due(1023, 1023))
        bank = optimization_bank(history, config, seed=20)
        self.assertEqual(bank.ref.source_id, history.prefix.prefix_id)
        self.assertEqual(bank.ref.bank_id, optimization_bank(history, config, seed=20).ref.bank_id)
        timeout = {"is_solution": True, "stop_cause": "SearchStoppedByLimit", "optimal": False}
        args = dict(settings=config, horizon=3, seed=20)
        with patch("srl.cpaior.baselines._solve_model", return_value=(fixture.plan, timeout, None)) as solve:
            best = build_cp_baseline(CP_LEX, fixture.project, history, **args)
            self.assertEqual(best.status, "native_incumbent")
            self.assertEqual(best.native, timeout)
            self.assertEqual(best.optimization_bank_id, bank.ref.bank_id)
            self.assertEqual(best.details["nominal_slot"], 0)
            self.assertEqual(best.details["buffer_budget"], 10)
            history.advance(RevealedObservation(fixture.prefix.series_id, 2, fixture.held_out_rows[1]))
            retained = build_cp_baseline(CP_LEX, fixture.project, history, previous=best, **args)
            solve.assert_called_once()
        self.assertEqual(retained.plan.plan_hash, best.plan.plan_hash)
        self.assertNotEqual(retained.current_prefix_id, retained.plan_built_prefix_id)
        self.assertIsNone(retained.fallback_reason)
        history.advance(RevealedObservation(fixture.prefix.series_id, 3, fixture.held_out_rows[1]))
        with patch("srl.cpaior.baselines._solve_model", return_value=(None, timeout, "invalid_export: bad queue")):
            retained = build_cp_baseline(CP_LEX, fixture.project, history, previous=retained, **args)
        self.assertEqual(retained.plan, best.plan)
        self.assertEqual(retained.fallback_reason, "invalid_export: bad queue")
        with patch("srl.cpaior.baselines._solve_model", return_value=(None, None, "no_incumbent")):
            fallback = build_cp_baseline(CP_DET, fixture.project, history, **args)
        self.assertEqual((fallback.status, fallback.fallback_reason), ("serial_fallback", "no_incumbent"))
        self.assertEqual(fallback.plan.nominal_durations, history.nominal_durations)
        self.assertEqual(sum(fallback.plan.buffers), 0)

    @unittest.skipUnless(which("cpoptimizer"), "CP Optimizer executable unavailable")
    def test_native_fixture_objectives_and_replayable_traces(self):
        with TemporaryDirectory() as directory:
            frozen, det, lex = fixture_traces(directory, execfile=which("cpoptimizer"))
            self.assertEqual(frozen.current_history, 1)
            self.assertEqual(det.status, "native_incumbent", det.fallback_reason)
            self.assertEqual(lex.status, "native_incumbent", lex.fallback_reason)
            self.assertEqual(det.details["objectives"], ("nominal_sink_end",))
            self.assertEqual(det.native["objective_values"], [4])
            self.assertEqual(sum(det.plan.buffers), 0)
            self.assertEqual(lex.details["objectives"], ("padded_nominal_sink_end", "sum_sampled_sink_start_delay"))
            self.assertEqual(lex.details["optimization_rows"], 3)
            self.assertEqual(lex.native["objective_values"], [5, 0])
            self.assertEqual(sum(lex.plan.buffers), 1)
            for result in (frozen, det, lex):
                trace = json.loads((Path(directory) / f"{result.method}.json").read_bytes())
                self.assertEqual(trace["score"]["plan_hash"], result.plan.plan_hash)
                self.assertEqual(trace["score"]["scenario_count"], 2)
