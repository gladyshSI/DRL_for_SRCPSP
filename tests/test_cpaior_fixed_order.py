"""Native CP-LEX enumeration and fixed-order adapter regressions."""

from dataclasses import replace
from graphlib import TopologicalSorter
from itertools import combinations
from shutil import which
import unittest
from unittest.mock import patch

import numpy as np

from srl.cpaior.baselines import optimization_bank
from srl.cpaior.fixed_order_cp import build_fixed_order_baseline, parent_padding_violations, score_variants
from srl.cpaior.fixed_order_fixture import fixture_inputs
from srl.cpaior.protocol import RevealedObservation
from srl.cpaior.scoring import ExplicitBank


def enumerated_objective(project, plan, rows):
    """Brute-force placements and all timings at or below a feasible bound."""
    n = project.n_jobs
    predecessors = {job: set() for job in range(n)}
    for left, right in (*project.edges, *(edge for queue in plan.worker_orders for edge in zip(queue, queue[1:]))):
        predecessors[right].add(left)
    order = tuple(TopologicalSorter(predecessors).static_order())
    budget = sum(plan.buffers)
    best = [sum(plan.nominal_durations) + budget, float("inf")]
    for selected in combinations(range(n), budget):
        padding = [job in selected for job in range(n)]
        padded = [length + bit for length, bit in zip(plan.nominal_durations, padding)]
        starts = [0] * n

        def explore(index):
            if index == n:
                delay = 0
                for row in rows:
                    realized = [0] * n
                    for job in order:
                        realized[job] = max([starts[job], *(realized[i] + int(row[i]) for i in predecessors[job])])
                    delay += realized[-1] - starts[-1]
                best[:] = min(best, [starts[-1] + padded[-1], delay])
                return
            job = order[index]
            earliest = max((starts[i] + padded[i] for i in predecessors[job]), default=0)
            for start in range(earliest, best[0] - padded[job] + 1):
                starts[job] = start
                explore(index + 1)

        explore(0)
    return best


class FixedOrderTests(unittest.TestCase):
    @unittest.skipUnless(which("cpoptimizer"), "CP Optimizer executable unavailable")
    def test_native_pair_matches_enumeration_and_controls(self):
        project, history, parent, settings = fixture_inputs()
        args = dict(settings=settings, horizon=3, seed=0, execfile=which("cpoptimizer"))
        bank = optimization_bank(history, settings, seed=0)
        rows = next(bank.iter_rows())
        self.assertEqual(set(rows[:, 2]), {1, 3})
        result = build_fixed_order_baseline(project, history, parent=parent, **args)
        self.assertEqual(result.optimization_bank_id, bank.ref.bank_id)
        self.assertEqual(result.selected_variant, "optimized", result.relocation.failure)
        self.assertEqual(result.relocation.native["objective_values"], enumerated_objective(project, parent.plan, rows))
        self.assertEqual(result.reconstruction.plan.buffers, parent.plan.buffers)
        self.assertTrue(result.padding_violations)
        self.assertEqual(result.parent.plan_hash, parent.plan.plan_hash)
        for attempt in (result.reconstruction, result.relocation):
            self.assertEqual(attempt.plan.worker_orders, parent.plan.worker_orders)
            self.assertEqual(attempt.plan.assignments, parent.plan.assignments)
            self.assertEqual(sum(attempt.plan.buffers), sum(parent.plan.buffers))
        held_out = ExplicitBank.from_rows(project, rows, purpose="held_out", source_id="development")
        scores = score_variants(project, result, held_out, chunk_size=2)
        self.assertEqual(set(scores), {"original", "reconstructed", "optimized"})
        self.assertEqual({score.bank_id for score in scores.values()}, {held_out.ref.bank_id})
        for bit in (0, 1):
            with self.subTest(bit=bit):
                control = replace(parent, plan=replace(parent.plan, buffers=(bit,) * project.n_jobs))
                extreme = build_fixed_order_baseline(project, history, parent=control, **args)
                self.assertEqual(extreme.selected_variant, "optimized", extreme.relocation.failure)
                self.assertEqual(extreme.plan.buffers, control.plan.buffers)
                self.assertEqual(extreme.plan.worker_orders, control.plan.worker_orders)

    def test_padding_audit_and_fallback_cadence(self):
        project, history, parent, settings = fixture_inputs()
        self.assertEqual(parent_padding_violations(project, parent.plan),
                         ({"predecessor": 4, "successor": 5, "kinds": ["precedence"],
                           "required_start": 5, "parent_start": 4},))
        with self.assertRaisesRegex(ValueError, "current greedy Frozen"):
            build_fixed_order_baseline(project, history, settings=settings, horizon=4, seed=0,
                                       parent=replace(parent, current_history=1))
        native = {"is_solution": True, "stop_cause": "limit", "objective_values": [5, 1]}
        args = dict(settings=settings, horizon=4, seed=0, parent=parent)
        reconstructed = replace(parent.plan, starts=(0, 0, 0, 2, 3, 5), buffer_placement="cp_interval_padding")
        with patch("srl.cpaior.fixed_order_cp._solve_model",
                   side_effect=[(reconstructed, native, None), (None, None, "no_incumbent")]) as solve:
            result = build_fixed_order_baseline(project, history, **args)
            calls = solve.call_args_list
            self.assertIs(calls[0].args[4], calls[1].args[4])
            self.assertTrue(calls[0].kwargs["fixed_buffer_bits"])
            self.assertFalse(calls[1].kwargs["fixed_buffer_bits"])
        self.assertEqual((result.selected_variant, result.fallback_reason), ("reconstructed", "no_incumbent"))
        self.assertEqual(result.reconstruction.native, native)
        with patch("srl.cpaior.fixed_order_cp._solve_model", return_value=(None, None, "no_incumbent")):
            fallback = build_fixed_order_baseline(project, history, **args)
        self.assertEqual(fallback.selected_variant, "original")
        self.assertEqual(fallback.plan, parent.plan)
        with patch("srl.cpaior.fixed_order_cp._solve_model",
                   side_effect=[(None, None, "no_incumbent"), (reconstructed, native, None)]):
            timeout = build_fixed_order_baseline(project, history, **args)
        self.assertEqual(timeout.selected_variant, "optimized")
        self.assertEqual(timeout.relocation.native, native)
        history.advance(RevealedObservation(history.prefix.series_id, 3, (0, 2, 6, 2, 1, 0)))
        with patch("srl.cpaior.fixed_order_cp._solve_model") as solve:
            carried = build_fixed_order_baseline(project, history, settings=replace(settings, refresh_interval=3),
                                                 horizon=5, seed=0, previous=result)
        solve.assert_not_called()
        self.assertTrue(carried.carried_forward)
        self.assertEqual(carried.plan.nominal_durations, parent.plan.nominal_durations)
        self.assertEqual(carried.plan_built_prefix_id, parent.plan_built_prefix_id)
        self.assertNotEqual(carried.current_prefix_id, carried.plan_built_prefix_id)
