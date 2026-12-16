"""Regression checks for rounded durations and the saved uniform control."""

from collections import Counter
import csv
from dataclasses import replace
from fractions import Fraction
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from lib.distribution import DiscreteDistribution
from lib.job import Job
from lib.problem import Problem
from lib.schedule import Schedule
from rl.scheduling_env import SchedulingEnv
from srl.cplex_scratch_comparison.model import apply_starting_point, build_model
from srl.cplex_scratch_comparison.runner import solve_direct
from srl.cplex_scratch_comparison.solutions import schedule_from_snapshot
from srl.duration_law_comparison.common import Config, digest, file_hash, load_config, read_json, write_json
from srl.duration_law_comparison.data import build_case, load_case, prepare
from srl.duration_law_comparison.laws import GROUP_COUNTS, GROUPED_BERNOULLI, GROUPS, grouped_bernoulli
from srl.duration_law_comparison.reporting import empty_row, measure, pending_indices, report, task_folder
from srl.duration_law_comparison.runner import run_case, snapshot
from tests.test_duration_law_comparison import record_for, spec_for


def follow_up(original, reference):
    return replace(original, name="grouped_follow_up", uniform_reference=reference,
                   laws=(original.laws[0], {"name": GROUPED_BERNOULLI}))


class GroupedLawTests(unittest.TestCase):
    def test_default_control_points_to_original_production_directory(self):
        config = load_config("srl/configs/duration_law_comparison/three_group_bernoulli.json")
        self.assertEqual(config.uniform_reference, load_config().directory.as_posix())
        self.assertEqual(config.task_count, 120)

    def test_adjacent_tick_support_preserves_expected_duration(self):
        for group in GROUPS:
            for p in (6, 8, 10):
                pmf, meta = grouped_bernoulli(p, group)
                exact = {int(tick): Fraction(weight) for tick, weight in meta["rounded_pmf_ticks"].items()}
                self.assertEqual(sum(exact.values()), 1)
                self.assertEqual(sum(tick*weight for tick, weight in exact.items()), 10*p)
                self.assertTrue(2 <= len(exact) <= 4)
                for label in ("ideal_low", "ideal_high"):
                    duration = 10*Fraction(meta[label])
                    self.assertIn(duration.numerator // duration.denominator, exact)
                self.assertEqual(pmf.values.tolist(), sorted(exact))
                self.assertAlmostEqual(pmf.e(), 10*p)
        pmf, _ = grouped_bernoulli(6, GROUPS[0])
        np.testing.assert_array_equal(pmf.values, [58, 59, 70, 71])
        np.testing.assert_allclose(pmf.probs, np.array([27, 126, 7, 10])/170)

    def test_groups_and_scenarios_replay_from_saved_nominals(self):
        config = follow_up(Config(evaluation_scenarios=8), "fixture")
        for size in (32, 62):
            spec = spec_for(size)
            row = record_for(spec, str(size))
            uniform, _ = build_case(config, row, spec, config.laws[0])
            # A saved duration vector must win over any re-generated vector.
            for job in uniform["true_problem"]["jobs"][1:-1]:
                job["duration"] = 8
            meta, banks = build_case(config, row, spec, config.laws[1], uniform=uniform)
            repeat, repeated = build_case(config, row, spec, config.laws[1], uniform=uniform)
            self.assertEqual(meta, repeat)
            self.assertEqual(meta["uniform_case_id"], uniform["case_id"])
            self.assertEqual(meta["ticks_per_unit"], 10)
            self.assertEqual(Counter(p["group"] for p in meta["job_parameters"][1:-1]),
                             dict(zip((g[0] for g in GROUPS), GROUP_COUNTS[size-2])))
            nominal = [0]+[80]*(size-2)+[0]
            np.testing.assert_array_equal(banks["optimization"][0], nominal)
            self.assertEqual([j["duration"] for j in meta["empirical_problem"]["jobs"]], nominal)
            for name, bank in banks.items():
                np.testing.assert_array_equal(bank, repeated[name])
                np.testing.assert_array_equal(bank[:, [0, -1]], 0)
                self.assertEqual(bank.dtype, np.int64)
            self.assertTrue(set(meta["seeds"].values()).isdisjoint(uniform["seeds"].values()))
            self.assertNotIn(meta["group_seed"], meta["seeds"].values())

    def test_scaled_coaml_features_and_buffers_keep_original_units(self):
        spec = spec_for()
        pmfs = [[0], [5, 7], [5, 7], [0]]
        original_env, scaled_env = SchedulingEnv(), SchedulingEnv(ticks_per_unit=10)

        def reset(env, scale):
            jobs = [Job(j, p*scale, DiscreteDistribution(np.array(support)*scale,
                                                       np.full(len(support), 1/len(support))))
                    for j, (p, support) in enumerate(zip((0, 6, 6, 0), pmfs))]
            return env.reset(Problem(1, 4, spec.to_graph(), jobs))

        a, b = reset(original_env, 1), reset(scaled_env, 10)
        torch.testing.assert_close(a.x, b.x)
        action, buffers = torch.tensor([1]), torch.tensor([1])
        a, _, _ = original_env.step(action, buffers)
        b, _, _ = scaled_env.step(action, buffers)
        torch.testing.assert_close(a.x, b.x)
        self.assertEqual(original_env.schedule.get_scheduled_start_time(1), 1)
        self.assertEqual(scaled_env.schedule.get_scheduled_start_time(1), 10)

    def test_native_cp_keeps_nominal_grid_and_fractional_recourse(self):
        engine = shutil.which("cpoptimizer") or shutil.which("cpoptimizer.exe")
        if not engine:
            self.skipTest("Native CP Optimizer executable is unavailable")
        problem = Problem(1, 3, spec_for(3).to_graph(),
                          [Job(j, p, DiscreteDistribution.set_uniform(p, p)) for j, p in enumerate((0, 60, 0))])
        bank = np.array([[0, 60, 0], [0, 71, 0]], dtype=np.int64)
        cp = build_model(problem, bank, "LEX", sum_of_buf=0, ticks_per_unit=10)
        with tempfile.TemporaryDirectory() as directory:
            result = solve_direct(cp, directory, seconds=2, execfile=engine)
            self.assertEqual(result["status"], "complete", result)
            self.assertEqual(result["native"]["objective_values"], [6, 11])
            saved = read_json(Path(directory) / result["best_incumbent"])["snapshot"]
            self.assertEqual(saved["ticks_per_unit"], 10)
            self.assertEqual(saved["starts"], [0, 0, 60])
            self.assertEqual(saved["scenario_starts"], [[0, 0, 71]])
            schedule, _ = schedule_from_snapshot(problem, saved)
            metrics = measure(schedule, np.repeat(bank[1:], 2, axis=0), ticks_per_unit=10)
            self.assertEqual(metrics["planned_makespan"], 6)
            self.assertAlmostEqual(metrics["mean_start_deviation"], 1.1/3)
            self.assertEqual(metrics["realized_makespan_mean"], 7.1)
            apply_starting_point(cp, saved)


class UniformControlTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        (self.root / "checkpoint").write_bytes(b"frozen model")
        self.original = Config(checkpoint="checkpoint", instances_per_size=1, calibration_samples=4,
                               optimization_random_scenarios=3, evaluation_scenarios=8, search_seconds=10)
        specs = [spec_for(32), spec_for(62)]
        cohort = [record_for(spec, str(spec.n_jobs)) for spec in specs]
        graph_index = {spec.fingerprint: spec for spec in specs}
        with patch("srl.duration_law_comparison.data.source_cohort", return_value=(cohort, graph_index, {})), patch(
            "srl.duration_law_comparison.data.load_manifest_graph", side_effect=lambda spec, **_: spec
        ):
            self.base, self.proof, self.tasks = prepare(self.original, self.root)
        self.config = follow_up(self.original, self.base.relative_to(self.root).as_posix())

    def save_source_result(self, index, method):
        task = self.tasks[index]
        meta, banks = load_case(self.base, self.proof, task, banks=("evaluation",))
        problem = Problem.from_dict(meta["true_problem"])
        schedule = Schedule(problem)
        for j in range(problem.n_jobs):
            schedule.schedule_job(0, j, sum(job.get_duration() for job in problem.jobs[:j]))
        saved = snapshot(schedule)
        folder = task_folder(self.base, task)
        row = empty_row(self.original, task, self.proof, meta, method, "complete")
        row.update(measure(schedule, banks["evaluation"]), feasible=True)
        if method == "CP-LEX":
            native = {"solver_infos": {"EffectiveWorkers": 2}, "objective_values": [1, 2]}
            incumbent = folder / "cp/attempts/fixture/incumbents/000001.json"
            write_json(incumbent, {"snapshot": saved, "native": native})
            write_json(folder / "cp/result.json", {"status": "complete", "task": task,
                "proof_sha256": digest(self.proof), "best_incumbent": incumbent.relative_to(self.base).as_posix(),
                "best_incumbent_sha256": file_hash(incumbent), "native_final": native, "budget": {"charged_seconds": 10}})
            row["native"] = native
        else:
            write_json(folder / "coaml_schedule.json", saved)
        write_json(folder / f"{method}.json", row)
        return row

    def test_import_reuses_each_verified_method_and_pairs_results(self):
        uniform = self.save_source_result(0, "frozen_COAML")
        self.save_source_result(2, "CP-LEX")
        self.save_source_result(2, "frozen_COAML")
        base, proof, tasks = prepare(self.config, self.root)
        for task in self.tasks[::2]:
            for name in ("case.json", "calibration.npy", "optimization.npy", "evaluation.npy"):
                file = Path("cases") / task["case_id"] / name
                self.assertEqual((self.base / file).read_bytes(), (base / file).read_bytes())
        self.assertEqual(pending_indices(proof, tasks), [0, 1, 3])
        failure = {"status": "no_incumbent", "failure": None, "best_incumbent": None,
                   "budget": {"charged_seconds": 10}}
        with patch("srl.duration_law_comparison.runner.run_coaml") as coaml, patch(
            "srl.duration_law_comparison.runner.run_cp", return_value=failure
        ) as cp:
            run_case(self.config, self.root, base, proof, tasks[0], "unused.json")
            cp.assert_called_once()
            coaml.assert_not_called()
            run_case(self.config, self.root, base, proof, tasks[2], "unused.json")
            cp.assert_called_once()
            coaml.assert_not_called()

        task = tasks[1]
        meta, _ = load_case(base, proof, task)
        row = empty_row(self.config, task, proof, meta, "frozen_COAML", "complete")
        for metric in ("planned_makespan", "mean_start_deviation", "productive_mean_start_deviation",
                       "realized_makespan_mean"):
            row[metric] = uniform[metric] + 0.5
        write_json(task_folder(base, task) / "frozen_COAML.json", {**row, "feasible": True})
        coverage = report(self.config, base, proof, tasks)
        self.assertEqual(coverage["rows"], 8)
        self.assertEqual(coverage["reused_rows"], 3)
        self.assertEqual(coverage["feasible_law_pairs"], 1)
        with (base / "paired_differences.csv").open(newline="", encoding="utf-8") as handle:
            pairs = list(csv.DictReader(handle))
        pair = next(row for row in pairs if row["paired_feasible"] == "True")
        self.assertEqual(pair["uniform_origin"], "reused")
        self.assertEqual(float(pair["delta_mean_start_deviation"]), 0.5)
        self.assertEqual(prepare(self.config, self.root), (base, proof, tasks))

    def test_tampered_uniform_banks_block_preparation(self):
        folder = self.base / "cases" / self.tasks[0]["case_id"]
        (folder / "calibration.npy").write_bytes(b"modified")
        with self.assertRaisesRegex(ValueError, "Duration bank changed: calibration"):
            prepare(self.config, self.root)
