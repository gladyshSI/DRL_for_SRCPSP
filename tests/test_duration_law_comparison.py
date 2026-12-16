"""Duration laws, input isolation, accounting, paired reports and native CP replay."""

from dataclasses import replace
import csv
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from lib.problem import Problem
from lib.schedule import Schedule
from rl.graph_dataset import PROJECT_ROOT, parse_precedence_graph
from srl.cplex_scratch_comparison.model import build_model, constraint_fingerprint
from srl.cplex_scratch_comparison.runner import budget_state, solve_direct
from srl.cplex_scratch_comparison.smoke import reference_model
from srl.cplex_scratch_comparison.solutions import schedule_from_snapshot
from srl.duration_law_comparison.common import (
    Config, allocation_guard, cpu_runtime, digest, file_hash, read_json, write_json,
)
from srl.duration_law_comparison.data import build_case, load_case, prepare, select_records, verify_prepared
from srl.duration_law_comparison.laws import make_law
from srl.duration_law_comparison.reporting import (
    METHODS, empty_row, measure, report, summarize, task_folder,
)
from srl.duration_law_comparison.runner import run_case, run_coaml, run_cp, run_worker
from srl.duration_law_comparison.smoke import require_smoke


def spec_for(n=4, extra=0):
    edges = [(j, j+1) for j in range(n-1)]
    shortcuts = [(a, b) for a in range(n-2) for b in range(a+2, n)]
    edges.extend(shortcuts[:extra])
    return parse_precedence_graph("\n".join(f"{j}:"+",".join(str(b) for a, b in edges if a == j) for j in range(n)))


def record_for(spec, identifier="toy"):
    return {"instance_id": identifier, "graph_fingerprint": spec.fingerprint, "graph_path": f"fixture/{identifier}.txt",
            "n_jobs": spec.n_jobs, "n_workers": 4 if spec.n_jobs == 32 else 5 if spec.n_jobs == 62 else 1,
            "split": "validation"}


class LawTests(unittest.TestCase):
    def test_uniform_inclusive_integer_symmetric_and_strict_width(self):
        config = Config(nominal_values=(2, 6, 10))
        for p in config.nominal_values:
            pmf, params = make_law(p, config.laws[0], np.random.default_rng(p))
            a = params["a_i"]
            self.assertTrue(1 <= a < p)
            np.testing.assert_array_equal(pmf.values, np.arange(p-a, p+a+1))
            np.testing.assert_allclose(pmf.probs, np.full(2*a+1, 1/(2*a+1)))
            self.assertEqual(pmf.e(), p)

    def test_bernoulli_exact_even_outcome_and_individual_q(self):
        for p in (6, 8, 10):
            pmf, params = make_law(p, Config().laws[1], np.random.default_rng(p))
            self.assertTrue(.1 <= params["q_i"] <= .5)
            np.testing.assert_array_equal(pmf.values, [p, 3*p//2])
            np.testing.assert_allclose(pmf.probs, [1-params["q_i"], params["q_i"]])

    def test_ceiling_exact_policy_and_endpoint_probabilities(self):
        law = dict(Config().laws[1])
        pmf, _ = make_law(5, law, np.random.default_rng(1))
        self.assertEqual(pmf.values.tolist(), [5, 8])
        with self.assertRaises(ValueError):
            make_law(5, {**law, "rounding": "exact"}, np.random.default_rng(1))
        for q, support in ((0., [6]), (1., [9])):
            pmf, _ = make_law(6, {**law, "q_min": q, "q_max": q}, np.random.default_rng(1))
            self.assertEqual(pmf.values.tolist(), support)
            self.assertEqual(pmf.probs.tolist(), [1.])
        pmf, _ = make_law(6, {**law, "disruption_multiplier": 1.}, np.random.default_rng(1))
        self.assertEqual(pmf.values.tolist(), [6])

    def test_zero_dummies_bad_laws_and_bad_protocols(self):
        for law in Config().laws:
            pmf, params = make_law(0, law, np.random.default_rng(0))
            self.assertEqual(pmf.to_dict(), {0: 1.})
            self.assertTrue(params["deterministic"])
        for change in ({"nominal_values": (0,)}, {"laws": ({"name": "unknown"},)},
                       {"solver_workers": 24}, {"search_seconds": 7201}):
            with self.assertRaises(ValueError):
                Config(**change)


class CaseTests(unittest.TestCase):
    def test_shared_nominals_reproducibility_calibration_and_independent_streams(self):
        config, spec = Config(evaluation_scenarios=32), spec_for(32)
        row = record_for(spec)
        first, banks = build_case(config, row, spec, config.laws[0])
        repeat, repeated = build_case(config, row, spec, config.laws[0])
        second, _ = build_case(config, row, spec, config.laws[1])
        self.assertEqual(first, repeat)
        self.assertEqual([j["duration"] for j in first["true_problem"]["jobs"]],
                         [j["duration"] for j in second["true_problem"]["jobs"]])
        self.assertNotEqual(first["case_id"], second["case_id"])
        self.assertEqual(len(set(first["seeds"].values())), 3)
        empirical = Problem.from_dict(first["empirical_problem"])
        for name in banks:
            np.testing.assert_array_equal(banks[name], repeated[name])
            np.testing.assert_array_equal(banks[name][:, [0, -1]], 0)
        for j in range(spec.n_jobs):
            values, counts = np.unique(banks["calibration"][:, j], return_counts=True)
            pmf = empirical.jobs[j].get_distribution()
            np.testing.assert_array_equal(pmf.values, values)
            np.testing.assert_allclose(pmf.probs, counts/64)
        np.testing.assert_array_equal(banks["optimization"][0], [j.get_duration() for j in empirical.jobs])
        flipped = replace(config, laws=tuple(reversed(config.laws)))
        unchanged, _ = build_case(flipped, row, spec, first["law_config"])
        self.assertEqual(unchanged, first)

    def test_seeded_cohort_and_guard(self):
        rows = [record_for(spec_for(n, k), f"p{n}_{k:02}") for n in (32, 62) for k in range(32)]
        selected = select_records(Config(), rows)
        self.assertEqual(len(selected), 60)
        self.assertEqual(selected, select_records(Config(), list(reversed(rows))))
        for n in (32, 62):
            self.assertEqual(sum(r["n_jobs"] == n for r in selected), 30)
        with self.assertRaises(ValueError):
            select_records(Config(), rows[:30])
        with patch.dict("os.environ", {"SLURM_JOB_PARTITION": "GPU", "SLURM_CPUS_PER_TASK": "2"}):
            with self.assertRaises(RuntimeError):
                allocation_guard()

    def test_hand_computed_right_shift_metrics_include_dummies(self):
        config, spec = Config(), spec_for()
        meta, _ = build_case(config, record_for(spec), spec, config.laws[0])
        problem = Problem.from_dict(meta["true_problem"])
        p1, p2 = [j.get_duration() for j in problem.jobs[1:-1]]
        schedule = Schedule(problem)
        for j, start in enumerate((0, 0, p1, p1+p2)):
            schedule.schedule_job(0, j, start)
        bank = np.array([[0, p1+2, p2, 0], [0, p1, p2+4, 0]], dtype=np.int64)
        result = measure(schedule, bank)
        self.assertEqual(result["planned_makespan"], p1+p2)
        # Scenario 1: job2 and sink delayed by 2. Scenario 2: sink by 4.
        self.assertEqual(result["mean_start_deviation"], 1.)
        self.assertEqual(result["productive_mean_start_deviation"], .5)
        self.assertEqual(result["realized_makespan_mean"], p1+p2+3.)
        self.assertAlmostEqual(result["realized_makespan_sd"], np.sqrt(2))


class PreparedTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="duration_law_test_")
        self.root = Path(self.temp.name)
        self.config = Config(checkpoint="checkpoint.pth", calibration_samples=8,
                             optimization_random_scenarios=3, evaluation_scenarios=8)
        (self.root / "checkpoint.pth").write_bytes(b"fixture-only")
        (self.root / "source.json").write_text("{}")
        rows, graphs = [], {}
        for n in (32, 62):
            for k in range(30):
                spec = spec_for(n, k)
                row = record_for(spec, f"p{n}_{k:02}")
                rows.append(row)
                graphs[spec.fingerprint] = spec
        with patch("srl.duration_law_comparison.data.source_cohort", return_value=(
                rows, graphs, {"source.json": file_hash(self.root / "source.json")})), patch(
                "srl.duration_law_comparison.data.load_manifest_graph", side_effect=lambda spec, **kwargs: spec):
            self.base, self.proof, self.tasks = prepare(self.config, self.root, local_fixture=True)

    def tearDown(self):
        self.temp.cleanup()

    def test_matrix_full_csv_coverage_missing_values_and_identical_reprepare(self):
        self.assertEqual(len(self.tasks), 120)
        for a, b in zip(self.tasks[::2], self.tasks[1::2]):
            self.assertEqual(a["base_instance_id"], b["base_instance_id"])
            self.assertEqual((a["distribution"], b["distribution"]), ("uniform", "bernoulli"))
        self.assertEqual(prepare(self.config, self.root, local_fixture=True), (self.base, self.proof, self.tasks))
        coverage = report(self.config, self.base, self.proof, self.tasks)
        self.assertEqual((coverage["rows"], coverage["feasible_rows"]), (240, 0))
        with (self.base / "results.csv").open(newline="") as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual(len(rows), 240)
        self.assertTrue(all(r["planned_makespan"] == "" and r["status"] == "pending" for r in rows))
        with (self.base / "summary.csv").open(newline="") as stream:
            groups = list(csv.DictReader(stream))
        self.assertEqual(len(groups), 8)
        self.assertTrue(all(g["n_expected"] == "30" and g["n_valid"] == "0" for g in groups))

    def test_tampered_bank_or_sources_fail_and_fixture_cannot_authorize_cluster(self):
        task = self.tasks[0]
        load_case(self.base, self.proof, task, banks=("calibration", "optimization", "evaluation"))
        path = self.base / "cases" / task["case_id"] / "evaluation.npy"
        path.write_bytes(b"tampered")
        with self.assertRaises(ValueError):
            load_case(self.base, self.proof, task, banks=("evaluation",))
        (self.root / "source.json").write_text("changed")
        with self.assertRaises(ValueError):
            verify_prepared(self.config, self.root, local_fixture=True)
        with self.assertRaises(RuntimeError):
            require_smoke(self.base, self.proof)

    def test_partial_reports_pairing_and_across_instance_standard_deviation(self):
        task = self.tasks[0]
        meta, _ = load_case(self.base, self.proof, task)
        for method in METHODS:
            row = empty_row(self.config, task, self.proof, meta, method, "complete")
            row.update(feasible=True, planned_makespan=20., mean_start_deviation=2.,
                       productive_mean_start_deviation=3., realized_makespan_mean=24.)
            write_json(task_folder(self.base, task) / f"{method}.json", row)
        report(self.config, self.base, self.proof, self.tasks)
        with (self.base / "summary.csv").open(newline="") as stream:
            groups = [g for g in csv.DictReader(stream) if g["n_valid"] == "1"]
        self.assertEqual(len(groups), 2)
        self.assertTrue(all(g["n_paired"] == "1" and g["coverage_complete"] == "False" for g in groups))
        a = row.copy()
        b = {**row, "case_id": "another", "planned_makespan": 22.}
        summary = summarize([a, b])[0]
        self.assertEqual(summary["planned_makespan_mean"], 21.)
        self.assertAlmostEqual(summary["planned_makespan_std"], np.sqrt(2))

    def fake_supervisor(self, status="complete", seconds=5):
        def supervise(command, attempt, remaining):
            self.assertIn("srl.duration_law_comparison", command)
            self.assertLessEqual(remaining, self.config.search_seconds)
            write_json(attempt / "search_start.json", {"epoch": 1})
            write_json(attempt / "worker_result.json", {"status": status, "native": {}, "failure": None})
            write_json(attempt / "accounting.json", {"charged_search_seconds": seconds, "attempt_wall_seconds": seconds})
            return {"termination_reason": "signal" if status == "interrupted" else None}
        return supervise

    def test_interrupt_budget_resume_and_terminal_task_skip(self):
        task = self.tasks[0]
        with patch("srl.duration_law_comparison.runner.supervise", self.fake_supervisor("interrupted")):
            interrupted = run_cp(self.config, self.base, self.proof, task, "fixture.json")
        self.assertEqual(interrupted["status"], "interrupted")
        self.assertEqual(interrupted["budget"]["remaining_seconds"], 7195)
        with patch("srl.duration_law_comparison.runner.supervise", self.fake_supervisor(seconds=2)):
            final = run_cp(self.config, self.base, self.proof, task, "fixture.json")
        self.assertEqual(final["budget"]["charged_seconds"], 7)
        with patch("srl.duration_law_comparison.runner.supervise", side_effect=AssertionError("relaunched")):
            self.assertEqual(run_cp(self.config, self.base, self.proof, task, "fixture.json"), final)

    def test_unknown_hard_kill_exhausts_budget(self):
        folder = task_folder(self.base, self.tasks[0]) / "cp"
        write_json(folder / "attempts/lost/search_start.json", {"epoch": 1})
        self.assertEqual(budget_state(folder, 7200)["remaining_seconds"], 0)

    def test_worker_cannot_consume_corrupt_calibration_or_evaluation_banks(self):
        task = self.tasks[0]
        folder = self.base / "cases" / task["case_id"]
        for name in ("calibration", "evaluation"):
            (folder / f"{name}.npy").write_bytes(b"must never be read by CP worker")
        attempt = task_folder(self.base, task) / "cp/attempts/worker_test"
        write_json(attempt / "request.json", {"task": task, "proof_sha256": digest(self.proof),
                                              "seconds": 1, "starting_incumbent": None})
        with patch("srl.duration_law_comparison.runner.solve_direct", return_value={"status": "complete"}) as solve:
            self.assertEqual(run_worker(self.config, self.base, self.proof, self.tasks, attempt)["status"], "complete")
        self.assertEqual(solve.call_args.args[0].durations.shape, (4, 32))
        self.assertEqual(solve.call_args.kwargs["workers"], 2)

    def test_cp_failure_preserves_previously_saved_coaml_result(self):
        task = self.tasks[0]
        meta, _ = load_case(self.base, self.proof, task)
        coaml = empty_row(self.config, task, self.proof, meta, "frozen_COAML", "complete")
        coaml.update(feasible=True, planned_makespan=100, mean_start_deviation=1,
                     productive_mean_start_deviation=1, realized_makespan_mean=102)
        write_json(task_folder(self.base, task) / "frozen_COAML.json", coaml)
        before = (task_folder(self.base, task) / "frozen_COAML.json").read_bytes()
        cp = {"status": "solver_error", "budget": {"charged_seconds": 1},
              "failure": "license unavailable", "best_incumbent": None}
        with patch("srl.duration_law_comparison.runner.run_cp", return_value=cp):
            result = run_case(self.config, self.root, self.base, self.proof, task, "unused.json")
        self.assertEqual(result["status"], "solver_error")
        self.assertEqual((task_folder(self.base, task) / "frozen_COAML.json").read_bytes(), before)
        self.assertFalse(read_json(task_folder(self.base, task) / "CP-LEX.json")["feasible"])


class FrozenIntegrationTests(unittest.TestCase):
    def test_actual_checkpoint_cpu_empirical_input_only_and_no_weight_updates(self):
        cpu_runtime()
        config, spec = Config(evaluation_scenarios=16), spec_for(32)
        meta, banks = build_case(config, record_for(spec), spec, config.laws[1])
        meta["bank_sha256"] = meta["scenario_fingerprints"]
        task = {"index": 0, **{k: meta[k] for k in ("case_id", "base_instance_id", "distribution", "n_jobs", "n_workers")}}
        proof = {"local_fixture_only": True}
        from srl.construct_srl_schedule import construct_schedule
        def observed_only(problem, actor, buffers):
            self.assertEqual(problem.to_dict(), Problem.from_dict(meta["empirical_problem"]).to_dict())
            self.assertFalse(hasattr(problem, "law_config"))
            return construct_schedule(problem, actor, buffers)
        with tempfile.TemporaryDirectory(prefix="duration_coaml_") as temporary, patch(
                "srl.construct_srl_schedule.construct_schedule", side_effect=observed_only):
            result = run_coaml(config, PROJECT_ROOT, Path(temporary), proof, task, meta, banks["evaluation"])
            self.assertEqual(result["status"], "complete", result.get("error"))
            self.assertTrue(result["feasible"])
            self.assertIn("actor", result["policy_fingerprints"])


class NativeCPTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.engine = shutil.which("cpoptimizer") or shutil.which("cpoptimizer.exe")
        if not cls.engine:
            raise unittest.SkipTest("Native CP Optimizer executable is unavailable")

    def test_each_law_preserves_cp_lex_formulation_and_replays(self):
        config, spec = Config(evaluation_scenarios=16), spec_for()
        for law in config.laws:
            meta, banks = build_case(config, record_for(spec), spec, law)
            problem = Problem.from_dict(meta["true_problem"])
            cp = build_model(problem, banks["optimization"], "LEX", sum_of_buf=1)
            reference = reference_model(problem, banks["optimization"], budget=1)
            self.assertEqual(constraint_fingerprint(cp.model), constraint_fingerprint(reference))
            with tempfile.TemporaryDirectory(prefix="duration_cp_") as temporary:
                result = solve_direct(cp, temporary, seconds=2, execfile=self.engine)
                self.assertEqual(result["status"], "complete", result)
                self.assertEqual(result["native"]["solver_infos"]["EffectiveWorkers"], 2)
                incumbent = read_json(Path(temporary) / result["best_incumbent"])
                schedule, _ = schedule_from_snapshot(problem, incumbent["snapshot"])
                self.assertGreaterEqual(measure(schedule, banks["evaluation"])["mean_start_deviation"], 0)


class InstallerTests(unittest.TestCase):
    def test_checksums_idempotence_conflicts_and_path_escape(self):
        from srl.install_duration_law_comparison_bundle import contained, install
        with tempfile.TemporaryDirectory(prefix="duration_install_") as temporary:
            root, stage = Path(temporary) / "root", Path(temporary) / "stage"
            root.mkdir()
            (root / "shared.py").write_bytes(b"shared")
            name = "srl/duration_law_comparison/example.py"
            (stage / name).parent.mkdir(parents=True)
            (stage / name).write_bytes(b"new")
            manifest = {"format": "duration-law-addon-v1", "files": {name: file_hash(stage / name)},
                        "required_shared_sha256": {"shared.py": file_hash(root / "shared.py")}}
            write_json(stage / "duration_law_transfer_manifest.json", manifest)
            self.assertEqual(install(root, stage)["added_files"], 1)
            self.assertEqual(install(root, stage)["added_files"], 0)
            (root / name).write_bytes(b"conflict")
            with self.assertRaises(FileExistsError):
                install(root, stage)
            with self.assertRaises(ValueError):
                contained(root, "../escape")


if __name__ == "__main__":
    unittest.main()
