"""Unchanged CP constraints, native solves, paired evaluation and isolation."""

from dataclasses import replace
import json
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from rl.graph_dataset import PROJECT_ROOT
from rl.baselines import scenario_fingerprint
from rl.policy_factory import build_policy, save_policy
from srl.large_scale_coaml.common import load_config
from srl.large_scale_coaml.rewards import right_shift_starts
from srl.cplex_scratch_comparison.common import (
    load_protocol, Protocol, matrix, optimization_bank, publish_json, file_hash,
)
from srl.cplex_scratch_comparison.model import build_model, constraint_fingerprint
from srl.cplex_scratch_comparison.smoke import reference_model, local_fixture, require_smoke
from srl.cplex_scratch_comparison.solutions import (
    sampled_objectives, schedule_from_snapshot, extract_snapshot, replay_audit,
)
from srl.cplex_scratch_comparison.runner import solve_direct, budget_state, run_task
from srl.cplex_scratch_comparison.reporting import compare, freeze_policies, read_results, solver_report
from srl.cplex_scratch_comparison.__main__ import allocation_guard
from tests.test_srl_rewards import make_problem
from tests.test_srl_policy_factory import write_checkpoint


def toy():
    problem = make_problem((0, 2, 3, 0), workers=2, edges=[(0, 1), (0, 2), (1, 3), (2, 3)])
    bank = np.array([[0, 2, 3, 0], [0, 4, 1, 0], [0, 1, 5, 0]], dtype=np.int64)
    return problem, bank


class ModelTests(unittest.TestCase):
    def test_explicit_constraints_equal_both_objectives_and_attachment(self):
        problem, bank = toy()
        reference = reference_model(problem, bank, budget=1)
        for name in ("LEX", "J"):
            cp = build_model(problem, bank, name, sum_of_buf=1)
            self.assertEqual(constraint_fingerprint(cp.model), constraint_fingerprint(reference))

    def test_nominal_makespan_not_padded_sink_end_and_full_denominator(self):
        problem, _ = toy()
        values = sampled_objectives(problem, [0, 0, 0, 3], [0, 0, 0, 1], [[0, 0, 0, 5], [0, 0, 0, 7]])
        self.assertEqual(values["C_nominal"], 3)
        self.assertEqual(values["buffered_sink_end"], 4)
        self.assertEqual(values["D"], .75)
        self.assertEqual(values["J"], 3.75)
        self.assertEqual(values["J_scaled"], 30)
        self.assertEqual(values["sink_delay_sum"], 6)

    def test_objectives_can_disagree_on_schedule_statistics(self):
        a = {"C": 10, "D": 15, "sink_sum": 30}
        b = {"C": 11, "D": 1, "sink_sum": 1}
        self.assertLess((a["C"], a["sink_sum"]), (b["C"], b["sink_sum"]))
        self.assertGreater(a["C"]+a["D"], b["C"]+b["D"])

    def test_import_handles_non_topological_job_ids(self):
        problem = make_problem((0, 2, 1, 0), workers=1, edges=[(0, 2), (2, 1), (1, 3)])
        snapshot = {"starts": [0, 1, 0, 3], "workers": [0]*4, "buffers": [0]*4, "worker_orders": [[0, 2, 1, 3]]}
        schedule, _ = schedule_from_snapshot(problem, snapshot)
        self.assertEqual(schedule.get_execution_orders(), [[0, 2, 1, 3]])
        self.assertEqual(schedule.get_scheduled_start_time(1), 1)

    def test_matrix_is_128_interleaved_pairs(self):
        class Dataset:
            validation_ids = [f"p{i}" for i in range(64)]
            rows = {f"p{i}": {"n_jobs": 32 if i < 32 else 62} for i in range(64)}
        tasks = matrix(Dataset())
        self.assertEqual(len(tasks), 128)
        self.assertEqual(len({(t["instance_id"], t["objective"]) for t in tasks}), 128)
        for a, b in zip(tasks[::2], tasks[1::2]):
            self.assertEqual(a["instance_id"], b["instance_id"])
            self.assertEqual((a["objective"], b["objective"]), ("LEX", "J"))

    def test_fixed_resources_and_wrong_allocation_rejected(self):
        protocol = load_protocol()
        self.assertEqual((protocol.solver_workers, protocol.memory, protocol.partition), (2, "24G", "24CPUNodes"))
        for change in ({"solver_workers": 24}, {"scenario_slots": 31}, {"search_seconds": 2}, {"memory": "48G"}):
            with self.assertRaises(ValueError):
                replace(protocol, **change)
        with patch.dict("os.environ", {"SLURM_JOB_PARTITION": "RTX6000Node", "SLURM_CPUS_PER_TASK": "2"}), self.assertRaises(RuntimeError):
            allocation_guard()

    def test_budget_restarts_do_not_grant_new_two_hours(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            publish_json(root/"attempts/a/accounting.json", {"charged_search_seconds": 70})
            self.assertEqual(budget_state(root, 100)["remaining_seconds"], 30)
            publish_json(root/"attempts/b/accounting.json", {"charged_search_seconds": 30})
            self.assertEqual(budget_state(root, 100)["remaining_seconds"], 0)

    def test_unknown_hard_kill_does_not_reset_budget(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            publish_json(root/"attempts/a/search_start.json", {"epoch": 1})
            value = budget_state(root, 7200)
            self.assertTrue(value["uncertain_hard_kill"])
            self.assertEqual(value["remaining_seconds"], 0)

    def test_additions_installer_never_overwrites_shared_or_conflicting_files(self):
        import hashlib
        from srl.install_cplex_scratch_comparison_bundle import install
        with tempfile.TemporaryDirectory() as temporary:
            root, stage = Path(temporary)/"root", Path(temporary)/"stage"
            (root/"rl").mkdir(parents=True)
            (root/"rl/shared.py").write_bytes(b"shared")
            name = "srl/cplex_scratch_comparison/example.py"
            (stage/name).parent.mkdir(parents=True)
            (stage/name).write_bytes(b"new")
            manifest = {"format": "cp-comparison-addon-v1", "files": {name: hashlib.sha256(b"new").hexdigest()},
                "required_shared_sha256": {"rl/shared.py": hashlib.sha256(b"shared").hexdigest()}}
            (stage/"cp_comparison_transfer_manifest.json").write_text(json.dumps(manifest))
            self.assertEqual(install(root, stage)["shared_files_modified"], 0)
            self.assertEqual(install(root, stage)["added_files"], 0)
            (root/name).write_bytes(b"old variant")
            with self.assertRaises(FileExistsError):
                install(root, stage)
            self.assertEqual((root/name).read_bytes(), b"old variant")
            (root/"rl/shared.py").write_bytes(b"modified shared")
            with self.assertRaises(ValueError):
                install(root, stage)


class NativeSolverTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.engine = shutil.which("cpoptimizer") or shutil.which("cpoptimizer.exe")
        if not cls.engine:
            raise unittest.SkipTest("CP Optimizer not installed")
        cls.temp = tempfile.TemporaryDirectory(prefix="cp_compare_native_")
        cls.root = Path(cls.temp.name)

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def test_real_both_objectives_export_replay_and_certificates(self):
        problem, bank = toy()
        for name in ("LEX", "J"):
            cp = build_model(problem, bank, name, sum_of_buf=1)
            result = solve_direct(cp, self.root/name, seconds=2, execfile=self.engine)
            self.assertEqual(result["status"], "complete", result)
            self.assertTrue(result["native"]["optimal"])
            self.assertEqual(result["native"]["solver_infos"]["EffectiveWorkers"], 2)
            incumbent = json.loads((self.root/name/result["best_incumbent"]).read_bytes())
            values = incumbent["audit"]["native_scenario_objectives"]
            expected = [values["J_scaled"]] if name == "J" else [values["buffered_sink_end"], values["sink_delay_sum"]]
            self.assertEqual(result["native"]["objective_values"], expected)
            self.assertEqual(sum(incumbent["snapshot"]["buffers"]), 1)

    def test_infeasible_binary_mode_budget_is_not_a_zero_cost_schedule(self):
        problem, bank = toy()
        cp = build_model(problem, bank, "J", num_of_buf_modes=1, sum_of_buf=1)
        result = solve_direct(cp, self.root/"infeasible", seconds=1, execfile=self.engine)
        self.assertEqual(result["status"], "no_incumbent")
        self.assertIsNone(result["best_incumbent"])

    def test_restart_starting_point_preserves_constraints(self):
        problem, bank = toy()
        cp = build_model(problem, bank, "J", sum_of_buf=1)
        initial = solve_direct(cp, self.root/"warm_first", seconds=1, execfile=self.engine)
        snapshot = json.loads((self.root/"warm_first"/initial["best_incumbent"]).read_bytes())["snapshot"]
        fresh = build_model(problem, bank, "J", sum_of_buf=1)
        resumed = solve_direct(fresh, self.root/"warm_second", seconds=1, execfile=self.engine, starting_point=snapshot)
        self.assertEqual(resumed["status"], "complete", resumed)
        self.assertEqual(initial["constraint_sha256"], resumed["constraint_sha256"])
        self.assertEqual(initial["native"]["objective_values"], resumed["native"]["objective_values"])

    def test_tiny_timeout_is_recorded_without_fabricated_solution(self):
        problem, bank = toy()
        result = solve_direct(build_model(problem, bank, "J", sum_of_buf=1), self.root/"timeout", seconds=.001, execfile=self.engine)
        self.assertIn(result["status"], ("complete", "no_incumbent"))
        self.assertTrue((self.root/"timeout/worker_result.json").exists())


class ParentProcessTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="cp_parent_")
        self.root = Path(self.temp.name)
        self.protocol = load_protocol()
        self.task = {"index": 0, "objective": "J", "instance_id": "fixture", "n_jobs": 32}
        publish_json(self.root/"banks/fixture.json", {"fixture_only": True})

    def tearDown(self):
        self.temp.cleanup()

    def fake(self, status="complete", *, missing_worker_result=False):
        class Process:
            pid = 999999999
            returncode = 0
            def __init__(inner, command, **kwargs):
                attempt = Path(command[command.index("--attempt-dir")+1])
                publish_json(attempt/"search_start.json", {"epoch": __import__("time").time()-.01})
                native = {"objective_values": [100]}
                publish_json(attempt/"incumbents/000001.json", {"native": native, "snapshot": {}, "audit": {}})
                if not missing_worker_result:
                    publish_json(attempt/"worker_result.json", {"status": status, "native": native, "failure": None})
                else:
                    inner.returncode = 1
            def poll(inner):
                return inner.returncode
            def wait(inner):
                return inner.returncode
        return Process

    def run_parent(self):
        return run_task(self.protocol, None, self.root, {"fixture_only": True}, self.task, config_path="unused.json")

    def test_completed_task_is_not_launched_again(self):
        with patch("srl.cplex_scratch_comparison.runner.subprocess.Popen", self.fake()):
            result = self.run_parent()
        self.assertEqual(result["status"], "complete")
        self.assertTrue(result["best_incumbent"])
        with patch("srl.cplex_scratch_comparison.runner.subprocess.Popen", side_effect=AssertionError("relaunched")):
            self.assertEqual(self.run_parent(), result)

    def test_interrupt_remains_resumable_with_remaining_budget(self):
        with patch("srl.cplex_scratch_comparison.runner.subprocess.Popen", self.fake("interrupted")):
            first = self.run_parent()
        self.assertEqual(first["status"], "interrupted")
        self.assertLess(first["budget"]["remaining_seconds"], 7200)
        self.assertGreater(first["budget"]["remaining_seconds"], 0)
        with patch("srl.cplex_scratch_comparison.runner.subprocess.Popen", self.fake()):
            second = self.run_parent()
        self.assertEqual(second["status"], "complete")
        self.assertLess(second["budget"]["remaining_seconds"], first["budget"]["remaining_seconds"])

    def test_worker_failure_is_not_reported_as_a_successful_solve(self):
        with patch("srl.cplex_scratch_comparison.runner.subprocess.Popen", self.fake(missing_worker_result=True)):
            result = self.run_parent()
        self.assertEqual(result["status"], "worker_error")

    def test_unknown_previous_hard_kill_never_starts_another_two_hours(self):
        publish_json(self.root/"tasks/000_J/attempts/old/search_start.json", {"epoch": 1})
        with patch("srl.cplex_scratch_comparison.runner.subprocess.Popen", side_effect=AssertionError("unbudgeted launch")):
            result = self.run_parent()
        self.assertEqual(result["status"], "budget_uncertain_after_hard_kill")

    def test_watchdog_terminates_only_its_owned_process(self):
        owned = []
        class Process:
            pid, returncode = 999999998, None
            def __init__(inner, command, **kwargs):
                owned.append(inner)
                attempt = Path(command[command.index("--attempt-dir")+1])
                publish_json(attempt/"search_start.json", {"epoch": 0})
            def poll(inner):
                return inner.returncode
            def wait(inner):
                return inner.returncode
        def terminate(process, **kwargs):
            self.assertIs(process, owned[0])
            process.returncode = -15
        with patch("srl.cplex_scratch_comparison.runner.subprocess.Popen", Process), \
                patch("srl.cplex_scratch_comparison.runner.terminate_owned", side_effect=terminate) as stop, \
                patch("srl.cplex_scratch_comparison.runner.time.time", return_value=10000), \
                patch("srl.cplex_scratch_comparison.runner.time.sleep"), \
                patch("srl.cplex_scratch_comparison.runner.tree_rss", return_value=1000):
            result = self.run_parent()
        self.assertEqual(stop.call_count, 1)
        self.assertIsNone(result["best_incumbent"])


class DataAndReportTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(1)
        cls.protocol = load_protocol()
        cls.dataset = local_fixture(cls.protocol)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def test_true_banks_are_paired_and_not_validation_draws(self):
        observed, hidden = self.dataset.load(self.dataset.validation_ids[0], role="validation")
        a = optimization_bank(observed, hidden, self.protocol)
        b = optimization_bank(observed, hidden, self.protocol)
        self.assertEqual(a, b)
        self.assertEqual(a["source"], "hidden_true_duration_generator")
        self.assertEqual((len(a["durations"]), a["stochastic_scenarios"]), (30, 29))
        self.assertEqual(a["durations"][0], [j.get_duration() for j in observed.problem.jobs])
        self.assertNotEqual(a["duration_bank_sha256"], scenario_fingerprint(hidden.sample_execution(30, stream="validation", draw_index=0)))

    def test_partial_scratch_policy_rejected_before_loading(self):
        with tempfile.TemporaryDirectory() as temporary:
            source = Path(temporary)/"source"
            publish_json(source/"result.json", {"status": "complete", "episodes": 8, "actor_init": "scratch"})
            with self.assertRaises(ValueError):
                freeze_policies(self.protocol, load_config(), self.dataset, Path(temporary)/"output", source_trial=source)

    def test_missing_solver_tasks_are_explicit(self):
        with tempfile.TemporaryDirectory() as temporary:
            with self.assertRaises(ValueError):
                read_results(temporary, matrix(self.dataset))
            result, missing = read_results(temporary, matrix(self.dataset), allow_partial=True)
            self.assertEqual(result, {})
            self.assertEqual(len(missing), 4)

    def test_full_paired_comparison_and_report_from_fixture_policies(self):
        from lib.schedule import Schedule
        from srl.cplex_scratch_comparison.solutions import topological_order
        with tempfile.TemporaryDirectory(prefix="cp_compare_report_") as temporary:
            root = Path(temporary)
            checkpoint = write_checkpoint(root/"tiny.pth")
            cfg = replace(load_config(), checkpoint=str(checkpoint))
            source = root/"scratch_source"
            policy = build_policy("scratch", "pretrained", 0, checkpoint_path=checkpoint)
            source.mkdir()
            result = {"status": "complete", "episodes": 2000, "actor_init": "scratch", "seed": 0, "arm": "D",
                "config": cfg.to_dict(), "dataset": self.dataset.metadata()}
            for name in ("final", "selected"):
                path = source/f"{name}.pt"
                save_policy(policy, path)
                result[name+"_policy"] = path.name
                result[name+"_policy_sha256"] = file_hash(path)
            publish_json(source/"result.json", result)
            base = root/"comparison"
            tasks = matrix(self.dataset)
            for task in tasks:
                observed, hidden = self.dataset.load(task["instance_id"], role="validation")
                problem = observed.problem
                bank = np.asarray(optimization_bank(observed, hidden, self.protocol)["durations"])
                cp = build_model(problem, bank, task["objective"])
                order = topological_order(problem)
                starts, buffers, cursor = [0]*problem.n_jobs, [0]*problem.n_jobs, 0
                for k, j in enumerate(order):
                    buffers[j] = int(k < 5*problem.n_workers)
                    starts[j] = cursor
                    cursor += problem.jobs[j].get_duration()+buffers[j]
                snapshot = {"starts": starts, "workers": [0]*problem.n_jobs, "buffers": buffers,
                    "worker_orders": [order]+[[] for _ in range(problem.n_workers-1)]}
                schedule, _ = schedule_from_snapshot(problem, snapshot)
                snapshot["scenario_starts"] = right_shift_starts(schedule, bank[1:]).tolist()
                audit = replay_audit(cp, snapshot)
                values = audit["native_scenario_objectives"]
                native = {"objective_values": [values["J_scaled"]] if task["objective"] == "J" else [values["buffered_sink_end"], values["sink_delay_sum"]],
                    "objective_bounds": [0] if task["objective"] == "J" else [0, 0], "objective_gaps": [1], "optimal": False}
                path = base/f"tasks/{task['index']:03d}_{task['objective']}/incumbent.json"
                publish_json(path, {"snapshot": snapshot, "audit": audit, "native": native})
                publish_json(path.parent/"result.json", {"status": "complete", "task": task,
                    "best_incumbent": path.relative_to(base).as_posix(), "best_incumbent_sha256": file_hash(path),
                    "budget": {"charged_seconds": 7200}, "native_final": native})
            output = compare(self.protocol, cfg, self.dataset, base, tasks, replicates=20, policy_source_trial=source)
            directory = Path(output["directory"])
            self.assertTrue((directory/"comparison.png").exists())
            self.assertTrue((directory/"per_project.csv").exists())
            summary = json.loads((directory/"summary.json").read_bytes())
            self.assertEqual(summary["primary_policy"], "scratch_final")
            self.assertEqual(len(summary["paired_SRL_minus_CP"]), 4)
            self.assertFalse(summary["test_scenarios_opened"])
            self.assertEqual(summary["compute"]["scenario_schedule_evaluations"], 5*2*1024)
            metadata = json.loads((source/"result.json").read_bytes())
            self.assertEqual(metadata, result)
            self.assertEqual(solver_report(base, tasks)["coverage"], {"complete": 4})


if __name__ == "__main__":
    unittest.main()
