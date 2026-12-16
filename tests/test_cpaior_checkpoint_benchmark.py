"""Regression tests for the independent checkpoint study."""

import csv
from dataclasses import replace
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch

from srl.cpaior import checkpoint_benchmark as benchmark
from srl.cpaior import checkpoint_slurm as slurm
from srl.cpaior.baselines import _serial_plan
from srl.cpaior.cohort import _publish_json
from srl.cpaior.fixtures import diamond_fixture, two_worker_fixture
from srl.cpaior.history import EmpiricalHistory
from srl.cpaior.joint_fixture import fixture_manifest
from srl.cpaior.manifest import GraphSettings, load_manifest
from srl.cpaior.protocol import PlanSnapshot, PublicProject, RevealedObservation, fingerprint
from srl.cpaior.scoring import ExplicitBank, score_checkpoint_plan, score_held_out


class CheckpointBenchmarkTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)

    def test_both_law_batches_have_the_same_independent_job_graph(self):
        manifest = load_manifest(benchmark.BENCHMARK_MANIFEST)
        self.assertEqual(manifest.checkpoints, tuple(2 ** i for i in range(11)))
        first = list(benchmark.tasks(manifest, benchmark.DEFAULT_LAWS))
        second = list(benchmark.tasks(manifest, ("two_point", "gamma")))
        self.assertFalse({key for key, _, _ in first} & {key for key, _, _ in second})
        for batch in (first, second):
            self.assertEqual(sum(stage == "checkpoint-cuda" for _, stage, _ in batch), 60)
            self.assertEqual(sum("/1/" in key and not key.endswith("/score") for key, _, _ in batch), 8)
            self.assertEqual(sum(key.count("/") == 2 and stage != "checkpoint-cuda"
                                 for key, stage, _ in batch), 88)
            self.assertEqual(sum(key.endswith("/score") for key, _, _ in batch), 148)
            for key, stage, parents in batch:
                if key.endswith("/score"):
                    self.assertEqual(parents, (key.removesuffix("/score"),))
                elif key.endswith(f"/{benchmark.FIXED}"):
                    self.assertEqual(parents, (key.rsplit("/", 1)[0] + f"/{benchmark.FROZEN}",))
                else:
                    self.assertEqual(parents, ())

    def test_numpy_aggregates_match_exact_chain_at_different_chunk_sizes(self):
        project = PublicProject("chain", 1, ((0, 1), (1, 2), (2, 3)), ((0,),) * 4)
        short, long = (0, 2, 1, 0), (0, 6, 1, 0)
        plan = PlanSnapshot.commit(project, starts=(0, 0, 2, 3), nominal_durations=short,
                                   assignments=(0,) * 4, worker_orders=((0, 1, 2, 3),), buffers=(0,) * 4,
                                   buffer_placement="before_worker_job")
        bank = ExplicitBank.from_rows(project, (short, long), purpose="held_out", source_id="chain")
        for chunk_size in (1, 2, 3):
            score = score_checkpoint_plan(project, plan, bank, chunk_size=chunk_size)
            self.assertEqual(score["planned_makespan"], 3)
            self.assertEqual(score["expected_start_deviation"], 1)
            self.assertEqual(score["objective"], 4)
            self.assertEqual(score["expected_makespan"], 5)
        fixture = two_worker_fixture()
        rows = (fixture.base.nominal_durations, (0, 2, 4, 2, 1, 0), (0, 2, 4, 2, 1, 0))
        bank = ExplicitBank.from_rows(fixture.project, rows, purpose="held_out", source_id="worker-queues")
        reference = score_held_out(fixture.project, fixture.base, bank)
        score = score_checkpoint_plan(fixture.project, fixture.base, bank, chunk_size=2)
        self.assertEqual(score["objective"], reference.cost)

    def test_best_sample_survives_later_episodes_and_ties(self):
        fixture = two_worker_fixture()
        history = EmpiricalHistory.from_prefix(fixture.project, fixture.prefix)
        manifest = load_manifest(benchmark.BENCHMARK_MANIFEST)
        case = manifest.cases()[0]

        class Learner:
            def __init__(self, *args, **kwargs):
                self.index = 0

            def train_checkpoint(self, project, history, count, *, observe_episode, continue_at_prefix):
                for _ in range(count):
                    self.index += 1
                    wins = self.index in (2, 11)
                    observe_episode(fixture.moved if wins else fixture.base,
                                    {"episode": self.index, "monitored_cost": 1 if wins else 2,
                                     "empirical_cost": 2, "monitoring_bank_id": "common",
                                     "bank_id": f"reward-{self.index}", "policy_version": "fixture"})

        best, report = benchmark.train_best(manifest, fixture.project, history, case, "buffer_ppo", 12,
                                            device="cpu", learner_factory=Learner)
        self.assertEqual(best, fixture.moved)
        self.assertEqual(report["best_episode"], 2)
        self.assertEqual(report["episodes"][-1]["best_so_far"], 1)

    def test_real_ppo_and_joint_batches_update_before_next_rollout(self):
        fixture = diamond_fixture()
        legacy = fixture_manifest()
        checkpoint = replace(load_manifest(benchmark.BENCHMARK_MANIFEST), assignment_srl=legacy.assignment_srl,
                             buffer_ppo=legacy.buffer_ppo, reward_scenarios=legacy.reward_scenarios)
        case = checkpoint.cases()[0]
        history = EmpiricalHistory.from_prefix(fixture.project, fixture.prefix)
        history.advance(RevealedObservation(fixture.prefix.series_id, 2, fixture.held_out_rows[1]))
        for method in ("buffer_ppo", "joint_srl_ppo"):
            with self.subTest(method=method), patch.object(benchmark, "ROLLOUT_EPISODES", 1):
                _, report = benchmark.train_best(checkpoint, fixture.project, history, case, method, 2, device="cpu")
                first, second = report["episodes"]
                self.assertTrue(first["policy_version"].endswith(":0"))
                self.assertNotEqual(first["policy_version"], second["policy_version"])
                self.assertNotEqual(first["reward_bank_id"], second["reward_bank_id"])
                self.assertEqual(first["monitoring_bank_id"], second["monitoring_bank_id"])

    def test_two_batches_reuse_same_lock_and_joint_report(self):
        manifest = replace(load_manifest(benchmark.BENCHMARK_MANIFEST), max_history=2,
                           graphs_by_size=((5, 1),),
                           graph_settings_by_size=((5, GraphSettings(1, (1, 2), (1, 2))),),
                           laws=("uniform", "two_point"), held_out_scenarios=11)
        with TemporaryDirectory() as directory:
            root = Path(directory)
            protocol = {**benchmark.design(manifest), "episodes": 3, "chunk_size": 4,
                        "checkpoint_sha256": benchmark.file_hash(benchmark.DEFAULT_CHECKPOINT)}
            lock = root / "protocol-lock.json"
            _publish_json(lock, {"protocol": protocol, "sha256": fingerprint(protocol)})

            def fake_solve(manifest, root, case, project, history, method, protocol_id, episodes, execfile):
                return _serial_plan(project, history), {"status": "fixture"}

            saved = {}
            for law in manifest.laws:
                benchmark.prepare(manifest, root, (law,))
                for key, stage, _ in benchmark.tasks(manifest, (law,)):
                    partition = benchmark.GPU_PARTITION if stage == "checkpoint-cuda" else benchmark.CPU_PARTITION
                    with (patch.dict(os.environ, {"SLURM_JOB_ID": "42", "SLURM_JOB_PARTITION": partition}),
                          patch.object(benchmark, "solve", fake_solve)):
                        result = benchmark.run_task(manifest, root, key)
                    saved.setdefault(benchmark.output_path(root, key), fingerprint(result))
            selected = list(benchmark.tasks(manifest, manifest.laws))
            states = slurm.task_states(root, selected, live=False)
            output = root / "report"
            benchmark.export_report(manifest, root, manifest.laws, output, states)
            with (output / "results.csv").open(newline="") as source:
                rows = list(csv.DictReader(source))
            self.assertEqual(len(rows), 22)
            self.assertTrue(all(row["status"] == "complete" and row["distance"] and row["objective"] for row in rows))
            self.assertEqual(len(list((root / "score-cache").glob("*/*.json"))), 4)
            self.assertFalse(list(root.rglob("*.npz")))
            for path, value in saved.items():
                self.assertEqual(fingerprint(benchmark.read_json(path)["result"]), value)

    def test_retry_reconnects_active_dependency(self):
        definitions = [("case/1/frozen_coaml", "checkpoint-cpu", ()),
                       ("case/1/frozen_coaml/score", "checkpoint-cpu", ("case/1/frozen_coaml",))]
        states = {definitions[0][0]: {"status": "failed", "job_id": "23", "dependency_jobs": {}},
                  definitions[1][0]: {"status": "active", "job_id": "24",
                                      "dependency_jobs": {definitions[0][0]: "23"}}}
        with (TemporaryDirectory() as directory, patch.object(slurm, "task_states", return_value=states),
              patch.object(slurm.subprocess, "check_output", side_effect=["25\n", "26\n"]) as submit,
              patch.object(slurm.subprocess, "run") as cancel, patch("builtins.print")):
            slurm._dispatch(Path("manifest.json"), Path(directory), definitions, pilot=False, live=True)
            self.assertEqual(submit.call_args_list[0].kwargs["env"]["CPAIOR_DEPENDENCY"], "")
            self.assertEqual(submit.call_args_list[1].kwargs["env"]["CPAIOR_DEPENDENCY"], "afterok:25")
            cancel.assert_called_once_with(["scancel", "24"], check=True)

    def test_pilot_report_locks_the_selected_budget_for_all_four_laws(self):
        manifest = load_manifest(benchmark.BENCHMARK_MANIFEST)
        pilot = benchmark.pilot_manifest(manifest)
        protocol_id = benchmark.pilot_protocol(pilot)
        definitions = list(benchmark.tasks(pilot, pilot.laws, pilot=True))
        with TemporaryDirectory() as directory:
            root = Path(directory)
            pilot_root = root / "pilot"
            for key, stage, _ in definitions:
                result = {"protocol_id": protocol_id, "key": key, "job_id": "42", "law": "uniform"}
                if stage == "checkpoint-cuda":
                    trace = [{"episode": index, "objective": 1, "best_so_far": 1}
                             for index in range(1, 101)]
                    result.update(partition=benchmark.GPU_PARTITION, best_episode=1, empirical_objective=1,
                                  seconds=2, peak_gpu_bytes=100, episodes=trace)
                else:
                    result.update(partition=benchmark.CPU_PARTITION, selected_chunk_size=4096,
                                  reference_seconds=3, timings=[{"chunk_size": 4096, "seconds": 2}])
                benchmark.publish_result(benchmark.output_path(pilot_root, key), result)
            states = slurm.task_states(pilot_root, definitions, live=False)
            output = pilot_root / "report"
            benchmark.export_pilot_report(pilot, pilot_root, pilot.laws, output, states)
            self.assertTrue((output / "objective_curves.png").is_file())
            benchmark.create_lock(manifest, root, 70)
            lock, _ = benchmark.read_lock(manifest, root)
            self.assertEqual((lock["episodes"], lock["chunk_size"]), (70, 4096))
            self.assertEqual(tuple(lock["laws"]), manifest.laws)
            self.assertEqual(len(lock["pilot"]), 10)
