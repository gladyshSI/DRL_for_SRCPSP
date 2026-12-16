"""Cluster orchestration checks using ONLY tiny synthetic unit fixtures on CPU."""

from contextlib import contextmanager
from dataclasses import replace
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import zipfile

import torch

from rl.experiment_config import ExperimentConfig, experiment_plan, load_experiment_config
from rl.graph_dataset import PROJECT_ROOT
from rl.policy_comparison import compare_trained_policies, paired_statistics, save_comparison
from rl.policy_factory import build_policy, load_policy
from rl.trainer import SRLTrainer
from rl.training_checkpoint import save_training_checkpoint
from srl.cluster_preflight import main as preflight
from srl.prepare_cluster_bundle import main as package, verify_transfer
from srl.run_srl_experiment import main
from tests.test_srl_policy_factory import write_checkpoint
from tests.test_srl_stochastic_instances import InstanceFixture


class ClusterTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.previous_threads = torch.get_num_threads()
        torch.set_num_threads(1)
        cls.addClassCleanup(torch.set_num_threads, cls.previous_threads)
        cls.fixture = InstanceFixture()
        cls.fixture.setUp()
        cls.addClassCleanup(cls.fixture.tearDown)
        cls.fixture.prepare()
        cls.root = cls.fixture.root
        cls.source = write_checkpoint(cls.root / "source.pth")
        cls.config = ExperimentConfig(name="tiny_cluster", dataset_manifest_path="data/instances/instance_manifest.json",
                                      checkpoint_path="source.pth", job_counts=(8,), seeds=(3,),
                                      episodes=1, train_instances_per_size=1, validation_instances_per_size=1,
                                      evaluation_instances_per_size=1, device="cpu", torch_threads=1, interop_threads=None,
                                      validation_scenarios=8, test_scenarios=8, bootstrap_samples=32,
                                      training={"batch_size": 2, "train_scenarios": 8, "validation_scenarios": 8,
                                                "warmup_episodes": 0, "warmup_critic_updates": 0, "actor_update_every": 1,
                                                "validate_every": 2, "n_candidates": 2, "n_fy_samples": 2, "critic_chunk_size": 2})
        cls.config_path = cls.write_config(cls.config)
        cls.results = [main(cls.config_path, stage="train", task_index=i, execute=True,
                            progress=False, project_root=cls.root) for i in range(4)]

    @classmethod
    def write_config(cls, config):
        path = cls.root / "srl/configs" / (config.name+".json")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"schema_version": 1, **config.to_dict()}), encoding="utf-8")
        return path

    def test_default_is_read_only_plan_even_with_train_stage(self):
        before = set(self.root.rglob("*"))
        with patch("srl.run_srl_experiment._execute_trial", side_effect=AssertionError("training started")):
            result = main(self.config_path, stage="train", project_root=self.root)
        self.assertEqual(result["stage"], "dry_run_no_training")
        self.assertEqual(result["task_count"], 4)
        self.assertEqual(before, set(self.root.rglob("*")))

    def test_task_grid_and_normalized_config_are_reproducible(self):
        config = load_experiment_config(self.config_path, project_root=self.root)
        self.assertEqual(config.sha256, self.config.sha256)
        study = replace(config, seeds=(0, 1, 2))
        self.assertEqual(len(study.tasks), 12)
        self.assertEqual([t["index"] for t in study.tasks], list(range(12)))
        for mode in study.buffer_modes:
            for seed in study.seeds:
                self.assertEqual({t["init_mode"] for t in study.tasks if t["buffer_mode"] == mode and t["seed"] == seed},
                                 {"scratch", "coaml"})
        self.assertEqual(config.training_config(3).seed, 3)

    def test_invalid_config_counts_modes_and_unknown_keys_are_rejected(self):
        for changes in ({"seeds": (0, 0)}, {"job_counts": ()}, {"buffer_modes": ("learned",)},
                        {"episodes": 0}, {"name": "../bad"}, {"torch_threads": 0},
                        {"training": {"seed": 1}}, {"training": {"batch_size": 0}}):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                replace(self.config, **changes)
        path = self.root / "unknown.json"
        path.write_text(json.dumps({"schema_version": 1, "surprise": 5}), encoding="utf-8")
        with self.assertRaises(ValueError):
            load_experiment_config(path, project_root=self.root)

    def test_cuda_execution_does_not_silently_fall_back_to_cpu(self):
        config = replace(self.config, name="no_cuda", device="cuda:0")
        path = self.write_config(config)
        with patch("torch.cuda.is_available", return_value=False):
            with self.assertRaisesRegex(RuntimeError, "GPU node"):
                main(path, stage="train", execute=True, progress=False, project_root=self.root)
        self.assertFalse((self.root / config.directory).exists())

    def test_completed_trials_have_updates_checkpoints_and_selected_best_policies(self):
        for result in self.results:
            self.assertEqual(result["status"], "complete")
            self.assertGreater(result["actor_updates"], 0)
            self.assertEqual(result["completed_episodes"], 1)
            self.assertIsInstance(result["actor_weights_changed"], bool)
            self.assertGreaterEqual(result["completed_episode_seconds"], 0)
            self.assertGreaterEqual(result["completed_validation_seconds"], 0)
            self.assertTrue((self.root / result["last_checkpoint"]).is_file())
            best = load_policy(self.root / result["best_policy"])
            self.assertEqual(best.metadata["init_mode"], result["task"]["init_mode"])
            self.assertEqual(best.metadata["buffer_mode"], result["task"]["buffer_mode"])
            self.assertEqual(best.provenance["dataset"], self.config.dataset(self.root).metadata())

    def test_completed_trial_and_running_trial_are_not_overwritten(self):
        with self.assertRaises(FileExistsError):
            main(self.config_path, stage="train", execute=True, progress=False, project_root=self.root)
        config = replace(self.config, name="reserved")
        path = self.write_config(config)
        base = self.root / config.directory
        base.mkdir(parents=True)
        lock = base / (config.tasks[0]["trial_id"]+".running")
        lock.write_text("another job", encoding="utf-8")
        with self.assertRaises(FileExistsError):
            main(path, stage="train", execute=True, progress=False, project_root=self.root)
        self.assertEqual(lock.read_text(encoding="utf-8"), "another job")

    def test_comparison_pairs_all_arms_on_identical_observations_and_banks(self):
        report = compare_trained_policies(self.config, project_root=self.root)
        self.assertEqual(len(report["policies"]), 6)
        self.assertEqual(len(report["records"]), 6)
        self.assertEqual(len(report["paired_comparisons"]), 6)
        self.assertEqual({r["method"] for r in report["records"]}, {"coaml_zero_shot", "scratch_srl", "coaml_srl"})
        self.assertEqual({r["split"] for r in report["records"]}, {"validation"})
        self.assertEqual(len({r["scenario_bank_sha256"] for r in report["records"]}), 1)
        self.assertEqual(len({r["calibration_sha256"] for r in report["records"]}), 1)
        for mode in self.config.buffer_modes:
            self.assertEqual(len({p["fingerprints"]["buffers"] for p in report["policies"] if p["metadata"]["buffer_mode"] == mode}), 1)
        self.assertTrue(all(r["feasible"] for r in report["records"]))
        self.assertEqual(len(report["learning_curves"]), 4)
        self.assertTrue(all(row["seeds"] == 1 for row in report["seed_aggregates"]))
        self.assertTrue(all(all(value is None for value in row["sample_std_over_seeds"].values())
                            for row in report["seed_aggregates"]))
        a = save_comparison(self.config, report, project_root=self.root)
        b = save_comparison(self.config, report, project_root=self.root)
        self.assertNotEqual(a, b)
        self.assertEqual(json.loads(a.read_bytes()), report)

    def test_test_evaluation_is_explicit_and_does_not_update_policies(self):
        before = [(self.root / r["best_policy"]).read_bytes() for r in self.results]
        report = compare_trained_policies(self.config, split="test", project_root=self.root)
        self.assertEqual({r["split"] for r in report["records"]}, {"test"})
        self.assertEqual(before, [(self.root / r["best_policy"]).read_bytes() for r in self.results])
        with self.assertRaises(ValueError):
            compare_trained_policies(self.config, split="train", project_root=self.root)

    def test_comparison_rejects_missing_trials_and_changed_artifacts(self):
        with self.assertRaisesRegex(ValueError, "Missing completed"):
            compare_trained_policies(replace(self.config, name="missing"), project_root=self.root)
        path = self.root / self.results[0]["best_policy"]
        original = path.read_bytes()
        try:
            path.write_bytes(original + b"changed")
            with self.assertRaisesRegex(ValueError, "policy file changed"):
                compare_trained_policies(self.config, project_root=self.root)
        finally:
            path.write_bytes(original)

    def test_comparison_rejects_changed_training_report(self):
        path = self.root / self.results[0]["training_report"]
        original = path.read_bytes()
        try:
            path.write_bytes(original + b" ")
            with self.assertRaisesRegex(ValueError, "Training report changed"):
                compare_trained_policies(self.config, project_root=self.root)
        finally:
            path.write_bytes(original)

    def test_comparison_rejects_changed_core_implementation(self):
        with patch("rl.policy_comparison._implementations", return_value={"changed.py": "different"}):
            with self.assertRaisesRegex(ValueError, "core implementation changed"):
                compare_trained_policies(self.config, project_root=self.root)

    def test_paired_statistics_group_topologies_before_bootstrapping(self):
        records = []
        for fingerprint, base, values in (("a", 10, (11, 12)), ("b", 20, (19, 20))):
            records.append({"method": "coaml_zero_shot", "buffer_mode": "zero", "seed": 0,
                            "instance_id": fingerprint, "graph_fingerprint": fingerprint,
                            "evaluation": {"makespan": base}, "normalized_delay": 0})
            for seed, value in zip((3, 4), values):
                records.append({"method": "scratch_srl", "buffer_mode": "zero", "seed": seed,
                                "instance_id": fingerprint, "graph_fingerprint": fingerprint,
                                "evaluation": {"makespan": value}, "normalized_delay": 0})
        pairs, statistics = paired_statistics(records, 32)
        self.assertEqual(len(pairs), 4)
        self.assertEqual(statistics[0]["topology_groups"], 2)
        self.assertEqual(statistics[0]["topology_mean_deltas"]["makespan_delta"], 0.5)
        self.assertEqual(statistics[0]["outcomes"], {"win": 1, "tie": 1, "loss": 2})

    def test_preemption_saves_completed_boundary_then_resumes_remaining_budget(self):
        config = replace(self.config, name="resume_fixture", episodes=2)
        path = self.write_config(config)

        @contextmanager
        def stopped():
            yield {"signal": 15}

        with patch("srl.run_srl_experiment._stop_signals", stopped):
            interrupted = main(path, stage="train", execute=True, progress=False, project_root=self.root)
        self.assertEqual(interrupted["status"], "interrupted")
        self.assertEqual(interrupted["completed_episodes"], 1)
        self.assertFalse((self.root / config.directory / config.tasks[0]["trial_id"] / "result.json").exists())
        resumed = main(path, stage="train", execute=True, resume_from=interrupted["last_checkpoint"],
                       progress=False, project_root=self.root)
        self.assertEqual(resumed["completed_episodes"], 2)
        self.assertEqual(resumed["status"], "complete")
        self.assertGreater(resumed["actor_updates"], interrupted["actor_updates"])

    def test_insufficient_actor_warmup_is_not_reported_as_completed_training(self):
        config = replace(self.config, name="no_actor", training={**self.config.training, "warmup_critic_updates": 1000})
        with self.assertRaisesRegex(ValueError, "No actor updates"):
            main(self.write_config(config), stage="train", execute=True, progress=False, project_root=self.root)
        self.assertTrue(list((self.root / config.directory).rglob("incomplete_trial.json")))
        self.assertFalse(list((self.root / config.directory).rglob("result.json")))

    def test_resume_at_budget_validates_and_exports_without_extra_episodes(self):
        config = replace(self.config, name="resume_at_budget")
        task = config.tasks[0]
        policy = build_policy(task["init_mode"], task["buffer_mode"], task["seed"], self.source)
        trainer = SRLTrainer(policy, config.dataset(self.root), config.training_config(task["seed"]))
        trainer.run_episode()
        self.assertEqual(trainer.report()["validations"], [])
        checkpoint = self.root / "manual_boundary.pt"
        save_training_checkpoint(trainer, checkpoint)
        result = main(self.write_config(config), stage="train", execute=True, resume_from=checkpoint,
                      progress=False, project_root=self.root)
        self.assertEqual(result["status"], "complete")
        self.assertEqual(result["completed_episodes"], 1)
        self.assertEqual(result["actor_updates"], trainer.actor_learner.update_count)
        report = json.loads((self.root / result["training_report"]).read_bytes())
        self.assertEqual([row["episode"] for row in report["validations"]], [1])
        self.assertTrue((self.root / result["best_policy"]).is_file())

    def test_tiny_cpu_preflight_has_no_training_episodes(self):
        report = preflight(self.config_path, device="cpu", project_root=self.root)
        self.assertTrue(report["no_training_episodes"])
        self.assertEqual(report["tiny_gnn_backward"], "passed")
        self.assertEqual(report["cpu_matching"], "passed")
        self.assertEqual(report["gpu"], None)

    def test_transfer_dry_run_and_archive_preserve_untracked_code_and_data_bytes(self):
        code = self.root / "rl/untracked.py"
        code.parent.mkdir(exist_ok=True)
        code.write_bytes(b"print('fixture')\r\n")
        ignored = self.root / "venv/ignored.py"
        ignored.parent.mkdir(exist_ok=True)
        ignored.write_text("ignored", encoding="utf-8")
        options = {"project_root": self.root, "dataset_manifest_path": self.config.dataset_manifest_path,
                   "checkpoint_path": self.config.checkpoint_path}
        dry = package(**options)
        self.assertEqual(dry["stage"], "transfer_dry_run")
        self.assertIn("rl/untracked.py", dry["paths"])
        self.assertNotIn("venv/ignored.py", dry["paths"])
        archive = self.root / "transfer.zip"
        package(archive, dry_run=False, **options)
        extracted = self.root / "extracted"
        extracted.mkdir()
        with zipfile.ZipFile(archive) as handle:
            self.assertEqual(handle.read("rl/untracked.py"), code.read_bytes())
            handle.extractall(extracted)
        self.assertEqual(verify_transfer(extracted)["stage"], "transfer_verified")
        (extracted / "rl/untracked.py").write_text("changed", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "checksum"):
            verify_transfer(extracted)
        with self.assertRaises(FileExistsError):
            package(archive, dry_run=False, **options)

    def test_slurm_scripts_use_requested_paths_resources_and_gpu_passthrough(self):
        for name in ("train_srl.sh", "compare_srl.sh", "preflight_srl.sh", "diagnose_srl.sh"):
            path = PROJECT_ROOT / "srl/cluster" / name
            raw = path.read_bytes()
            self.assertNotIn(b"\r", raw)
            text = raw.decode()
            for expected in ("#! /bin/bash", "#SBATCH --cpus-per-task=4", "#SBATCH --partition=RTX8000Nodes",
                             "#SBATCH --gres=gpu:1", "#SBATCH --gres-flags=enforce-binding", "srun singularity exec --nv",
                             "/apps/containerCollections/CUDA12/pytorch-NGC-25-01.sif", "/projects/rcpspst/SRL_models/venv/bin/python",
                             "#SBATCH --output=/projects/rcpspst/SRL_models/report/",
                             "#SBATCH --error=/projects/rcpspst/SRL_models/report/",
                             "--bind /projects/rcpspst/SRL_models:/projects/rcpspst/SRL_models",
                             "cd /projects/rcpspst/SRL_models"):
                self.assertIn(expected, text)
        submit = (PROJECT_ROOT / "srl/cluster/submit_srl.sh").read_text()
        self.assertIn("--dependency=", submit)
        self.assertIn("--count-tasks", submit)
        self.assertIn("mkdir -p report", submit)
        self.assertIn("cd /projects/rcpspst/SRL_models", submit)
        self.assertIn("--bind /projects/rcpspst/SRL_models:/projects/rcpspst/SRL_models", submit)
        self.assertIn("/projects/rcpspst/SRL_models/venv/bin/python", submit)


if __name__ == "__main__":
    unittest.main()
