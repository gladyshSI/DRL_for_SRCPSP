"""Restricted persistence, immutable inference export and exact CPU resume."""

from dataclasses import replace
import io
import json
from pathlib import Path
import random
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from rl.policy_factory import load_policy
from rl.replay_buffer import _retained_bytes
from rl.actor import DEFAULT_CHECKPOINT
from rl.graph_dataset import PROJECT_ROOT
from rl.instance_dataset import DEFAULT_INSTANCE_DIR
from rl.training_checkpoint import (RunCheckpoints, _digest, _global_rng, load_training_checkpoint,
                                    save_best_policy, save_training_checkpoint)
from srl.train_srl import main
from tests import test_srl_trainer as training_fixtures
from tests.test_srl_policy_factory import write_checkpoint
from tests.test_srl_stochastic_instances import InstanceFixture


def assert_tree(test, left, right):
    if isinstance(left, torch.Tensor):
        test.assertIsInstance(right, torch.Tensor)
        test.assertEqual(left.dtype, right.dtype)
        torch.testing.assert_close(left.cpu(), right.cpu(), rtol=0, atol=0)
    elif isinstance(left, dict):
        test.assertEqual(set(left), set(right))
        for key in left:
            assert_tree(test, left[key], right[key])
    elif isinstance(left, (list, tuple)):
        test.assertEqual(type(left), type(right))
        test.assertEqual(len(left), len(right))
        for a, b in zip(left, right):
            assert_tree(test, a, b)
    else:
        test.assertEqual(left, right)


class TrainingCheckpointTests(InstanceFixture):
    dataset = training_fixtures.TrainerTests.dataset
    trainer = training_fixtures.TrainerTests.trainer

    @classmethod
    def setUpClass(cls):
        cls.previous_threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.previous_threads)

    def setUp(self):
        super().setUp()
        self.checkpoint = write_checkpoint(self.root / "source.pth")
        self.prepare()
        self.dataset_path = self.root / "data/instances/instance_manifest.json"
        self.path = self.root / "run/training.pt"

    def load(self, path=None, **kwargs):
        return load_training_checkpoint(self.path if path is None else path, project_root=self.root, **kwargs)

    def saved(self, **kwargs):
        trainer = self.trainer(**kwargs)
        trainer.run(1, final_validation=False)
        save_training_checkpoint(trainer, self.path)
        return trainer

    def rewrite(self, change):
        payload = torch.load(self.path, map_location="cpu", weights_only=True)
        payload.pop("sha256")
        change(payload)
        payload["sha256"] = _digest(payload)
        torch.save(payload, self.path)

    def assert_sessions(self, left, right):
        self.assertEqual(left.config, right.config)
        self.assertEqual(left.policy.fingerprints(), right.policy.fingerprints())
        for a, b in ((left.critic, right.critic), (left.critic_learner.target, right.critic_learner.target)):
            assert_tree(self, dict(a.state_dict()), dict(b.state_dict()))
        for a, b in ((left.actor_learner, right.actor_learner), (left.critic_learner, right.critic_learner)):
            assert_tree(self, a.optimizer.state_dict(), b.optimizer.state_dict())
        assert_tree(self, left.actor_learner.sampler.get_rng_state(), right.actor_learner.sampler.get_rng_state())
        assert_tree(self, left.best_actor_state, right.best_actor_state)
        self.assertEqual(left._instance_rng.getstate(), right._instance_rng.getstate())
        self.assertEqual(left.replay._rng.getstate(), right.replay._rng.getstate())
        self.assertEqual(left.replay.size_bytes, right.replay.size_bytes)
        self.assertEqual(training_fixtures.without_times(left.report()), training_fixtures.without_times(right.report()))

    def test_models_optimizers_gradients_modes_replay_and_rng_roundtrip(self):
        trainer = self.saved()
        before_rng = _global_rng()
        # The loader must restore the recorded RNGs, not the caller's new states.
        random.random()
        np.random.rand(7)
        torch.rand(7)
        loaded = self.load()
        assert_tree(self, before_rng, _global_rng())
        self.assert_sessions(trainer, loaded)
        for a, b in ((trainer.policy.actor, loaded.policy.actor), (trainer.critic, loaded.critic)):
            self.assertEqual([m.training for m in a.modules()], [m.training for m in b.modules()])
            for pa, pb in zip(a.parameters(), b.parameters()):
                assert_tree(self, pa.grad, pb.grad)
                self.assertNotEqual(pa.untyped_storage().data_ptr(), pb.untyped_storage().data_ptr())
        # Sampling after reload checks both replay order and its exact RNG cursor.
        a, b = trainer.replay.sample_batch(2), loaded.replay.sample_batch(2)
        assert_tree(self, a.states.critic.to_dict(), b.states.critic.to_dict())
        assert_tree(self, a.states.actions, b.states.actions)
        assert_tree(self, a.rewards, b.rewards)
        self.assertFalse(any(p.requires_grad or p.grad is not None for p in loaded.critic_learner.target.parameters()))

    def test_uninterrupted_and_resumed_cpu_learning_match_exactly(self):
        for init, buffers in (("scratch", "pretrained"), ("coaml", "zero")):
            with self.subTest(init=init, buffers=buffers):
                uninterrupted = self.trainer(init=init, buffers=buffers)
                split = self.trainer(init=init, buffers=buffers)
                uninterrupted.run(3)
                split.run(1, final_validation=False)
                path = self.root / f"run/{init}_{buffers}.pt"
                save_training_checkpoint(split, path)
                resumed = self.load(path)
                resumed.run(2)
                self.assert_sessions(uninterrupted, resumed)

    def test_checkpoint_before_training_and_empty_replay_resume(self):
        trainer = self.trainer()
        save_training_checkpoint(trainer, self.path)
        loaded = self.load()
        self.assert_sessions(trainer, loaded)
        self.assertEqual(len(loaded.replay), 0)
        self.assertIsNone(loaded.best_actor_state)
        loaded.run(1)
        self.assertEqual(loaded.completed_episodes, 1)

    def test_replay_eviction_order_and_byte_accounting_survive_resume(self):
        trainer = self.saved(batch_size=1, replay_max_entries=2)
        record = trainer.replay._entries[0][0]
        shared = replace(record.next_state, instance_id=record.state.instance_id)
        copied = replace(shared, instance_id=record.state.instance_id.encode().decode())
        self.assertIsNot(copied.instance_id, shared.instance_id)
        self.assertEqual(replace(record, next_state=shared).nbytes, replace(record, next_state=copied).nbytes)
        small, expanded = {"a": 1}, dict.fromkeys(range(100))
        for key in tuple(expanded):
            del expanded[key]
        expanded.update(small)
        self.assertEqual(_retained_bytes(small), _retained_bytes(expanded))
        loaded = self.load()
        self.assertEqual(len(loaded.replay), 2)
        self.assertEqual(loaded.replay.size_bytes, trainer.replay.size_bytes)
        a, b = trainer.replay.sample_batch(2), loaded.replay.sample_batch(2)
        assert_tree(self, a.states.critic.to_dict(), b.states.critic.to_dict())
        assert_tree(self, a.done, b.done)
        trainer.run(1)
        loaded.run(1)
        self.assert_sessions(trainer, loaded)

    def test_training_and_inference_load_without_original_coaml_file(self):
        trainer = self.saved()
        best_path = self.root / "run/best.pt"
        save_best_policy(trainer, best_path)
        self.checkpoint.rename(self.root / "source_moved.pth")
        self.assert_sessions(trainer, self.load())
        best = load_policy(best_path)
        self.assertEqual(best.fingerprints()["actor"], trainer.report()["best_validation"]["actor_sha256"])
        self.assertEqual(best.provenance["dataset"], trainer.dataset.metadata())
        self.assertEqual(best.fingerprints()["buffers"], trainer.policy.fingerprints()["buffers"])

    def test_export_selects_best_snapshot_without_mutating_online_actor(self):
        trainer = self.trainer()
        trainer.validate()
        best_hash = trainer.report()["best_validation"]["actor_sha256"]
        with torch.no_grad():
            next(trainer.policy.actor.parameters()).add_(0.5)
        before, rng = trainer.policy.fingerprints(), _global_rng()
        path = self.root / "run/best.pt"
        save_best_policy(trainer, path)
        self.assertEqual(load_policy(path).fingerprints()["actor"], best_hash)
        self.assertEqual(trainer.policy.fingerprints(), before)
        assert_tree(self, rng, _global_rng())
        with self.assertRaises(FileExistsError):
            save_best_policy(trainer, path)

    def test_save_is_read_only_and_never_overwrites_source_or_checkpoint(self):
        trainer = self.saved()
        source, saved = self.checkpoint.read_bytes(), self.path.read_bytes()
        rng = _global_rng()
        with self.assertRaises(FileExistsError):
            save_training_checkpoint(trainer, self.path)
        with self.assertRaises(FileExistsError):
            save_training_checkpoint(trainer, self.checkpoint)
        self.assertEqual(source, self.checkpoint.read_bytes())
        self.assertEqual(saved, self.path.read_bytes())
        assert_tree(self, rng, _global_rng())
        with self.assertRaises(ValueError):
            save_training_checkpoint(trainer, self.dataset_path.parent / "new.pt")

    def test_failed_atomic_write_leaves_no_published_partial_file(self):
        trainer = self.trainer()

        def fail(payload, path):
            path.write_bytes(b"incomplete")
            raise OSError("simulated disk error")

        with patch("rl.training_checkpoint.torch.save", side_effect=fail):
            with self.assertRaisesRegex(OSError, "disk error"):
                save_training_checkpoint(trainer, self.path)
        self.assertFalse(self.path.exists())
        self.assertEqual(list(self.path.parent.iterdir()), [])

    def test_incomplete_episode_cannot_be_checkpointed_or_reentered(self):
        trainer = self.trainer()
        with patch.object(trainer._env, "step", side_effect=RuntimeError("failed step")):
            with self.assertRaisesRegex(RuntimeError, "failed step"):
                trainer.run_episode()
        self.assertFalse(trainer.at_episode_boundary)
        with self.assertRaisesRegex(ValueError, "boundary"):
            save_training_checkpoint(trainer, self.path)
        with self.assertRaises(RuntimeError):
            trainer.run_episode()

    def test_payload_uses_only_primitives_and_tensors(self):
        self.saved()
        payload = torch.load(self.path, map_location="cpu", weights_only=True)
        forbidden = {"sigma_ratio", "beta_ratio", "calibration_samples", "stream_seeds"}

        def check(value):
            if isinstance(value, torch.Tensor):
                self.assertEqual(value.device.type, "cpu")
                self.assertFalse(value.requires_grad)
            elif type(value) is dict:
                self.assertFalse(forbidden & set(value))
                for child in value.values():
                    check(child)
            elif type(value) in (list, tuple):
                for child in value:
                    check(child)
            else:
                self.assertTrue(value is None or type(value) in (str, int, float, bool))
        check(payload)

    def test_truncated_unsafe_and_checksum_corrupt_files_are_rejected(self):
        self.saved()
        payload = torch.load(self.path, weights_only=True)
        payload["counters"]["episodes"] += 1
        torch.save(payload, self.path)
        with self.assertRaisesRegex(ValueError, "checksum"):
            self.load()
        self.path.write_bytes(b"truncated torch file")
        with self.assertRaises(ValueError):
            self.load()
        torch.save({"format_version": "structured-training-checkpoint-v1", "object": np.arange(2)}, self.path)
        with self.assertRaisesRegex(ValueError, "Unsupported"):
            self.load()

    def test_changed_code_versions_threads_and_requested_config_are_rejected(self):
        trainer = self.saved()
        with self.assertRaisesRegex(ValueError, "configuration differs"):
            self.load(expected_config=replace(trainer.config, temperature=0.5))
        with patch("rl.training_checkpoint._environment", return_value={}):
            with self.assertRaisesRegex(ValueError, "software/backend/thread"):
                self.load()
        for key in ("versions", "implementation"):
            original = self.path.read_bytes()
            self.rewrite(lambda payload: payload[key].update({next(iter(payload[key])): "changed"}))
            with self.assertRaisesRegex(ValueError, "incompatible"):
                self.load()
            self.path.write_bytes(original)

    def test_dataset_change_and_invalid_replay_are_rejected(self):
        self.saved()
        original = self.dataset_path.read_bytes()
        self.dataset_path.write_bytes(original + b" ")
        with self.assertRaisesRegex(ValueError, "Dataset manifests"):
            self.load()
        self.dataset_path.write_bytes(original)
        self.rewrite(lambda payload: payload["replay"]["records"][0]["state"].update({"instance_id": "test-instance"}))
        with self.assertRaisesRegex(ValueError, "training split"):
            self.load()

    def test_bad_optimizer_and_validation_bank_leave_global_rng_unchanged(self):
        self.saved()
        original = self.path.read_bytes()
        self.rewrite(lambda p: next(iter(p["critic_optimizer"]["state"].values())).update({"exp_avg": torch.zeros(1)}))
        rng = _global_rng()
        with self.assertRaisesRegex(ValueError, "optimizer moment"):
            self.load()
        assert_tree(self, rng, _global_rng())
        self.path.write_bytes(original)
        self.rewrite(lambda p: p["validation_banks"].update({next(iter(p["validation_banks"])): "bad-hash"}))
        with self.assertRaisesRegex(ValueError, "validation bank"):
            self.load()
        assert_tree(self, rng, _global_rng())

    def test_run_writer_saves_periodic_final_best_and_json_after_validation(self):
        trainer = self.trainer()
        writer = RunCheckpoints(trainer, self.root / "output", every=1)
        trainer.run(2, on_episode_end=writer.after_episode)
        writer.finish(trainer)
        self.assertEqual(len(list(writer.directory.glob("training_*.pt"))), 2)
        self.assertEqual(len(list(writer.directory.glob("report_*.json"))), 2)
        self.assertGreaterEqual(len(list(writer.directory.glob("best_*.pt"))), 1)
        self.assertEqual(json.loads(writer.report_path.read_text(encoding="utf-8")), trainer.report())
        restored = self.load(writer.last_checkpoint)
        self.assert_sessions(trainer, restored)
        self.assertEqual(restored.report()["validations"][-1]["episode"], 2)
        with self.assertRaises(FileExistsError):
            RunCheckpoints(trainer, writer.directory)

    def test_inconsistent_counters_rng_and_terminal_replay_are_rejected(self):
        self.saved()
        original, rng = self.path.read_bytes(), _global_rng()
        mutations = (
            lambda p: p["counters"]["reward_draws"].update({next(iter(p["counters"]["reward_draws"])): 100}),
            lambda p: p["rng"]["matching"].update({"forward": torch.zeros(1, dtype=torch.uint8)}),
            lambda p: p["replay"]["records"][-1].update({"next_state": p["replay"]["records"][-1]["state"]}),
        )
        for mutate in mutations:
            self.path.write_bytes(original)
            self.rewrite(mutate)
            with self.assertRaises(ValueError):
                self.load()
            assert_tree(self, rng, _global_rng())

    def test_pycharm_main_saves_then_resumes_with_saved_settings(self):
        options = {"dataset_manifest_path": self.dataset_path, "checkpoint_path": self.checkpoint,
                   "init_mode": "coaml", "buffer_mode": "zero", "seed": 4, "episodes": 1,
                   "job_counts": (8,), "train_instances_per_size": 1, "batch_size": 2,
                   "train_scenarios": 8, "validation_scenarios": 8, "warmup_episodes": 0,
                   "warmup_critic_updates": 0, "n_candidates": 2, "n_fy_samples": 2,
                   "critic_chunk_size": 2, "progress": False, "project_root": self.root}
        threads = torch.get_num_threads()
        with patch("sys.stdout", new_callable=io.StringIO):
            first = main(**options, final_validation=False, output_dir="first")
            self.checkpoint.rename(self.root / "source_moved.pth")
            resumed = main(resume_from=first.last_checkpoint_path, episodes=1,
                           output_dir="second", progress=False, project_root=self.root)
        self.assertEqual(resumed.completed_episodes, 2)
        self.assertEqual(resumed.config, first.config)
        self.assertEqual(resumed.policy.metadata["init_mode"], "coaml")
        self.assertEqual(resumed.policy.metadata["buffer_mode"], "zero")
        self.assertTrue(resumed.last_checkpoint_path.exists())
        self.assertTrue(resumed.best_policy_path.exists())
        self.assertEqual(torch.get_num_threads(), threads)

    def test_automatic_run_directories_are_unique(self):
        trainer = self.trainer()
        a, b = RunCheckpoints(trainer), RunCheckpoints(trainer)
        self.assertNotEqual(a.directory, b.directory)
        self.assertTrue(a.directory.is_relative_to(self.root / "data/structured_rl/runs"))

    def test_resume_in_a_fresh_python_process_matches_in_process_continuation(self):
        trainer = self.saved()
        trainer.run(1, final_validation=False)
        code = """
import sys
import torch
sys.path.insert(0, sys.argv[1])
torch.set_num_threads(1)
from rl.training_checkpoint import load_training_checkpoint, save_training_checkpoint
session = load_training_checkpoint(sys.argv[3], project_root=sys.argv[2])
session.run(1, final_validation=False)
save_training_checkpoint(session, session.dataset.root / 'run/from_process.pt')
"""
        result = subprocess.run([sys.executable, "-B", "-c", code, str(PROJECT_ROOT), str(self.root), str(self.path)],
                                capture_output=True, text=True, timeout=90)
        self.assertEqual(result.returncode, 0, result.stderr)
        loaded = self.load(self.root / "run/from_process.pt")
        self.assert_sessions(trainer, loaded)

    def test_actual_saved_32_job_gnn_checkpoint_roundtrip(self):
        manifest = PROJECT_ROOT / DEFAULT_INSTANCE_DIR / "instance_manifest.json"
        if not manifest.exists() or not DEFAULT_CHECKPOINT.exists():
            self.skipTest("Saved v2 dataset and original checkpoint required")
        with patch("sys.stdout", new_callable=io.StringIO):
            trainer = main(episodes=1, job_counts=(32,), train_instances_per_size=1, batch_size=2,
                           train_scenarios=8, validation_scenarios=8, warmup_episodes=1,
                           warmup_critic_updates=0, actor_update_every=1, n_candidates=2, n_fy_samples=2,
                           critic_chunk_size=2, progress=False, save_checkpoints=False)
        with tempfile.TemporaryDirectory(prefix=".srl_checkpoint_test_", dir=PROJECT_ROOT) as directory:
            path = Path(directory) / "training.pt"
            self.assertTrue(path.resolve().is_relative_to(PROJECT_ROOT.resolve()))
            save_training_checkpoint(trainer, path)
            loaded = load_training_checkpoint(path)
            self.assert_sessions(trainer, loaded)
            self.assertEqual(loaded.completed_episodes, 1)
            self.assertEqual(loaded.actor_learner.update_count, 1)


if __name__ == "__main__":
    unittest.main()
