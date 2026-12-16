"""Split isolation, collection/learning cadence, fixed validation and live runs."""

from dataclasses import replace
import io
import json
import random
import unittest
from unittest.mock import patch

import numpy as np
import torch

from rl.baselines import scenario_fingerprint
from rl.actor import DEFAULT_CHECKPOINT
from rl.graph_dataset import PROJECT_ROOT
from rl.instance_dataset import DEFAULT_INSTANCE_DIR
from rl.policy_factory import build_policy
from rl.rewards import ScheduleEvaluation
from rl.trainer import SRLTrainer, TrainingConfig, TrainingDataset, actor_update_due
from srl.train_srl import main
from tests.test_srl_policy_factory import write_checkpoint
from tests.test_srl_stochastic_instances import InstanceFixture


def without_times(value):
    if isinstance(value, dict):
        return {k: without_times(v) for k, v in value.items() if k != "seconds"}
    if isinstance(value, list):
        return [without_times(v) for v in value]
    return value


class ConfigurationTests(unittest.TestCase):
    def test_invalid_counts_and_learning_settings(self):
        invalid = ({"seed": True}, {"seed": -1}, {"seed": 2**63}, {"batch_size": 0},
                   {"batch_size": 3, "replay_max_entries": 2}, {"replay_max_bytes": 0},
                   {"train_scenarios": 0}, {"validation_scenarios": 0}, {"validation_draw_index": -1},
                   {"reward_chunk_size": 0}, {"warmup_episodes": -1}, {"warmup_critic_updates": -1},
                   {"actor_update_every": 0}, {"validate_every": 0}, {"actor_learning_rate": 0},
                   {"critic_learning_rate": float("nan")}, {"polyak_rate": 1.1},
                   {"max_grad_norm": 0}, {"temperature": 0}, {"n_candidates": 0},
                   {"n_fy_samples": 0}, {"forward_noise": -0.1}, {"backward_noise": float("inf")},
                   {"fy_noise": -1}, {"critic_chunk_size": 0})
        for kwargs in invalid:
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                TrainingConfig(**kwargs)

    def test_both_warmups_and_global_critic_cadence_at_exact_boundaries(self):
        config = TrainingConfig()
        for episodes, updates, expected in ((19, 1000, False), (20, 999, False), (20, 1000, True),
                                            (20, 1001, False), (20, 1002, True), (21, 1002, True),
                                            (100, 998, False), (0, 2000, False)):
            with self.subTest(episodes=episodes, updates=updates):
                self.assertEqual(actor_update_due(episodes, updates, config), expected)
        immediate = replace(config, warmup_episodes=0, warmup_critic_updates=0, actor_update_every=3)
        self.assertFalse(actor_update_due(0, 0, immediate))
        self.assertTrue(actor_update_due(0, 3, immediate))
        self.assertFalse(actor_update_due(0, 4, immediate))


class TrainerTests(InstanceFixture):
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

    def dataset(self, **kwargs):
        options = {"job_counts": (8,), "train_instances_per_size": 1,
                   "validation_instances_per_size": 1, "max_cached_instances": 1, "project_root": self.root}
        options.update(kwargs)
        return TrainingDataset(self.dataset_path, **options)

    def trainer(self, *, init="scratch", buffers="pretrained", **kwargs):
        settings = {"seed": 3, "batch_size": 2, "train_scenarios": 8, "validation_scenarios": 8,
                    "warmup_episodes": 1, "warmup_critic_updates": 2, "actor_update_every": 2,
                    "validate_every": 2, "n_candidates": 2, "n_fy_samples": 2, "critic_chunk_size": 2}
        settings.update(kwargs)
        config = TrainingConfig(**settings)
        policy = build_policy(init, buffers, config.seed, checkpoint_path=self.checkpoint)
        return SRLTrainer(policy, self.dataset(), config)

    def test_dataset_selection_cache_and_test_split_exclusion(self):
        data = self.dataset()
        self.assertEqual(len(data.train_ids), 1)
        self.assertEqual(len(data.validation_ids), 1)
        train = data.load(data.train_ids[0], split="train")
        self.assertIs(data.load(data.train_ids[0], split="train"), train)
        val = data.load(data.validation_ids[0], split="validation")
        self.assertEqual(val[0].split, "validation")
        self.assertEqual(len(data._cache), 1)
        self.assertIsNot(data.load(data.train_ids[0], split="train"), train)
        test = next(r["instance_id"] for r in json.loads(self.dataset_path.read_bytes())["records"]
                    if r["split"] == "test")
        for instance_id, split in ((test, "test"), (test, "train"), (data.validation_ids[0], "train")):
            with self.assertRaises(ValueError):
                data.load(instance_id, split=split)
        full = self.dataset(train_instances_per_size=None, validation_instances_per_size=None)
        self.assertGreater(len(full.train_ids), 1)
        self.assertGreater(len(full.validation_ids), 1)
        metadata = data.metadata()
        metadata["selection"]["job_counts"].clear()
        self.assertEqual(data.metadata()["selection"]["job_counts"], [8])

    def test_invalid_selection_and_changed_manifest_are_rejected(self):
        for kwargs in ({"job_counts": ()}, {"job_counts": (8, 8)}, {"job_counts": (32,)},
                       {"train_instances_per_size": 100}, {"validation_instances_per_size": 100},
                       {"max_cached_instances": 0}, {"train_instances_per_size": 0}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                self.dataset(**kwargs)
        data = self.dataset()
        self.dataset_path.write_bytes(self.dataset_path.read_bytes() + b" ")
        with self.assertRaisesRegex(ValueError, "changed"):
            data.verify_unchanged()

    def test_index_cannot_relabel_validation_as_training(self):
        manifest = json.loads(self.dataset_path.read_bytes())
        next(r for r in manifest["records"] if r["split"] == "validation")["split"] = "train"
        self.dataset_path.write_text(json.dumps(manifest), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "authoritative"):
            self.dataset()

    def test_source_graph_mutation_is_checked_before_first_load(self):
        data = self.dataset()
        manifest = json.loads(self.dataset_path.read_bytes())
        row = next(r for r in manifest["records"] if r["instance_id"] == data.train_ids[0])
        path = self.root / row["graph_path"]
        path.write_bytes(path.read_bytes() + b"\n")
        with self.assertRaises(ValueError):
            data.load(data.train_ids[0], split="train")

    def test_live_collection_updates_and_terminal_replay_without_file_writes(self):
        trainer = self.trainer()
        files = {p: p.read_bytes() for p in self.root.rglob("*") if p.is_file()}
        before = trainer.policy.fingerprints()
        events = []
        report = trainer.run(3, progress=events.append)
        self.assertEqual(report["completed_episodes"], 3)
        self.assertEqual(report["critic_updates"], report["transitions"] - 1)
        self.assertGreater(report["actor_updates"], 0)
        self.assertNotEqual(before["actor"], report["current_fingerprints"]["actor"])
        self.assertEqual(before["buffers"], report["current_fingerprints"]["buffers"])
        self.assertEqual([r["episode"] for r in report["validations"]], [0, 2, 3])
        self.assertEqual([e["event"] for e in events],
                         ["validation", "episode", "episode", "validation", "episode", "validation"])
        steps = [s for e in report["episodes"] for s in e["actor_update_steps"]]
        self.assertEqual(len(steps), report["actor_updates"])
        self.assertTrue(all(s >= 2 and s % 2 == 0 for s in steps))
        entries = trainer.replay.sample(len(trainer.replay))
        self.assertEqual(sum(t.done for t in entries), 3)
        self.assertEqual({t.state.instance_id for t in entries}, set(trainer.dataset.train_ids))
        for transition in entries:
            self.assertEqual(transition.next_state is None, transition.done)
            self.assertLess(transition.reward, 0) if transition.done else self.assertEqual(transition.reward, 0)
        for row in report["episodes"]:
            self.assertTrue(row["feasible"])
            self.assertTrue(np.isfinite(list(row["critic_metrics"].values())).all())
        self.assertEqual(files, {p: p.read_bytes() for p in self.root.rglob("*") if p.is_file()})
        report["episodes"].clear()
        self.assertEqual(len(trainer.report()["episodes"]), 3)

    def test_actor_uses_same_sample_after_critic_step(self):
        trainer = self.trainer(warmup_episodes=0, warmup_critic_updates=0, actor_update_every=1)
        current = {}
        critic_update, actor_update = trainer.critic_learner.update, trainer.actor_learner.update

        def critic(batch):
            current["states"] = batch.states
            current["before"] = trainer.critic_learner.update_count
            return critic_update(batch)

        def actor(states):
            self.assertIs(states, current["states"])
            self.assertEqual(trainer.critic_learner.update_count, current["before"] + 1)
            return actor_update(states)

        with patch.object(trainer.critic_learner, "update", side_effect=critic):
            with patch.object(trainer.actor_learner, "update", side_effect=actor):
                row = trainer.run_episode()
        self.assertGreater(row["actor_updates"], 0)
        self.assertEqual(row["actor_updates"], row["critic_updates"])

    def test_actor_stays_unchanged_until_each_warmup_has_passed(self):
        for gate in ({"warmup_episodes": 100, "warmup_critic_updates": 0},
                     {"warmup_episodes": 0, "warmup_critic_updates": 1000}):
            with self.subTest(gate=gate):
                trainer = self.trainer(**gate)
                before = trainer.policy.fingerprints()
                row = trainer.run_episode()
                self.assertGreater(row["critic_updates"], 0)
                self.assertEqual(row["actor_updates"], 0)
                self.assertEqual(before, trainer.policy.fingerprints())

    def test_just_completed_episode_unlocks_actor_on_terminal_transition(self):
        trainer = self.trainer(batch_size=1, warmup_episodes=1, warmup_critic_updates=0, actor_update_every=1)
        row = trainer.run_episode()
        self.assertEqual(row["actor_updates"], 1)
        self.assertEqual(row["actor_update_steps"], [row["total_critic_updates"]])

    def test_repeated_instances_have_fresh_indexed_training_banks(self):
        trainer = self.trainer(warmup_critic_updates=1000)
        first, second = trainer.run_episode(), trainer.run_episode()
        self.assertEqual(first["instance_id"], second["instance_id"])
        self.assertEqual([first["scenario_draw_index"], second["scenario_draw_index"]], [0, 1])
        self.assertNotEqual(first["scenario_bank_sha256"], second["scenario_bank_sha256"])
        _, source = trainer.dataset.load(first["instance_id"], split="train")
        for row in (first, second):
            bank = source.sample_execution(8, stream="reward", draw_index=row["scenario_draw_index"])
            self.assertEqual(row["scenario_bank_sha256"], scenario_fingerprint(bank))
        self.assertEqual(trainer.report()["reward_draw_counters"], {first["instance_id"]: 2})

    def test_validation_is_fixed_read_only_and_does_not_consume_training_rng(self):
        trainer = self.trainer()
        trainer.run_episode()
        fingerprints = trainer.policy.fingerprints()
        critic = {k: v.clone() for k, v in trainer.critic.state_dict().items()}
        sampler_rng = trainer.actor_learner.sampler.get_rng_state()
        instance_rng, replay_rng = trainer._instance_rng.getstate(), trainer.replay._rng.getstate()
        counters = (trainer.completed_episodes, trainer.transitions, trainer.actor_learner.update_count,
                    trainer.critic_learner.update_count, dict(trainer._reward_draws), len(trainer.replay))
        modules = list(trainer.policy.actor.modules())
        modules[-1].training = not modules[0].training
        modes = [m.training for m in modules]
        a, b = trainer.validate(), trainer.validate()
        self.assertEqual(a["records"], b["records"])
        self.assertEqual(a["selection_key"], b["selection_key"])
        self.assertTrue(a["improved"])
        self.assertFalse(b["improved"])
        self.assertEqual(fingerprints, trainer.policy.fingerprints())
        for k, v in critic.items():
            torch.testing.assert_close(trainer.critic.state_dict()[k], v, rtol=0, atol=0)
        for stream, state in sampler_rng.items():
            torch.testing.assert_close(trainer.actor_learner.sampler.get_rng_state()[stream], state, rtol=0, atol=0)
        self.assertEqual(instance_rng, trainer._instance_rng.getstate())
        self.assertEqual(replay_rng, trainer.replay._rng.getstate())
        self.assertEqual(modes, [m.training for m in modules])
        self.assertEqual(counters, (trainer.completed_episodes, trainer.transitions, trainer.actor_learner.update_count,
                                   trainer.critic_learner.update_count, dict(trainer._reward_draws), len(trainer.replay)))
        row = a["records"][0]
        _, source = trainer.dataset.load(row["instance_id"], split="validation")
        expected = source.sample_execution(8, stream="validation", draw_index=0)
        self.assertEqual(row["scenario_bank_sha256"], scenario_fingerprint(expected))
        self.assertNotEqual(row["scenario_bank_sha256"], scenario_fingerprint(source.sample_execution(8, stream="reward")))

    def test_selection_prefers_makespan_then_raw_normalized_delay_and_owns_best_state(self):
        trainer = self.trainer()
        evaluation = ScheduleEvaluation(**trainer.validate()["records"][0]["evaluation"])
        trainer._best = None
        outcomes = ((30, 1_000_000, True), (31, 0, False), (30, 10, True), (30, 20, False), (29, 1e12, True))
        for makespan, delay, improved in outcomes:
            fake = replace(evaluation, makespan=makespan, mean_total_start_delay=delay)
            with patch("rl.trainer.evaluate_execution_schedule", return_value=fake):
                record = trainer.validate()
            self.assertEqual(record["improved"], improved)
            self.assertEqual(record["selection_key"], [makespan, delay / (8 * evaluation.horizon_scale)])
        snapshot = trainer.best_actor_state
        self.assertTrue(all(v.device.type == "cpu" for v in snapshot.values()))
        name = next(k for k, v in snapshot.items() if v.is_floating_point())
        snapshot[name].add_(100)
        self.assertFalse(torch.equal(snapshot[name], trainer.best_actor_state[name]))
        best = trainer.best_actor_state[name].clone()
        with torch.no_grad():
            trainer.policy.actor.state_dict()[name].add_(1)
        torch.testing.assert_close(trainer.best_actor_state[name], best, rtol=0, atol=0)

    def test_two_seeded_sessions_match_without_advancing_global_rng(self):
        torch_rng, py_rng, np_rng = torch.get_rng_state().clone(), random.getstate(), np.random.get_state()
        a, b = self.trainer(), self.trainer()
        first, second = a.run(2), b.run(2)
        self.assertEqual(without_times(first), without_times(second))
        self.assertEqual(py_rng, random.getstate())
        torch.testing.assert_close(torch_rng, torch.get_rng_state(), rtol=0, atol=0)
        after = np.random.get_state()
        self.assertEqual(np_rng[0], after[0])
        np.testing.assert_array_equal(np_rng[1], after[1])
        self.assertEqual(np_rng[2:], after[2:])

    def test_live_run_continues_counters_and_deduplicates_final_validation(self):
        trainer = self.trainer()
        first = trainer.run(2)
        self.assertEqual([r["episode"] for r in first["validations"]], [0, 2])
        second = trainer.run(1)
        self.assertEqual([r["episode"] for r in second["validations"]], [0, 2, 3])
        self.assertEqual([r["scenario_draw_index"] for r in second["episodes"]], [0, 1, 2])
        self.assertGreater(second["critic_updates"], first["critic_updates"])
        for episodes in (0, -1, True):
            with self.assertRaises(ValueError):
                trainer.run(episodes)

    def test_replay_entry_and_byte_limits_are_reported_during_training(self):
        trainer = self.trainer(batch_size=1, replay_max_entries=2)
        row = trainer.run_episode()
        self.assertEqual(row["replay_entries"], 2)
        self.assertGreater(row["evicted_transitions"], 0)
        self.assertEqual(row["replay_bytes"], trainer.replay.size_bytes)
        self.assertLessEqual(row["replay_bytes"], trainer.config.replay_max_bytes)
        self.assertEqual(row["critic_updates"], row["transitions"])

    def test_both_initializations_and_zero_buffer_control_train(self):
        for init, buffers in (("scratch", "zero"), ("coaml", "pretrained"), ("coaml", "zero")):
            with self.subTest(init=init, buffers=buffers):
                trainer = self.trainer(init=init, buffers=buffers, batch_size=1,
                                       warmup_episodes=0, warmup_critic_updates=0, actor_update_every=1)
                report = trainer.run(1)
                self.assertGreater(report["actor_updates"], 0)
                self.assertEqual(report["initial_fingerprints"]["buffers"], report["current_fingerprints"]["buffers"])
                self.assertTrue(report["episodes"][0]["feasible"])
                self.assertEqual(report["policy_metadata"]["init_mode"], init)
                if buffers == "zero":
                    self.assertTrue(all(t.buffers.sum() == 0 for t in trainer.replay.sample(len(trainer.replay))))

    def test_pycharm_main_runs_with_function_arguments_and_restores_threads(self):
        previous = torch.get_num_threads()
        with patch("sys.stdout", new_callable=io.StringIO):
            trainer = main(self.dataset_path, self.checkpoint, init_mode="coaml", buffer_mode="zero",
                           seed=4, episodes=1, job_counts=(8,), train_instances_per_size=1,
                           batch_size=1, train_scenarios=8, validation_scenarios=8, warmup_episodes=0,
                           warmup_critic_updates=0, actor_update_every=1, n_candidates=2, n_fy_samples=2,
                           critic_chunk_size=2, torch_threads=2, progress=False, project_root=self.root,
                           save_checkpoints=False)
        self.assertIsInstance(trainer, SRLTrainer)
        self.assertEqual(trainer.completed_episodes, 1)
        self.assertGreater(trainer.actor_learner.update_count, 0)
        self.assertEqual(trainer.config.seed, 4)
        self.assertEqual(torch.get_num_threads(), previous)
        with self.assertRaises(ValueError):
            main(self.dataset_path, self.checkpoint, job_counts=(32,), torch_threads=2, project_root=self.root)
        self.assertEqual(torch.get_num_threads(), previous)

    def test_saved_dataset_sizes_and_actual_gnn_complete_training_episode(self):
        manifest = PROJECT_ROOT / DEFAULT_INSTANCE_DIR / "instance_manifest.json"
        if not manifest.exists() or not DEFAULT_CHECKPOINT.exists():
            self.skipTest("Saved v2 dataset and original checkpoint required")
        inventory = TrainingDataset(manifest, train_instances_per_size=1)
        for split, ids in (("train", inventory.train_ids), ("validation", inventory.validation_ids)):
            self.assertEqual(len(ids), 5)
            actual = {}
            for instance_id in ids:
                observed, _ = inventory.load(instance_id, split=split)
                actual[observed.problem.n_jobs] = observed.problem.n_workers
            self.assertEqual(actual, {32: 4, 62: 5, 122: 8, 202: 12, 402: 15})
        with patch("sys.stdout", new_callable=io.StringIO):
            trainer = main(episodes=1, job_counts=(32,), train_instances_per_size=1, batch_size=2,
                           train_scenarios=8, validation_scenarios=8, warmup_episodes=1,
                           warmup_critic_updates=0, actor_update_every=1, n_candidates=2, n_fy_samples=2,
                           critic_chunk_size=2, progress=False, save_checkpoints=False)
        report = trainer.report()
        self.assertEqual(report["completed_episodes"], 1)
        self.assertEqual(report["actor_updates"], 1)
        self.assertEqual(report["critic_updates"], report["transitions"] - 1)
        self.assertTrue(report["episodes"][0]["feasible"])
        self.assertEqual([r["episode"] for r in report["validations"]], [0, 1])
        self.assertEqual(report["initial_fingerprints"]["buffers"], report["current_fingerprints"]["buffers"])
        self.assertTrue(np.isfinite(list(report["episodes"][0]["actor_metrics"].values())).all())


if __name__ == "__main__":
    unittest.main()
