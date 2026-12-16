"""Hand-calculated TD targets, isolated optimization, and real training graphs."""

from dataclasses import fields, replace
import json
from pathlib import Path
import random
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from rl.actor import DEFAULT_CHECKPOINT
from rl.critic import build_critic
from rl.critic_learning import (CriticLearner, compute_td_targets, decode_next_actions,
                                make_target_critic, polyak_update)
from rl.graph_dataset import PROJECT_ROOT
from rl.hidden_reward_env import HiddenRewardSchedulingEnv
from rl.instance_dataset import DEFAULT_INSTANCE_DIR, load_prepared_instance
from rl.matching_adapter import solve_progress_matching
from rl.policy_factory import ZeroBufferPolicy, build_policy
from rl.replay_buffer import ReplayBuffer, Transition, batch_transitions
from rl.scheduling_env import SchedulingEnv
from rl.state_batching import batch_graph_states
from tests.test_srl_graph_state import action_for, assert_state_equal
from tests.test_srl_policy_factory import write_checkpoint
from tests.test_srl_replay_buffer import episode_fixture


def weights(model):
    return {name: value.detach().clone() for name, value in model.state_dict().items()}


def assert_weights(test, model, expected):
    for name, value in model.state_dict().items():
        torch.testing.assert_close(value, expected[name], rtol=0, atol=0)


def constant_q(critic, value):
    with torch.no_grad():
        for p in critic.parameters():
            p.zero_()
        critic.q_mlp[-1].bias.fill_(value)


class CriticLearningTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.previous_threads = torch.get_num_threads()
        torch.set_num_threads(1)
        cls.directory = tempfile.TemporaryDirectory(prefix="srl_td_")
        cls.source = write_checkpoint(Path(cls.directory.name) / "source.pth")

    @classmethod
    def tearDownClass(cls):
        cls.directory.cleanup()
        torch.set_num_threads(cls.previous_threads)

    def setUp(self):
        self.policy = build_policy("scratch", "pretrained", seed=5, checkpoint_path=self.source)
        self.critic = build_critic(11)
        self.episode = episode_fixture()
        larger = episode_fixture(5, 3)
        self.batch = batch_transitions([replace(self.episode[0], reward=1.),
                                        replace(self.episode[-1], reward=-7.),
                                        replace(larger[1], reward=3.)])

    def learner(self, **kwargs):
        return CriticLearner(self.critic, self.policy.actor, self.policy.buffer_policy, **kwargs)

    def test_target_is_an_exact_frozen_independent_copy_without_rng_or_source_changes(self):
        self.critic.train()
        for p in self.critic.parameters():
            p.grad = torch.ones_like(p)
        expected = weights(self.critic)
        cpu, numpy_state, python_state = torch.get_rng_state().clone(), np.random.get_state(), random.getstate()
        target = make_target_critic(self.critic)
        assert_weights(self, target, expected)
        assert_weights(self, self.critic, expected)
        self.assertTrue(self.critic.training)
        self.assertTrue(all(p.requires_grad and p.grad is not None for p in self.critic.parameters()))
        self.assertFalse(any(m.training for m in target.modules()))
        self.assertTrue(all(not p.requires_grad and p.grad is None for p in target.parameters()))
        for name, p in self.critic.named_parameters():
            self.assertNotEqual(p.untyped_storage().data_ptr(), dict(target.named_parameters())[name].untyped_storage().data_ptr())
        torch.testing.assert_close(torch.get_rng_state(), cpu, rtol=0, atol=0)
        after = np.random.get_state()
        self.assertEqual(after[0], numpy_state[0])
        np.testing.assert_array_equal(after[1], numpy_state[1])
        self.assertEqual(after[2:], numpy_state[2:])
        self.assertEqual(random.getstate(), python_state)

    def test_polyak_hand_calculation_and_zero_one_endpoints(self):
        target = make_target_critic(self.critic)
        with torch.no_grad():
            for p in self.critic.parameters():
                p.fill_(1)
            for p in target.parameters():
                p.fill_(3)
        source = weights(self.critic)
        polyak_update(self.critic, target, 0.25)
        for p in target.parameters():
            torch.testing.assert_close(p, torch.full_like(p, 2.5), rtol=0, atol=0)
        expected = weights(target)
        polyak_update(self.critic, target, 0)
        assert_weights(self, target, expected)
        polyak_update(self.critic, target, 1)
        assert_weights(self, target, source)
        assert_weights(self, self.critic, source)
        self.assertTrue(all(not p.requires_grad and p.grad is None for p in target.parameters()))

    def test_polyak_rejects_aliases_trainable_targets_dtype_mismatch_and_invalid_rates(self):
        target = make_target_critic(self.critic)
        for rate in (-0.1, 1.1, True, float("nan"), float("inf"), 10**1000):
            with self.subTest(rate=repr(rate)[:20]), self.assertRaises(ValueError):
                polyak_update(self.critic, target, rate)
        with self.assertRaisesRegex(ValueError, "independent"):
            polyak_update(self.critic, self.critic)
        with self.assertRaises(ValueError):
            polyak_update(self.critic.double(), target)
        self.critic.float()
        target.requires_grad_(True)
        with self.assertRaisesRegex(ValueError, "frozen"):
            polyak_update(self.critic, target)

    def test_decoder_splits_graphs_handles_negative_scores_and_restores_mixed_modes(self):
        successors = self.batch.next_states
        actor = self.policy.actor.train()
        actor.model.convs[0].eval()
        modes = [m.training for m in actor.modules()]
        fingerprints = self.policy.fingerprints()

        def scores(graph):
            self.assertFalse(torch.is_grad_enabled())
            self.assertFalse(any(m.training for m in actor.modules()))
            return -torch.ones(graph.edges_eval_index.shape[1])

        count = int(successors.pair_ptr[-1])
        expected_buffers = torch.arange(count) % 2
        with patch.object(actor, "edge_scores", side_effect=scores) as score_call, \
                patch.object(self.policy.buffer_policy, "predict", return_value=expected_buffers) as buffer_call:
            decoded = decode_next_actions(successors, actor, self.policy.buffer_policy)
        self.assertEqual(score_call.call_count, 1)
        self.assertEqual(buffer_call.call_count, 1)
        self.assertEqual([m.training for m in actor.modules()], modes)
        self.assertEqual(self.policy.fingerprints(), fingerprints)
        self.assertIsNone(successors.actions)
        torch.testing.assert_close(decoded.buffers, expected_buffers, rtol=0, atol=0)
        for action in decoded.split_pair_values(decoded.actions):
            self.assertEqual(int(action.sum()), 1)
            self.assertEqual(action[0].item(), 1)  # Progress fallback uses local first edge.
        decoded.validate()

    def test_decoder_predictions_align_after_pair_permutation_and_own_input_copies(self):
        state = self.episode[0].next_state
        permutation = torch.arange(state.pair_count-1, -1, -1)
        actor_graph = state.actor.clone()
        actor_graph.edges_eval_index = actor_graph.edges_eval_index[:, permutation]
        permuted = replace(state, actor=actor_graph, critic_pairs=state.critic_pairs[:, permutation],
                           pair_job_ids=state.pair_job_ids[permutation], pair_worker_ids=state.pair_worker_ids[permutation])
        batch = batch_graph_states([permuted])
        scores = -torch.arange(1, permuted.pair_count+1).float()
        buffers = torch.arange(permuted.pair_count) % 2
        with patch.object(self.policy.actor, "edge_scores", return_value=scores), \
                patch.object(self.policy.buffer_policy, "predict", return_value=buffers):
            decoded = decode_next_actions(batch, self.policy.actor, self.policy.buffer_policy)
        self.assertEqual(decoded.actions.nonzero().flatten().tolist(), [0])
        torch.testing.assert_close(decoded.buffers, buffers, rtol=0, atol=0)
        assert_state_equal(self, decoded.unbatch()[0], permuted)
        decoded.critic.x.zero_()
        self.assertGreater(batch.critic.x.abs().sum(), 0)

    def test_decoder_restores_modes_on_model_errors_and_rejects_bad_predictions(self):
        actor = self.policy.actor.train()
        modes = [m.training for m in actor.modules()]
        with patch.object(actor, "edge_scores", side_effect=RuntimeError("inference failed")):
            with self.assertRaisesRegex(RuntimeError, "inference failed"):
                decode_next_actions(self.batch.next_states, actor, self.policy.buffer_policy)
        self.assertEqual([m.training for m in actor.modules()], modes)
        count = int(self.batch.next_states.pair_ptr[-1])
        for scores in (torch.zeros(count+1), torch.full((count,), float("nan")), torch.ones(count, dtype=torch.long)):
            with patch.object(actor, "edge_scores", return_value=scores), self.assertRaises(ValueError):
                decode_next_actions(self.batch.next_states, actor, self.policy.buffer_policy)
        for buffers in (torch.zeros(count+1), torch.full((count,), 0.5)):
            with patch.object(self.policy.buffer_policy, "predict", return_value=buffers), self.assertRaises(ValueError):
                decode_next_actions(self.batch.next_states, actor, self.policy.buffer_policy)
        self.assertEqual([m.training for m in actor.modules()], modes)

    def test_mixed_gamma_one_targets_scatter_to_original_rows_without_gradients(self):
        target = make_target_critic(self.critic)
        constant_q(target, 2.)
        captured = []
        handle = target.register_forward_pre_hook(lambda model, args: captured.append(args[0]))
        try:
            values = compute_td_targets(self.batch, target, self.policy.actor, self.policy.buffer_policy)
        finally:
            handle.remove()
        torch.testing.assert_close(values, torch.tensor([3., -7., 5.]), rtol=0, atol=0)
        self.assertFalse(values.requires_grad)
        self.assertIsNone(values.grad_fn)
        self.assertEqual(len(captured), 1)
        self.assertEqual(captured[0].num_graphs, 2)
        self.assertFalse(captured[0].done.any())
        captured[0].validate()
        self.assertTrue(all(p.grad is None for p in target.parameters()))
        self.assertTrue(all(p.grad is None for p in self.policy.actor.parameters()))
        self.assertTrue(all(p.grad is None for p in self.policy.buffer_policy.parameters()))

    def test_all_terminal_targets_skip_actor_buffers_and_target_forward(self):
        batch = batch_transitions([self.episode[-1], replace(self.episode[-1], reward=-2.)])
        target = make_target_critic(self.critic)
        with patch.object(self.policy.actor, "edge_scores", side_effect=AssertionError("Do not decode")), \
                patch.object(self.policy.buffer_policy, "predict", side_effect=AssertionError("Do not predict buffers")), \
                patch.object(target, "forward", side_effect=AssertionError("Do not bootstrap")):
            values = compute_td_targets(batch, target, self.policy.actor, self.policy.buffer_policy)
        torch.testing.assert_close(values, batch.rewards, rtol=0, atol=0)
        values.zero_()
        self.assertLess(batch.rewards.sum(), 0)

    def test_exact_terminal_mse_gradient_clipping_and_post_step_polyak(self):
        constant_q(self.critic, 0.)
        learner = self.learner()
        before_target = weights(learner.target)
        batch = batch_transitions([self.episode[-1]])
        with patch.object(self.policy.actor, "edge_scores", side_effect=AssertionError("No terminal actor call")):
            stats = learner.update(batch)
        self.assertAlmostEqual(stats.loss, 0.75**2, places=6)
        self.assertEqual((stats.q_mean, stats.target_mean, stats.mean_abs_td_error), (0., -0.75, 0.75))
        self.assertAlmostEqual(stats.grad_norm, 1.5, places=6)
        self.assertLessEqual(self.critic.q_mlp[-1].bias.grad.abs().item(), 1.)
        self.assertLess(self.critic.q_mlp[-1].bias.item(), 0)
        self.assertEqual((stats.update_index, stats.batch_size, stats.bootstrap_count), (1, 1, 0))
        for name, value in learner.target.state_dict().items():
            expected = before_target[name] * 0.995 + self.critic.state_dict()[name] * 0.005
            torch.testing.assert_close(value, expected, rtol=1e-5, atol=1e-8)

    def test_update_changes_only_critic_and_target_and_metrics_hold_no_graphs(self):
        learner = self.learner()
        actor_before = self.policy.fingerprints()
        critic_before, target_before = weights(self.critic), weights(learner.target)
        self.policy.actor.train()
        for p in self.policy.actor.parameters():
            p.grad = torch.full_like(p, 0.125)
        actor_gradients = [p.grad.clone() for p in self.policy.actor.parameters()]
        stats = learner.update(self.batch)
        self.assertTrue(self.policy.actor.training)
        self.assertEqual(actor_before, self.policy.fingerprints())
        self.assertTrue(any(not torch.equal(v, self.critic.state_dict()[name]) for name, v in critic_before.items()))
        self.assertEqual(learner.update_count, 1)
        self.assertEqual({id(p) for group in learner.optimizer.param_groups for p in group["params"]},
                         {id(p) for p in self.critic.parameters()})
        for p, expected in zip(self.policy.actor.parameters(), actor_gradients):
            torch.testing.assert_close(p.grad, expected, rtol=0, atol=0)
        self.assertTrue(all(p.grad is None for p in self.policy.buffer_policy.parameters()))
        self.assertTrue(all(not p.requires_grad and p.grad is None for p in learner.target.parameters()))
        for name, value in learner.target.state_dict().items():
            torch.testing.assert_close(value, 0.995 * target_before[name] + 0.005 * self.critic.state_dict()[name], rtol=1e-5, atol=1e-7)
        norm = sum(p.grad.square().sum() for p in self.critic.parameters() if p.grad is not None).sqrt()
        self.assertLessEqual(norm.item(), 1.00001)
        self.assertTrue(all(isinstance(getattr(stats, f.name), (float, int)) for f in fields(stats)))

    def test_both_actor_initializations_and_buffer_controls_allow_finite_updates(self):
        for initialization in ("coaml", "scratch"):
            for mode in ("pretrained", "zero"):
                with self.subTest(initialization=initialization, buffers=mode):
                    policy = build_policy(initialization, mode, seed=6, checkpoint_path=self.source)
                    before = policy.fingerprints()
                    learner = CriticLearner(build_critic(12), policy.actor, policy.buffer_policy)
                    stats = learner.update(self.batch)
                    self.assertTrue(np.isfinite(stats.loss))
                    self.assertEqual(policy.fingerprints(), before)

    def test_short_fixed_terminal_fit_reduces_loss(self):
        learner = self.learner(polyak_rate=0)
        batch = batch_transitions([self.episode[-1]])
        losses = [learner.update(batch).loss for _ in range(30)]
        self.assertTrue(np.isfinite(losses).all())
        self.assertLess(losses[-1], 0.25 * losses[0])
        self.assertEqual(learner.update_count, 30)

    def test_configuration_is_independent_and_invalid_settings_or_frozen_online_fail(self):
        learner = self.learner()
        config = learner.config
        self.assertEqual((config["gamma"], config["optimizer"]), (1., "Adam"))
        self.assertEqual((config["learning_rate"], config["polyak_rate"], config["max_grad_norm"]), (1e-3, 0.005, 1.))
        config["critic_config"]["node_features"].clear()
        self.assertEqual(len(learner.config["critic_config"]["node_features"]), 19)
        for name in ("learning_rate", "max_grad_norm"):
            for value in (0, -1, True, float("nan"), float("inf")):
                with self.subTest(name=name, value=value), self.assertRaises(ValueError):
                    self.learner(**{name: value})
        for value in (-0.1, 1.1, True):
            with self.assertRaises(ValueError):
                self.learner(polyak_rate=value)
        self.critic.requires_grad_(False)
        with self.assertRaisesRegex(ValueError, "trainable"):
            self.learner()

    def test_trainable_buffers_and_shared_critic_storage_are_rejected(self):
        self.policy.buffer_policy.model.requires_grad_(True)
        with self.assertRaisesRegex(ValueError, "frozen"):
            self.learner()
        self.policy.buffer_policy.model.requires_grad_(False)
        self.policy.actor.shared_critic_parameter = self.critic.q_mlp[-1].bias
        with self.assertRaisesRegex(ValueError, "independent"):
            self.learner()

    def test_invalid_replay_layouts_fail_before_any_optimizer_or_target_update(self):
        learner = self.learner()
        before, target_before = weights(self.critic), weights(learner.target)
        bad = [replace(self.batch, rewards=torch.zeros(3, 1)),
               replace(self.batch, rewards=torch.full((3,), float("nan"))),
               replace(self.batch, done=torch.zeros(3)),
               replace(self.batch, next_indices=torch.tensor([0, 0])),
               replace(self.batch, next_indices=torch.tensor([2, 0])),
               replace(self.batch, next_states=None),
               replace(self.batch, next_states=replace(self.batch.next_states, instance_ids=("other", "other"))),
               replace(self.batch, states=replace(self.batch.states, actions=None, buffers=None))]
        for invalid in bad:
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                learner.update(invalid)
        self.assertEqual(learner.update_count, 0)
        self.assertFalse(learner.optimizer.state)
        assert_weights(self, self.critic, before)
        assert_weights(self, learner.target, target_before)

    def test_reward_gradients_and_input_batches_remain_detached_and_unmodified(self):
        rewards = self.batch.rewards.clone().requires_grad_()
        batch = replace(self.batch, rewards=rewards)
        reference = batch.snapshot()
        self.learner().update(batch)
        self.assertIsNone(rewards.grad)
        for a, b in zip(batch.states.unbatch(), reference.states.unbatch()):
            assert_state_equal(self, a, b)
        for a, b in zip(batch.next_states.unbatch(), reference.next_states.unbatch()):
            assert_state_equal(self, a, b)
        torch.testing.assert_close(batch.rewards.detach(), reference.rewards, rtol=0, atol=0)
        torch.testing.assert_close(batch.states.actions, reference.states.actions, rtol=0, atol=0)
        torch.testing.assert_close(batch.states.buffers, reference.states.buffers, rtol=0, atol=0)

    def test_nonfinite_gradient_fails_before_step_and_clears_critic_gradients(self):
        learner = self.learner()
        before, target_before = weights(self.critic), weights(learner.target)
        hook = self.critic.q_mlp[-1].bias.register_hook(lambda gradient: gradient * float("nan"))
        try:
            with self.assertRaises(RuntimeError):
                learner.update(self.batch)
        finally:
            hook.remove()
        assert_weights(self, self.critic, before)
        assert_weights(self, learner.target, target_before)
        self.assertFalse(learner.optimizer.state)
        self.assertEqual(learner.update_count, 0)
        self.assertTrue(all(p.grad is None for p in self.critic.parameters()))

    def test_target_mode_and_nonfinite_values_are_checked(self):
        learner = self.learner()
        learner.target.train()
        with self.assertRaisesRegex(ValueError, "frozen"):
            learner.update(self.batch)
        learner.target.eval()
        with torch.no_grad():
            learner.target.q_mlp[-1].bias.fill_(float("nan"))
        with self.assertRaisesRegex(ValueError, "finite"):
            learner.update(self.batch)
        self.assertEqual(learner.update_count, 0)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA unavailable")
    def test_cuda_learner_moves_cpu_replay_and_uses_cpu_policy_without_gradients(self):
        learner = CriticLearner(self.critic.to("cuda"), self.policy.actor, self.policy.buffer_policy)
        before = self.policy.fingerprints()
        stats = learner.update(self.batch)
        self.assertTrue(np.isfinite(stats.loss))
        self.assertEqual(next(learner.target.parameters()).device.type, "cuda")
        self.assertEqual(self.policy.fingerprints(), before)
        self.assertEqual(self.batch.states.critic.x.device.type, "cpu")


@unittest.skipUnless((PROJECT_ROOT / DEFAULT_INSTANCE_DIR / "instance_manifest.json").is_file()
                     and Path(DEFAULT_CHECKPOINT).is_file(), "Saved instances/checkpoint unavailable")
class SavedCriticLearningTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.previous_threads = torch.get_num_threads()
        torch.set_num_threads(1)
        cls.policy = build_policy("coaml", "pretrained")
        cls.path = PROJECT_ROOT / DEFAULT_INSTANCE_DIR / "instance_manifest.json"
        cls.manifest = json.loads(cls.path.read_bytes())

    @classmethod
    def tearDownClass(cls):
        del cls.policy
        torch.set_num_threads(cls.previous_threads)

    def observed(self, n):
        row = next(r for r in self.manifest["records"] if r["n_jobs"] == n and r["split"] == "train")
        return load_prepared_instance(self.path, row["instance_id"])

    def test_all_five_saved_training_sizes_allow_finite_td_updates_with_both_buffer_controls(self):
        policy_before = self.policy.fingerprints()
        for buffer_policy in (self.policy.buffer_policy, ZeroBufferPolicy()):
            records = []
            for n in (32, 62, 122, 202, 402):
                observed, _ = self.observed(n)
                env = SchedulingEnv()
                env.reset(observed.problem)
                state = env.graph_state(observed)
                action, buffers = action_for(state), buffer_policy.predict(state.actor)
                _, done, _ = env.step(action, buffers)
                records.append(Transition(state, action, buffers, 0., None if done else env.graph_state(observed), done))
            learner = CriticLearner(build_critic(31), self.policy.actor, buffer_policy)
            stats = learner.update(batch_transitions(records))
            self.assertEqual((stats.batch_size, stats.bootstrap_count), (5, 5))
            self.assertTrue(np.isfinite([stats.loss, stats.grad_norm]).all())
            self.assertEqual(self.policy.fingerprints(), policy_before)

    def test_complete_hidden_training_episode_supports_short_replay_updates(self):
        observed, source = self.observed(32)
        env = HiddenRewardSchedulingEnv(n_scenarios=8)
        env.reset(observed, source, stream="reward", draw_index=0)
        replay = ReplayBuffer(seed=32)
        while True:
            state = env.graph_state(observed)
            with torch.no_grad():
                scores = self.policy.actor.edge_scores(state.actor)
                action = solve_progress_matching(*state.actor.edges_eval_index, scores)
                buffers = self.policy.buffer_policy.predict(state.actor)
            _, reward, done, _ = env.step(action, buffers)
            replay.add(Transition(state, action, buffers, reward, None if done else env.graph_state(observed), done))
            if done:
                break
        batch = replay.sample_batch(len(replay))
        self.assertEqual(int(batch.done.sum()), 1)
        self.assertTrue((batch.rewards[~batch.done] == 0).all())
        self.assertTrue((batch.rewards[batch.done] < 0).all())
        learner = CriticLearner(build_critic(32), self.policy.actor, self.policy.buffer_policy)
        before = self.policy.fingerprints()
        losses = [learner.update(batch).loss for _ in range(3)]
        self.assertTrue(np.isfinite(losses).all())
        self.assertEqual(learner.update_count, 3)
        self.assertEqual(self.policy.fingerprints(), before)


if __name__ == "__main__":
    unittest.main()
