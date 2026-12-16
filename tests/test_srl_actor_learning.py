"""Structured targets, independent streams, actor-only gradients and integration."""

from dataclasses import fields, replace
import json
from pathlib import Path
import random
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch
from torch import nn

from rl.actor import DEFAULT_CHECKPOINT
from rl.actor_learning import (ActorLearner, ActorTargets, MatchingSampler, actor_surrogate,
                               build_actor_targets, softmax_matching_target)
from rl.critic import build_critic
from rl.critic_learning import CriticLearner
from rl.graph_dataset import PROJECT_ROOT
from rl.instance_dataset import DEFAULT_INSTANCE_DIR, load_prepared_instance
from rl.policy_factory import ZeroBufferPolicy, build_policy
from rl.replay_buffer import ReplayBuffer, Transition
from rl.scheduling_env import SchedulingEnv
from rl.state_batching import batch_graph_states
from tests.test_srl_critic_learning import assert_weights, weights
from tests.test_srl_graph_state import action_for, assert_state_equal, observed_fixture
from tests.test_srl_policy_factory import write_checkpoint
from tests.test_srl_replay_buffer import episode_fixture


class TabularActor(nn.Module):
    """Independent edge parameters for exact algorithm-gradient tests only."""

    def __init__(self, count):
        super().__init__()
        self.scores = nn.Parameter(torch.zeros(count))

    def edge_scores(self, graph):
        if graph.edges_eval_index.shape[1] != self.scores.numel():
            raise ValueError("Wrong tabular fixture size")
        return self.scores


def q_probe(batch):
    """Known complete-action Q, independent of candidate chunk position."""
    result = []
    for left, right in zip(batch.pair_ptr[:-1].tolist(), batch.pair_ptr[1:].tolist()):
        action = batch.actions[left:right].double()
        utility = batch.pair_job_ids[left:right].double() + 0.25 * batch.pair_worker_ids[left:right]
        result.append((action * utility).sum())
    return torch.stack(result)


def assert_rng_equal(test, left, right):
    for name in ("forward", "backward", "fy"):
        torch.testing.assert_close(left[name], right[name], rtol=0, atol=0)


class ActorLearningTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.previous_threads = torch.get_num_threads()
        torch.set_num_threads(1)
        cls.directory = tempfile.TemporaryDirectory(prefix="srl_actor_learning_")
        cls.source = write_checkpoint(Path(cls.directory.name) / "source.pth")

    @classmethod
    def tearDownClass(cls):
        cls.directory.cleanup()
        torch.set_num_threads(cls.previous_threads)

    def setUp(self):
        self.states = [episode_fixture()[0].state, episode_fixture(5, 3)[1].state]
        self.batch = batch_graph_states(self.states)
        self.scores = torch.zeros(int(self.batch.pair_ptr[-1]))
        self.critic = build_critic(11)
        self.policy = build_policy("scratch", "pretrained", seed=5, checkpoint_path=self.source)

    def learner(self, **kwargs):
        return ActorLearner(self.policy.actor, self.critic, self.policy.buffer_policy,
                            n_candidates=4, n_fy_samples=5, critic_chunk_size=3, **kwargs)

    def test_samples_are_graph_local_valid_progress_matchings_with_variable_pair_counts(self):
        samples = MatchingSampler(3).sample(self.batch, self.scores, stream="backward", n_samples=16)
        self.assertEqual([a.shape for a in samples], [(16, s.pair_count) for s in self.states])
        for state, actions in zip(self.states, samples):
            self.assertEqual(actions.dtype, torch.long)
            self.assertEqual(actions.device.type, "cpu")
            self.assertFalse(actions.requires_grad)
            for action in actions:
                batch_graph_states([state], actions=[action]).validate()

    def test_zero_noise_retains_duplicates_and_all_negative_scores_make_progress(self):
        sampler = MatchingSampler(0, forward_noise=0, backward_noise=0, fy_noise=0)
        samples = sampler.sample(self.batch, self.scores-100, stream="backward", n_samples=7)
        for actions in samples:
            self.assertEqual(actions.unique(dim=0).shape[0], 1)
            self.assertTrue((actions.sum(1) == 1).all())
            self.assertTrue((actions[:, 0] == 1).all())

    def test_named_rngs_repeat_and_forward_candidate_and_fy_calls_are_independent(self):
        a, b = MatchingSampler(5), MatchingSampler(5)
        a.sample(self.batch, self.scores, stream="forward", n_samples=8)
        for stream in ("backward", "fy"):
            for x, y in zip(a.sample(self.batch, self.scores, stream=stream, n_samples=6),
                            b.sample(self.batch, self.scores, stream=stream, n_samples=6)):
                torch.testing.assert_close(x, y, rtol=0, atol=0)
        a.sample(self.batch, self.scores, stream="backward", n_samples=3)
        for x, y in zip(a.sample(self.batch, self.scores, stream="fy", n_samples=9),
                        b.sample(self.batch, self.scores, stream="fy", n_samples=9)):
            torch.testing.assert_close(x, y, rtol=0, atol=0)
        self.assertFalse(torch.equal(a.get_rng_state()["forward"], b.get_rng_state()["forward"]))

    def test_sampler_preserves_global_rngs_and_returns_owned_rng_state(self):
        cpu, numpy_state, python_state = torch.get_rng_state().clone(), np.random.get_state(), random.getstate()
        with patch("torch.cuda.manual_seed_all", side_effect=AssertionError("Do not reseed CUDA")):
            sampler = MatchingSampler(12)
            sampler.sample(self.batch, self.scores, stream="forward", n_samples=2)
        torch.testing.assert_close(torch.get_rng_state(), cpu, rtol=0, atol=0)
        after = np.random.get_state()
        self.assertEqual(after[0], numpy_state[0])
        np.testing.assert_array_equal(after[1], numpy_state[1])
        self.assertEqual(after[2:], numpy_state[2:])
        self.assertEqual(random.getstate(), python_state)
        saved = sampler.get_rng_state()
        reference = sampler.get_rng_state()
        saved["fy"].zero_()
        assert_rng_equal(self, sampler.get_rng_state(), reference)

    def test_rng_restore_repeats_future_draws_and_invalid_restore_is_transactional(self):
        sampler = MatchingSampler(7)
        saved = sampler.get_rng_state()
        expected = sampler.sample(self.batch, self.scores, stream="backward", n_samples=8)
        sampler.set_rng_state(saved)
        actual = sampler.sample(self.batch, self.scores, stream="backward", n_samples=8)
        for a, b in zip(actual, expected):
            torch.testing.assert_close(a, b, rtol=0, atol=0)
        before = sampler.get_rng_state()
        with self.assertRaises((ValueError, RuntimeError)):
            sampler.set_rng_state({**before, "fy": torch.zeros(1, dtype=torch.uint8)})
        assert_rng_equal(self, sampler.get_rng_state(), before)

    def test_invalid_sampler_settings_and_requests_do_not_advance_streams(self):
        for kwargs in ({"seed": -1}, {"seed": True}, {"forward_noise": -0.1}, {"fy_noise": float("nan")}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                MatchingSampler(**kwargs)
        sampler = MatchingSampler()
        before = sampler.get_rng_state()
        for kwargs in ({"stream": "other"}, {"stream": "fy", "n_samples": 0},
                       {"stream": "fy", "n_samples": True}):
            with self.assertRaises(ValueError):
                sampler.sample(self.batch, self.scores, **kwargs)
        with self.assertRaises(ValueError):
            sampler.sample(self.batch, torch.full_like(self.scores, float("nan")), stream="forward")
        assert_rng_equal(self, sampler.get_rng_state(), before)

    def test_duplicate_multiplicity_and_known_softmax_matching_target(self):
        actions = torch.tensor([[1, 0], [1, 0], [0, 1]])
        target, probabilities = softmax_matching_target(actions, torch.zeros(3))
        torch.testing.assert_close(target, torch.tensor([2/3, 1/3], dtype=torch.float64))
        torch.testing.assert_close(probabilities, torch.full((3,), 1/3, dtype=torch.float64))
        target, probabilities = softmax_matching_target(torch.eye(2).long(), torch.tensor([0., np.log(3)]), 1.)
        torch.testing.assert_close(target, torch.tensor([0.25, 0.75], dtype=torch.float64))
        torch.testing.assert_close(probabilities, target)

    def test_softmax_is_stable_at_extreme_q_and_tiny_temperature_and_shift_invariant(self):
        actions = torch.eye(2).long()
        target, probabilities = softmax_matching_target(actions, torch.tensor([-1e308, 1e308], dtype=torch.float64), 1e-300)
        torch.testing.assert_close(target, torch.tensor([0., 1.], dtype=torch.float64), rtol=0, atol=0)
        self.assertTrue(torch.isfinite(probabilities).all())
        q = torch.tensor([0.25, 0.5], dtype=torch.float64)
        a, _ = softmax_matching_target(actions, q, 0.1)
        b, _ = softmax_matching_target(actions, q+1000, 0.1)
        torch.testing.assert_close(a, b, rtol=1e-10, atol=1e-10)
        for temperature in (0, -1, True, float("nan")):
            with self.assertRaises(ValueError):
                softmax_matching_target(actions, q, temperature)
        with self.assertRaises(ValueError):
            softmax_matching_target(actions, torch.tensor([float("nan"), 0.]))

    def test_candidate_chunking_preserves_q_order_buffers_and_per_graph_targets(self):
        recorded = []

        def probe(batch):
            self.assertFalse(torch.is_grad_enabled())
            self.assertFalse(self.critic.training)
            self.assertLessEqual(batch.num_graphs, 3)
            for buffers in batch.split_pair_values(batch.buffers):
                torch.testing.assert_close(buffers, torch.arange(buffers.numel()) % 2)
            recorded.extend(batch.instance_ids)
            return q_probe(batch)

        predicted_buffers = torch.cat([torch.arange(s.pair_count) % 2 for s in self.states])
        with patch.object(self.policy.buffer_policy, "predict", return_value=predicted_buffers), \
                patch.object(self.critic, "forward", side_effect=probe):
            targets = build_actor_targets(self.batch, self.scores, self.critic, self.policy.buffer_policy,
                                          MatchingSampler(3), n_candidates=5, n_fy_samples=7,
                                          temperature=0.5, critic_chunk_size=3)
        self.assertEqual(len(recorded), 10)
        self.assertTrue(self.critic.training)
        self.assertEqual(targets.q_values.shape, (2, 5))
        for i, (state, actions) in enumerate(zip(self.states, targets.candidates)):
            utility = state.pair_job_ids.double() + 0.25 * state.pair_worker_ids
            expected_q = (actions * utility).sum(1)
            torch.testing.assert_close(targets.q_values[i], expected_q)
            target, probabilities = softmax_matching_target(actions, expected_q, 0.5)
            left, right = self.batch.pair_ptr[i:i+2]
            torch.testing.assert_close(targets.weighted_actions[left:right], target)
            torch.testing.assert_close(targets.weights[i], probabilities)
        self.assertFalse(targets.weighted_actions.requires_grad)
        self.assertFalse(targets.fy_actions.requires_grad)

    def test_chunk_size_does_not_change_sampling_or_targets(self):
        results = []
        for chunk in (1, 7):
            with patch.object(self.critic, "forward", side_effect=q_probe):
                results.append(build_actor_targets(self.batch, self.scores, self.critic, ZeroBufferPolicy(),
                                                   MatchingSampler(9), n_candidates=5, n_fy_samples=5,
                                                   critic_chunk_size=chunk))
        for field in ("weighted_actions", "fy_actions", "q_values", "weights", "buffers"):
            torch.testing.assert_close(getattr(results[0], field), getattr(results[1], field), rtol=0, atol=0)

    def test_surrogate_exact_edge_gradient_graph_mean_and_detached_targets(self):
        scores = torch.arange(7, dtype=torch.float64).requires_grad_()
        weighted = torch.linspace(0, 1, 7, dtype=torch.float64).requires_grad_()
        fy = (1-weighted.detach()).requires_grad_()
        targets = ActorTargets(weighted, fy, (), torch.zeros(2, 1), torch.ones(2, 1), torch.zeros(7))
        loss = actor_surrogate(scores, targets, num_graphs=2)
        loss.backward()
        torch.testing.assert_close(scores.grad, (fy.detach()-weighted.detach())/2, rtol=0, atol=0)
        self.assertIsNone(weighted.grad)
        self.assertIsNone(fy.grad)
        self.assertAlmostEqual(loss.item(), (scores.detach()*(fy.detach()-weighted.detach())).sum().item()/2)

    def test_hand_controlled_actor_step_moves_toward_weighted_matching_only(self):
        state = self.states[0]
        actor = TabularActor(state.pair_count)
        learner = ActorLearner(actor, self.critic, ZeroBufferPolicy(), max_grad_norm=10)
        critic_before = weights(self.critic)
        for parameter in self.critic.parameters():
            parameter.grad = torch.ones_like(parameter)
        # Initial pair order is (w0,j1),(w0,j2),(w1,j1),(w1,j2).
        weighted = torch.tensor([1., 0., 0., 1.], requires_grad=True)
        fy = torch.tensor([0., 1., 1., 0.], requires_grad=True)
        targets = ActorTargets(weighted, fy, (torch.eye(4, dtype=torch.long),), torch.zeros(1, 4),
                               torch.full((1, 4), 0.25), torch.zeros(4, dtype=torch.long))
        with patch("rl.actor_learning.build_actor_targets", return_value=targets):
            stats = learner.update(batch_graph_states([state]))
        self.assertGreater(actor.scores[0].item(), 0)
        self.assertGreater(actor.scores[3].item(), 0)
        self.assertLess(actor.scores[1].item(), 0)
        torch.testing.assert_close(actor.scores.grad, fy.detach()-weighted.detach())
        self.assertIsNone(weighted.grad)
        self.assertIsNone(fy.grad)
        assert_weights(self, self.critic, critic_before)
        self.assertTrue(all(torch.equal(p.grad, torch.ones_like(p)) for p in self.critic.parameters()))
        self.assertEqual(stats.update_index, 1)

    def test_real_gnn_update_reaches_encoder_and_matching_head_without_changing_critic_buffers(self):
        learner = self.learner(seed=13)
        actor_before = weights(self.policy.actor)
        critic_before, buffer_before = weights(self.critic), weights(self.policy.buffer_policy)
        self.policy.actor.train()
        self.policy.actor.model.convs[0].eval()
        modes = [m.training for m in self.policy.actor.modules()]
        for p in self.critic.parameters():
            p.grad = torch.full_like(p, 0.125)
        stats = learner.update(self.batch)
        self.assertTrue(np.isfinite([stats.loss, stats.grad_norm, stats.mean_candidate_q]).all())
        self.assertEqual([m.training for m in self.policy.actor.modules()], modes)
        self.assertTrue(any(not torch.equal(value, self.policy.actor.state_dict()[name]) for name, value in actor_before.items()))
        for group in (self.policy.actor.model.convs, self.policy.actor.model.edge_mlp):
            gradients = [p.grad for p in group.parameters() if p.grad is not None]
            self.assertTrue(gradients)
            self.assertGreater(sum(g.abs().sum().item() for g in gradients), 0)
            self.assertTrue(all(torch.isfinite(g).all() for g in gradients))
        assert_weights(self, self.critic, critic_before)
        assert_weights(self, self.policy.buffer_policy, buffer_before)
        self.assertTrue(all(torch.equal(p.grad, torch.full_like(p, 0.125)) for p in self.critic.parameters()))
        self.assertTrue(all(p.grad is None for p in self.policy.buffer_policy.parameters()))
        norm = sum(p.grad.square().sum() for p in self.policy.actor.parameters() if p.grad is not None).sqrt()
        self.assertLessEqual(norm.item(), 1.00001)
        self.assertTrue(all(isinstance(getattr(stats, f.name), (float, int)) for f in fields(stats)))

    def test_same_seed_repeats_updates_and_keeps_forward_stream_unchanged(self):
        a = self.learner(seed=21)
        policy_b = build_policy("scratch", "pretrained", seed=5, checkpoint_path=self.source)
        b = ActorLearner(policy_b.actor, build_critic(11), policy_b.buffer_policy, seed=21,
                         n_candidates=4, n_fy_samples=5, critic_chunk_size=3)
        before = a.sampler.get_rng_state()["forward"]
        for _ in range(2):
            self.assertEqual(a.update(self.batch), b.update(self.batch))
        self.assertEqual(self.policy.fingerprints(), policy_b.fingerprints())
        torch.testing.assert_close(a.sampler.get_rng_state()["forward"], before, rtol=0, atol=0)

    def test_forward_sampler_returns_feasible_controls_and_only_advances_forward_stream(self):
        learner = self.learner(seed=22)
        before = learner.sampler.get_rng_state()
        fingerprints, critic_before = self.policy.fingerprints(), weights(self.critic)
        decoded = learner.sample_forward(self.batch)
        decoded.validate()
        after = learner.sampler.get_rng_state()
        self.assertFalse(torch.equal(before["forward"], after["forward"]))
        for name in ("backward", "fy"):
            torch.testing.assert_close(before[name], after[name], rtol=0, atol=0)
        self.assertEqual(fingerprints, self.policy.fingerprints())
        assert_weights(self, self.critic, critic_before)
        for a, b in zip(decoded.unbatch(), self.states):
            assert_state_equal(self, a, b)

    def test_sampling_rollout_and_alternating_critic_actor_updates_work_with_replay(self):
        observed = observed_fixture(5, 3)
        env = SchedulingEnv()
        env.reset(observed.problem)
        learner = self.learner(seed=23)
        replay = ReplayBuffer(seed=23)
        while True:
            state = env.graph_state(observed)
            sampled = learner.sample_forward(batch_graph_states([state]))
            action, buffers = sampled.unbatch_controls()
            _, done, _ = env.step(action[0], buffers[0])
            replay.add(Transition(state, action[0], buffers[0], -0.75 if done else 0.,
                                  None if done else env.graph_state(observed), done))
            if done:
                break
        self.assertEqual(len(env.schedule.get_scheduled()), 5)
        batch = replay.sample_batch(len(replay))
        critic_learner = CriticLearner(self.critic, self.policy.actor, self.policy.buffer_policy)
        critic_stats = critic_learner.update(batch)
        target_before = weights(critic_learner.target)
        actor_stats = learner.update(batch.states)
        assert_weights(self, critic_learner.target, target_before)
        self.assertTrue(np.isfinite([critic_stats.loss, actor_stats.loss]).all())

    def test_both_actor_initializations_and_buffer_controls_allow_actor_steps(self):
        for initialization in ("coaml", "scratch"):
            for mode in ("pretrained", "zero"):
                with self.subTest(initialization=initialization, buffers=mode):
                    policy = build_policy(initialization, mode, seed=6, checkpoint_path=self.source)
                    buffers = weights(policy.buffer_policy)
                    learner = ActorLearner(policy.actor, self.critic, policy.buffer_policy, seed=24,
                                           n_candidates=3, n_fy_samples=3)
                    self.assertTrue(np.isfinite(learner.update(self.batch).loss))
                    assert_weights(self, policy.buffer_policy, buffers)

    def test_nonfinite_gradients_restore_rng_and_leave_weights_optimizer_critic_unchanged(self):
        learner = self.learner(seed=25)
        actor_before, critic_before = weights(self.policy.actor), weights(self.critic)
        rng_before = learner.sampler.get_rng_state()
        hook = self.policy.actor.model.edge_mlp[-1].bias.register_hook(lambda gradient: gradient * float("nan"))
        try:
            with self.assertRaises(RuntimeError):
                learner.update(self.batch)
        finally:
            hook.remove()
        assert_weights(self, self.policy.actor, actor_before)
        assert_weights(self, self.critic, critic_before)
        assert_rng_equal(self, learner.sampler.get_rng_state(), rng_before)
        self.assertFalse(learner.optimizer.state)
        self.assertEqual(learner.update_count, 0)
        self.assertTrue(all(p.grad is None for p in self.policy.actor.parameters()))

    def test_target_failure_restores_rng_and_model_modes_without_optimizer_changes(self):
        learner = self.learner(seed=26)
        before = learner.sampler.get_rng_state()
        self.critic.train()
        self.policy.actor.train()
        with patch.object(self.critic, "forward", side_effect=RuntimeError("critic failed")):
            with self.assertRaisesRegex(RuntimeError, "critic failed"):
                learner.update(self.batch)
        assert_rng_equal(self, before, learner.sampler.get_rng_state())
        self.assertTrue(self.critic.training)
        self.assertTrue(self.policy.actor.training)
        self.assertEqual(learner.update_count, 0)

    def test_invalid_hyperparameters_frozen_actor_trainable_buffers_and_aliasing_fail(self):
        for kwargs in ({"temperature": 0}, {"learning_rate": -1}, {"n_candidates": 0},
                       {"n_fy_samples": True}, {"critic_chunk_size": 0}, {"backward_noise": -0.1}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                ActorLearner(self.policy.actor, self.critic, self.policy.buffer_policy, **kwargs)
        self.policy.actor.requires_grad_(False)
        with self.assertRaises(ValueError):
            self.learner()
        self.policy.actor.requires_grad_(True)
        self.policy.buffer_policy.model.requires_grad_(True)
        with self.assertRaises(ValueError):
            self.learner()
        self.policy.buffer_policy.model.requires_grad_(False)
        self.policy.actor.shared = self.critic.q_mlp[-1].bias
        with self.assertRaisesRegex(ValueError, "independent"):
            self.learner()

    def test_terminal_states_are_rejected_and_replay_controls_do_not_determine_targets(self):
        observed = observed_fixture()
        env = SchedulingEnv()
        env.reset(observed.problem)
        done = False
        while not done:
            state = env.graph_state(observed)
            _, done, _ = env.step(action_for(state))
        terminal = batch_graph_states([env.graph_state(observed)])
        with self.assertRaisesRegex(ValueError, "nonterminal"):
            self.learner().update(terminal)
        actions = [action_for(s) for s in self.states]
        controlled = batch_graph_states(self.states, actions=actions,
                                        buffers=[torch.ones(s.pair_count) for s in self.states])
        targets = build_actor_targets(controlled, self.scores, self.critic, ZeroBufferPolicy(),
                                      MatchingSampler(27), n_candidates=2, n_fy_samples=2)
        self.assertEqual(int(targets.buffers.sum()), 0)

    def test_config_is_independent_and_zero_direction_first_step_is_valid(self):
        learner = self.learner(seed=28)
        config = learner.config
        self.assertEqual((config["learning_rate"], config["temperature"]), (1e-5, 0.01))
        self.assertEqual((config["forward_noise"], config["backward_noise"], config["fy_noise"]), (0.1, 0.2, 0.1))
        config["seed"] = 99
        self.assertEqual(learner.config["seed"], 28)
        actor = TabularActor(self.states[0].pair_count)
        no_noise = ActorLearner(actor, self.critic, ZeroBufferPolicy(), forward_noise=0,
                                backward_noise=0, fy_noise=0, n_candidates=3, n_fy_samples=3)
        before = weights(actor)
        stats = no_noise.update(batch_graph_states([self.states[0]]))
        assert_weights(self, actor, before)
        self.assertEqual((stats.grad_norm, stats.direction_norm), (0., 0.))
        self.assertEqual(stats.mean_unique_candidates, 1.)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA unavailable")
    def test_cuda_actor_with_cpu_replay_and_critic_uses_detached_cpu_rng(self):
        self.policy.actor.to("cuda")
        learner = self.learner(seed=29)
        before = weights(self.critic)
        stats = learner.update(self.batch)
        self.assertTrue(np.isfinite(stats.loss))
        assert_weights(self, self.critic, before)
        self.assertEqual(self.batch.critic.x.device.type, "cpu")
        self.assertTrue(any(p.grad is not None for p in self.policy.actor.parameters()))


@unittest.skipUnless((PROJECT_ROOT / DEFAULT_INSTANCE_DIR / "instance_manifest.json").is_file()
                     and Path(DEFAULT_CHECKPOINT).is_file(), "Saved instances/checkpoint unavailable")
class SavedActorLearningTests(unittest.TestCase):
    def test_actual_pretrained_gnn_actor_steps_on_all_five_training_sizes(self):
        previous_threads = torch.get_num_threads()
        torch.set_num_threads(1)
        try:
            path = PROJECT_ROOT / DEFAULT_INSTANCE_DIR / "instance_manifest.json"
            manifest = json.loads(path.read_bytes())
            policy = build_policy("coaml", "pretrained")
            buffers_before = weights(policy.buffer_policy)
            for n in (32, 62, 122, 202, 402):
                row = next(r for r in manifest["records"] if r["n_jobs"] == n and r["split"] == "train")
                observed, _ = load_prepared_instance(path, row["instance_id"])
                env = SchedulingEnv()
                env.reset(observed.problem)
                state = env.graph_state(observed)
                env.step(action_for(state, singleton=True))
                batch = batch_graph_states([env.graph_state(observed)])
                critic = build_critic(30)
                before = weights(critic)
                learner = ActorLearner(policy.actor, critic, policy.buffer_policy, seed=30,
                                       n_candidates=3, n_fy_samples=4, critic_chunk_size=3)
                stats = learner.update(batch)
                self.assertTrue(np.isfinite([stats.loss, stats.grad_norm, stats.direction_norm]).all())
                self.assertTrue(any(p.grad is not None for p in policy.actor.model.convs.parameters()))
                assert_weights(self, critic, before)
                assert_weights(self, policy.buffer_policy, buffers_before)
                self.assertTrue(all(p.grad is None for p in policy.buffer_policy.parameters()))
        finally:
            torch.set_num_threads(previous_threads)


if __name__ == "__main__":
    unittest.main()
