"""Owned snapshots, bounded FIFO eviction, reproducible sampling, and TD batches."""

from collections import Counter
from dataclasses import fields, replace
import json
import random
import unittest

import numpy as np
import torch

from rl.critic import build_critic
from rl.graph_dataset import PROJECT_ROOT
from rl.hidden_reward_env import HiddenRewardSchedulingEnv
from rl.instance_dataset import DEFAULT_INSTANCE_DIR, load_prepared_instance
from rl.replay_buffer import (DEFAULT_MAX_BYTES, DEFAULT_MAX_ENTRIES, ReplayBuffer, Transition,
                              batch_transitions)
from rl.scheduling_env import SchedulingEnv
from tests.test_srl_graph_state import action_for, assert_state_equal, observed_fixture


def episode_fixture(n=4, workers=2):
    observed = observed_fixture(n, workers)
    env = SchedulingEnv()
    env.reset(observed.problem)
    transitions = []
    while True:
        state = env.graph_state(observed)
        action = action_for(state, singleton=True)
        buffers = torch.arange(state.pair_count) % 2
        _, done, _ = env.step(action, buffers)
        successor = None if done else env.graph_state(observed)
        transitions.append(Transition(state, action, buffers, -0.75 if done else 0., successor, done))
        if done:
            return transitions


def assert_transition_equal(test, left, right):
    assert_state_equal(test, left.state, right.state)
    torch.testing.assert_close(left.action.long(), right.action.long(), rtol=0, atol=0)
    torch.testing.assert_close(left.buffers.long(), right.buffers.long(), rtol=0, atol=0)
    test.assertEqual((left.reward, left.done), (right.reward, right.done))
    if left.next_state is None:
        test.assertIsNone(right.next_state)
    else:
        assert_state_equal(test, left.next_state, right.next_state)


class ReplayBufferTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.previous_threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.previous_threads)

    def setUp(self):
        self.episode = episode_fixture()
        self.transition = self.episode[0]

    def filled(self, count=5, seed=7, **kwargs):
        replay = ReplayBuffer(seed=seed, **kwargs)
        for i in range(count):
            replay.add(replace(self.transition, reward=float(i)))
        return replay

    def test_defaults_and_invalid_capacities_seeds_or_records(self):
        replay = ReplayBuffer()
        self.assertEqual((replay.max_entries, replay.max_bytes), (5000, 512 * 1024**2))
        self.assertEqual((DEFAULT_MAX_ENTRIES, DEFAULT_MAX_BYTES), (replay.max_entries, replay.max_bytes))
        self.assertEqual((len(replay), replay.size_bytes), (0, 0))
        for name in ("max_entries", "max_bytes"):
            for value in (0, -1, True, 2.5):
                with self.subTest(name=name, value=value), self.assertRaises(ValueError):
                    ReplayBuffer(**{name: value})
        for seed in (-1, True, 1.5, 2**63):
            with self.subTest(seed=seed), self.assertRaises(ValueError):
                ReplayBuffer(seed=seed)
        with self.assertRaises(TypeError):
            replay.add(self.transition.state)

    def test_insert_owns_state_successor_actions_buffers_and_sampling_copies(self):
        expected = self.transition.snapshot()
        replay = ReplayBuffer()
        replay.add(self.transition)
        size = replay.size_bytes
        self.transition.state.actor.x.zero_()
        self.transition.state.critic.x.zero_()
        self.transition.next_state.context.zero_()
        self.transition.action.zero_()
        self.transition.buffers.zero_()
        sampled = replay.sample(1)[0]
        assert_transition_equal(self, sampled, expected)
        sampled.state.critic.x.zero_()
        sampled.next_state.critic.edge_attr.zero_()
        sampled.action.zero_()
        sampled.buffers.zero_()
        assert_transition_equal(self, replay.sample(1)[0], expected)
        self.assertEqual(replay.size_bytes, size)

    def test_snapshot_detaches_autograd_and_canonicalizes_controls_and_scalar_reward(self):
        state, successor = self.transition.state, self.transition.next_state
        state.actor.x.requires_grad_()
        state.critic.x.requires_grad_()
        state.context.requires_grad_()
        successor.critic.x.requires_grad_()
        action = self.transition.action.float().requires_grad_()
        buffers = self.transition.buffers.float().requires_grad_()
        reward = torch.tensor(0., requires_grad=True)
        record = replace(self.transition, action=action, buffers=buffers, reward=reward)
        replay = ReplayBuffer()
        replay.add(record)
        actual = replay.sample(1)[0]
        self.assertIs(type(actual.reward), float)
        self.assertEqual((actual.action.dtype, actual.buffers.dtype), (torch.long, torch.long))
        for snapshot in (actual.state, actual.next_state):
            snapshot.validate()
            for field in fields(snapshot):
                value = getattr(snapshot, field.name)
                tensors = [value] if isinstance(value, torch.Tensor) else (
                    [v for _, v in value] if field.name in ("actor", "critic") and value is not None else [])
                for tensor in tensors:
                    self.assertEqual(tensor.device.type, "cpu")
                    self.assertFalse(tensor.requires_grad)
                    self.assertIsNone(tensor.grad_fn)

    def test_snapshot_compacts_tensor_views_and_discards_private_object_attributes(self):
        state = self.transition.state
        original = state.critic.x.clone()
        backing = torch.zeros((original.shape[0] + 1000, original.shape[1]))
        backing[:len(original)] = original
        state.critic.x = backing[:len(original)]
        object.__setattr__(state.critic, "_hidden_source", object())
        object.__setattr__(state, "hidden_source", object())
        snapshot = self.transition.snapshot()
        tensor = snapshot.state.critic.x
        self.assertEqual(tensor.untyped_storage().nbytes(), tensor.numel() * tensor.element_size())
        self.assertFalse(hasattr(snapshot.state.critic, "_hidden_source"))
        self.assertFalse(hasattr(snapshot.state, "hidden_source"))
        backing.zero_()
        torch.testing.assert_close(tensor, original, rtol=0, atol=0)

    def test_unexpected_graph_fields_and_live_non_graph_states_are_rejected(self):
        for name in ("actor", "critic"):
            transition = self.transition.snapshot()
            getattr(transition.state, name).execution_bank = torch.ones(2, 4)
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, "observable tensor fields"):
                transition.snapshot()
        with self.assertRaises(TypeError):
            replace(self.transition, state=SchedulingEnv()).snapshot()

    def test_invalid_rewards_controls_and_nonprogress_actions_are_rejected(self):
        for reward in (float("nan"), float("inf"), 1e100, 10**1000, True, "0", torch.tensor([1.]),
                       torch.tensor(1j), torch.tensor(True)):
            with self.subTest(reward=repr(reward)[:50]), self.assertRaises(ValueError):
                replace(self.transition, reward=reward).snapshot()
        n = self.transition.state.pair_count
        for changes in ({"action": torch.zeros(n)}, {"action": torch.ones(n)},
                        {"action": torch.full((n,), float("nan"))}, {"action": torch.zeros(n+1)},
                        {"buffers": torch.full((n,), 2)}, {"buffers": torch.zeros(n+1)}, {"done": 1}):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                replace(self.transition, **changes).snapshot()

    def test_terminal_and_successor_contract_is_strict(self):
        terminal = self.episode[-1]
        self.assertTrue(terminal.done)
        self.assertIsNone(terminal.snapshot().next_state)
        changes = [replace(self.transition, next_state=None),
                   replace(self.transition, done=True, next_state=None),
                   replace(terminal, done=False, next_state=self.transition.state),
                   replace(terminal, next_state=self.transition.state)]
        for invalid in changes:
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                invalid.snapshot()
        observed = observed_fixture()
        env = SchedulingEnv()
        env.reset(observed.problem)
        done = False
        while not done:
            state = env.graph_state(observed)
            _, done, _ = env.step(action_for(state))
        completed = env.graph_state(observed)
        with self.assertRaisesRegex(ValueError, "nonterminal state"):
            replace(self.transition, state=completed).snapshot()

    def test_wrong_instance_static_features_scheduled_jobs_and_worker_tails_fail(self):
        successor = self.transition.next_state
        for wrong in (replace(successor, instance_id="other"),
                      replace(successor, horizon_scale=successor.horizon_scale+1),
                      self.episode[1].next_state):
            with self.subTest(wrong=wrong), self.assertRaises(ValueError):
                replace(self.transition, next_state=wrong).snapshot()
        wrong = successor.snapshot()
        wrong.critic.x[1, 14] += 0.1  # Observable q10 is static within an episode.
        with self.assertRaisesRegex(ValueError, "calibration"):
            replace(self.transition, next_state=wrong).snapshot()
        wrong = successor.snapshot()
        wrong.worker_tail_jobs[0] = 0
        with self.assertRaisesRegex(ValueError, "worker tails"):
            replace(self.transition, next_state=wrong).snapshot()

    def test_worker_relations_must_extend_the_recorded_matching(self):
        wrong = self.transition.next_state.snapshot()
        # Preserve valid type labels/dimensions but alter a membership endpoint.
        edge = (wrong.critic.edge_type == 4).nonzero().flatten()[-1]
        wrong.critic.edge_index[1, edge] = wrong.n_jobs + 1
        wrong.validate()
        with self.assertRaisesRegex(ValueError, "relations"):
            replace(self.transition, next_state=wrong).snapshot()

    def test_entry_limit_evicts_oldest_and_reports_evictions(self):
        replay = ReplayBuffer(max_entries=2)
        for i in range(5):
            evicted = replay.add(replace(self.transition, reward=float(i)))
            self.assertEqual(evicted, int(i >= 2))
            self.assertLessEqual(len(replay), 2)
        self.assertEqual(sorted(t.reward for t in replay.sample(2)), [3., 4.])

    def test_byte_accounting_includes_tensor_storage_and_is_stable_across_copies(self):
        transition = self.transition.snapshot()
        payload = transition.action.numel() * transition.action.element_size() + transition.buffers.numel() * transition.buffers.element_size()
        for state in (transition.state, transition.next_state):
            for field in fields(state):
                value = getattr(state, field.name)
                tensors = [value] if isinstance(value, torch.Tensor) else (
                    [v for _, v in value] if field.name in ("actor", "critic") and value is not None else [])
                payload += sum(t.numel() * t.element_size() for t in tensors)
        self.assertGreater(transition.nbytes, payload)
        for _ in range(5):
            self.assertEqual(transition.snapshot().nbytes, transition.nbytes)
        replay = ReplayBuffer()
        replay.add(transition)
        self.assertEqual(replay.size_bytes, transition.nbytes)

    def test_exact_byte_boundary_and_multi_entry_byte_eviction(self):
        small = self.episode[-1].snapshot()
        replay = ReplayBuffer(max_entries=10, max_bytes=2 * small.nbytes)
        for i in range(4):
            replay.add(replace(small, reward=float(i)))
        self.assertEqual(len(replay), 2)
        self.assertEqual(replay.size_bytes, 2 * small.nbytes)
        self.assertEqual(sorted(t.reward for t in replay.sample(2)), [2., 3.])
        single = ReplayBuffer(max_bytes=small.nbytes)
        single.add(small)
        self.assertEqual(single.size_bytes, single.max_bytes)
        self.assertEqual(single.add(small), 1)
        # One larger record requires removing both older records.
        large = self.transition.snapshot()
        bounded = ReplayBuffer(max_entries=3, max_bytes=max(large.nbytes, 2 * small.nbytes))
        bounded.add(small)
        bounded.add(small)
        self.assertEqual(bounded.add(large), 2)
        self.assertEqual((len(bounded), bounded.size_bytes), (1, large.nbytes))

    def test_oversized_and_invalid_insertions_preserve_contents_bytes_and_rng(self):
        small = self.episode[-1].snapshot()
        a, b = ReplayBuffer(max_bytes=small.nbytes, seed=17), ReplayBuffer(max_bytes=small.nbytes, seed=17)
        a.add(small)
        b.add(small)
        before = a.size_bytes
        with self.assertRaisesRegex(ValueError, "exceeds replay"):
            a.add(self.transition)
        with self.assertRaises(ValueError):
            a.add(replace(small, reward=float("nan")))
        self.assertEqual((len(a), a.size_bytes), (1, before))
        assert_transition_equal(self, a.sample(1)[0], b.sample(1)[0])

    def test_sampling_is_reproducible_without_replacement_and_isolates_global_rngs(self):
        cpu, numpy_state, python_state = torch.get_rng_state().clone(), np.random.get_state(), random.getstate()
        a, b, c = self.filled(seed=23), self.filled(seed=23), self.filled(seed=24)
        order_a, order_b, order_c = [], [], []
        for _ in range(4):
            order_a.extend(t.reward for t in a.sample(3))
            order_b.extend(t.reward for t in b.sample(3))
            order_c.extend(t.reward for t in c.sample(3))
        self.assertEqual(order_a, order_b)
        self.assertNotEqual(order_a, order_c)
        self.assertEqual(len({t.reward for t in a.sample(5)}), 5)
        torch.testing.assert_close(torch.get_rng_state(), cpu, rtol=0, atol=0)
        after = np.random.get_state()
        self.assertEqual(after[0], numpy_state[0])
        np.testing.assert_array_equal(after[1], numpy_state[1])
        self.assertEqual(after[2:], numpy_state[2:])
        self.assertEqual(random.getstate(), python_state)

    def test_uniform_sampling_has_no_systematic_fifo_preference(self):
        replay = self.filled(count=4, seed=42)
        counts = Counter(replay.sample(1)[0].reward for _ in range(400))
        self.assertEqual(set(counts), {0., 1., 2., 3.})
        self.assertTrue(all(65 <= count <= 135 for count in counts.values()), counts)

    def test_invalid_sample_requests_do_not_advance_rng_and_clear_releases_bytes(self):
        a, b = self.filled(), self.filled()
        for invalid in (0, -1, True, 2.5, 6):
            with self.subTest(size=invalid), self.assertRaises(ValueError):
                a.sample(invalid)
        self.assertEqual([t.reward for t in a.sample(3)], [t.reward for t in b.sample(3)])
        a.clear()
        self.assertEqual((len(a), a.size_bytes), (0, 0))
        with self.assertRaises(ValueError):
            a.sample(1)
        self.assertEqual(a.add(self.transition), 0)
        self.assertEqual(len(a), 1)

    def test_mixed_batch_controls_rewards_successor_indices_and_exact_roundtrip(self):
        larger = episode_fixture(5, 3)
        transitions = [self.episode[0], self.episode[-1], larger[1]]
        batch = batch_transitions(transitions)
        self.assertEqual(batch.num_transitions, 3)
        self.assertEqual(batch.done.tolist(), [False, True, False])
        self.assertEqual(batch.states.done.tolist(), [False, False, False])
        self.assertEqual(batch.next_indices.tolist(), [0, 2])
        self.assertEqual(batch.rewards.dtype, torch.float32)
        torch.testing.assert_close(batch.rewards, torch.tensor([0., -0.75, 0.]))
        self.assertIsNone(batch.next_states.actions)
        self.assertIsNone(batch.next_states.buffers)
        for t, state, action, buffers in zip(transitions, batch.states.unbatch(), *batch.states.unbatch_controls()):
            assert_state_equal(self, t.state, state)
            torch.testing.assert_close(t.action.long(), action, rtol=0, atol=0)
            torch.testing.assert_close(t.buffers.long(), buffers, rtol=0, atol=0)
        for i, successor in zip(batch.next_indices.tolist(), batch.next_states.unbatch()):
            assert_state_equal(self, transitions[i].next_state, successor)
        batch.states.validate()
        batch.next_states.validate()

    def test_all_terminal_batch_has_no_successor_graph_or_decoding_placeholders(self):
        terminal = self.episode[-1]
        batch = batch_transitions([terminal, terminal])
        self.assertEqual(batch.done.tolist(), [True, True])
        self.assertIsNone(batch.next_states)
        self.assertEqual(batch.next_indices.shape, (0,))
        self.assertEqual(batch.next_indices.dtype, torch.long)
        self.assertFalse(batch.states.done.any())
        values = build_critic(2)(batch.states)
        self.assertEqual(values.shape, (2,))
        self.assertTrue(torch.isfinite(values).all())

    def test_batch_and_device_snapshots_are_independent_from_inputs_and_each_other(self):
        batch = batch_transitions([self.transition, self.episode[-1]])
        copy = batch.to("cpu")
        reference = batch.snapshot()
        self.transition.state.critic.x.zero_()
        copy.states.critic.x.zero_()
        copy.states.actions.zero_()
        copy.next_states.context.zero_()
        copy.rewards.zero_()
        copy.done.zero_()
        copy.next_indices.zero_()
        for a, b in zip(batch.states.unbatch(), reference.states.unbatch()):
            assert_state_equal(self, a, b)
        for a, b in zip(batch.next_states.unbatch(), reference.next_states.unbatch()):
            assert_state_equal(self, a, b)
        torch.testing.assert_close(batch.rewards, reference.rewards, rtol=0, atol=0)
        torch.testing.assert_close(batch.done, reference.done, rtol=0, atol=0)
        torch.testing.assert_close(batch.next_indices, reference.next_indices, rtol=0, atol=0)

    def test_sample_batch_feeds_current_critic_and_keeps_successors_undecoded(self):
        replay = ReplayBuffer(seed=5)
        for t in self.episode:
            replay.add(t)
        batch = replay.sample_batch(len(replay))
        values = build_critic(3)(batch.states)
        self.assertEqual(values.shape, batch.rewards.shape)
        values.square().mean().backward()
        self.assertFalse(batch.states.critic.x.requires_grad)
        self.assertFalse(batch.rewards.requires_grad)
        self.assertEqual(batch.next_states.num_graphs, int((~batch.done).sum()))
        self.assertIsNone(batch.next_states.actions)

    def test_invalid_batch_inputs_fail(self):
        for transitions in ([], [self.transition.state], [replace(self.transition, next_state=None)]):
            with self.subTest(transitions=transitions), self.assertRaises(ValueError):
                batch_transitions(transitions)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA unavailable")
    def test_gpu_input_is_stored_on_cpu_and_sample_batch_can_move_back_to_cuda(self):
        record = replace(self.transition, state=self.transition.state.to("cuda"),
                         next_state=self.transition.next_state.to("cuda"),
                         action=self.transition.action.to("cuda"), buffers=self.transition.buffers.to("cuda"))
        replay = ReplayBuffer()
        replay.add(record)
        sampled = replay.sample(1)[0]
        assert_transition_equal(self, sampled, self.transition)
        batch = replay.sample_batch(1, device="cuda")
        self.assertEqual(batch.states.critic.x.device.type, "cuda")
        self.assertEqual(batch.next_states.critic.x.device.type, "cuda")
        self.assertEqual(batch.next_indices.device.type, "cuda")
        self.assertEqual(batch.rewards.device.type, "cuda")
        values = build_critic(5, device="cuda")(batch.states)
        self.assertTrue(torch.isfinite(values).all())


@unittest.skipUnless((PROJECT_ROOT / DEFAULT_INSTANCE_DIR / "instance_manifest.json").is_file(), "Saved instances unavailable")
class SavedReplayTests(unittest.TestCase):
    def test_complete_saved_hidden_reward_episode_keeps_only_terminal_reward_and_no_terminal_successor(self):
        previous_threads = torch.get_num_threads()
        torch.set_num_threads(1)
        try:
            path = PROJECT_ROOT / DEFAULT_INSTANCE_DIR / "instance_manifest.json"
            manifest = json.loads(path.read_bytes())
            row = next(r for r in manifest["records"] if r["n_jobs"] == 32 and r["split"] == "validation")
            observed, source = load_prepared_instance(path, row["instance_id"])
            env = HiddenRewardSchedulingEnv(n_scenarios=8)
            env.reset(observed, source, stream="validation", draw_index=0)
            replay = ReplayBuffer(seed=32)
            while True:
                state = env.graph_state(observed)
                action, buffers = action_for(state), torch.zeros(state.pair_count, dtype=torch.long)
                _, reward, done, _ = env.step(action, buffers)
                successor = None if done else env.graph_state(observed)
                replay.add(Transition(state, action, buffers, reward, successor, done))
                if done:
                    break
            transitions = replay.sample(len(replay))
            terminals = [t for t in transitions if t.done]
            self.assertEqual(len(terminals), 1)
            self.assertLess(terminals[0].reward, 0)
            self.assertIsNone(terminals[0].next_state)
            self.assertTrue(all(t.reward == 0 for t in transitions if not t.done))
            batch = batch_transitions(transitions)
            self.assertEqual(batch.next_states.num_graphs, len(replay)-1)
            self.assertEqual(int(batch.done.sum()), 1)
        finally:
            torch.set_num_threads(previous_threads)

    def test_saved_32_to_402_job_transitions_replay_batch_and_finite_critic_backward(self):
        previous_threads = torch.get_num_threads()
        torch.set_num_threads(1)
        try:
            path = PROJECT_ROOT / DEFAULT_INSTANCE_DIR / "instance_manifest.json"
            manifest = json.loads(path.read_bytes())
            replay = ReplayBuffer(seed=31)
            for n in (32, 62, 122, 202, 402):
                row = next(r for r in manifest["records"] if r["n_jobs"] == n and r["split"] == "validation")
                observed, _ = load_prepared_instance(path, row["instance_id"])
                env = SchedulingEnv()
                env.reset(observed.problem)
                state = env.graph_state(observed)
                action, buffers = action_for(state), torch.arange(state.pair_count) % 2
                _, done, _ = env.step(action, buffers)
                successor = None if done else env.graph_state(observed)
                replay.add(Transition(state, action, buffers, 0., successor, done))
            batch = replay.sample_batch(5)
            self.assertEqual(set(batch.states.n_jobs.tolist()), {32, 62, 122, 202, 402})
            self.assertLessEqual(replay.size_bytes, replay.max_bytes)
            self.assertFalse(batch.done.any())
            self.assertEqual(batch.next_states.num_graphs, 5)
            critic = build_critic(31)
            critic(batch.states).square().mean().backward()
            self.assertTrue(all(p.grad is None or torch.isfinite(p.grad).all() for p in critic.parameters()))
        finally:
            torch.set_num_threads(previous_threads)


if __name__ == "__main__":
    unittest.main()
