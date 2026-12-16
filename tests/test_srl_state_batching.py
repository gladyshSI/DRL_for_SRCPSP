"""Round-trip offsets, graph isolation, binary controls, and model gradients."""

from dataclasses import replace
from pathlib import Path
import tempfile
import unittest

import torch
from torch_geometric.nn import GATv2Conv

from rl.graph_state import build_graph_state
from rl.policy_factory import build_policy
from rl.scheduling_env import SchedulingEnv
from rl.state_batching import batch_graph_states
from tests.test_srl_graph_state import action_for, assert_state_equal, observed_fixture
from tests.test_srl_policy_factory import write_checkpoint


def states_fixture():
    result = []
    for n, m in ((4, 2), (5, 3), (3, 1)):
        observed = observed_fixture(n, m)
        env = SchedulingEnv()
        env.reset(observed.problem)
        if n == 5:
            state = env.graph_state(observed)
            env.step(action_for(state))
        if n == 3:
            done = False
            while not done:
                state = env.graph_state(observed)
                _, done, _ = env.step(action_for(state))
        result.append(env.graph_state(observed))
    return result


class StateBatchingTests(unittest.TestCase):
    def setUp(self):
        self.states = states_fixture()

    def test_different_size_and_terminal_states_roundtrip_all_features_and_mappings(self):
        batch = batch_graph_states(self.states)
        self.assertEqual(batch.num_graphs, 3)
        self.assertEqual(batch.done.tolist(), [False, False, True])
        self.assertEqual(batch.job_ptr.tolist(), [0, 4, 9, 12])
        self.assertEqual(batch.worker_ptr.tolist(), [0, 2, 5, 6])
        self.assertEqual(batch.critic_node_ptr.tolist(), [0, 6, 14, 18])
        self.assertEqual(batch.pair_ptr[-1], sum(s.pair_count for s in self.states))
        for original, restored in zip(self.states, batch.unbatch()):
            assert_state_equal(self, original, restored)

    def test_encoder_prediction_edges_and_mappings_stay_in_their_own_graph(self):
        batch = batch_graph_states(self.states)
        for graph in (batch.actor, batch.critic):
            src, dst = graph.edge_index
            torch.testing.assert_close(graph.batch[src], graph.batch[dst], rtol=0, atol=0)
        src, dst = batch.actor.edges_eval_index
        torch.testing.assert_close(batch.actor.batch[src], batch.pair_batch, rtol=0, atol=0)
        torch.testing.assert_close(batch.actor.batch[dst], batch.pair_batch, rtol=0, atol=0)
        src, dst = batch.critic_pairs
        torch.testing.assert_close(batch.critic.batch[src], batch.pair_batch, rtol=0, atol=0)
        torch.testing.assert_close(batch.critic.batch[dst], batch.pair_batch, rtol=0, atol=0)
        self.assertEqual((batch.actor_to_critic == -1).sum().item(), 2)
        self.assertEqual(batch.worker_tail_jobs.tolist(), torch.cat([s.worker_tail_jobs for s in self.states]).tolist())

    def test_actions_buffers_and_pair_slices_preserve_alignment_and_own_storage(self):
        actions = [action_for(s).float().requires_grad_() for s in self.states]
        buffers = [torch.ones(s.pair_count, dtype=torch.bool) for s in self.states]
        batch = batch_graph_states(self.states, actions=actions, buffers=buffers)
        self.assertEqual(batch.actions.dtype, torch.long)
        self.assertFalse(batch.actions.requires_grad)
        unpacked, unpacked_buffers = batch.unbatch_controls()
        for a, b, original, original_b in zip(unpacked, unpacked_buffers, actions, buffers):
            torch.testing.assert_close(a, original.long(), rtol=0, atol=0)
            torch.testing.assert_close(b, original_b.long(), rtol=0, atol=0)
        unpacked[0].zero_()
        self.assertGreater(batch.actions.sum(), 0)

    def test_pair_score_slices_preserve_actor_gradients_including_empty_terminal_slice(self):
        batch = batch_graph_states(self.states)
        scores = torch.arange(int(batch.pair_ptr[-1]), dtype=torch.float32).requires_grad_()
        parts = batch.split_pair_values(scores)
        self.assertEqual([part.numel() for part in parts], [s.pair_count for s in self.states])
        sum(part.sum() for part in parts).backward()
        torch.testing.assert_close(scores.grad, torch.ones_like(scores), rtol=0, atol=0)
        with self.assertRaises(ValueError):
            batch.split_pair_values(torch.zeros(scores.numel()+1))

    def test_batch_and_device_copy_are_independent_from_inputs_and_each_other(self):
        batch = batch_graph_states(self.states)
        reference = batch.unbatch()
        self.states[0].actor.x.zero_()
        self.states[0].critic.x.zero_()
        self.states[0].job_to_actor.zero_()
        copy = batch.to("cpu")
        copy.actor.x.zero_()
        copy.critic.x.zero_()
        copy.context.zero_()
        for original, actual in zip(reference, batch.unbatch()):
            assert_state_equal(self, original, actual)

    def test_all_terminal_batch_has_empty_actor_and_controls(self):
        terminal = self.states[-1]
        batch = batch_graph_states([terminal, terminal], actions=[torch.empty(0), torch.empty(0)])
        self.assertEqual(batch.actor.x.shape, (0, 12))
        self.assertEqual(batch.actor.edge_index.shape, (2, 0))
        self.assertEqual(batch.actor.edges_eval_index.shape, (2, 0))
        self.assertEqual(batch.pair_ptr.tolist(), [0, 0, 0])
        self.assertEqual(batch.actions.numel(), 0)
        for restored in batch.unbatch():
            assert_state_equal(self, restored, terminal)

    def test_empty_batch_invalid_actions_nonmatchings_and_buffer_shapes_fail(self):
        with self.assertRaises(ValueError):
            batch_graph_states([])
        state = self.states[0]
        for action in (torch.zeros(state.pair_count), torch.ones(state.pair_count),
                       torch.zeros(state.pair_count+1), torch.full((state.pair_count,), float("nan"))):
            with self.subTest(action=action), self.assertRaises(ValueError):
                batch_graph_states([state], actions=[action])
        for kwargs in ({"actions": []}, {"buffers": [torch.zeros(state.pair_count)]},
                       {"actions": [action_for(state)], "buffers": [torch.full((state.pair_count,), 2)]}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                batch_graph_states([state], **kwargs)

    def test_cross_graph_edges_pairs_offsets_and_membership_corruption_are_detected(self):
        original = batch_graph_states(self.states)
        altered = original.snapshot()
        altered.critic.edge_index[1, 0] = altered.critic_node_ptr[1]
        with self.assertRaisesRegex(ValueError, "outside"):
            altered.validate()
        altered = original.snapshot()
        altered.critic_pairs[0, 0] = altered.critic_node_ptr[1]
        with self.assertRaises(ValueError):
            altered.validate()
        altered = original.snapshot()
        altered.actor.batch[0] = 1
        with self.assertRaisesRegex(ValueError, "membership"):
            altered.validate()
        altered = original.snapshot()
        altered.pair_ptr[-1] += 1
        with self.assertRaises(ValueError):
            altered.validate()
        altered = replace(original, job_to_critic=torch.cat((original.job_to_critic, torch.tensor([999]))))
        with self.assertRaises(ValueError):
            altered.validate()

    def test_batched_actor_scores_match_individual_scores_and_support_gradients(self):
        batch = batch_graph_states(self.states)
        with tempfile.TemporaryDirectory(prefix="srl_batch_model_") as directory:
            policy = build_policy("scratch", "pretrained", seed=3, checkpoint_path=write_checkpoint(Path(directory)/"source.pth"))
            scores = policy.actor.edge_scores(batch.actor)
            parts = batch.split_pair_values(scores)
            for state, part in zip(self.states, parts):
                if state.done:
                    self.assertEqual(part.numel(), 0)
                else:
                    torch.testing.assert_close(part, policy.actor.edge_scores(state.actor), rtol=1e-5, atol=1e-6)
            scores.sum().backward()
            self.assertIsNotNone(policy.actor.model.edge_mlp[-1].bias.grad)
            self.assertGreater(policy.actor.model.edge_mlp[-1].bias.grad[0].abs().item(), 0)
            self.assertTrue(all(p.grad is None for p in policy.buffer_policy.parameters()))

    def test_full_critic_message_passing_matches_separate_graphs(self):
        batch = batch_graph_states(self.states)
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(9)
            encoder = GATv2Conv(19, 8, edge_dim=6, heads=2, concat=False)
        output = encoder(batch.critic.x, batch.critic.edge_index, batch.critic.edge_attr)
        for i, state in enumerate(self.states):
            left, right = batch.critic_node_ptr[i:i+2]
            separate = encoder(state.critic.x, state.critic.edge_index, state.critic.edge_attr)
            torch.testing.assert_close(output[left:right], separate, rtol=1e-5, atol=1e-6)


if __name__ == "__main__":
    unittest.main()
