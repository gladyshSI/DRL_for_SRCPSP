"""Whole-action Q values, worker tokens, permutation symmetry, and gradients."""

from dataclasses import replace
import json
from pathlib import Path
import random
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch
from torch import nn

from lib.job import Job
from lib.problem import Problem
from rl.critic import CRITIC_MODEL_VERSION, WholeMatchingCritic, build_critic
from rl.graph_dataset import PROJECT_ROOT
from rl.instance_dataset import DEFAULT_INSTANCE_DIR, load_prepared_instance
from rl.policy_factory import build_policy
from rl.scheduling_env import SchedulingEnv
from rl.state_batching import batch_graph_states
from rl.stochastic_instances import ObservableInstance
from tests.test_srl_graph_state import action_for, assert_state_equal, observed_fixture
from tests.test_srl_policy_factory import write_checkpoint
from tests.test_srl_state_batching import states_fixture


def controls_for(state, assignments):
    action = torch.zeros(state.pair_count, dtype=torch.long)
    buffers = torch.zeros_like(action)
    for worker, job, buffer in assignments:
        edge = ((state.pair_worker_ids == worker) & (state.pair_job_ids == job)).nonzero().item()
        action[edge], buffers[edge] = 1, buffer
    return action, buffers


def packed(states):
    return batch_graph_states(states, actions=[action_for(s) for s in states],
                              buffers=[torch.arange(s.pair_count) % 2 for s in states])


class CriticTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.previous_threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.previous_threads)

    def setUp(self):
        self.states = states_fixture()
        self.batch = packed(self.states)
        self.critic = build_critic(seed=11)

    def test_architecture_and_independent_configuration_match_the_plan(self):
        config = self.critic.config
        self.assertEqual(config["model_version"], CRITIC_MODEL_VERSION)
        self.assertEqual(config["worker_mlp"], [130, 64, 64])
        self.assertEqual(config["q_mlp"], [264, 128, 64, 1])
        self.assertEqual(len(self.critic.convs), 3)
        for i, conv in enumerate(self.critic.convs):
            self.assertEqual(conv.in_channels, 19 if i == 0 else 64)
            self.assertEqual((conv.out_channels, conv.edge_dim, conv.heads), (64, 6, 2))
            self.assertFalse(conv.concat)
            self.assertEqual((conv.dropout, conv.fill_value), (0, 0))
        config["node_features"].clear()
        self.assertEqual(len(self.critic.config["node_features"]), 19)
        self.assertTrue(self.critic.training)
        self.assertTrue(all(p.requires_grad for p in self.critic.parameters()))
        self.assertFalse(any(isinstance(m, nn.Dropout) for m in self.critic.modules()))

    def test_seed_reproducibility_rng_isolation_and_independent_parameter_storage(self):
        cpu, numpy_state, python_state = torch.get_rng_state().clone(), np.random.get_state(), random.getstate()
        with patch("torch.cuda.manual_seed_all", side_effect=AssertionError("Do not seed CUDA")):
            a, b, c = build_critic(19), build_critic(19), build_critic(20)
        torch.testing.assert_close(torch.get_rng_state(), cpu, rtol=0, atol=0)
        after = np.random.get_state()
        self.assertEqual(after[0], numpy_state[0])
        np.testing.assert_array_equal(after[1], numpy_state[1])
        self.assertEqual(after[2:], numpy_state[2:])
        self.assertEqual(random.getstate(), python_state)
        for name, value in a.state_dict().items():
            torch.testing.assert_close(value, b.state_dict()[name], rtol=0, atol=0)
            self.assertNotEqual(value.data_ptr(), b.state_dict()[name].data_ptr())
        self.assertFalse(torch.equal(a.convs[0].lin_l.weight, c.convs[0].lin_l.weight))
        self.assertFalse(torch.equal(a.q_mlp[0].weight, c.q_mlp[0].weight))
        for invalid in (-1, True, 1.5, 2**63):
            with self.subTest(seed=invalid), self.assertRaises(ValueError):
                build_critic(invalid)

    def test_batched_values_equal_separate_values_for_mixed_sizes_and_terminal(self):
        together = self.critic(self.batch)
        self.assertEqual(together.shape, (3,))
        self.assertTrue(torch.isfinite(together).all())
        for i, state in enumerate(self.states):
            separate = self.critic(packed([state]))
            torch.testing.assert_close(together[i:i+1], separate, rtol=1e-5, atol=1e-6)
        self.assertEqual(together[-1].item(), 0)

    def test_worker_tokens_use_physical_pairs_idle_zeros_and_selected_buffers_over_horizon(self):
        state = self.states[0]
        action, buffers = controls_for(state, [(1, 2, 1)])
        # An unused edge with buffer one must not affect the idle worker.
        buffers[(state.pair_worker_ids == 0).nonzero()[0]] = 1
        batch = batch_graph_states([state], actions=[action], buffers=[buffers])
        embeddings = torch.arange(state.critic.num_nodes * 64).reshape(-1, 64).float().requires_grad_()
        tokens, graph = self.critic._worker_tokens(batch, embeddings)
        self.assertEqual(tokens.shape, (2, 130))
        torch.testing.assert_close(tokens[:, :64], embeddings[state.worker_to_critic])
        torch.testing.assert_close(tokens[0, 64:], torch.zeros(66), rtol=0, atol=0)
        torch.testing.assert_close(tokens[1, 64:128], embeddings[2])
        torch.testing.assert_close(tokens[:, 128], torch.tensor([0., 1 / state.horizon_scale]))
        torch.testing.assert_close(tokens[:, 129], torch.tensor([0., 1.]))
        self.assertEqual(graph.tolist(), [0, 0])
        tokens.sum().backward()
        self.assertGreater(embeddings.grad[state.worker_to_critic].abs().sum().item(), 0)
        self.assertGreater(embeddings.grad[2].abs().sum().item(), 0)

    def test_worker_offsets_and_idle_terminal_tokens_do_not_mix_graphs(self):
        embeddings = torch.arange(self.batch.critic.num_nodes * 64).reshape(-1, 64).float()
        tokens, graph = self.critic._worker_tokens(self.batch, embeddings)
        self.assertEqual(graph.tolist(), [0, 0, 1, 1, 1, 2])
        for i, state in enumerate(self.states):
            local = packed([state])
            left, right = self.batch.critic_node_ptr[i:i+2]
            expected, _ = self.critic._worker_tokens(local, embeddings[left:right])
            start, end = self.batch.worker_ptr[i:i+2]
            torch.testing.assert_close(tokens[start:end], expected, rtol=0, atol=0)
        torch.testing.assert_close(tokens[-1, 64:], torch.zeros(66), rtol=0, atol=0)

    def test_action_coverage_uses_candidates_and_workers_not_all_jobs(self):
        seen = []
        handle = self.critic.q_mlp[0].register_forward_pre_hook(lambda module, args: seen.append(args[0].detach().clone()))
        try:
            self.critic(self.batch)
        finally:
            handle.remove()
        self.assertEqual(seen[0].shape, (3, 264))
        for i, state in enumerate(self.states):
            left, right = self.batch.pair_ptr[i:i+2]
            count = int(self.batch.actions[left:right].sum())
            candidates = int(state.critic.x[:, 3].sum())
            torch.testing.assert_close(seen[0][i, -2:],
                                       torch.tensor([count / max(candidates, 1), count / state.n_workers]))
            torch.testing.assert_close(seen[0][i, -8:-2], state.context)

    def test_distinct_selected_jobs_change_worker_tokens(self):
        state = self.states[0]
        embeddings = torch.arange(state.critic.num_nodes * 64).reshape(-1, 64).float()
        tokens = []
        for job in (1, 2):
            action, buffers = controls_for(state, [(0, job, 0)])
            batch = batch_graph_states([state], actions=[action], buffers=[buffers])
            tokens.append(self.critic._worker_tokens(batch, embeddings)[0])
        torch.testing.assert_close(tokens[0][:, :64], tokens[1][:, :64])
        self.assertFalse(torch.equal(tokens[0][:, 64:128], tokens[1][:, 64:128]))

    def test_complete_action_and_buffers_reach_the_q_head(self):
        # Configure an exact probe Q = sum of assigned flags or buffer/H.
        state = self.states[0]
        for field in (128, 129):
            with torch.no_grad():
                for layer in (self.critic.worker_mlp, self.critic.q_mlp):
                    for parameter in layer.parameters():
                        parameter.zero_()
                self.critic.worker_mlp[0].weight[0, field] = 1
                self.critic.worker_mlp[2].weight[0, 0] = 1
                self.critic.q_mlp[0].weight[0, 128] = 1  # First action-sum feature.
                self.critic.q_mlp[2].weight[0, 0] = 1
                self.critic.q_mlp[4].weight[0, 0] = 1
            for assignments in ([(0, 1, 0)], [(0, 1, 1)], [(0, 1, 1), (1, 2, 1)]):
                action, buffers = controls_for(state, assignments)
                batch = batch_graph_states([state], actions=[action], buffers=[buffers])
                expected = sum(a[2] for a in assignments) / state.horizon_scale if field == 128 else len(assignments)
                self.assertAlmostEqual(self.critic(batch).item(), expected, places=6)

    def test_unselected_buffers_are_ignored_and_inputs_are_not_modified(self):
        original = self.batch.snapshot()
        altered = replace(self.batch, buffers=1 - self.batch.buffers)
        altered.buffers[self.batch.actions.bool()] = self.batch.buffers[self.batch.actions.bool()]
        torch.testing.assert_close(self.critic(self.batch), self.critic(altered), rtol=0, atol=0)
        for left, right in zip(original.unbatch(), self.batch.unbatch()):
            assert_state_equal(self, left, right)
        torch.testing.assert_close(original.actions, self.batch.actions, rtol=0, atol=0)
        torch.testing.assert_close(original.buffers, self.batch.buffers, rtol=0, atol=0)

    def test_consistent_prediction_edge_permutation_preserves_values(self):
        state = self.states[0]
        action, buffers = controls_for(state, [(0, 1, 1), (1, 2, 0)])
        permutation = torch.arange(state.pair_count - 1, -1, -1)
        actor = state.actor.clone()
        actor.edges_eval_index = actor.edges_eval_index[:, permutation]
        permuted = replace(state, actor=actor, critic_pairs=state.critic_pairs[:, permutation],
                           pair_job_ids=state.pair_job_ids[permutation], pair_worker_ids=state.pair_worker_ids[permutation])
        a = batch_graph_states([state], actions=[action], buffers=[buffers])
        b = batch_graph_states([permuted], actions=[action[permutation]], buffers=[buffers[permutation]])
        torch.testing.assert_close(self.critic(a), self.critic(b), rtol=1e-5, atol=1e-6)

    def test_consistent_job_worker_relabeling_preserves_values_before_and_after_step(self):
        observed = observed_fixture(5, 3)
        job_order, worker_order = [0, 3, 2, 1, 4], [0, 2, 1]
        problem = observed.problem
        jobs = [Job(i, problem.jobs[j].get_duration(), problem.jobs[j].get_distribution()) for i, j in enumerate(job_order)]
        # All productive jobs have source/sink arcs, so this relabeling preserves edges.
        permuted = ObservableInstance("relabelled", "unit-graph", "train",
                                      Problem(3, 5, problem.graph, jobs), observed.calibration_samples[:, job_order])
        a, b = SchedulingEnv(), SchedulingEnv()
        a.reset(observed.problem)
        b.reset(permuted.problem)
        for assignments in ([(1, 1, 1), (2, 3, 0)], [(1, 2, 1)]):
            sa, sb = a.graph_state(observed), b.graph_state(permuted)
            ca = controls_for(sa, assignments)
            cb = controls_for(sb, [(worker_order[w], job_order[j], buf) for w, j, buf in assignments])
            qa = self.critic(batch_graph_states([sa], actions=[ca[0]], buffers=[ca[1]]))
            qb = self.critic(batch_graph_states([sb], actions=[cb[0]], buffers=[cb[1]]))
            torch.testing.assert_close(qa, qb, rtol=1e-5, atol=1e-6)
            a.step(ca[0], ca[1])
            b.step(cb[0], cb[1])

    def test_backward_reaches_encoder_action_mlp_and_head_only(self):
        with tempfile.TemporaryDirectory(prefix="srl_critic_") as directory:
            policy = build_policy("scratch", "pretrained", seed=5,
                                  checkpoint_path=write_checkpoint(Path(directory) / "source.pth"))
            state = self.states[0]
            scores = policy.actor.edge_scores(state.actor)
            action = action_for(state).float().requires_grad_()
            buffers = policy.buffer_policy.predict(state.actor)
            batch = batch_graph_states([state], actions=[action], buffers=[buffers])
            # Even explicitly supplied floating controls cannot carry gradients.
            controls = batch.actions.float().requires_grad_()
            buffer_controls = batch.buffers.float().requires_grad_()
            batch = replace(batch, actions=controls, buffers=buffer_controls)
            before = policy.fingerprints()
            loss = (self.critic(batch) + 1).square().mean()
            loss.backward()
            for group in (self.critic.convs, self.critic.worker_mlp, self.critic.q_mlp):
                gradients = [p.grad for p in group.parameters() if p.grad is not None]
                self.assertTrue(gradients)
                self.assertTrue(all(torch.isfinite(g).all() for g in gradients))
                self.assertGreater(sum(g.abs().sum().item() for g in gradients), 0)
            self.assertIsNone(action.grad)
            self.assertIsNone(controls.grad)
            self.assertIsNone(buffer_controls.grad)
            self.assertTrue(scores.requires_grad)
            self.assertTrue(all(p.grad is None for p in policy.actor.parameters()))
            self.assertTrue(all(p.grad is None for p in policy.buffer_policy.parameters()))
            self.assertEqual(policy.fingerprints(), before)

    def test_all_terminal_q_and_parameter_gradients_are_zero(self):
        batch = packed([self.states[-1], self.states[-1]])
        values = self.critic(batch)
        torch.testing.assert_close(values, torch.zeros(2), rtol=0, atol=0)
        values.sum().backward()
        self.assertTrue(all(p.grad is None or torch.count_nonzero(p.grad) == 0 for p in self.critic.parameters()))

    def test_invalid_controls_versions_and_cross_graph_pairs_are_rejected(self):
        with self.assertRaises(TypeError):
            self.critic(self.states[0])
        for batch in (batch_graph_states(self.states), replace(self.batch, buffers=None),
                      replace(self.batch, actions=torch.zeros_like(self.batch.actions)),
                      replace(self.batch, buffers=torch.full_like(self.batch.buffers, 2)),
                      replace(self.batch, feature_version="unknown")):
            with self.subTest(batch=batch), self.assertRaises(ValueError):
                self.critic(batch)
        altered = self.batch.snapshot()
        altered.critic_pairs[1, 0] = altered.critic_node_ptr[1]
        with self.assertRaises(ValueError):
            self.critic(altered)

    def test_forward_is_deterministic_in_train_eval_and_rejects_nonfinite_output(self):
        a, b = self.critic(self.batch), self.critic.eval()(self.batch)
        torch.testing.assert_close(a, b, rtol=0, atol=0)
        with torch.no_grad():
            self.critic.q_mlp[-1].bias.fill_(float("nan"))
        with self.assertRaisesRegex(ValueError, "nonfinite"):
            self.critic(self.batch)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA unavailable")
    def test_cuda_batch_equivalence_backward_and_device_mismatch(self):
        cpu = self.critic(self.batch)
        self.critic.to("cuda")
        with self.assertRaisesRegex(ValueError, "same device"):
            self.critic(self.batch)
        batch = self.batch.to("cuda")
        values = self.critic(batch)
        torch.testing.assert_close(values.cpu(), cpu, rtol=1e-4, atol=1e-5)
        values.sum().backward()
        self.assertTrue(any(p.grad is not None for p in self.critic.convs.parameters()))


@unittest.skipUnless((PROJECT_ROOT / DEFAULT_INSTANCE_DIR / "instance_manifest.json").is_file(), "Saved instances unavailable")
class SavedCriticTests(unittest.TestCase):
    def test_saved_32_to_402_job_states_batched_q_and_finite_gradients(self):
        previous_threads = torch.get_num_threads()
        torch.set_num_threads(1)
        try:
            manifest_path = PROJECT_ROOT / DEFAULT_INSTANCE_DIR / "instance_manifest.json"
            manifest = json.loads(manifest_path.read_bytes())
            states = []
            for n in (32, 62, 122, 202, 402):
                row = next(r for r in manifest["records"] if r["n_jobs"] == n and r["split"] == "validation")
                observed, _ = load_prepared_instance(manifest_path, row["instance_id"])
                env = SchedulingEnv()
                env.reset(observed.problem)
                states.append(env.graph_state(observed))
            critic = build_critic(27)
            values = critic(packed(states))
            for i, state in enumerate(states):
                torch.testing.assert_close(values[i:i+1], critic(packed([state])), rtol=1e-5, atol=1e-6)
            values.square().sum().backward()
            self.assertTrue(all(p.grad is None or torch.isfinite(p.grad).all() for p in critic.parameters()))
        finally:
            torch.set_num_threads(previous_threads)


if __name__ == "__main__":
    unittest.main()
