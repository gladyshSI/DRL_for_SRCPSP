"""Observable features, physical mappings, edge order, and independent snapshots."""

from dataclasses import fields, replace
import json
from math import log1p
import unittest
from unittest.mock import patch

import numpy as np
import torch

from lib.distribution import DiscreteDistribution
from lib.graph import PrecedenceGraph
from lib.job import Job
from lib.problem import Problem
from rl.graph_state import CRITIC_EDGE_TYPES, CRITIC_FEATURES, GraphState, build_graph_state
from rl.graph_dataset import PROJECT_ROOT
from rl.hidden_reward_env import HiddenRewardSchedulingEnv
from rl.instance_dataset import DEFAULT_INSTANCE_DIR, load_prepared_instance
from rl.matching_adapter import solve_progress_matching
from rl.scheduling_env import SchedulingEnv
from rl.stochastic_instances import ObservableInstance
from tests.test_srl_hidden_rewards import assert_graph_equal
from tests.test_srl_stochastic_instances import InstanceFixture


def observed_fixture(n=4, workers=2, calibration=None):
    """Synthetic unit fixture only; production uses the approved saved graphs."""
    nominal = (0,) + tuple(range(1, n - 1)) + (0,)
    samples = np.tile(nominal, (4, 1)).astype(np.int64) if calibration is None else np.asarray(calibration, dtype=np.int64)
    edges = [(0, j) for j in range(1, n-1)] + [(j, n-1) for j in range(1, n-1)]
    jobs = []
    for j, duration in enumerate(nominal):
        values, counts = np.unique(samples[:, j], return_counts=True)
        jobs.append(Job(j, duration, DiscreteDistribution(values, counts / len(samples))))
    problem = Problem(workers, n, PrecedenceGraph.set_from_edges_list(edges), jobs)
    return ObservableInstance(f"fixture-{n}-{workers}", "unit-graph", "train", problem, samples)


def assert_state_equal(test, left, right):
    for field in fields(GraphState):
        a, b = getattr(left, field.name), getattr(right, field.name)
        if field.name in ("actor", "critic") and a is not None:
            assert_graph_equal(test, a, b)
        elif isinstance(a, torch.Tensor):
            torch.testing.assert_close(a, b, rtol=0, atol=0)
        else:
            test.assertEqual(a, b, field.name)


def action_for(state, singleton=False):
    if state.done:
        return torch.empty(0, dtype=torch.long)
    src, dst = state.actor.edges_eval_index
    return solve_progress_matching(src, dst, (-1 if singleton else 1) * torch.ones(src.numel()))


class GraphStateTests(unittest.TestCase):
    def setUp(self):
        self.observed = observed_fixture()
        self.env = SchedulingEnv()
        self.graph = self.env.reset(self.observed.problem)

    def test_initial_full_graph_flags_and_legacy_actor_are_preserved(self):
        state = self.env.graph_state(self.observed)
        self.assertEqual(state.critic.x.shape, (6, 19))
        assert_graph_equal(self, state.actor, self.graph)
        self.assertFalse(state.done)
        self.assertEqual(state.horizon_scale, 7)
        self.assertEqual(len(CRITIC_FEATURES), 19)
        torch.testing.assert_close(state.critic.x[:4, 2], torch.tensor([1., 0, 0, 0]))
        torch.testing.assert_close(state.critic.x[:4, 3], torch.tensor([0., 1, 1, 0]))
        torch.testing.assert_close(state.critic.x[:4, 12], torch.tensor([1., 0, 0, 0]))
        torch.testing.assert_close(state.critic.x[:4, 13], torch.tensor([0., 0, 0, 1]))
        self.assertEqual(state.critic.x[0, 4].item(), 0)
        self.assertEqual(state.critic.x[3, 4].item(), 0)

    def test_calibration_statistics_inverse_cdf_quantiles_and_context(self):
        samples = [[0, 0, 2, 0], [0, 2, 2, 0], [0, 6, 2, 0], [0, 6, 2, 0]]
        observed = observed_fixture(calibration=samples)
        env = SchedulingEnv()
        env.reset(observed.problem)
        state = env.graph_state(observed, makespan_cap=9)
        values = state.critic.x[1]
        np.testing.assert_allclose(values[4:9].numpy(), [1/7, 0, 6/7, 3.5/7, 6.75/49], rtol=1e-6)
        np.testing.assert_allclose(values[14:18].numpy(), np.array([0, 2, 6, 6])/7, rtol=1e-6)
        self.assertAlmostEqual(values[18].item(), log1p(4), places=6)
        np.testing.assert_allclose(state.context.numpy(), [1/4, 2/4, log1p(4), log1p(2), 1, 9/7], rtol=1e-6)
        for invalid in (-1, True, 0.5):
            with self.assertRaises(ValueError):
                env.graph_state(observed, makespan_cap=invalid)

    def test_actor_machine_maps_to_worker_communication_to_sentinel(self):
        state = self.env.graph_state(self.observed)
        torch.testing.assert_close(state.job_to_actor, torch.tensor([-1, 0, 1, 2]))
        torch.testing.assert_close(state.worker_to_actor, torch.tensor([3, 4]))
        torch.testing.assert_close(state.actor_to_critic, torch.tensor([1, 2, 3, 4, 5, -1]))
        torch.testing.assert_close(state.critic_to_actor, torch.tensor([-1, 0, 1, 2, 3, 4]))
        torch.testing.assert_close(state.worker_tail_jobs, torch.tensor([0, -1]))
        for e, (worker, job) in enumerate(zip(state.pair_worker_ids.tolist(), state.pair_job_ids.tolist())):
            self.assertEqual(state.critic_pairs[:, e].tolist(), [4+worker, job])
            self.assertEqual(state.actor.edges_eval_index[:, e].tolist(), [3+worker, job-1])

    def test_prediction_and_encoder_edge_permutations_keep_supplied_order(self):
        graph = self.graph.clone()
        graph.edges_eval_index = graph.edges_eval_index[:, torch.tensor([3, 1, 0, 2])]
        permutation = torch.arange(graph.edge_index.shape[1]-1, -1, -1)
        graph.edge_index, graph.edge_attr = graph.edge_index[:, permutation], graph.edge_attr[permutation]
        state = build_graph_state(self.observed, self.env.schedule, actor_graph=graph)
        assert_graph_equal(self, state.actor, graph)
        self.assertEqual(state.pair_worker_ids.tolist(), [1, 0, 0, 1])
        self.assertEqual(state.pair_job_ids.tolist(), [2, 2, 1, 1])

    def test_distinct_edge_relations_preserve_precedence_worker_order_membership(self):
        initial = self.env.graph_state(self.observed)
        graph, _, _ = self.env.step(action_for(initial), torch.ones(initial.pair_count, dtype=torch.long))
        state = self.env.graph_state(self.observed)
        edge_sets = {name: {tuple(edge) for edge, kind in zip(state.critic.edge_index.T.tolist(), state.critic.edge_type.tolist()) if kind == i}
                     for i, name in enumerate(CRITIC_EDGE_TYPES)}
        problem = self.observed.problem
        expected = {(j, k) for j, successors in problem.graph.get_copy_of_all_edges().items() for k in successors}
        self.assertEqual(edge_sets["precedence"], expected)
        self.assertEqual(edge_sets["reverse_precedence"], {(k, j) for j, k in expected})
        sequences = self.env.schedule.get_execution_orders()
        self.assertEqual(edge_sets["worker_order"], {(a, b) for seq in sequences for a, b in zip(seq, seq[1:])})
        self.assertEqual(edge_sets["job_worker"], {(j, 4+w) for w, seq in enumerate(sequences) for j in seq})
        self.assertEqual(edge_sets["worker_job"], {(4+w, j) for w, seq in enumerate(sequences) for j in seq})
        self.assertEqual(state.critic.edge_attr.shape[1], 6)
        assert_graph_equal(self, state.actor, graph)

    def test_planned_times_and_availability_include_buffers_only_once(self):
        state = self.env.graph_state(self.observed)
        self.env.step(action_for(state), torch.ones(state.pair_count, dtype=torch.long))
        state = self.env.graph_state(self.observed)
        schedule = self.env.schedule
        for j in schedule.get_scheduled():
            self.assertAlmostEqual(state.critic.x[j, 9].item(), schedule.get_scheduled_start_time(j)/7)
            self.assertAlmostEqual(state.critic.x[j, 10].item(), schedule.get_scheduled_end_time(j)/7)
        for w, sequence in enumerate(schedule.get_execution_orders()):
            expected = schedule.get_scheduled_end_time(sequence[-1]) if sequence else 0
            self.assertAlmostEqual(state.critic.x[4+w, 11].item(), expected/7)
            self.assertEqual(state.critic.x[4+w, 4:11].count_nonzero().item(), 0)
            self.assertEqual(state.critic.x[4+w, 14:].count_nonzero().item(), 0)

    def test_earlier_snapshots_do_not_change_when_environment_advances_or_inputs_mutate(self):
        old = self.env.graph_state(self.observed)
        reference = old.snapshot()
        self.graph.x.zero_()
        schedule = self.env.schedule
        schedule.schedule_job(0, 1, 0)
        self.env.step(action_for(old))
        assert_state_equal(self, old, reference)
        later = self.env.graph_state(self.observed)
        self.assertNotEqual(old.actor.num_nodes, later.actor.num_nodes)
        copy = old.to("cpu")
        copy.actor.x.zero_()
        copy.critic.x.zero_()
        copy.job_to_actor.zero_()
        assert_state_equal(self, old, reference)

    def test_terminal_snapshot_has_full_critic_but_no_actor_or_pairs(self):
        done = False
        while not done:
            state = self.env.graph_state(self.observed)
            _, done, _ = self.env.step(action_for(state))
        terminal = self.env.graph_state(self.observed)
        self.assertTrue(terminal.done)
        self.assertIsNone(terminal.actor)
        self.assertEqual(terminal.critic.num_nodes, 6)
        self.assertEqual(terminal.pair_count, 0)
        self.assertEqual(terminal.critic_pairs.shape, (2, 0))
        self.assertTrue((terminal.job_to_actor == -1).all())
        self.assertTrue((terminal.critic_to_actor == -1).all())

    def test_rejects_stale_features_duplicate_pairs_and_mismatched_instances(self):
        changed = self.graph.clone()
        changed.x[0, 0] += 1
        with self.assertRaisesRegex(ValueError, "current schedule"):
            build_graph_state(self.observed, self.env.schedule, actor_graph=changed)
        changed = self.graph.clone()
        changed.edges_eval_index[:, 0] = changed.edges_eval_index[:, 1]
        with self.assertRaisesRegex(ValueError, "complete"):
            build_graph_state(self.observed, self.env.schedule, actor_graph=changed)
        with self.assertRaisesRegex(ValueError, "different problems"):
            build_graph_state(observed_fixture(workers=3), self.env.schedule)
        state = self.env.graph_state(self.observed)
        self.env.step(action_for(state))
        with self.assertRaises(ValueError):
            build_graph_state(self.observed, self.env.schedule, actor_graph=self.graph)

    def test_calibration_and_schedule_problem_mismatches_are_rejected(self):
        calibration = self.observed.calibration_samples
        calibration[0, 1] += 3
        altered = replace(self.observed, _calibration=calibration)
        with self.assertRaisesRegex(ValueError, "PMFs"):
            self.env.graph_state(altered)
        schedule = self.env.schedule
        problem = schedule.get_problem()
        problem.jobs[1] = Job(1, 1, DiscreteDistribution.set_uniform(9, 9))
        with patch.object(schedule, "get_problem", return_value=problem):
            with self.assertRaisesRegex(ValueError, "distributions"):
                build_graph_state(self.observed, schedule)
        with self.assertRaises(RuntimeError):
            SchedulingEnv().graph_state(self.observed)

    def test_tensor_only_state_contains_no_schedule_calibration_or_hidden_parameters(self):
        state = self.env.graph_state(self.observed)
        for field in fields(state):
            value = getattr(state, field.name)
            self.assertTrue(value is None or isinstance(value, (torch.Tensor, str, int, bool)) or field.name in ("actor", "critic"))
        self.assertEqual(set(state.actor.keys()), {"x", "edge_index", "edge_attr", "edges_eval_index"})
        self.assertEqual(set(state.critic.keys()), {"x", "edge_index", "edge_attr", "edge_type"})


class ObservableStateIntegrationTests(InstanceFixture):
    def test_different_hidden_banks_produce_identical_states_through_the_episode(self):
        observed, source = self.build()
        a, b = HiddenRewardSchedulingEnv(), HiddenRewardSchedulingEnv()
        a.reset(observed, source, draw_index=0)
        b.reset(observed, source, draw_index=1)
        self.assertFalse(np.array_equal(a.scenarios, b.scenarios))
        done = False
        while not done:
            sa, sb = a.graph_state(observed), b.graph_state(observed)
            assert_state_equal(self, sa, sb)
            action = action_for(sa)
            _, _, done, _ = a.step(action)
            b.step(action)
        assert_state_equal(self, a.graph_state(observed), b.graph_state(observed))


@unittest.skipUnless((PROJECT_ROOT / DEFAULT_INSTANCE_DIR / "instance_manifest.json").is_file(), "Saved instances unavailable")
class SavedGraphStateTests(unittest.TestCase):
    def test_actual_32_and_62_job_states_preserve_supplied_actor_graphs(self):
        path = PROJECT_ROOT / DEFAULT_INSTANCE_DIR / "instance_manifest.json"
        manifest = json.loads(path.read_bytes())
        for n in (32, 62):
            row = next(r for r in manifest["records"] if r["n_jobs"] == n and r["split"] == "validation")
            observed, _ = load_prepared_instance(path, row["instance_id"])
            env = SchedulingEnv()
            graph = env.reset(observed.problem)
            for _ in range(3):
                state = env.graph_state(observed)
                assert_graph_equal(self, state.actor, graph)
                self.assertEqual(state.critic.num_nodes, n + observed.problem.n_workers)
                graph, done, _ = env.step(action_for(state))
                if done:
                    break


if __name__ == "__main__":
    unittest.main()
