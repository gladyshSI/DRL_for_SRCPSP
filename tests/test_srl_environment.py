"""Focused construction tests, with no checkpoint or training dependency."""

import unittest
from unittest.mock import patch

import torch

from experiments.use_coaml_model_for_sch import (
    partial_sch_to_cropped_data_with_com_node,
    schedule_edges,
)
from lib.distribution import DiscreteDistribution
from lib.graph import PrecedenceGraph
from lib.job import Job
from lib.problem import Problem
from rl.matching_adapter import solve_progress_matching
from rl.scheduling_env import SchedulingEnv


def make_problem(durations=(1, 3, 2, 1), workers=2, edges=None):
    if edges is None:
        edges = [(0, 1), (0, 2), (1, 3), (2, 3)]
    return Problem(
        n_workers=workers,
        n_jobs=len(durations),
        graph=PrecedenceGraph.set_from_edges_list(edges),
        jobs=[Job(j, d, DiscreteDistribution.set_uniform(d, d)) for j, d in enumerate(durations)],
    )


def schedule_signature(schedule):
    return (
        schedule.get_execution_orders(), schedule.get_candidates(),
        [(j, schedule.get_scheduled_worker(j), schedule.get_scheduled_start_time(j))
         for j in sorted(schedule.get_scheduled())],
    )


class SchedulingEnvTests(unittest.TestCase):
    def assert_feasible(self, schedule):
        problem = schedule.get_problem()
        for job in schedule.get_scheduled():
            for pred in problem.graph.get_predecessors(job):
                self.assertIn(pred, schedule.get_scheduled())
                self.assertLessEqual(schedule.get_scheduled_end_time(pred), schedule.get_scheduled_start_time(job))
        for sequence in schedule.get_execution_orders():
            for left, right in zip(sequence, sequence[1:]):
                self.assertLessEqual(schedule.get_scheduled_end_time(left), schedule.get_scheduled_start_time(right))

    def test_reset_and_legacy_graph_parity(self):
        problem = make_problem()
        before = problem.to_dict()
        env = SchedulingEnv()
        graph = env.reset(problem)
        self.assertEqual(env.schedule.get_scheduled(), {0})
        self.assertEqual(env.schedule.get_scheduled_worker(0), 0)
        self.assertEqual(env.schedule.get_scheduled_start_time(0), 0)
        self.assertEqual(graph.x.shape, (6, 12))
        self.assertEqual(graph.edge_attr.shape[1], 6)
        self.assertEqual(graph.edges_eval_index.shape, (2, 4))
        expected = partial_sch_to_cropped_data_with_com_node(env.schedule)
        for name in ("x", "edge_index", "edge_attr", "edges_eval_index"):
            torch.testing.assert_close(getattr(graph, name), getattr(expected, name))
        self.assertEqual(problem.to_dict(), before)

    def test_matching_decoded_before_schedule_changes(self):
        env = SchedulingEnv()
        env.reset(make_problem())
        graph, done, info = env.step(torch.tensor([1, 0, 0, 1]))
        self.assertFalse(done)
        self.assertEqual(info["assignments"], [(0, 1, 0), (1, 2, 0)])
        self.assertEqual(info["scheduled_count"], 3)
        self.assertEqual(info["selected_count"], 2)
        self.assertEqual(env.schedule.get_execution_orders(), [[0, 1], [2]])
        self.assertEqual(graph.edges_eval_index.shape, (2, 2))
        self.assert_feasible(env.schedule)

    def test_complete_episodes_with_manual_scores_and_adapter(self):
        problems = [make_problem(), make_problem(workers=1),
                    make_problem((0, 3, 2, 0)),
                    make_problem((1, 2, 1), workers=3, edges=[(0, 1), (1, 2)])]
        for problem in problems:
            for score in (-1.0, 0.0, 1.0):
                with self.subTest(workers=problem.n_workers, durations=[j.get_duration() for j in problem.jobs], score=score):
                    env = SchedulingEnv()
                    graph = env.reset(problem)
                    steps = 0
                    done = False
                    while not done:
                        src, dst = graph.edges_eval_index
                        action = solve_progress_matching(src, dst, torch.full((src.numel(),), score))
                        previous = len(env.schedule.get_scheduled())
                        graph, done, info = env.step(action)
                        steps += 1
                        self.assertGreater(info["scheduled_count"], previous)
                        self.assertLessEqual(steps, problem.n_jobs - 1)
                        self.assert_feasible(env.schedule)
                    self.assertIsNone(graph)
                    self.assertEqual(env.schedule.get_scheduled(), set(range(problem.n_jobs)))
                    with self.assertRaisesRegex(RuntimeError, "complete"):
                        env.step(torch.ones(1))

    def test_partial_idle_keeps_other_worker_tail(self):
        env = SchedulingEnv()
        env.reset(make_problem())
        _, _, info = env.step(torch.tensor([0, 0, 1, 0]))
        self.assertEqual(info["assignments"], [(1, 1, 0)])
        self.assertEqual(env.schedule.get_execution_orders(), [[0], [1]])
        self.assertEqual(env.schedule.get_scheduled_start_time(0), 0)

    def test_buffer_is_aligned_with_selected_edge(self):
        for buffer, expected_start in ((0, 1), (1, 2)):
            env = SchedulingEnv()
            env.reset(make_problem())
            _, _, info = env.step(torch.tensor([1, 0, 0, 0]), torch.tensor([buffer, 1, 1, 1]))
            self.assertEqual(info["assignments"], [(0, 1, buffer)])
            self.assertEqual(env.schedule.get_scheduled_start_time(1), expected_start)
            self.assertEqual(env.schedule.get_scheduled(), {0, 1})

    def test_assignments_applied_in_worker_order(self):
        env = SchedulingEnv()
        env.reset(make_problem())
        with patch("rl.scheduling_env.schedule_edges", wraps=schedule_edges) as apply:
            env.step(torch.tensor([0, 1, 1, 0]))
        self.assertEqual(apply.call_args.args[1], [(3, 2, 0), (4, 1, 0)])

    def test_invalid_actions_and_buffers_leave_schedule_unchanged(self):
        env = SchedulingEnv()
        env.reset(make_problem())
        before = schedule_signature(env.schedule)
        bad_actions = [torch.zeros(4), torch.ones(3), torch.ones((2, 2)),
                       torch.tensor([1, 1, 0, 0]), torch.tensor([1, 0, 1, 0]),
                       torch.tensor([0.5, 0, 0, 0]), torch.tensor([2, 0, 0, 0]),
                       torch.tensor([float("nan"), 0, 0, 0]),
                       torch.tensor([float("inf"), 0, 0, 0])]
        for action in bad_actions:
            with self.subTest(action=action):
                with self.assertRaises(ValueError):
                    env.step(action)
                self.assertEqual(schedule_signature(env.schedule), before)
        for buffers in (torch.ones(3), torch.full((4,), 0.3), torch.full((4,), float("nan"))):
            with self.assertRaises(ValueError):
                env.step(torch.tensor([1, 0, 0, 0]), buffers)
            self.assertEqual(schedule_signature(env.schedule), before)
        with self.assertRaises(TypeError):
            env.step([1, 0, 0, 0])
        # Rejected actions have not invalidated the original observation.
        env.step(torch.tensor([1, 0, 0, 1]))

    def test_unexpected_failure_does_not_commit_transition(self):
        env = SchedulingEnv()
        env.reset(make_problem())
        before = schedule_signature(env.schedule)

        def fail_after_apply(*args, **kwargs):
            schedule_edges(*args, **kwargs)
            raise RuntimeError("simulated transition failure")

        with patch("rl.scheduling_env.schedule_edges", side_effect=fail_after_apply):
            with self.assertRaisesRegex(RuntimeError, "simulated"):
                env.step(torch.tensor([1, 0, 0, 1]))
        self.assertEqual(schedule_signature(env.schedule), before)

    def test_observations_and_schedule_are_independent_snapshots(self):
        env = SchedulingEnv()
        graph = env.reset(make_problem())
        graph.edges_eval_index.fill_(-100)
        graph.x.zero_()
        snapshot = env.schedule
        snapshot.schedule_job(worker_id=0, job_id=1)
        self.assertEqual(env.schedule.get_scheduled(), {0})
        next_graph, _, _ = env.step(torch.tensor([1, 0, 0, 1]))
        next_graph.edges_eval_index.fill_(-100)
        terminal, done, _ = env.step(torch.tensor([1, 0]))
        self.assertTrue(done)
        self.assertIsNone(terminal)

    def test_reset_starts_fresh_episode(self):
        env = SchedulingEnv()
        env.reset(make_problem())
        env.step(torch.tensor([1, 0, 0, 1]))
        graph = env.reset(make_problem())
        self.assertEqual(env.schedule.get_scheduled(), {0})
        self.assertEqual(graph.edges_eval_index.shape[1], 4)

    def test_step_requires_reset(self):
        env = SchedulingEnv()
        with self.assertRaisesRegex(RuntimeError, "reset"):
            env.step(torch.ones(1))
        with self.assertRaisesRegex(RuntimeError, "reset"):
            _ = env.schedule

    def test_unsupported_problems_fail_before_legacy_graph_building(self):
        cycle = make_problem((1, 1, 1), edges=[(0, 1), (1, 2), (2, 1)])
        missing_job = make_problem(edges=[(0, 1), (1, 3)])
        multiple_sources = make_problem(edges=[(0, 2), (1, 2), (2, 3)])
        zero_horizon = make_problem((0, 0, 0, 0))
        no_workers = make_problem(workers=0)
        wrong_ids = make_problem()
        wrong_ids.jobs[1].set_id(9)
        negative_duration = make_problem((-1, 3, 2, 1))
        for problem in (cycle, missing_job, multiple_sources, zero_horizon, no_workers, wrong_ids, negative_duration):
            with self.subTest(problem=problem):
                with patch("rl.scheduling_env.partial_sch_to_cropped_data_with_com_node") as builder:
                    with self.assertRaises(ValueError):
                        SchedulingEnv().reset(problem)
                    builder.assert_not_called()


if __name__ == "__main__":
    unittest.main()
