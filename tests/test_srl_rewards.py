"""Finite-scenario checks for joint Right-Shift simulation and terminal rewards."""

from dataclasses import replace
import itertools
import unittest
from unittest.mock import patch

import numpy as np
import torch

from lib.distribution import DiscreteDistribution
from lib.graph import PrecedenceGraph
from lib.job import Job
from lib.problem import Problem
from lib.schedule import Schedule
from rl.matching_adapter import solve_progress_matching
from rl.reward_env import RewardSchedulingEnv
from rl.rewards import evaluate_schedule, make_scenarios, terminal_reward, validate_scenarios


def make_problem(durations=(1, 2, 1), edges=None, supports=None, workers=1):
    if edges is None:
        edges = list(zip(range(len(durations) - 1), range(1, len(durations))))
    if supports is None:
        supports = [(d,) for d in durations]
    return Problem(
        workers, len(durations), PrecedenceGraph.set_from_edges_list(edges),
        [Job(j, d, DiscreteDistribution(np.array(values, dtype=np.int64), np.full(len(values), 1 / len(values))))
         for j, (d, values) in enumerate(zip(durations, supports))],
    )


def make_schedule(problem, assignments=None):
    schedule = Schedule(problem)
    if assignments is None:
        start = 0
        assignments = []
        for j, job in enumerate(problem.jobs):
            assignments.append((0, j, start))
            start += job.get_duration()
    for worker, job, start in assignments:
        schedule.schedule_job(worker_id=worker, job_id=job, start_time=start)
    return schedule


def reference_delays(schedule, scenarios):
    """Simple independent per-scenario recurrence, without legacy graph helpers."""
    problem = schedule.get_problem()
    predecessors = {j: problem.graph.get_predecessors(j) for j in range(problem.n_jobs)}
    for sequence in schedule.get_execution_orders():
        for left, right in zip(sequence, sequence[1:]):
            predecessors[right].add(left)
    result = []
    for scenario in scenarios:
        actual = {}
        while len(actual) < problem.n_jobs:
            ready = [j for j in range(problem.n_jobs) if j not in actual and predecessors[j] <= actual.keys()]
            if not ready:
                raise AssertionError("Reference received a cyclic schedule")
            for j in ready:
                actual[j] = max([schedule.get_scheduled_start_time(j)] +
                                [actual[i] + int(scenario[i]) for i in predecessors[j]])
        result.append([actual[j] - schedule.get_scheduled_start_time(j) for j in range(problem.n_jobs)])
    return np.asarray(result, dtype=np.int64)


class ScenarioEvaluationTests(unittest.TestCase):
    def test_nominal_and_shorter_durations_never_shift_left(self):
        problem = make_problem(supports=[(1,), (1, 2, 4), (1,)])
        evaluation = evaluate_schedule(make_schedule(problem), np.array([[1, 2, 1], [1, 1, 1]]))
        self.assertEqual(evaluation.makespan, 4)
        self.assertEqual(evaluation.expected_start_delays, (0.0, 0.0, 0.0))
        self.assertEqual(evaluation.mean_total_start_delay, 0)
        self.assertEqual(evaluation.stability_upper_bound, 6)
        self.assertEqual(evaluation.horizon_scale, 7)
        self.assertEqual(terminal_reward(evaluation), -4 / 7)

    def test_longer_duration_delays_successor_and_includes_sink(self):
        problem = make_problem(supports=[(1,), (2, 4), (1,)])
        evaluation = evaluate_schedule(make_schedule(problem), np.array([[1, 4, 1]]))
        self.assertEqual(evaluation.expected_start_delays, (0.0, 0.0, 2.0))
        self.assertEqual(evaluation.mean_total_start_delay, 2)
        self.assertAlmostEqual(evaluation.mean_start_delay, 2 / 3)
        self.assertAlmostEqual(terminal_reward(evaluation), -(4 + 0.5 * 2 / 7) / 7)

    def test_planned_buffer_absorbs_delay_without_being_reapplied(self):
        problem = make_problem(supports=[(1,), (2, 3, 4), (1,)])
        schedule = make_schedule(problem, [(0, 0, 0), (0, 1, 1), (0, 2, 4)])
        no_delay = evaluate_schedule(schedule, np.array([[1, 3, 1]]))
        self.assertEqual(no_delay.mean_total_start_delay, 0)
        remaining = evaluate_schedule(schedule, np.array([[1, 4, 1]]))
        self.assertEqual(remaining.expected_start_delays, (0.0, 0.0, 1.0))

    def test_worker_execution_edges_propagate_delay(self):
        problem = make_problem((1, 2, 2, 1), edges=[(0, 1), (0, 2), (1, 3), (2, 3)],
                               supports=[(1,), (2, 5), (2,), (1,)])
        evaluation = evaluate_schedule(make_schedule(problem), np.array([[1, 5, 2, 1]]))
        self.assertEqual(evaluation.expected_start_delays, (0.0, 0.0, 3.0, 3.0))

    def test_shared_uncertain_ancestor_is_reused_across_branches(self):
        problem = make_problem((1, 1, 1, 1, 1), workers=2,
                               edges=[(0, 1), (1, 2), (1, 3), (2, 4), (3, 4)],
                               supports=[(1,), (1, 3), (1,), (1,), (1,)])
        schedule = make_schedule(problem, [(0, 0, 0), (0, 1, 1), (0, 2, 2), (1, 3, 2), (0, 4, 3)])
        evaluation = evaluate_schedule(schedule, np.array([[1, 1, 1, 1, 1], [1, 3, 1, 1, 1]]))
        self.assertEqual(evaluation.expected_start_delays, (0.0, 0.0, 1.0, 1.0, 1.0))
        self.assertEqual(evaluation.mean_total_start_delay, 3)
        # Treating the two branch delays as independent would give 1.5 here.
        self.assertEqual(evaluation.expected_start_delays[-1], 1)

    def test_maximum_of_expectations_differs_from_expected_maximum(self):
        problem = make_problem((1, 1, 1, 1, 1, 1), workers=2,
                               edges=[(0, 1), (0, 2), (1, 3), (2, 4), (3, 5), (4, 5)],
                               supports=[(1,), (1, 3), (1, 3), (1,), (1,), (1,)])
        schedule = make_schedule(problem, [(0, 0, 0), (0, 1, 1), (1, 2, 1), (0, 3, 2), (1, 4, 2), (0, 5, 10)])
        evaluation = evaluate_schedule(schedule, np.array([[1, 3, 1, 1, 1, 1], [1, 1, 3, 1, 1, 1]]))
        self.assertEqual(evaluation.max_expected_job_delay, 1)
        self.assertEqual(evaluation.expected_max_start_delay, 2)
        self.assertEqual(evaluation.worst_sampled_start_delay, 2)

    def test_all_finite_scenarios_match_independent_reference(self):
        supports = [(1, 2), (1, 3), (1, 2), (1,)]
        problem = make_problem((1, 2, 1, 1), workers=2, supports=supports,
                               edges=[(0, 1), (0, 2), (1, 3), (2, 3)])
        schedule = make_schedule(problem, [(0, 0, 0), (0, 1, 1), (1, 2, 1), (0, 3, 3)])
        scenarios = np.array(list(itertools.product(*supports)), dtype=np.int64)
        expected = reference_delays(schedule, scenarios)
        for chunk_size in (1, 3, 256):
            evaluation = evaluate_schedule(schedule, scenarios, chunk_size=chunk_size)
            np.testing.assert_allclose(evaluation.expected_start_delays, expected.mean(axis=0))
            self.assertEqual(evaluation.mean_total_start_delay, expected.sum(axis=1).mean())
            self.assertEqual(evaluation.expected_max_start_delay, expected.max(axis=1).mean())
            self.assertEqual(evaluation.max_expected_job_delay, expected.mean(axis=0).max())
            self.assertEqual(evaluation.worst_sampled_start_delay, int(expected.max()))
        for scenario, delays in zip(scenarios, expected):
            evaluation = evaluate_schedule(schedule, scenario[None, :])
            np.testing.assert_array_equal(evaluation.expected_start_delays, delays)

    def test_durations_above_uint8_and_int32_ranges(self):
        problem = make_problem((1, 300, 1), supports=[(1,), (300, 3_000_000_000), (1,)])
        evaluation = evaluate_schedule(make_schedule(problem), np.array([[1, 3_000_000_000, 1]], dtype=np.int64))
        self.assertEqual(evaluation.worst_sampled_start_delay, 2_999_999_700)

    def test_evaluation_does_not_mutate_schedule_or_scenarios(self):
        problem = make_problem(supports=[(1,), (2, 4), (1,)])
        schedule = make_schedule(problem)
        scenarios = make_scenarios(problem, 64, seed=4)
        before = scenarios.copy()
        orders = schedule.get_execution_orders()
        starts = [schedule.get_scheduled_start_time(j) for j in range(problem.n_jobs)]
        scenarios.flags.writeable = False
        first = evaluate_schedule(schedule, scenarios)
        self.assertEqual(first, evaluate_schedule(schedule, scenarios))
        np.testing.assert_array_equal(scenarios, before)
        self.assertEqual(schedule.get_execution_orders(), orders)
        self.assertEqual([schedule.get_scheduled_start_time(j) for j in range(problem.n_jobs)], starts)

    def test_invalid_banks_and_partial_schedule_are_rejected(self):
        problem = make_problem(supports=[(1,), (2, 4), (1,)])
        schedule = make_schedule(problem)
        for scenarios in (np.empty((0, 3), dtype=int), np.ones((2, 2), dtype=int),
                          np.array([[1.0, 2.0, 1.0]]), np.array([[1, -2, 1]]),
                          np.array([[1, 99, 1]]), np.array([[1, float("nan"), 1]]),
                          np.array([[True, True, True]])):
            with self.subTest(scenarios=scenarios):
                with self.assertRaises(ValueError):
                    evaluate_schedule(schedule, scenarios)
        partial = Schedule(problem)
        partial.schedule_job(0, 0, 0)
        with self.assertRaisesRegex(ValueError, "complete"):
            evaluate_schedule(partial, np.array([[1, 2, 1]]))
        with self.assertRaises(ValueError):
            evaluate_schedule(schedule, np.array([[1, 2, 1]]), chunk_size=0)

    def test_invalid_baseline_is_rejected_without_legacy_traversal(self):
        schedule = make_schedule(make_problem())
        with patch.object(schedule, "get_scheduled_start_time", side_effect=lambda j: [0, 1, 2][j]):
            with self.assertRaisesRegex(ValueError, "violates"):
                evaluate_schedule(schedule, np.array([[1, 2, 1]]))
        zero = make_problem((0, 0, 0))
        zero_schedule = make_schedule(zero)
        zero.graph.add_edge(1, 0)
        with patch.object(zero_schedule, "get_problem", return_value=zero):
            with self.assertRaisesRegex(ValueError, "acyclic"):
                evaluate_schedule(zero_schedule, np.zeros((1, 3), dtype=np.int64))

    def test_makespan_priority_and_equal_makespan_stability_ordering(self):
        problem = make_problem((1, 2, 1, 1), supports=[(1,), (2, 4), (1,), (1,)])
        fragile = make_schedule(problem, [(0, 0, 0), (0, 1, 1), (0, 2, 3), (0, 3, 10)])
        stable = make_schedule(problem, [(0, 0, 0), (0, 1, 1), (0, 2, 5), (0, 3, 10)])
        scenarios = np.array([[1, 4, 1, 1]])
        fragile_eval, stable_eval = evaluate_schedule(fragile, scenarios), evaluate_schedule(stable, scenarios)
        self.assertEqual(fragile_eval.makespan, stable_eval.makespan)
        self.assertGreater(terminal_reward(stable_eval), terminal_reward(fragile_eval))
        worst_stability = replace(fragile_eval, mean_total_start_delay=float(fragile_eval.stability_upper_bound))
        worse_makespan = replace(fragile_eval, makespan=fragile_eval.makespan + 1, mean_total_start_delay=0)
        self.assertGreater(terminal_reward(worst_stability), terminal_reward(worse_makespan))
        for delay in (-1.0, float("nan"), float("inf"), fragile_eval.stability_upper_bound + 1.0):
            with self.assertRaises(ValueError):
                terminal_reward(replace(fragile_eval, mean_total_start_delay=delay))


class SamplingAndRewardEnvTests(unittest.TestCase):
    def test_sampling_is_repeatable_local_and_respects_probabilities(self):
        problem = make_problem(supports=[(1,), (2, 4), (1,)])
        problem.jobs[1] = Job(1, 2, DiscreteDistribution(np.array([2, 4]), np.array([0.9, 0.1])))
        global_before = np.random.get_state()
        first = make_scenarios(problem, 10_000, seed=0)
        second = make_scenarios(problem, 10_000, seed=0)
        np.testing.assert_array_equal(first, second)
        self.assertEqual(first.dtype, np.dtype(np.int64))
        self.assertAlmostEqual(float((first[:, 1] == 4).mean()), 0.1, delta=0.02)
        global_after = np.random.get_state()
        self.assertEqual(global_before[0], global_after[0])
        np.testing.assert_array_equal(global_before[1], global_after[1])
        self.assertEqual(global_before[2:], global_after[2:])

    def test_reused_generators_produce_reproducible_fresh_banks(self):
        problem = make_problem(supports=[(1,), (2, 4), (1,)])
        a, b = np.random.default_rng(7), np.random.default_rng(7)
        first = make_scenarios(problem, rng=a)
        second = make_scenarios(problem, rng=a)
        np.testing.assert_array_equal(first, make_scenarios(problem, rng=b))
        np.testing.assert_array_equal(second, make_scenarios(problem, rng=b))
        self.assertFalse(np.array_equal(first, second))

    def test_bad_sampling_inputs_are_rejected(self):
        problem = make_problem()
        with self.assertRaises(ValueError):
            make_scenarios(problem, 0)
        with self.assertRaises(ValueError):
            make_scenarios(problem, seed=0, rng=np.random.default_rng(1))
        with self.assertRaises(TypeError):
            make_scenarios(problem, rng=object())
        for probabilities in ([0.2, 0.2], [-0.1, 1.1], [float("nan"), 1]):
            problem.jobs[1] = Job(1, 2, DiscreteDistribution(np.array([2, 4]), np.array(probabilities)))
            with self.assertRaises(ValueError):
                make_scenarios(problem)

    def test_reward_environment_returns_zero_then_exact_terminal_reward(self):
        problem = make_problem(supports=[(1,), (2, 4), (1,)])
        bank = np.array([[1, 4, 1]], dtype=np.int64)
        env = RewardSchedulingEnv()
        graph = env.reset(problem, scenarios=bank)
        bank[0, 1] = 2
        snapshot = env.scenarios
        snapshot[0, 1] = 2
        self.assertEqual(env.scenarios[0, 1], 4)
        done = False
        intermediate = 0
        while not done:
            src, dst = graph.edges_eval_index
            action = solve_progress_matching(src, dst, -torch.ones(src.numel()))
            graph, reward, done, info = env.step(action)
            if not done:
                intermediate += 1
                self.assertEqual(reward, 0)
                self.assertNotIn("evaluation", info)
        self.assertEqual(intermediate, 1)
        self.assertIsNone(graph)
        self.assertEqual(info["evaluation"], evaluate_schedule(env.schedule, env.scenarios))
        self.assertEqual(reward, terminal_reward(info["evaluation"]))
        self.assertGreater(info["evaluation"].mean_total_start_delay, 0)
        with self.assertRaises(RuntimeError):
            env.step(torch.ones(1))

    def test_reward_environment_reset_stream_and_pre_reset_errors(self):
        problem = make_problem(supports=[(1,), (2, 4), (1,)])
        a, b = RewardSchedulingEnv(seed=12), RewardSchedulingEnv(seed=12)
        with self.assertRaises(RuntimeError):
            _ = a.scenarios
        with self.assertRaises(RuntimeError):
            a.step(torch.ones(1))
        a.reset(problem)
        b.reset(problem)
        np.testing.assert_array_equal(a.scenarios, b.scenarios)
        first = a.scenarios
        a.reset(problem)
        b.reset(problem)
        np.testing.assert_array_equal(a.scenarios, b.scenarios)
        self.assertFalse(np.array_equal(a.scenarios, first))
        original = a.scenarios
        with self.assertRaises(ValueError):
            a.reset(problem, scenarios=np.zeros((1, 1), dtype=np.int64))
        np.testing.assert_array_equal(a.scenarios, original)

    def test_bank_validator_returns_owned_int64_storage(self):
        problem = make_problem()
        bank = np.array([[1, 2, 1]], dtype=np.uint8)
        validated = validate_scenarios(problem, bank)
        self.assertEqual(validated.dtype, np.dtype(np.int64))
        validated[0, 0] = 0
        self.assertEqual(bank[0, 0], 1)


if __name__ == "__main__":
    unittest.main()
