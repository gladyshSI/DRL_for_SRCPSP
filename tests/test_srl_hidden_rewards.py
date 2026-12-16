"""Independent execution banks, joint delays, bounded rewards, and observations."""

from dataclasses import replace
import itertools
import json
from math import isfinite
import unittest
from unittest.mock import patch

import numpy as np
import torch

from lib.job import Job
from lib.schedule import Schedule
from rl.actor import load_pretrained_bundle
from rl.duration_samplers import NormalExponentialSampler
from rl.graph_dataset import PROJECT_ROOT
from rl.hidden_reward_env import HiddenRewardSchedulingEnv
from rl.instance_dataset import DEFAULT_INSTANCE_DIR, load_prepared_instance
from rl.matching_adapter import solve_progress_matching
from rl.rewards import (
    SUPPORT_INDEPENDENT_REWARD_VERSION,
    evaluate_execution_schedule,
    evaluate_schedule,
    support_independent_reward,
    terminal_reward,
    validate_execution_scenarios,
)
from rl.scheduling_env import SchedulingEnv
from rl.stochastic_instances import HiddenScenarioSource
from tests.test_srl_rewards import make_problem, make_schedule, reference_delays
from tests.test_srl_stochastic_instances import InstanceFixture


def assert_metrics(test, evaluation, expected):
    np.testing.assert_allclose(evaluation.expected_start_delays, expected.mean(axis=0))
    test.assertAlmostEqual(evaluation.mean_total_start_delay, float(expected.sum(axis=1).mean()))
    test.assertAlmostEqual(evaluation.mean_start_delay, float(expected.mean()))
    test.assertAlmostEqual(evaluation.max_expected_job_delay, float(expected.mean(axis=0).max()))
    test.assertAlmostEqual(evaluation.expected_max_start_delay, float(expected.max(axis=1).mean()))
    test.assertEqual(evaluation.worst_sampled_start_delay, int(expected.max()))


def assert_graph_equal(test, a, b):
    test.assertEqual(set(a.keys()), set(b.keys()))
    for key in a.keys():
        if isinstance(a[key], torch.Tensor):
            test.assertTrue(torch.equal(a[key], b[key]), key)
        else:
            test.assertEqual(a[key], b[key])


class ExecutionEvaluationTests(unittest.TestCase):
    def test_hand_calculated_zero_durations_and_outside_empirical_support(self):
        problem = make_problem((0, 1, 2, 0), workers=2,
                               edges=[(0, 1), (0, 2), (1, 3), (2, 3)])
        schedule = make_schedule(problem, [(0, 0, 0), (0, 1, 0), (1, 2, 0), (0, 3, 2)])
        bank = np.array([[0, 5, 2, 0], [0, 0, 4, 0]], dtype=np.int64)
        evaluation = evaluate_execution_schedule(schedule, bank)
        self.assertEqual(evaluation.expected_start_delays, (0, 0, 0, 2.5))
        self.assertEqual(evaluation.mean_total_start_delay, 2.5)
        self.assertEqual(evaluation.makespan, 2)
        self.assertEqual(evaluation.horizon_scale, 7)
        self.assertIsNone(evaluation.stability_upper_bound)
        self.assertAlmostEqual(support_independent_reward(evaluation), -(2 + 0.5 * 2.5 / 30.5) / 7)
        with self.assertRaisesRegex(ValueError, "outside"):
            evaluate_schedule(schedule, bank)

    def test_planned_buffers_absorb_delay_and_worker_edges_propagate_remainder(self):
        problem = make_problem((0, 2, 2, 0),
                               edges=[(0, 1), (0, 2), (1, 3), (2, 3)])
        schedule = make_schedule(problem, [(0, 0, 0), (0, 1, 0), (0, 2, 3), (0, 3, 5)])
        absorbed = evaluate_execution_schedule(schedule, np.array([[0, 3, 2, 0]]))
        self.assertEqual(absorbed.mean_total_start_delay, 0)
        shifted = evaluate_execution_schedule(schedule, np.array([[0, 5, 2, 0]]))
        self.assertEqual(shifted.expected_start_delays, (0, 0, 2, 2))

    def test_shared_ancestor_draw_is_reused_on_both_branches(self):
        problem = make_problem((0, 1, 1, 1, 0), workers=2,
                               edges=[(0, 1), (1, 2), (1, 3), (2, 4), (3, 4)])
        schedule = make_schedule(problem, [(0, 0, 0), (0, 1, 0), (0, 2, 1), (1, 3, 1), (0, 4, 2)])
        bank = np.array([[0, 1, 1, 1, 0], [0, 5, 1, 1, 0]])
        evaluation = evaluate_execution_schedule(schedule, bank)
        self.assertEqual(evaluation.expected_start_delays, (0, 0, 2, 2, 2))
        self.assertEqual(evaluation.mean_total_start_delay, 6)

    def test_joint_metrics_match_reference_across_chunk_sizes(self):
        problem = make_problem((0, 2, 1, 0), workers=2,
                               edges=[(0, 1), (0, 2), (1, 3), (2, 3)])
        schedule = make_schedule(problem, [(0, 0, 0), (0, 1, 0), (1, 2, 0), (0, 3, 2)])
        bank = np.array(list(itertools.product((0, 3), (0, 2, 9), (0, 5), (0, 1))), dtype=np.int64)
        expected = reference_delays(schedule, bank)
        for chunk_size in (1, 7, 256):
            with self.subTest(chunk_size=chunk_size):
                evaluation = evaluate_execution_schedule(schedule, bank, chunk_size=chunk_size)
                assert_metrics(self, evaluation, expected)

    def test_agrees_with_finite_evaluator_when_scenarios_are_in_support(self):
        problem = make_problem((0, 2, 0), supports=[(0,), (0, 2, 5), (0,)])
        schedule = make_schedule(problem)
        bank = np.array([[0, 0, 0], [0, 2, 0], [0, 5, 0]])
        finite = evaluate_schedule(schedule, bank)
        independent = evaluate_execution_schedule(schedule, bank)
        self.assertEqual(independent, replace(finite, stability_upper_bound=None))
        self.assertEqual(support_independent_reward(finite), support_independent_reward(independent))

    def test_does_not_read_or_change_empirical_pmfs(self):
        problem = make_problem((0, 1, 0))
        schedule = make_schedule(problem)
        before = problem.to_dict()
        with patch.object(Job, "get_distribution", side_effect=AssertionError("Execution must not inspect PMFs")):
            evaluate_execution_schedule(schedule, np.array([[0, 99, 0]]))
            validate_execution_scenarios(problem, np.array([[0, 0, 0]]))
        self.assertEqual(problem.to_dict(), before)

    def test_repeated_evaluation_preserves_schedule_and_readonly_scenarios(self):
        schedule = make_schedule(make_problem((0, 1, 0)))
        bank = np.array([[0, 8, 0], [0, 0, 0]], dtype=np.int64)
        before = bank.copy()
        orders = schedule.get_execution_orders()
        starts = [schedule.get_scheduled_start_time(j) for j in range(3)]
        bank.flags.writeable = False
        first = evaluate_execution_schedule(schedule, bank)
        self.assertEqual(first, evaluate_execution_schedule(schedule, bank))
        np.testing.assert_array_equal(bank, before)
        self.assertEqual(schedule.get_execution_orders(), orders)
        self.assertEqual([schedule.get_scheduled_start_time(j) for j in range(3)], starts)

    def test_invalid_banks_partial_schedule_and_chunk_size_are_rejected(self):
        problem = make_problem((0, 1, 0))
        schedule = make_schedule(problem)
        invalid = (np.empty((0, 3), dtype=int), np.zeros((1, 2), dtype=int),
                   np.zeros((1, 3, 1), dtype=int), np.array([[0.0, 1.0, 0.0]]),
                   np.array([[0, -1, 0]]), np.array([[False, True, False]]),
                   np.array([[0, float("nan"), 0]]), np.array([[0, float("inf"), 0]]),
                   np.array([[0, 2**63, 0]], dtype=np.uint64))
        for bank in invalid:
            with self.subTest(bank=bank), self.assertRaises(ValueError):
                evaluate_execution_schedule(schedule, bank)
        with self.assertRaisesRegex(ValueError, "complete"):
            evaluate_execution_schedule(Schedule(problem), np.zeros((1, 3), dtype=np.int64))
        for chunk in (0, -1, True, 1.5):
            with self.subTest(chunk=chunk), self.assertRaises(ValueError):
                evaluate_execution_schedule(schedule, np.zeros((1, 3), dtype=np.int64), chunk_size=chunk)

    def test_int64_overflow_is_rejected_and_large_durations_are_preserved(self):
        schedule = make_schedule(make_problem((0, 1, 0)))
        evaluation = evaluate_execution_schedule(schedule, np.array([[0, 3_000_000_000, 0]], dtype=np.int64))
        self.assertEqual(evaluation.worst_sampled_start_delay, 2_999_999_999)
        with self.assertRaisesRegex(ValueError, "overflow"):
            evaluate_execution_schedule(schedule, np.array([[0, np.iinfo(np.int64).max, 0]], dtype=np.int64))

    def test_infeasible_baseline_and_cyclic_worker_precedence_are_rejected(self):
        schedule = make_schedule(make_problem((0, 2, 0)))
        with patch.object(schedule, "get_scheduled_start_time", side_effect=lambda j: [0, 0, 1][j]):
            with self.assertRaisesRegex(ValueError, "violates"):
                evaluate_execution_schedule(schedule, np.array([[0, 2, 0]]))
        zero = make_problem((0, 0, 0))
        zero_schedule = make_schedule(zero)
        zero.graph.add_edge(1, 0)
        with patch.object(zero_schedule, "get_problem", return_value=zero):
            with self.assertRaisesRegex(ValueError, "acyclic"):
                evaluate_execution_schedule(zero_schedule, np.zeros((1, 3), dtype=np.int64))

    def test_execution_validator_owns_storage_and_all_zero_evaluation_is_valid(self):
        problem = make_problem((0, 0, 0))
        bank = np.zeros((2, 3), dtype=np.uint8)
        owned = validate_execution_scenarios(problem, bank)
        owned[0, 1] = 9
        self.assertEqual(owned.dtype, np.dtype(np.int64))
        self.assertTrue((bank == 0).all())
        evaluation = evaluate_execution_schedule(make_schedule(problem), bank)
        self.assertEqual(evaluation.mean_total_start_delay, 0)
        self.assertEqual(support_independent_reward(evaluation), 0)


class SupportIndependentRewardTests(unittest.TestCase):
    def test_transform_is_applied_after_scenario_average(self):
        schedule = make_schedule(make_problem((0, 1, 0)))
        evaluation = evaluate_execution_schedule(schedule, np.array([[0, 0, 0], [0, 9, 0]]))
        self.assertEqual(evaluation.mean_total_start_delay, 4)
        self.assertEqual(evaluation.horizon_scale, 4)
        self.assertAlmostEqual(support_independent_reward(evaluation), -(1 + 0.5 * 4 / 16) / 4)
        wrong_per_scenario_transform = -(1 + 0.5 * (0 + 8 / 20) / 2) / 4
        self.assertNotAlmostEqual(support_independent_reward(evaluation), wrong_per_scenario_transform)

    def test_equal_makespan_prefers_smaller_delay_on_the_same_bank(self):
        problem = make_problem((0, 1, 1, 0))
        fragile = make_schedule(problem, [(0, 0, 0), (0, 1, 0), (0, 2, 1), (0, 3, 10)])
        stable = make_schedule(problem, [(0, 0, 0), (0, 1, 0), (0, 2, 5), (0, 3, 10)])
        bank = np.array([[0, 4, 1, 0]])
        fragile_eval = evaluate_execution_schedule(fragile, bank)
        stable_eval = evaluate_execution_schedule(stable, bank)
        self.assertEqual(fragile_eval.makespan, stable_eval.makespan)
        self.assertGreater(support_independent_reward(stable_eval), support_independent_reward(fragile_eval))

    def test_one_unit_makespan_improvement_dominates_large_delay(self):
        base = evaluate_execution_schedule(make_schedule(make_problem()), np.array([[1, 2, 1]]))
        extreme = replace(base, mean_total_start_delay=np.finfo(float).max, stability_upper_bound=None)
        slower = replace(base, makespan=base.makespan + 1, mean_total_start_delay=0, stability_upper_bound=None)
        self.assertTrue(isfinite(support_independent_reward(extreme)))
        self.assertGreater(support_independent_reward(extreme), support_independent_reward(slower))

    def test_reward_does_not_use_support_or_bank_maxima_as_scales(self):
        schedule = make_schedule(make_problem((0, 1, 1)))
        first = evaluate_execution_schedule(schedule, np.array([[0, 4, 1]]))
        # Final-job duration changes the bank maximum, but no job's start delay.
        second = evaluate_execution_schedule(schedule, np.array([[0, 4, 3_000_000_000]]))
        self.assertEqual(first, second)
        self.assertEqual(support_independent_reward(first), support_independent_reward(second))
        self.assertEqual(support_independent_reward(first),
                         support_independent_reward(replace(first, stability_upper_bound=0)))

    def test_invalid_delay_and_scales_and_old_reward_misuse_are_rejected(self):
        evaluation = evaluate_execution_schedule(make_schedule(make_problem()), np.array([[1, 2, 1]]))
        for value in (-1, float("nan"), float("inf")):
            with self.subTest(value=value), self.assertRaises(ValueError):
                support_independent_reward(replace(evaluation, mean_total_start_delay=value))
        for change in ({"horizon_scale": 0}, {"makespan": -1}, {"expected_start_delays": ()}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                support_independent_reward(replace(evaluation, **change))
        with self.assertRaises(ValueError):
            terminal_reward(evaluation)


class HiddenRewardEnvironmentTests(InstanceFixture):
    def test_reward_banks_advance_and_explicit_draws_reproduce_without_consuming_counter(self):
        observed, source = self.build()
        a, b = HiddenRewardSchedulingEnv(), HiddenRewardSchedulingEnv()
        for index in (0, 1):
            a.reset(observed, source)
            b.reset(observed, source)
            np.testing.assert_array_equal(a.scenarios, b.scenarios)
            np.testing.assert_array_equal(a.scenarios, source.sample_execution(64, draw_index=index))
        a.reset(observed, source, draw_index=7)
        explicit = a.scenarios
        a.reset(observed, source, draw_index=7)
        np.testing.assert_array_equal(a.scenarios, explicit)
        a.reset(observed, source)
        np.testing.assert_array_equal(a.scenarios, source.sample_execution(64, draw_index=2))

    def test_validation_and_test_banks_are_fixed_and_separate_from_reward(self):
        observed, source = self.build()
        env = HiddenRewardSchedulingEnv(n_scenarios=128)
        for stream in ("validation", "test"):
            env.reset(observed, source, stream=stream)
            bank = env.scenarios
            env.reset(observed, source, stream=stream)
            np.testing.assert_array_equal(env.scenarios, bank)
            np.testing.assert_array_equal(bank, source.sample_execution(128, stream=stream, draw_index=0))
        env.reset(observed, source)
        np.testing.assert_array_equal(env.scenarios, source.sample_execution(128, draw_index=0))

    def test_zero_intermediate_then_exact_terminal_reward_and_version(self):
        observed, source = self.build()
        before = observed.to_dict()
        env = HiddenRewardSchedulingEnv()
        graph = env.reset(observed, source)
        assert_graph_equal(self, graph, SchedulingEnv().reset(observed.problem))
        done, intermediate = False, 0
        while not done:
            src, dst = graph.edges_eval_index
            action = solve_progress_matching(src, dst, -torch.ones(src.numel()))
            graph, reward, done, info = env.step(action)
            if not done:
                intermediate += 1
                self.assertEqual(reward, 0)
                self.assertNotIn("evaluation", info)
        self.assertGreater(intermediate, 0)
        self.assertIsNone(graph)
        self.assertEqual(info["evaluation"], evaluate_execution_schedule(env.schedule, env.scenarios))
        self.assertEqual(reward, support_independent_reward(info["evaluation"]))
        self.assertEqual(info["reward_version"], SUPPORT_INDEPENDENT_REWARD_VERSION)
        self.assertEqual(info["scenario_stream"], "reward")
        self.assertEqual(info["scenario_draw_index"], 0)
        self.assertEqual(observed.to_dict(), before)
        for key in ("sampler", "profile", "stream_seeds", "scenarios"):
            self.assertNotIn(key, info)
        with self.assertRaises(RuntimeError):
            env.step(torch.ones(1))

    def test_actor_observations_do_not_depend_on_hidden_execution_bank(self):
        observed, source = self.build()
        alternate = replace(source, stream_seeds=tuple((key, value + 1) for key, value in source.stream_seeds))
        a, b = HiddenRewardSchedulingEnv(), HiddenRewardSchedulingEnv()
        ga, gb = a.reset(observed, source), b.reset(observed, alternate)
        self.assertFalse(np.array_equal(a.scenarios, b.scenarios))
        done = False
        while not done:
            assert_graph_equal(self, ga, gb)
            src, dst = ga.edges_eval_index
            action = solve_progress_matching(src, dst, -torch.ones(src.numel()))
            ga, _, da, _ = a.step(action)
            gb, _, db, _ = b.step(action)
            self.assertEqual(da, db)
            done = da

    def test_external_bank_and_snapshots_are_owned(self):
        observed, source = self.build()
        env = HiddenRewardSchedulingEnv()
        bank = source.sample_execution(7)
        original = bank.copy()
        with patch.object(HiddenScenarioSource, "sample_execution", side_effect=AssertionError("Use supplied bank")):
            graph = env.reset(observed, source, scenarios=bank)
        bank[:, 1] = 0
        snapshot = env.scenarios
        snapshot[:, 1] = 999
        np.testing.assert_array_equal(env.scenarios, original)
        done = False
        while not done:
            src, dst = graph.edges_eval_index
            action = solve_progress_matching(src, dst, -torch.ones(src.numel()))
            graph, _, done, info = env.step(action)
        self.assertEqual(info["scenario_stream"], "provided")
        self.assertIsNone(info["scenario_draw_index"])
        self.assertEqual(info["evaluation"].n_scenarios, 7)

    def test_bad_resets_preserve_episode_and_reward_counter(self):
        observed, source = self.build()
        env = HiddenRewardSchedulingEnv()
        env.reset(observed, source)
        before = env.scenarios
        invalid_settings = ({"stream": "calibration"}, {"draw_index": -1},
                            {"scenarios": np.zeros((1, 1), dtype=np.int64)},
                            {"scenarios": np.zeros((1, 8)), "draw_index": 0})
        for settings in invalid_settings:
            with self.subTest(settings=settings), self.assertRaises(ValueError):
                env.reset(observed, source, **settings)
            np.testing.assert_array_equal(env.scenarios, before)
        other, _ = self.build(workers=4)
        with self.assertRaisesRegex(ValueError, "same instance"):
            env.reset(other, source)
        wrong_nominal = replace(source, sampler=NormalExponentialSampler((1,) + source.sampler.nominal_durations[1:], 0.2, 0.5))
        with self.assertRaisesRegex(ValueError, "nominal"):
            env.reset(observed, wrong_nominal)
        with self.assertRaises(TypeError):
            env.reset(observed.problem, source)
        env.reset(observed, source)
        np.testing.assert_array_equal(env.scenarios, source.sample_execution(64, draw_index=1))

    def test_pre_reset_errors_and_zero_nominal_productive_jobs(self):
        env = HiddenRewardSchedulingEnv()
        with self.assertRaises(RuntimeError):
            _ = env.scenarios
        with self.assertRaises(RuntimeError):
            env.step(torch.ones(1))
        observed, source = self.build(nominal_range=(0, 0), dummy_durations=(1, 0))
        graph = env.reset(observed, source)
        done = False
        while not done:
            src, dst = graph.edges_eval_index
            action = solve_progress_matching(src, dst, -torch.ones(src.numel()))
            graph, reward, done, info = env.step(action)
        self.assertEqual(info["evaluation"].mean_total_start_delay, 0)
        self.assertEqual(reward, -1 / 9)


@unittest.skipUnless((PROJECT_ROOT / DEFAULT_INSTANCE_DIR / "instance_manifest.json").is_file(),
                     "Prepared v2 instance dataset is unavailable")
class SavedInstanceRewardTests(unittest.TestCase):
    def test_saved_32_job_instance_pretrained_rollout_and_out_of_calibration_execution(self):
        index_path = PROJECT_ROOT / DEFAULT_INSTANCE_DIR / "instance_manifest.json"
        data = json.loads(index_path.read_bytes())
        record = next(row for row in data["records"] if row["n_jobs"] == 32 and row["split"] == "validation")
        observed, source = load_prepared_instance(index_path, record["instance_id"])
        before = observed.to_dict()
        self.assertEqual(observed.problem.n_workers, 4)
        env = HiddenRewardSchedulingEnv(n_scenarios=512)
        graph = env.reset(observed, source, stream="validation")
        self.assertTrue((env.scenarios[:, 1:-1] > observed.calibration_samples.max(axis=0)[1:-1]).any())
        actor, buffers = load_pretrained_bundle()
        actor.eval()
        done = False
        with torch.no_grad():
            while not done:
                src, dst = graph.edges_eval_index
                action = solve_progress_matching(src, dst, actor.edge_scores(graph))
                graph, reward, done, info = env.step(action, buffers.predict(graph))
        self.assertIsNone(graph)
        self.assertEqual(env.schedule.get_scheduled(), set(range(32)))
        assert_metrics(self, info["evaluation"], reference_delays(env.schedule, env.scenarios))
        self.assertTrue(isfinite(reward))
        self.assertEqual(info["evaluation"].n_scenarios, 512)
        self.assertEqual(observed.to_dict(), before)


if __name__ == "__main__":
    unittest.main()
