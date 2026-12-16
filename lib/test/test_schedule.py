import math
from itertools import product
from graphlib import TopologicalSorter
from unittest import TestCase, expectedFailure

import numpy as np
import time

from lib.distribution import DiscreteDistribution
from lib.graph import PrecedenceGraph
from lib.job import Job
from lib.problem import Problem
from lib.schedule import Schedule, sensitivity_test, get_exact_left_shift_overlap_distributions, \
    get_max_possible_right_shift


class TestSchedule(TestCase):
    def setUp(self):
        g = PrecedenceGraph()
        g.add_edge(0, 1)
        g.add_edge(0, 2)
        g.add_edge(0, 3)
        g.add_edge(1, 4)
        g.add_edge(2, 4)
        g.add_edge(3, 5)
        g.add_edge(4, 5)

        dist0 = DiscreteDistribution(values=np.array([0]), probs=np.array([1.]))
        dist3 = DiscreteDistribution(values=np.array([2, 3, 4]), probs=np.array([1./3]*3))
        jobs = ([Job(0, 0, dist0)] +
                [Job(i, 3, dist3) for i in range(1, 5)] +
                [Job(5, 0, dist0)])

        problem = Problem(n_workers=2, n_jobs=len(jobs), graph=g, jobs=jobs)
        self.schedule = Schedule(problem=problem)

    def generate_schedule(self):
        self.schedule.schedule_job(worker_id=0, job_id=0)
        self.schedule.schedule_job(worker_id=0, job_id=2)
        self.schedule.schedule_job(worker_id=0, job_id=1)
        self.schedule.schedule_job(worker_id=1, job_id=3)
        self.schedule.schedule_job(worker_id=1, job_id=4)
        self.schedule.schedule_job(worker_id=0, job_id=5)

    def test_schedule_job(self):
        self.schedule.schedule_job(worker_id=0, job_id=0, start_time=1)
        self.schedule.schedule_job(worker_id=0, job_id=2, start_time=6)
        self.schedule.schedule_job(worker_id=0, job_id=1, start_time=3)

        self.assertEqual({0, 1, 2}, self.schedule._scheduled)
        self.assertEqual({3, 4}, self.schedule._candidates)
        self.assertRaises(ValueError, self.schedule.schedule_job, worker_id=0, job_id=3, start_time=1)  # Not enough space
        self.assertRaises(ValueError, self.schedule.schedule_job, worker_id=1, job_id=1, start_time=1)  # Already scheduled
        self.assertRaises(ValueError, self.schedule.schedule_job, worker_id=1, job_id=3, start_time=0)  # Precedence constraints
        self.assertRaises(ValueError, self.schedule.schedule_job, worker_id=1, job_id=5, start_time=1)  # Precedence constarints
        self.assertRaises(ValueError, self.schedule.schedule_job, worker_id=1, job_id=4, start_time=8)  # Precedence constarints
        self.assertRaises(ValueError, self.schedule.schedule_job, worker_id=2, job_id=5, start_time=1)  # There is no such worker
        self.assertRaises(ValueError, self.schedule.schedule_job, worker_id=-1, job_id=5, start_time=1)  # There is no such worker
        self.assertRaises(ValueError, self.schedule.schedule_job, worker_id=1, job_id=6, start_time=1)  # There is no such job
        self.assertRaises(ValueError, self.schedule.schedule_job, worker_id=1, job_id=-1, start_time=1)  # There is no such job
        self.schedule.schedule_job(worker_id=1, job_id=3, start_time=1)
        self.schedule.schedule_job(worker_id=1, job_id=4, start_time=9)
        self.schedule.schedule_job(worker_id=0, job_id=5, start_time=12)

        self.assertEqual([[0, 1, 2, 5], [3, 4]], self.schedule._w_exec_seq)
        self.assertEqual([[1, 3, 6, 12], [1, 9]], self.schedule._w_st_times)
        self.assertEqual(set(), self.schedule._candidates)
        self.assertEqual({
            0: (0, 1),
            1: (0, 3),
            2: (0, 6),
            3: (1, 1),
            4: (1, 9),
            5: (0, 12)}, dict(self.schedule._j_schedule))
        self.assertEqual({
            0: {1: 2, 2: 5, 3: 0},
            1: {2: 0, 4: 3},
            2: {4: 0, 5: 3},
            3: {4: 5, 5: 8},
            4: {5: 0}
        }, {i: dict(val) for i, val in self.schedule._edges.items()})
        self.assertEqual({
            1: {0: 2},
            2: {1: 0, 0: 5},
            3: {0: 0},
            4: {1: 3, 2: 0, 3: 5},
            5: {2: 3, 3: 8, 4: 0}
        }, {i: dict(val) for i, val in self.schedule._reverse_edges.items()})

    def test_schedule_job_on_top(self):
        self.generate_schedule()

        self.assertEqual([[0, 2, 1, 5], [3, 4]], self.schedule._w_exec_seq)
        self.assertEqual([[0, 0, 3, 9], [0, 6]], self.schedule._w_st_times)
        self.assertEqual(set(), self.schedule._candidates)
        self.assertEqual({
            0: (0, 0),
            1: (0, 3),
            2: (0, 0),
            3: (1, 0),
            4: (1, 6),
            5: (0, 9)}, dict(self.schedule._j_schedule))
        self.assertEqual({
            0: {1: 3, 2: 0, 3: 0},
            1: {4: 0, 5: 3},
            2: {1: 0, 4: 3},
            3: {4: 3, 5: 6},
            4: {5: 0}
        }, {i: dict(val) for i, val in self.schedule._edges.items()})
        self.assertEqual({
            1: {0: 3, 2: 0},
            2: {0: 0},
            3: {0: 0},
            4: {1: 0, 2: 3, 3: 3},
            5: {1: 3, 3: 6, 4: 0}
        }, {i: dict(val) for i, val in self.schedule._reverse_edges.items()})

    def test_get_first_tasks(self):
        self.assertEqual(set(), self.schedule.get_first_jobs())
        self.generate_schedule()
        self.assertEqual({0, 3}, self.schedule.get_first_jobs())

    def test_get_last_tasks(self):
        self.assertEqual(set(), self.schedule.get_last_jobs())
        self.generate_schedule()
        self.assertEqual({5, 4}, self.schedule.get_last_jobs())

    def test_get_makespan(self):
        self.assertEqual(0, self.schedule.get_makespan())
        self.generate_schedule()
        self.assertEqual(9, self.schedule.get_makespan())

    def test_topological_sort(self):
        self.assertEqual([], self.schedule.topological_sort())
        self.assertEqual([], self.schedule.topological_sort(reverse=True))
        self.schedule.schedule_job(worker_id=0, job_id=0, start_time=0)
        self.schedule.schedule_job(worker_id=0, job_id=2, start_time=0)
        self.schedule.schedule_job(worker_id=0, job_id=1, start_time=3)
        self.schedule.schedule_job(worker_id=1, job_id=4, start_time=6)

        self.assertEqual([0, 2, 1, 4], self.schedule.topological_sort())
        self.assertEqual([4, 1, 2, 0], self.schedule.topological_sort(reverse=True))

        self.schedule.schedule_job(worker_id=1, job_id=3, start_time=0)
        self.schedule.schedule_job(worker_id=0, job_id=5, start_time=9)

        order = self.schedule.topological_sort()
        rev_order = self.schedule.topological_sort(reverse=True)
        for fr_id, to_ids in self.schedule._edges.items():
            for to_id, _ in to_ids.items():
                self.assertTrue(order.index(fr_id) < order.index(to_id))
                self.assertTrue(rev_order.index(fr_id) > rev_order.index(to_id))

    def test_calculate_new_starting_times_after_right_shift(self):
        self.generate_schedule()
        new_durations = np.array([[0, 4, 2, 4, 3, 0]])
        order = self.schedule.topological_sort()
        print(f'order: {order}')
        self.assertEqual([0, 3, 0, 0, 7, 10],
                         list(self.schedule.calculate_new_starting_times_after_right_shift(order,
                                                                                            {j: j for j in order},
                                                                                           self.schedule._j_schedule,
                                                                                           self.schedule._reverse_edges,
                                                                                           new_durations)[0]))

    def test_calculate_exact_overlap_distributions(self):
        self.schedule.schedule_job(worker_id=0, job_id=0)
        self.schedule.schedule_job(worker_id=0, job_id=2)
        self.schedule.schedule_job(worker_id=0, job_id=1)
        self.schedule.schedule_job(worker_id=1, job_id=3)
        overlaps = {
            0: {0: 1.},
            1: {0: round(2. / 3, 8), 1: round(1. / 3, 8)},
            2: {0: 1.},
            3: {0: 1.}
        }
        print("Check partial schedule:")
        ovps = self.schedule.calculate_exact_overlap_distributions()
        # print("ovps = ", {i: {int(v): float(p.round(8)) for v, p in zip(val.values, val.probs)} for i, val in ovps.items()})
        self.assertEqual(overlaps, {i: {int(v): float(p.round(8)) for v, p in zip(val.values, val.probs)} for i, val in
                                    ovps.items()})

        self.schedule.schedule_job(worker_id=1, job_id=4)
        self.schedule.schedule_job(worker_id=0, job_id=5)
        overlaps = {
            0: {0: 1.},
            1: {0: round(2./3, 8), 1: round(1./3, 8)},
            2: {0: 1.},
            3: {0: 1.},
            4: {0: round(5./9, 8), 1: round(3./9, 8), 2: round(1./9, 8)},
            5: {0: round(13./27, 8), 1: round(9./27, 8), 2: round(4./27, 8), 3: round(1./27, 8)}
        }
        t1 = time.time()
        print("Check full schedule:")
        ovps = self.schedule.calculate_exact_overlap_distributions()
        t2 = time.time()
        print(t2 - t1)
        # print("ovps = ", {i: {int(v): float(p.round(8)) for v, p in zip(val.values, val.probs)} for i, val in ovps.items()})
        self.assertEqual(overlaps, {i: {int(v): float(p.round(8)) for v, p in zip(val.values, val.probs)} for i, val in ovps.items()})

    def _make_diamond_schedule(self):
        a, b, c, d = range(4)
        graph = PrecedenceGraph.set_from_edges_list([(a, b), (a, c), (b, d), (c, d)])
        duration_a = DiscreteDistribution(values=np.array([1, 3]), probs=np.array([0.5, 0.5]))
        fixed_duration = DiscreteDistribution(values=np.array([1]), probs=np.array([1.0]))
        jobs = [Job(a, 2, duration_a)] + [Job(job_id, 1, fixed_duration) for job_id in (b, c, d)]
        schedule = Schedule(Problem(n_workers=4, n_jobs=4, graph=graph, jobs=jobs))

        for worker_id, (job_id, start_time) in enumerate(zip((a, b, c, d), (0, 2, 2, 3))):
            schedule.schedule_job(worker_id=worker_id, job_id=job_id, start_time=start_time)

        return schedule

    @expectedFailure
    def test_diamond_delay(self):
        schedule = self._make_diamond_schedule()
        actual = schedule.calculate_exact_overlap_distributions()[3].to_dict()

        # Both branches finish on time in the same scenario, when A takes one time unit.
        self.assertEqual(actual.keys(), {0, 1})
        for probability in actual.values():
            self.assertAlmostEqual(probability, 0.5, msg=f"Delay distribution for D: {actual}")

    def test_expected_start_delay_bounds_with_shared_ancestor(self):
        schedule = self._make_diamond_schedule()
        self.assertEqual(
            schedule.calculate_expected_start_delay_bounds(),
            {0: (0.0, 0.0), 1: (0.5, 0.5), 2: (0.5, 0.5), 3: (0.5, 0.75)},
        )

    def _make_independent_branches_schedule(self):
        graph = PrecedenceGraph.set_from_edges_list([(0, 2), (1, 2)])
        random_duration = DiscreteDistribution(values=np.array([1, 3]), probs=np.array([0.5, 0.5]))
        fixed_duration = DiscreteDistribution(values=np.array([1]), probs=np.array([1.0]))
        jobs = [Job(0, 2, random_duration), Job(1, 2, random_duration), Job(2, 1, fixed_duration)]
        schedule = Schedule(Problem(n_workers=3, n_jobs=3, graph=graph, jobs=jobs))
        for job_id, start_time in enumerate((0, 0, 2)):
            schedule.schedule_job(worker_id=job_id, job_id=job_id, start_time=start_time)

        return schedule

    def test_expected_start_delay_bounds_with_independent_branches(self):
        schedule = self._make_independent_branches_schedule()
        self.assertEqual(schedule.calculate_expected_start_delay_bounds()[2], (0.75, 0.75))

    def test_cdf_mc_chain_with_one_scenario(self):
        graph = PrecedenceGraph.set_from_edges_list([(0, 1), (1, 2)])
        uncertain = DiscreteDistribution.from_dict({1: 0.5, 3: 0.5})
        fixed = DiscreteDistribution.from_dict({1: 1.0})
        jobs = [Job(0, 2, uncertain), Job(1, 1, fixed), Job(2, 1, fixed)]
        schedule = Schedule(Problem(n_workers=1, n_jobs=3, graph=graph, jobs=jobs))
        for job_id, start_time in enumerate((0, 2, 3)):
            schedule.schedule_job(worker_id=0, job_id=job_id, start_time=start_time)

        self.assertEqual(
            schedule.estimate_expected_start_delays_cdf_mc([[1, 1, 1]]),
            {0: 0.0, 1: 0.5, 2: 0.5},
        )

    def test_cdf_mc_diamond_with_each_scenario(self):
        schedule = self._make_diamond_schedule()
        original = schedule.to_dict()
        for duration_a in (1, 3):
            with self.subTest(duration_a=duration_a):
                estimates = schedule.estimate_expected_start_delays_cdf_mc([[duration_a, 1, 1, 1]])
                self.assertEqual(estimates, {0: 0.0, 1: 0.5, 2: 0.5, 3: 0.5})
        self.assertEqual(schedule.to_dict(), original)

    def test_cdf_mc_correction_for_independent_branches(self):
        schedule = self._make_independent_branches_schedule()
        scenarios = np.array([[a, b, 1] for a, b in product((1, 3), repeat=2)])
        full_graph = schedule._execution_predecessors()
        simple_graph = schedule._simplify_execution_graph(full_graph)
        order = list(TopologicalSorter(full_graph).static_order())
        full = schedule._execution_starts(scenarios, full_graph, order)
        simple = schedule._execution_starts(scenarios, simple_graph, order)
        corrections = full - simple

        self.assertTrue((corrections >= 0).all())
        np.testing.assert_array_equal(corrections[:, 2], [0, 1, 0, 0])
        self.assertEqual(schedule._calculate_start_delay_cdf_bounds(simple_graph)[2], (0.5, 0.5))
        self.assertEqual(schedule.estimate_expected_start_delays_cdf_mc(scenarios)[2], 0.75)
        # A single positive correction can take the estimate above the exact CDF interval.
        self.assertEqual(schedule.estimate_expected_start_delays_cdf_mc(scenarios[1:2])[2], 1.5)

    def test_cdf_mc_full_execution_includes_worker_order(self):
        from rl.rewards import evaluate_execution_schedule

        graph = PrecedenceGraph.set_from_edges_list([(0, 2), (1, 2)])
        uncertain = DiscreteDistribution.from_dict({1: 0.5, 3: 0.5})
        fixed = DiscreteDistribution.from_dict({1: 1.0})
        jobs = [Job(0, 2, uncertain), Job(1, 1, fixed), Job(2, 1, fixed)]
        schedule = Schedule(Problem(n_workers=2, n_jobs=3, graph=graph, jobs=jobs))
        schedule.schedule_job(worker_id=0, job_id=0, start_time=0)
        schedule.schedule_job(worker_id=0, job_id=1, start_time=2)
        schedule.schedule_job(worker_id=1, job_id=2, start_time=3)
        scenarios = np.array([[1, 1, 1], [3, 1, 1]])

        full_graph = schedule._execution_predecessors()
        order = list(TopologicalSorter(full_graph).static_order())
        starts = schedule._execution_starts(scenarios, full_graph, order)
        ordinary = evaluate_execution_schedule(schedule, scenarios)
        np.testing.assert_array_equal(starts, [[0, 2, 3], [0, 3, 4]])
        expected = dict(enumerate(ordinary.expected_start_delays))
        self.assertEqual(expected, {0: 0.0, 1: 0.5, 2: 0.5})
        self.assertEqual(schedule.estimate_expected_start_delays_cdf_mc(scenarios), expected)

    def test_cdf_mc_rejects_empty_sample(self):
        with self.assertRaisesRegex(ValueError, "nonempty duration matrix"):
            self._make_diamond_schedule().estimate_expected_start_delays_cdf_mc(np.empty((0, 4), dtype=int))

    def test_expected_start_delay_bounds_enclose_exhaustive_expectations(self):
        self.generate_schedule()
        schedule = self.schedule
        problem = schedule.get_problem()
        order = schedule.topological_sort()
        predecessors = {job_id: problem.graph.get_predecessors(job_id) for job_id in order}
        for worker_jobs in schedule.get_execution_orders():
            for before, after in zip(worker_jobs, worker_jobs[1:]):
                predecessors[after].add(before)

        exact = dict.fromkeys(order, 0.0)
        duration_pmfs = [job.get_distribution().to_tuples() for job in problem.jobs]
        for scenario in product(*duration_pmfs):
            weight = math.prod(probability for _, probability in scenario)
            finishes = {}
            for job_id in order:
                planned = schedule.get_scheduled_start_time(job_id)
                actual = max([planned] + [finishes[p] for p in predecessors[job_id]])
                exact[job_id] += weight * (actual - planned)
                finishes[job_id] = actual + scenario[job_id][0]

        bounds = schedule.calculate_expected_start_delay_bounds()
        self.assertEqual(bounds.keys(), exact.keys())
        self.assertAlmostEqual(exact[1], 1.0 / 3.0)  # Job 1 waits for job 2 on the same worker.
        for job_id, mean_delay in exact.items():
            with self.subTest(job_id=job_id):
                lower, upper = bounds[job_id]
                self.assertLessEqual(lower, mean_delay + 1e-12)
                self.assertLessEqual(mean_delay, upper + 1e-12)

    def test_expected_start_delay_bounds_include_rare_delay_across_sparse_support(self):
        graph = PrecedenceGraph.set_from_edges_list([(1, 0)])
        fixed_duration = DiscreteDistribution(values=np.array([1]), probs=np.array([1.0]))
        rare_duration = DiscreteDistribution(
            values=np.array([1, 1_000_001]), probs=np.array([1.0 - 1e-9, 1e-9]),
        )
        jobs = [Job(0, 1, fixed_duration), Job(1, 1, rare_duration)]
        schedule = Schedule(Problem(n_workers=1, n_jobs=2, graph=graph, jobs=jobs))
        schedule.schedule_job(worker_id=0, job_id=1, start_time=0)
        schedule.schedule_job(worker_id=0, job_id=0, start_time=1)

        # The worker order repeats the precedence edge. The delay has one source.
        lower, upper = schedule.calculate_expected_start_delay_bounds()[0]
        self.assertAlmostEqual(lower, 0.001, delta=1e-10)
        self.assertAlmostEqual(upper, 0.001, delta=1e-10)

    def test_estimate_discr_overlap_distributions_by_monte_carlo(self):
        self.schedule.schedule_job(worker_id=0, job_id=0)
        self.schedule.schedule_job(worker_id=0, job_id=2)
        self.schedule.schedule_job(worker_id=0, job_id=1)
        self.schedule.schedule_job(worker_id=1, job_id=3)
        overlaps = {
            0: {0: 1.},
            1: {0: round(2. / 3, 2), 1: round(1. / 3, 2)},
            2: {0: 1.},
            3: {0: 1.}
        }
        print("Check partial schedule ~ 3sec:")
        ovps = self.schedule.estimate_discr_overlap_distributions_by_monte_carlo(num_points=10 ** 7)
        self.assertEqual(overlaps, {i: {int(v): float(p.round(2)) for v, p in zip(val.values, val.probs)} for i, val in
                                    ovps.items()})

        self.schedule.schedule_job(worker_id=1, job_id=4)
        self.schedule.schedule_job(worker_id=0, job_id=5)
        overlaps = {
            0: {0: 1.},
            1: {0: round(2. / 3, 2), 1: round(1. / 3, 2)},
            2: {0: 1.},
            3: {0: 1.},
            4: {0: round(5. / 9, 2), 1: round(3. / 9, 2), 2: round(1. / 9, 2)},
            5: {0: round(13. / 27, 2), 1: round(9. / 27, 2), 2: round(4. / 27, 2), 3: round(1. / 27, 2)}
        }
        print("Check full schedule ~ 3sec:")
        t1 = time.time()
        ovps = self.schedule.estimate_discr_overlap_distributions_by_monte_carlo(num_points=10**7)
        t2 = time.time()
        print("Total time:", t2-t1)
        # print("ovps = ",
        #       {i: {int(v): float(p.round(3)) for v, p in zip(val.values, val.probs)} for i, val in ovps.items()})
        self.assertEqual(overlaps, {i: {int(v): float(p.round(2)) for v, p in zip(val.values, val.probs)} for i, val in ovps.items()})

    def test_get_max_possible_right_shift(self):
        self.generate_schedule()
        self.assertEqual(3, get_max_possible_right_shift(self.schedule, 3))
        self.assertEqual(0, get_max_possible_right_shift(self.schedule, 1))
        self.assertEqual(0, get_max_possible_right_shift(self.schedule, 4))
        self.assertEqual(0, get_max_possible_right_shift(self.schedule, 2))
        self.assertEqual(math.inf, get_max_possible_right_shift(self.schedule, 5))


    def test_sensitivity_test(self):
        self.schedule.schedule_job(worker_id=0, job_id=0, start_time=0)
        self.schedule.schedule_job(worker_id=0, job_id=1, start_time=3)
        self.schedule.schedule_job(worker_id=1, job_id=2, start_time=0)
        self.schedule.schedule_job(worker_id=1, job_id=3, start_time=3)
        self.schedule.schedule_job(worker_id=1, job_id=4, start_time=6)

        self.assertEqual([0., 1., 0., 0., 1., 0.], sensitivity_test(self.schedule, 1, 1.))
        self.assertEqual([0., -1., 0., 0., 0., 0.], sensitivity_test(self.schedule, 1, -1.))
        self.assertEqual([0., 0., 0., 1., 1., 0.], sensitivity_test(self.schedule, 3, 1.))
        self.assertEqual([-1., 0., -1., -1., 0., 0.], sensitivity_test(self.schedule, 3, -1.))
        self.assertEqual([0., 4.5, 0., 0., 4.5, 0.], sensitivity_test(self.schedule, 1, 4.5))
        self.assertEqual([-1.5, -4.5, 0., 0., 0., 0.], sensitivity_test(self.schedule, 1, -4.5))

    def test_get_exact_left_shift_overlap_distributions(self):
        self.schedule.schedule_job(worker_id=0, job_id=0)
        self.schedule.schedule_job(worker_id=0, job_id=2)
        self.schedule.schedule_job(worker_id=0, job_id=1)
        self.schedule.schedule_job(worker_id=1, job_id=3)
        overlaps = {
            0: {0: round(10. / 27, 8), 1: round(14. / 27, 8), 2: round(3. / 27, 8)},
            1: {0: 1.},
            2: {0: round(2. / 3, 8), 1: round(1. / 3, 8)},
            3: {0: 1.}
        }
        print("Check partial schedule:")
        ovps = get_exact_left_shift_overlap_distributions(self.schedule)
        print("ovps = ", {i: {int(v): float(p.round(8)) for v, p in zip(val.values, val.probs)} for i, val in ovps.items()})
        self.assertEqual(overlaps,
                         {i: {int(v): float(p.round(8)) for v, p in zip(val.values, val.probs)} for i, val in
                          ovps.items()})

        self.schedule.schedule_job(worker_id=1, job_id=4)
        self.schedule.schedule_job(worker_id=0, job_id=5)
        overlaps = {
            0: {0: round(26. / 81, 8), 1: round(40. / 81, 8), 2: round(12. / 81, 8), 3: round(3. / 81, 8)},
            1: {0: round(2. / 3, 8), 1: round(1. / 3, 8)},
            2: {0: round(5. / 9, 8), 1: round(3. / 9, 8), 2: round(1. / 9, 8)},
            3: {0: 1.},
            4: {0: 1.},
            5: {0: 1.}
        }
        t1 = time.time()
        print("Check full schedule:")
        ovps = get_exact_left_shift_overlap_distributions(self.schedule)
        t2 = time.time()
        print(t2 - t1)
        print("ovps = ", {i: {int(v): float(p.round(8)) for v, p in zip(val.values, val.probs)} for i, val in ovps.items()})
        self.assertEqual(overlaps,
                         {i: {int(v): float(p.round(8)) for v, p in zip(val.values, val.probs)} for i, val in
                          ovps.items()})