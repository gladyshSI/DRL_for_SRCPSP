"""Small deterministic acceptance tests for CPAIOR history and Right-Shift."""

from dataclasses import replace
from graphlib import TopologicalSorter
from itertools import accumulate
import math
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from experiments.use_coaml_model_for_sch import partial_sch_to_cropped_data_with_com_node
from lib.schedule import Schedule
from srl.cpaior.cohort import generate_graph, publish_cohort
from srl.cpaior.fixtures import diamond_fixture, two_worker_fixture
from srl.cpaior.history import EmpiricalHistory
from srl.cpaior.manifest import GraphSettings, load_manifest
from srl.cpaior.protocol import ObservationPrefix, PlanSnapshot, PublicProject, RevealedObservation
from srl.cpaior.scoring import DenseEpisodeReward, ExplicitBank, score_empirical, score_held_out, score_realized
from srl.cpaior.streams import HeldOutBank, PhysicalStream, prepare_streams


def scalar_delay(project, starts, queues, row):
    predecessors = {job: set() for job in starts}
    edges = (*project.edges, *(edge for queue in queues for edge in zip(queue, queue[1:])))
    for left, right in edges:
        if left in starts and right in starts:
            predecessors[right].add(left)
    actual = {}
    for job in TopologicalSorter(predecessors).static_order():
        actual[job] = max([starts[job], *(actual[p] + row[p] for p in predecessors[job])])
    return sum(actual[job] - starts[job] for job in starts) / project.n_jobs


class HistoryTests(unittest.TestCase):
    def test_incremental_counts_rounding_and_legacy_features(self):
        fixture = two_worker_fixture()
        history = EmpiricalHistory.from_prefix(fixture.project, fixture.prefix)
        self.assertEqual(history.marginals[1].probabilities, (1.0,))
        self.assertEqual(history.marginals[1].spread, 0)
        self.assertEqual(history.nominal_durations, fixture.base.nominal_durations)

        def features():
            schedule = Schedule(history.to_problem())
            schedule.schedule_job(0, 0, 0)
            data = partial_sch_to_cropped_data_with_com_node(schedule)
            self.assertTrue(data.x.isfinite().all())
            return data.x

        before = features()
        for index, row in enumerate(((0, 3, 2, 1, 1, 0), (0, 2, 1, 2, 2, 0)), 2):
            history.advance(RevealedObservation(fixture.prefix.series_id, index, row))
            rebuilt = EmpiricalHistory.from_prefix(fixture.project, history.prefix)
            self.assertEqual(history.marginals, rebuilt.marginals)
            self.assertEqual(history.nominal_durations, rebuilt.nominal_durations)
            if index == 2:
                self.assertEqual(history.marginals[2].probabilities, (1.0,))
                self.assertEqual(history.marginals[1].probabilities, (0.5, 0.5))
                self.assertEqual(history.marginals[1].mean, 2.5)
                self.assertEqual(history.marginals[1].spread, 0.5)
                self.assertEqual(history.nominal_durations[1], 3)
                self.assertFalse(before.equal(features()))
        self.assertEqual((history.nominal_durations[0], history.nominal_durations[-1]), (0, 0))

    def test_empirical_product_recombines_observations(self):
        fixture = two_worker_fixture()
        history = EmpiricalHistory.from_prefix(fixture.project, fixture.prefix)
        count = load_manifest().reward_scenarios
        bank = history.sample_bank(seed=19, scenario_count=count)
        self.assertEqual(bank.ref.source_id, history.prefix.prefix_id)
        rows, weights = bank.compressed()
        self.assertEqual(rows.tolist(), [list(fixture.prefix.rows[0])])
        self.assertEqual(weights.tolist(), [1000])
        self.assertEqual(score_empirical(fixture.project, fixture.base, bank).scenario_count, 1000)
        history.advance(RevealedObservation(fixture.prefix.series_id, 2, (0, 3, 4, 2, 1, 0)))
        new_bank = history.sample_bank(seed=19, scenario_count=30)
        self.assertNotEqual(new_bank.ref.bank_id, bank.ref.bank_id)
        rows = next(new_bank.iter_rows())
        expected_indices = np.random.default_rng(19).integers(2, size=(30, 4))
        expected = np.asarray(history.prefix.rows)[expected_indices, np.arange(1, 5)]
        np.testing.assert_array_equal(rows[:, 1:-1], expected)
        np.testing.assert_array_equal(rows[:, [0, -1]], 0)
        self.assertGreater(len(set(map(tuple, rows)) - set(history.prefix.rows)), 0)
        self.assertEqual(history.h, 2)


class ScoringTests(unittest.TestCase):
    def test_streamed_held_out_recipe_matches_materialized_rows_on_fixture(self):
        manifest = replace(load_manifest(), graphs_by_size=((5, 1),),
                           graph_settings_by_size=((5, GraphSettings(1, (1, 2), (1, 2))),),
                           laws=("uniform",), max_history=2, held_out_scenarios=11)
        project = generate_graph(manifest.graphs()[0]).project
        with TemporaryDirectory() as directory:
            root = Path(directory)
            index = publish_cohort(manifest, root / "cohort", historical_manifest=None)
            series_path, = prepare_streams(manifest, index, root / "private")
            prefix = PhysicalStream(project, series_path).initial_prefix()
            nominal = EmpiricalHistory.from_prefix(project, prefix).nominal_durations
            plan = PlanSnapshot.commit(project, starts=(0, *accumulate(nominal[:-1])),
                                       nominal_durations=nominal, assignments=(0,) * project.n_jobs,
                                       worker_orders=(tuple(range(project.n_jobs)),),
                                       buffers=(0,) * project.n_jobs, buffer_placement="before_worker_job")
            bank = HeldOutBank(series_path.parent / "held-out.json", root / "private" / "pmfs")
            streamed = score_held_out(project, plan, bank, chunk_size=3)
            materialized = ExplicitBank.from_rows(project, next(bank.iter_rows(chunk_size=11)),
                                                  purpose="held_out", source_id="fixture")
            self.assertEqual(streamed.bank_id, bank.ref.bank_id)
            self.assertEqual(streamed.scenario_count, 11)
            self.assertEqual(streamed.cost, score_held_out(project, plan, materialized).cost)

    def test_chain_carry_forward_and_realized_score(self):
        project = PublicProject("chain", 1, ((0, 1), (1, 2), (2, 3)), ((0,),) * 4)
        short = (0, 2, 1, 0)
        long = (0, 6, 1, 0)
        plan = PlanSnapshot.commit(project, starts=(0, 0, 2, 3), nominal_durations=short,
                                   assignments=(0,) * 4, worker_orders=((0, 1, 2, 3),),
                                   buffers=(0,) * 4, buffer_placement="before_worker_job")
        first = RevealedObservation("chain-series", 1, short)
        history = EmpiricalHistory.from_prefix(project, ObservationPrefix.start(project, first))
        before = (plan.plan_hash, plan.starts, plan.nominal_durations, plan.planned_length)
        bank = ExplicitBank.from_rows(project, (short, long), purpose="held_out", source_id="chain")
        score = score_held_out(project, plan, bank, chunk_size=1)
        self.assertEqual((score.planned_length, score.mean_start_delay, score.cost), (3, 1, 4))
        observed = RevealedObservation(first.series_id, 2, long)
        self.assertEqual(score_realized(project, plan, observed).cost, 5)
        history.advance(observed)
        self.assertEqual(history.nominal_durations[1], 4)
        self.assertEqual(score_held_out(project, plan, bank), score)
        reversed_bank = ExplicitBank.from_rows(project, (long, short), purpose="held_out", source_id="chain")
        self.assertEqual(score_held_out(project, plan, reversed_bank).cost, score.cost)
        self.assertEqual(before, (plan.plan_hash, plan.starts, plan.nominal_durations, plan.planned_length))

    def test_chunked_order_compression_worker_edges_and_diamond(self):
        diamond, workers = diamond_fixture(), two_worker_fixture()
        for project, plan, values in ((diamond.project, diamond.plan, diamond.held_out_rows),
                                      (workers.project, workers.base, (workers.base.nominal_durations,
                                                                      (0, 2, 4, 2, 1, 0)))):
            rows = (values[1], values[0], values[1])
            bank = ExplicitBank.from_rows(project, rows, purpose="held_out", source_id="test")
            expected = [plan.planned_length + scalar_delay(project, dict(enumerate(plan.starts)),
                                                          plan.worker_orders, row) for row in rows]
            for compress, chunk_size in ((False, 1), (True, 2), (True, 3)):
                costs, delays = [], []
                score = score_held_out(project, plan, bank, compress=compress, chunk_size=chunk_size,
                                       scenario_sink=costs.extend, job_delay_sink=delays.append)
                np.testing.assert_allclose(costs, expected)
                self.assertAlmostEqual(score.cost, sum(expected) / len(rows))
                self.assertAlmostEqual(sum(delays[0]) / project.n_jobs, score.mean_start_delay)
            with self.assertRaisesRegex(ValueError, "empirical"):
                score_empirical(project, plan, bank)
        score = score_held_out(diamond.project, diamond.plan, ExplicitBank.from_rows(
            diamond.project, diamond.held_out_rows, purpose="held_out", source_id="diamond"))
        self.assertEqual(score.cost, 5)

    def test_wrong_bank_count_and_noninteger_rows(self):
        fixture = diamond_fixture()
        with self.assertRaises(ValueError):
            ExplicitBank.from_rows(fixture.project, np.asarray(fixture.held_out_rows, dtype=float),
                                   purpose="held_out", source_id="invalid")
        bank = ExplicitBank.from_rows(fixture.project, fixture.held_out_rows, purpose="held_out", source_id="test")

        class ShortBank:
            ref = replace(bank.ref, scenario_count=3)

            def iter_rows(self, chunk_size):
                return bank.iter_rows(chunk_size=chunk_size)

        with self.assertRaisesRegex(ValueError, "Consumed row count"):
            score_held_out(fixture.project, fixture.plan, ShortBank())

    def test_dense_rewards_recompute_queue_edits_and_telescope(self):
        fixture = two_worker_fixture()
        project, plan = fixture.project, fixture.base
        rows = ((0, 2, 1, 2, 1, 0), (0, 2, 3, 2, 1, 0))
        prefix = ObservationPrefix(project.project_hash, "dense-fixture", rows)
        history = EmpiricalHistory.from_prefix(project, prefix)
        bank = ExplicitBank.from_rows(project, rows, purpose="empirical_reward", source_id=prefix.prefix_id)
        episode = DenseEpisodeReward(project, history, bank)
        self.assertEqual(episode.cost, 0)
        rewards = []
        partials = (({0: 0, 1: 0, 2: 0}, ((0, 1), (2,))),
                    ({0: 0, 1: 0, 2: 0, 3: 2, 4: 2}, ((0, 1, 3), (2, 4))),
                    ({0: 0, 1: 0, 2: 1, 3: 3, 4: 0}, ((0, 1, 3), (4, 2))))
        for starts, queues in partials:
            old_cost = episode.cost
            rewards.append(episode.step(starts, queues))
            length = max(start + plan.nominal_durations[job] for job, start in starts.items())
            expected = length + sum(scalar_delay(project, starts, queues, row) for row in rows) / len(rows)
            self.assertAlmostEqual(episode.cost, expected)
            self.assertAlmostEqual(rewards[-1], -(expected - old_cost) / 100)
        self.assertLess(rewards[0], 0)
        rewards.append(episode.finish(plan))
        self.assertGreater(rewards[-1], 0)
        full = score_empirical(project, plan, bank)
        self.assertAlmostEqual(full.mean_start_delay, 1 / 6)
        self.assertAlmostEqual(episode.cost, full.cost)
        self.assertAlmostEqual(math.fsum(rewards), -full.cost / 100)
        self.assertTrue(episode.done)
        with self.assertRaisesRegex(ValueError, "already finished"):
            episode.finish(plan)
        history.advance(RevealedObservation(prefix.series_id, 3, rows[0]))
        with self.assertRaisesRegex(ValueError, "current empirical prefix"):
            DenseEpisodeReward(project, history, bank)
