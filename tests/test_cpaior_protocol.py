"""Hand-checkable contracts for the repeated-project protocol."""

from dataclasses import FrozenInstanceError, replace
from graphlib import TopologicalSorter
import json
import unittest

import numpy as np

from lib.distribution import DiscreteDistribution
from lib.graph import PrecedenceGraph
from lib.job import Job
from lib.problem import Problem
from lib.schedule import Schedule
from rl.rewards import evaluate_execution_schedule
from srl.cpaior.fixtures import diamond_fixture, two_worker_fixture
from srl.cpaior.manifest import CohortManifest, DEFAULT_MANIFEST, load_manifest, training_checkpoints
from srl.cpaior.protocol import ReleaseRecord, RevealedObservation, ScenarioBankRef, ScoreRecord


def legacy_schedule(project, plan):
    """Test adapter that supplies only the snapshot's original nominal times."""
    graph = PrecedenceGraph.set_from_edges_list(project.edges)
    jobs = [Job(j, p, DiscreteDistribution.set_uniform(p, p)) for j, p in enumerate(plan.nominal_durations)]
    schedule = Schedule(Problem(project.n_workers, project.n_jobs, graph, jobs))
    order = TopologicalSorter()
    for left, right in project.edges:
        order.add(right, left)
    for queue in plan.worker_orders:
        for left, right in zip(queue, queue[1:]):
            order.add(right, left)
    for job in order.static_order():
        schedule.schedule_job(plan.assignments[job], job, plan.starts[job])
    return schedule


class ProtocolTests(unittest.TestCase):
    def test_versioned_json_round_trips_and_owned_tuples(self):
        two, diamond = two_worker_fixture(), diamond_fixture()
        score = diamond.score(diamond.project, diamond.plan, diamond.bank)
        records = (two.project, two.prefix, two.base, two.moved, two.reference, two.deployment,
                   two.deployment.learner, diamond.private_case, diamond.bank, score,
                   RevealedObservation(two.prefix.series_id, 2, two.prefix.rows[0]))
        for record in records:
            with self.subTest(record=type(record).__name__):
                data = json.loads(json.dumps(record.to_dict()))
                self.assertEqual(type(record).from_dict(data), record)
                data["schema_version"] = 2
                with self.assertRaises(ValueError):
                    type(record).from_dict(data)
        data = json.loads(json.dumps(two.base.to_dict()))
        snapshot = type(two.base).from_dict(data)
        data["nominal_durations"][1] = 100
        data["worker_orders"][0].reverse()
        self.assertEqual(snapshot.plan_hash, two.base.plan_hash)
        with self.assertRaises(FrozenInstanceError):
            snapshot.starts = ()
        self.assertNotEqual(two.base.plan_hash, two.moved.plan_hash)
        self.assertNotEqual(two.base.plan_hash, replace(two.base, buffers=(0,) * 6).plan_hash)
        self.assertNotEqual(two.base.plan_hash, replace(two.base, nominal_durations=(0, 1, 2, 2, 1, 0)).plan_hash)
        self.assertEqual(replace(two.project, edges=two.project.edges[::-1]).project_hash, two.project.project_hash)
        self.assertEqual(replace(diamond.bank, payload_ref="elsewhere.npy").bank_id, diamond.bank.bank_id)

    def test_public_planner_receives_only_constraints_and_revealed_rows(self):
        fixture = two_worker_fixture()
        project, prefix = fixture.project, fixture.prefix
        self.assertEqual(set(project.to_dict()), {"schema_version", "project_id", "n_workers",
                                                 "edges", "eligible_workers", "time_unit"})
        self.assertEqual(set(prefix.to_dict()), {"schema_version", "project_hash", "series_id", "rows"})
        with self.assertRaises(ValueError):
            type(project).from_dict({**project.to_dict(), "target_means": prefix.rows[0]})
        self.assertEqual(fixture.plan(project, prefix).nominal_durations, prefix.rows[0])
        self.assertEqual(prefix.h, 1)

    def test_bad_durations_graphs_and_queues_are_rejected(self):
        fixture = two_worker_fixture()
        plan, project = fixture.base, fixture.project
        for row in ((1, 2, 2, 2, 1, 0), (0, 0, 2, 2, 1, 0), (0, 2.0, 2, 2, 1, 0),
                    (0, 2, 2, 2, True, 0), (0, 2, 2, 2, 1, 1)):
            with self.subTest(row=row), self.assertRaises(ValueError):
                project.duration_row(row)
        with self.assertRaises(ValueError):
            replace(project, edges=(*project.edges, (3, 1)))
        with self.assertRaises(ValueError):
            replace(plan, worker_orders=((0, 1, 3, 5), (2, 2)))
        with self.assertRaises(ValueError):
            replace(plan, starts=(0, 0, 0, 2, 1, 4)).validate(project)
        with self.assertRaises(ValueError):
            replace(plan, buffers=(0, 0, 0, 0, 2, 0))
        restricted = replace(project, eligible_workers=((0,),) * project.n_jobs)
        with self.assertRaisesRegex(ValueError, "ineligible"):
            replace(plan, project_hash=restricted.project_hash).validate(restricted)

    def test_commit_before_first_reveal_and_keep_phase_and_counts_distinct(self):
        fixture = two_worker_fixture()
        prefix, plan, record = fixture.prefix, fixture.base, fixture.deployment
        self.assertEqual((record.current_history, record.release_index, record.next_observation_index), (1, 1, 2))
        self.assertEqual((record.plan_hash, record.prefix_id), (plan.plan_hash, prefix.prefix_id))
        self.assertEqual(record.learner.completed_episodes, 0)
        self.assertIsNone(record.learner.last_trained_history)
        self.assertEqual(fixture.reference.phase, "pre_training")
        self.assertIsNone(fixture.reference.next_observation_index)
        learner = fixture.train(fixture.project, prefix)
        updated = ReleaseRecord.commit(prefix, plan, horizon=2, method_id="adaptive",
                                       kind="deployment", phase="post_training", learner=learner)
        self.assertEqual(updated.learner.last_trained_history, 1)
        self.assertEqual(updated.learner.completed_episodes, 1)
        with self.assertRaises(ValueError):
            replace(record, next_observation_index=3)
        with self.assertRaises(ValueError):
            replace(updated, learner=replace(learner, last_trained_history=2))
        row = RevealedObservation(prefix.series_id, 2, (0, 2, 4, 2, 1, 0))
        extended = prefix.reveal(row)
        self.assertEqual((prefix.h, extended.h, record.current_history), (1, 2, 1))
        with self.assertRaises(ValueError):
            extended.reveal(row)
        prospective = ReleaseRecord.commit(extended, plan, horizon=2, method_id="frozen",
                                           kind="prospective", phase="inference", learner=record.learner,
                                           built_from=prefix)
        self.assertIsNone(prospective.next_observation_index)
        self.assertEqual(prospective.plan_built_prefix_id, prefix.prefix_id)
        self.assertEqual(prospective.plan_hash, record.plan_hash)

    def test_worker_only_edge_and_movable_buffer(self):
        fixture = two_worker_fixture()
        realized = np.array([[0, 2, 4, 2, 1, 0]])
        base = evaluate_execution_schedule(legacy_schedule(fixture.project, fixture.base), realized)
        moved = evaluate_execution_schedule(legacy_schedule(fixture.project, fixture.moved), realized)
        self.assertEqual(base.expected_start_delays, (0, 0, 0, 2, 1, 2))
        self.assertEqual(moved.expected_start_delays, (0, 0, 0, 1, 2, 1))
        self.assertEqual((sum(fixture.base.buffers), sum(fixture.moved.buffers)), (1, 1))
        self.assertEqual((base.makespan, moved.makespan), (4, 5))

    def test_diamond_exact_cost_and_immutable_carry_forward(self):
        fixture = diamond_fixture()
        plan, prefix = fixture.plan, fixture.prefix
        before = (plan.plan_hash, plan.starts, plan.nominal_durations, plan.planned_length)
        score = fixture.score(fixture.project, plan, fixture.bank)
        self.assertEqual((prefix.h, score.scenario_count), (1, 2))
        self.assertEqual((score.planned_length, score.mean_start_delay, score.cost), (4, 1, 5))
        schedule = legacy_schedule(fixture.project, plan)
        for row, starts in zip(fixture.held_out_rows, fixture.actual_starts):
            evaluation = evaluate_execution_schedule(schedule, np.array([row]))
            self.assertEqual(evaluation.expected_start_delays, tuple(a - s for a, s in zip(starts, plan.starts)))
        advanced = prefix.reveal(RevealedObservation(prefix.series_id, 2, fixture.held_out_rows[1]))
        self.assertNotEqual(advanced.prefix_id, prefix.prefix_id)
        self.assertNotEqual(advanced.rows[1], plan.nominal_durations)
        for rows in (fixture.held_out_rows, fixture.held_out_rows[::-1]):
            evaluation = evaluate_execution_schedule(schedule, np.array(rows))
            self.assertEqual((evaluation.makespan, evaluation.mean_start_delay), (4, 1))
        self.assertEqual(before, (plan.plan_hash, plan.starts, plan.nominal_durations, plan.planned_length))
        empirical = ScenarioBankRef.from_rows(fixture.project, prefix.rows,
                                             purpose="empirical_reward", source_id=prefix.prefix_id)
        training = ScoreRecord.for_bank(fixture.project, plan, empirical,
                                        evaluator_version="fixture-v1", mean_start_delay=0)
        self.assertEqual(training.cost, 4)
        with self.assertRaises(ValueError):
            replace(fixture.bank, purpose="realized", observation_index=2)


class ManifestTests(unittest.TestCase):
    def test_default_cohort_and_integer_checkpoints(self):
        manifest = load_manifest()
        self.assertEqual(manifest.graphs_by_size, ((400, 1),))
        self.assertEqual((manifest.max_history, len(manifest.cases())), (1023, 4))
        self.assertEqual((manifest.reward_scenarios, manifest.held_out_scenarios), (1_000, 1_000_000))
        self.assertEqual(manifest.checkpoints, (1, 3, 7, 15, 31, 63, 127, 255, 511, 1023))
        self.assertEqual(training_checkpoints(8), (1, 3, 7))
        self.assertEqual(training_checkpoints(1 << 70)[-1], (1 << 70) - 1)
        with self.assertRaises(ValueError):
            training_checkpoints(0)

    def test_size_count_and_law_order_changes_preserve_existing_identities(self):
        data = json.loads(DEFAULT_MANIFEST.read_text(encoding="utf-8"))
        old = CohortManifest.from_dict(data)
        data["graphs_by_size"] = {"400": 2, "120": 1}
        data["graph_settings_by_size"]["120"] = {**data["graph_settings_by_size"]["400"], "n_workers": 8}
        data["laws"].reverse()
        expanded = CohortManifest.from_dict(data)
        self.assertEqual(len(expanded.cases()), 12)
        new = {case.case_id: case for case in expanded.cases()}
        for case in old.cases():
            self.assertEqual(new[case.case_id], case)
            self.assertEqual(new[case.case_id].series_id(0), case.series_id(0))
            self.assertEqual(new[case.case_id].seed_for("physical", 0), case.seed_for("physical", 0))
        self.assertEqual(len({case.graph.seed_for("target-means") for case in old.cases()}), 1)
        self.assertEqual(len({case.seed_for("held-out") for case in old.cases()}), 4)
        self.assertNotEqual(old.cases()[0].seed_for("held-out"), old.cases()[0].seed_for("physical", 0))
