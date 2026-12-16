"""Shared rollout, single-head reductions and exact joint checkpoint resume."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch

from rl.policy_factory import state_fingerprint
from rl.training_checkpoint import _digest
from srl.cpaior.assignment_srl import AssignmentSRL
from srl.cpaior.baselines import FrozenCOAML
from srl.cpaior.buffer_ppo import BufferPPO
from srl.cpaior.fixtures import diamond_fixture
from srl.cpaior.history import EmpiricalHistory
from srl.cpaior.joint_fixture import fixture_manifest
from srl.cpaior.joint_srl_ppo import JointSRLPPO
from srl.cpaior.protocol import RevealedObservation


class JointTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)

    def fixture(self):
        fixture = diamond_fixture()
        self.manifest = fixture_manifest()
        self.options = dict(case_id="joint-fixture", series_id=fixture.prefix.series_id, seed=8)
        history = EmpiricalHistory.from_prefix(fixture.project, fixture.prefix)
        return fixture, history

    def test_single_head_reductions_match_standalone(self):
        fixture, history = self.fixture()
        for mode, single_cls in (("assignment_only", AssignmentSRL), ("buffer_only", BufferPPO)):
            with self.subTest(mode=mode):
                joint = JointSRLPPO(self.manifest, **self.options, mode=mode)
                single = single_cls(self.manifest, **self.options)
                self.assertEqual(joint.build(fixture.project, history).plan.plan_hash,
                                 single.build(fixture.project, history).plan.plan_hash)
                controlled = joint.train_checkpoint(fixture.project, history, 1)
                direct = single.train_checkpoint(fixture.project, history, 1)
                expected = [{k: v for k, v in row.items() if k != "seconds"} for row in direct["episodes"]]
                self.assertEqual([{k: v for k, v in row.items() if k != "seconds"}
                                  for row in controlled["episodes"]], expected)
                self.assertEqual(joint.build(fixture.project, history).plan, single.build(fixture.project, history).plan)
                self.assertEqual(joint.completed_episodes, 1)
                if mode == "assignment_only":
                    self.assertEqual(joint.assignment.actor_learner.update_count, single.actor_learner.update_count)
                    self.assertEqual(joint.buffer.optimizer_updates, 0)
                else:
                    self.assertEqual(joint.buffer.optimizer_updates, single.optimizer_updates)
                    self.assertEqual(joint.assignment.actor_learner.update_count, 0)

    def test_shared_rewards_order_and_exact_checkpoint_resume(self):
        fixture, history = self.fixture()
        project = fixture.project
        live = JointSRLPPO(self.manifest, **self.options)
        self.assertEqual(live.build(project, history).plan, FrozenCOAML().build(project, history).plan)
        with self.assertRaisesRegex(ValueError, "cap"):
            live.train_checkpoint(project, history, 501)
        ppo_policy = live.buffer.buffer_policy
        initial_buffer = state_fingerprint(ppo_policy.state_dict())
        original_optimize = live.buffer._optimize
        original_collect = live._collect_episode

        def collect(*args):
            episode, steps, plan, cost, total = original_collect(*args)
            self.assertEqual(episode.rewards, [step.reward for step in steps])
            self.assertEqual(live.assignment.actor_learner.update_count, 0)
            return episode, steps, plan, cost, total

        def optimize(*args, **kwargs):
            self.assertGreater(live.assignment.actor_learner.update_count, 0)
            self.assertEqual(state_fingerprint(ppo_policy.state_dict()), initial_buffer)
            return original_optimize(*args, **kwargs)

        with TemporaryDirectory() as directory:
            output = Path(directory)
            with (patch.object(live, "_collect_episode", side_effect=collect),
                  patch.object(live.buffer, "_optimize", side_effect=optimize)):
                first = live.train_checkpoint(project, history, 2, output=output, include_actions=True)
            self.assertEqual(first["shared_episodes"], 2)
            self.assertEqual(first["initial_ratio_max_error"], 0)
            self.assertGreater(first["extra_candidate_evaluations"], 0)
            self.assertEqual(first["decisions"], sum(row["construction_steps"] for row in first["episodes"]))
            self.assertEqual(len(live.assignment._replay), 0)
            self.assertTrue((output / "episodes.png").exists())
            resumed = JointSRLPPO(self.manifest, **self.options)
            self.assertEqual(resumed.restore_checkpoint(output / "history-1.pt"), live.learner_record)
            self.assertEqual(_digest(resumed._state()), _digest(live._state()))
            wrong_series = JointSRLPPO(self.manifest, **{**self.options, "series_id": "other"})
            with self.assertRaisesRegex(ValueError, "series or training"):
                wrong_series.restore_checkpoint(output / "history-1.pt")
            counts = (live.assignment.actor_learner.update_count, live.buffer.optimizer_updates)
            history.advance(RevealedObservation(history.prefix.series_id, 2, fixture.held_out_rows[1]))
            self.assertEqual(live.build(project, history).plan.nominal_durations[1], 4)
            self.assertEqual((live.assignment.actor_learner.update_count, live.buffer.optimizer_updates), counts)
            with self.assertRaisesRegex(ValueError, "checkpoint"):
                live.train_checkpoint(project, history, 1)
            history.advance(RevealedObservation(history.prefix.series_id, 3, fixture.held_out_rows[0]))
            expected = live.train_checkpoint(project, history, 2, include_actions=True)
            continued = resumed.train_checkpoint(project, history, 2, include_actions=True)
            for report in (expected, continued):
                del report["timing"], report["seconds"]
                for episode in report["episodes"]:
                    del episode["collection_seconds"]
            self.assertEqual(expected, continued)
            self.assertEqual(_digest(resumed._state()), _digest(live._state()))
            self.assertEqual(resumed.build(project, history).plan, live.build(project, history).plan)
            self.assertEqual(resumed.completed_episodes, 4)
            self.assertEqual(history.h, 3)
