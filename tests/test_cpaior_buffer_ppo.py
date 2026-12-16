"""Masked PPO, frozen assignment and checkpoint behavior on a tiny project."""

from dataclasses import replace
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch

from rl.actor import _score_and_value
from rl.policy_factory import state_fingerprint
from rl.scheduling_env import SchedulingEnv
from srl.cpaior.assignment_srl import episode_reward_bank, monitoring_bank
from srl.cpaior.baselines import FrozenCOAML
from srl.cpaior.buffer_fixture import fixture_manifest
from srl.cpaior.buffer_ppo import BufferPPO, PPOStep, episode_advantages, joint_log_probability
from srl.cpaior.fixtures import diamond_fixture
from srl.cpaior.history import EmpiricalHistory
from srl.cpaior.manifest import BufferPPOSettings
from srl.cpaior.protocol import RevealedObservation


class BufferPPOTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)

    def fixture(self):
        fixture = diamond_fixture()
        manifest = fixture_manifest()
        history = EmpiricalHistory.from_prefix(fixture.project, fixture.prefix)
        learner = BufferPPO(manifest, case_id="fixture", series_id=fixture.prefix.series_id, seed=7)
        return fixture, history, learner

    def test_masked_joint_probability_and_terminal_bootstrap(self):
        fixture, history, learner = self.fixture()
        graph = SchedulingEnv().reset(history.to_problem())
        mask = torch.tensor([True, True])
        bits = torch.tensor([1, 0])
        logits = torch.tensor([math.log(3), 0.0])
        expected = math.log(0.75 * 0.5)
        self.assertAlmostEqual(float(joint_log_probability(logits, bits)), expected, places=6)
        first = PPOStep(graph, mask, bits, expected, 1.0, -2.0, False, fixture.prefix.prefix_id, "v0")
        terminal = replace(first, reward=-3.0, old_value=4.0, done=True)
        advantages, returns = episode_advantages([first, terminal], 0.95)
        self.assertAlmostEqual(advantages[0], 1 - 0.95 * 7)
        self.assertEqual((advantages[-1], returns[-1]), (-7.0, -3.0))
        with patch.object(learner.buffer_policy, "selected_parameters",
                          return_value=(logits, torch.tensor(0.0))):
            valid = replace(first, matching=torch.tensor([True, False, True]),
                            buffers=torch.tensor([1, 0, 0]))
            self.assertAlmostEqual(float(learner.buffer_policy.evaluate(valid)[0]), expected, places=6)
            with self.assertRaisesRegex(ValueError, "outside the matching"):
                learner.buffer_policy.evaluate(replace(valid, buffers=torch.tensor([1, 1, 0])))

    def test_zero_update_greedy_identity_and_threshold_tie(self):
        fixture, history, learner = self.fixture()
        frozen = FrozenCOAML()
        self.assertEqual(learner.build(fixture.project, history).plan.plan_hash,
                         frozen.build(fixture.project, history).plan.plan_hash)

        def ties(model, graph):
            scores, predictions = _score_and_value(model, graph)
            return scores, torch.full_like(predictions, 0.5)

        with (
            patch("rl.actor._score_and_value", side_effect=ties),
            patch("srl.cpaior.buffer_ppo._score_and_value", side_effect=ties),
        ):
            plan = learner.build(fixture.project, history).plan
            self.assertEqual(sum(plan.buffers), 0)
            self.assertEqual(plan.plan_hash, frozen.build(fixture.project, history).plan.plan_hash)

    def test_early_sampled_buffer_changes_next_frozen_matcher_input(self):
        fixture, history, learner = self.fixture()
        bank = episode_reward_bank(history, learner.manifest, 1)
        graphs = []
        original = learner.actor.edge_scores

        def observe(graph):
            graphs.append(graph.x.detach().clone())
            return original(graph)

        plans, second_graphs = [], []
        for first_bit in (0, 1):
            graphs.clear()

            def sample(graph, mask, rng):
                bits = torch.zeros_like(mask, dtype=torch.long)
                if len(graphs) == 1:
                    bits[mask] = first_bit
                return bits, 0.0, 0.0

            with (
                patch.object(learner.actor, "edge_scores", side_effect=observe),
                patch.object(learner.buffer_policy, "sample", side_effect=sample),
            ):
                steps, plan, _, _ = learner._collect(fixture.project, history, history.to_problem(), bank,
                                                     fixture.prefix.prefix_id, "controlled")
            self.assertEqual(len(graphs), len(steps))
            plans.append(plan)
            second_graphs.append(graphs[1])
        self.assertEqual(plans[1].starts[1] - plans[0].starts[1], 1)
        self.assertFalse(torch.equal(*second_graphs))

    def test_on_policy_checkpoint_updates_and_prefix_refresh(self):
        fixture, history, learner = self.fixture()
        actor_before = state_fingerprint(learner.actor.model.state_dict())
        buffer_before = state_fingerprint(learner.buffer_policy.state_dict())
        optimizer = learner.optimizer
        with self.assertRaisesRegex(ValueError, "cap"):
            learner.train_checkpoint(fixture.project, history, 501)
        with self.assertRaises(ValueError):
            BufferPPOSettings(episode_cap=501)
        with TemporaryDirectory() as directory:
            output = Path(directory)
            first = learner.train_checkpoint(fixture.project, history, 2, output=output, include_actions=True)
            self.assertLessEqual(first["initial_ratio_max_error"], 1e-6)
            self.assertTrue((output / "episodes.png").exists())
            self.assertEqual(json.loads((output / "history-1.json").read_bytes()), first)
            self.assertEqual(first["decisions"], sum(ep["construction_steps"] for ep in first["episodes"]))
            for episode in first["episodes"]:
                self.assertEqual(episode["policy_version"], first["behavior_version"])
                self.assertAlmostEqual(episode["scaled_return"], -episode["empirical_cost"] / 100)
                self.assertEqual(episode["monitoring_bank_id"], monitoring_bank(history, learner.manifest).ref.bank_id)
                self.assertNotEqual(episode["monitoring_bank_id"], episode["bank_id"])
                self.assertTrue(episode["actions"][-1]["done"])
                for action in episode["actions"]:
                    self.assertTrue(all(bit == 0 for bit, selected in
                                        zip(action["buffers"], action["matching"]) if not selected))
            self.assertEqual(sum(update["decisions"] for update in first["updates"]),
                             first["decisions"] * learner.settings.epochs)
            self.assertNotEqual(state_fingerprint(learner.buffer_policy.state_dict()), buffer_before)
            self.assertTrue(all(parameter.grad is None for parameter in learner.actor.parameters()))
            self.assertEqual(state_fingerprint(learner.actor.model.state_dict()), actor_before)
            before_updates = learner.optimizer_updates
            history.advance(RevealedObservation(fixture.prefix.series_id, 2, fixture.held_out_rows[1]))
            self.assertEqual(learner.build(fixture.project, history).plan.nominal_durations[1], 4)
            self.assertEqual(learner.optimizer_updates, before_updates)
            with self.assertRaisesRegex(ValueError, "checkpoint"):
                learner.train_checkpoint(fixture.project, history, 1)
            history.advance(RevealedObservation(fixture.prefix.series_id, 3, fixture.held_out_rows[0]))
            second = learner.train_checkpoint(fixture.project, history, 1, output=output)
            self.assertNotEqual(second["behavior_version"], first["behavior_version"])
            self.assertNotEqual(second["prefix_id"], first["prefix_id"])
            self.assertEqual(learner.learner_record.completed_episodes, 3)
            self.assertEqual(learner.learner_record.last_trained_history, 3)
            self.assertIs(learner.optimizer, optimizer)
            self.assertEqual(state_fingerprint(learner.actor.model.state_dict()), actor_before)
