"""Checkpoint, five-step target and policy ownership checks for CPAIOR SRL."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import torch

from rl.actor_learning import ActorTargets, actor_surrogate, softmax_matching_target
from rl.critic_learning import compute_n_step_targets
from rl.policy_factory import state_fingerprint
from rl.stochastic_instances import ObservableInstance
from srl.cpaior.assignment_fixture import fixture_manifest
from srl.cpaior.assignment_srl import AssignmentSRL, monitoring_bank
from srl.cpaior.baselines import FrozenCOAML
from srl.cpaior.fixtures import diamond_fixture
from srl.cpaior.history import EmpiricalHistory
from srl.cpaior.manifest import AssignmentSettings, load_manifest
from srl.cpaior.protocol import ObservationPrefix, PublicProject, RevealedObservation
from srl.large_scale_coaml.replay import make_batch


class AssignmentSRLTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)

    def learner(self, series_id):
        return AssignmentSRL(fixture_manifest(), case_id="fixture", series_id=series_id, seed=7)

    def test_five_step_target_bootstraps_only_nonterminal_successors(self):
        n = 8
        project = PublicProject("td-chain", 1, tuple(zip(range(n - 1), range(1, n))), ((0,),) * n)
        row = (0, *(2,) * (n - 2), 0)
        prefix = ObservationPrefix.start(project, RevealedObservation("td-fixture", 1, row))
        history = EmpiricalHistory.from_prefix(project, prefix)
        learner = self.learner(prefix.series_id)
        observed = ObservableInstance(prefix.prefix_id, project.project_hash, "development",
                                      history.to_problem(), np.asarray(prefix.rows, dtype=np.int64))
        bank = history.sample_bank(seed=0, scenario_count=12)
        episode, _ = learner._collect(project, history, observed, bank)
        self.assertEqual(len(episode.states), 7)
        batch = make_batch([(episode, 0), (episode, 2), (episode, 5)], horizon=5)
        self.assertEqual(batch.horizons.tolist(), [5, 5, 2])
        self.assertEqual(batch.bootstrap_indices.tolist(), [0])
        base = [sum(episode.rewards[:5]), sum(episode.rewards[2:]), sum(episode.rewards[5:])]
        torch.testing.assert_close(batch.reward_sums, torch.tensor(base))
        target = learner.critic_learner.target
        with patch.object(target, "forward", return_value=torch.tensor([2.0])) as forward:
            got = compute_n_step_targets(batch, target, learner.actor, learner.buffer_policy)
        forward.assert_called_once()
        torch.testing.assert_close(got, torch.tensor([base[0] + 2.0, *base[1:]]))
        self.assertEqual(make_batch([(episode, 0)]).horizons.tolist(), [3])

    def test_preferred_matching_logit_increases(self):
        candidates = torch.tensor([[1, 0], [0, 1]])
        preferred, weights = softmax_matching_target(candidates, torch.tensor([1.0, 0.0]))
        scores = torch.nn.Parameter(torch.zeros(2))
        optimizer = torch.optim.SGD([scores], lr=0.1)
        target = ActorTargets(preferred, torch.tensor([0.5, 0.5]), (candidates,),
                              torch.tensor([[1.0, 0.0]]), weights[None], torch.zeros(2))
        actor_surrogate(scores, target, 1).backward()
        optimizer.step()
        self.assertGreater(scores[0].item(), 0)
        self.assertLess(scores[1].item(), 0)

    def test_checkpoint_trace_prefix_refresh_and_independent_reset(self):
        fixture = diamond_fixture()
        project, prefix = fixture.project, fixture.prefix
        history = EmpiricalHistory.from_prefix(project, prefix)
        learner = self.learner(prefix.series_id)
        frozen = FrozenCOAML().build(project, history)
        self.assertEqual(learner.build(project, history).plan.plan_hash, frozen.plan.plan_hash)
        self.assertIsNone(learner.learner_record.last_trained_history)
        buffer_hash = state_fingerprint(learner.buffer_policy.model.state_dict())
        self.assertEqual(load_manifest().assignment_srl.episode_cap, 500)
        with self.assertRaisesRegex(ValueError, "cap"):
            learner.train_checkpoint(project, history, 501)
        with self.assertRaises(ValueError):
            AssignmentSettings(episode_cap=501)
        with TemporaryDirectory() as directory:
            output = Path(directory)
            first = learner.train_checkpoint(project, history, 2, output=output, diagnose_ranking=True)
            self.assertEqual(first["td_horizon"], 5)
            self.assertEqual(first["frozen_buffer_hash"], buffer_hash)
            self.assertEqual(first["ranking"]["candidate_completions"], 2)
            self.assertEqual(learner.learner_record.completed_episodes, 2)
            self.assertEqual(learner.learner_record.last_trained_history, 1)
            self.assertEqual(history.h, 1)
            self.assertTrue((output / "episodes.png").exists())
            self.assertEqual(json.loads((output / "history-1.json").read_bytes()), first)
            self.assertEqual({ep["monitoring_bank_id"] for ep in first["episodes"]},
                             {monitoring_bank(history, fixture_manifest()).ref.bank_id})
            for ep in first["episodes"]:
                self.assertNotEqual(ep["monitoring_bank_id"], ep["bank_id"])
                self.assertAlmostEqual(ep["scaled_return"], -ep["empirical_cost"] / 100)
                self.assertEqual(ep["construction_steps"], len(ep["step_rewards"]))
                self.assertEqual(ep["prefix_id"], prefix.prefix_id)
                self.assertIsNotNone(ep["actor"])
            repeat = self.learner(prefix.series_id).train_checkpoint(project, history, 2, diagnose_ranking=True)
            for actual, reproduced in zip(first["episodes"], repeat["episodes"]):
                self.assertEqual({key: value for key, value in actual.items() if key != "seconds"},
                                 {key: value for key, value in reproduced.items() if key != "seconds"})
            with self.assertRaisesRegex(ValueError, "checkpoint"):
                learner.train_checkpoint(project, history, 1)
            actor_optimizer = learner.actor_learner.optimizer
            critic_optimizer = learner.critic_learner.optimizer
            previous_updates = (learner.actor_learner.update_count, learner.critic_learner.update_count)
            history.advance(RevealedObservation(prefix.series_id, 2, fixture.held_out_rows[1]))
            self.assertEqual(learner.build(project, history).plan.nominal_durations[1], 4)
            self.assertEqual((learner.actor_learner.update_count, learner.critic_learner.update_count), previous_updates)
            with self.assertRaisesRegex(ValueError, "checkpoint"):
                learner.train_checkpoint(project, history, 1)
            history.advance(RevealedObservation(prefix.series_id, 3, fixture.held_out_rows[0]))
            learner.train_checkpoint(project, history, 1, output=output)
            self.assertEqual(learner.learner_record.completed_episodes, 3)
            self.assertEqual(learner.learner_record.last_trained_history, 3)
            self.assertIs(learner.actor_learner.optimizer, actor_optimizer)
            self.assertIs(learner.critic_learner.optimizer, critic_optimizer)
            self.assertEqual({episode.instance_id for episode, _ in learner._replay}, {history.prefix.prefix_id})
            self.assertEqual(state_fingerprint(learner.buffer_policy.model.state_dict()), buffer_hash)
        independent = self.learner("other-series")
        self.assertEqual(independent.completed_episodes, 0)
        self.assertEqual(independent.actor_learner.update_count, 0)
        with self.assertRaisesRegex(ValueError, "independent series"):
            independent.build(project, history)
