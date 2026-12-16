"""Objective, temporal, action, leakage and persistence integrity for COAML-200."""

from copy import deepcopy
from dataclasses import replace
import json
from pathlib import Path
import random
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from lib.schedule import Schedule
from rl.actor_learning import ActorLearner
from rl.critic import build_critic
from rl.critic_learning import make_target_critic
from rl.policy_factory import build_policy
from rl.rewards import evaluate_execution_schedule
from rl.state_batching import batch_graph_states
from rl.training_checkpoint import _digest
from tests.test_srl_rewards import make_problem, make_schedule
from tests.test_srl_replay_buffer import episode_fixture
from tests.test_srl_policy_factory import write_checkpoint
from tests.test_srl_stochastic_instances import InstanceFixture
from tests.test_srl_critic_learning import constant_q
from srl.large_scale_coaml.common import Config, ARMS, publish_tensors, read_tensors
from srl.large_scale_coaml.rewards import (decompose_rewards, right_shift_starts, prefix_cost,
    scenario_objectives, remaining_targets)
from srl.large_scale_coaml.replay import EpisodeRecord, EpisodeReplay, make_batch
from srl.large_scale_coaml.learning import bank_components, BalancedCriticLearner, td3_targets
from srl.large_scale_coaml.banks import collect_bank, BankPool, worker_reassignments
from srl.large_scale_coaml.trainer import collect_episode
from srl.large_scale_coaml.evaluation import cluster_summary


def indexed_episode(length=5, identifier=1):
    transitions = episode_fixture(max(4, length+1), 2)[-length:]
    return EpisodeRecord(identifier, transitions[0].state.instance_id, transitions[0].state.n_jobs, 0,
        [t.state for t in transitions], [t.action for t in transitions], [t.buffers for t in transitions],
        [float(i+1) for i in range(length)],
        [t.state.pair_job_ids[t.action.bool()].tolist() for t in transitions], [0.]*(length+1), {}).validate()


class DenseRewardTests(unittest.TestCase):
    def test_hand_computed_increments_and_zero_duration_sink(self):
        problem = make_problem((0, 1, 2, 0), workers=2,
            edges=[(0, 1), (0, 2), (1, 3), (2, 3)])
        schedule = make_schedule(problem, [(0, 0, 0), (0, 1, 0), (1, 2, 0), (0, 3, 2)])
        bank = np.array([[0, 5, 2, 0], [0, 0, 4, 0]], dtype=np.int64)
        evaluation = evaluate_execution_schedule(schedule, bank)
        rewards, costs = decompose_rewards(schedule, evaluation, [[1], [2], [3]])
        np.testing.assert_allclose(costs, [0., 1., 2., 2.625], rtol=0, atol=1e-12)
        np.testing.assert_allclose(rewards, [-.01, -.01, -.00625], rtol=0, atol=1e-12)
        sparse, _ = decompose_rewards(schedule, evaluation, [[1], [2], [3]], "sparse")
        self.assertEqual(sparse[:-1], [0., 0.])
        self.assertAlmostEqual(sum(sparse), sum(rewards), places=14)
        self.assertNotEqual(rewards[-1], -costs[-1]/100)
        np.testing.assert_allclose(scenario_objectives(schedule, bank), [2.75, 2.5])

    def test_many_projects_banks_increments_and_prefix_invariance(self):
        rng = np.random.default_rng(74)
        for example in range(40):
            n = 4+example % 7
            durations = [0]+rng.integers(0, 8, size=n-2).tolist()+[0]
            if max(durations) == 0:
                durations[1] = 1
            problem = make_problem(tuple(durations), workers=3,
                edges=[(0, j) for j in range(1, n-1)]+[(j, n-1) for j in range(1, n-1)])
            schedule = Schedule(problem)
            schedule.schedule_job(0, 0, 0)
            prefixes = [deepcopy(schedule)]
            order = rng.permutation(np.arange(1, n-1)).tolist()+[n-1]
            for j in order:
                w = int(rng.integers(3))
                sequence = schedule.get_execution_orders()[w]
                tail = schedule.get_scheduled_end_time(sequence[-1]) if sequence else 0
                st = max(schedule.get_first_possible_st_t(w, j), tail)+int(rng.integers(2))
                schedule.schedule_job(w, j, st)
                prefixes.append(deepcopy(schedule))
            for seed in range(4):
                bank = rng.integers(0, 21, size=(7+seed*5, n), dtype=np.int64)
                bank[:, [0, -1]] = 0
                evaluation = evaluate_execution_schedule(schedule, bank)
                rewards, costs = decompose_rewards(schedule, evaluation, [[j] for j in order])
                self.assertLess(abs(sum(rewards)+(evaluation.makespan+evaluation.mean_start_delay)/100), 1e-10)
                actual = right_shift_starts(schedule, bank)
                for t, prefix in enumerate(prefixes):
                    jobs = sorted(prefix.get_scheduled())
                    partial = right_shift_starts(prefix, bank, partial=True)
                    np.testing.assert_array_equal(partial[:, jobs], actual[:, jobs])
                    self.assertAlmostEqual(float(prefix_cost(prefix, bank).mean()), costs[t], places=11)
                    if t:
                        self.assertAlmostEqual(rewards[t-1], -(costs[t]-costs[t-1])/100, places=13)

    def test_reward_trace_rejects_missing_or_duplicate_jobs(self):
        schedule = make_schedule(make_problem((0, 1, 0)))
        evaluation = evaluate_execution_schedule(schedule, np.array([[0, 2, 0]]))
        for trace in ([[1]], [[1], [1], [2]], [[0], [1], [2]], [[1, 1], [2]]):
            with self.assertRaises(ValueError):
                decompose_rewards(schedule, evaluation, trace)

    def test_remaining_returns_use_candidate_bank_prefix(self):
        j = np.array([[20., 24.], [22., 26.]])
        prefix = np.array([8., 10.])
        np.testing.assert_allclose(remaining_targets(j, prefix, "dense"), [[-.12, -.14], [-.14, -.16]])
        np.testing.assert_allclose(remaining_targets(j, prefix, "sparse"), -j/100)


class TemporalAndLossTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(1)
        cls.temporary = tempfile.TemporaryDirectory(prefix="coaml200_tests_")
        cls.source = write_checkpoint(Path(cls.temporary.name)/"tiny.pth")

    @classmethod
    def tearDownClass(cls):
        cls.temporary.cleanup()
        torch.set_num_threads(cls.threads)

    def setUp(self):
        self.policy = build_policy("coaml", "pretrained", 0, checkpoint_path=self.source)

    def test_horizons_one_to_five_and_no_terminal_bootstrap(self):
        critic = build_critic(2)
        constant_q(critic, 7.)
        target = make_target_critic(critic)
        for length in range(1, 6):
            episode = indexed_episode(length)
            batch = make_batch([(episode, t) for t in range(length)])
            result = td3_targets(batch, target, self.policy.actor, self.policy.buffer_policy)
            expected = [sum(episode.rewards[t:t+3])+(7 if t+3 < length else 0) for t in range(length)]
            torch.testing.assert_close(result, torch.tensor(expected))
            self.assertFalse(result.requires_grad)
            self.assertEqual(batch.bootstrap_indices.tolist(), list(range(max(0, length-3))))

    def test_episode_adjacency_not_minibatch_order(self):
        a, b = indexed_episode(5, 1), indexed_episode(4, 2)
        b.rewards = [100., 200., 300., 400.]
        batch = make_batch([(a, 2), (b, 0), (a, 4), (b, 3)])
        torch.testing.assert_close(batch.reward_sums, torch.tensor([12., 600., 5., 400.]))
        self.assertEqual(batch.bootstrap_indices.tolist(), [1])
        self.assertEqual(batch.references, [(1, a.instance_id, 2), (2, b.instance_id, 0), (1, a.instance_id, 4), (2, b.instance_id, 3)])

    def test_bootstrap_decodes_current_policy_once(self):
        episode = indexed_episode(5)
        target = make_target_critic(build_critic(0))
        from srl.large_scale_coaml import learning
        real = learning.decode_next_actions
        with patch.object(learning, "decode_next_actions", wraps=real) as decode:
            td3_targets(make_batch([(episode, 0), (episode, 4)]), target, self.policy.actor, self.policy.buffer_policy)
            self.assertEqual(decode.call_count, 1)
        with patch.object(learning, "decode_next_actions", side_effect=AssertionError("terminal decoded")):
            td3_targets(make_batch([(episode, 4)]), target, self.policy.actor, self.policy.buffer_policy)

    def test_balanced_loss_matches_hand_values_and_shift_invariance(self):
        q = torch.tensor([1., 3., 5.], requires_grad=True)
        y = torch.tensor([2., 2., 8.])
        anchor, gap, weighted = bank_components(q, y, .5, .2)
        self.assertAlmostEqual(float(anchor.detach()), 1.)
        self.assertAlmostEqual(float(gap.detach()), 8/3, places=5)
        self.assertAlmostEqual(float(weighted.detach()), .2*(8/3)/.25, places=5)
        _, other_gap, _ = bank_components(q+7, y+19, .5, .2)
        torch.testing.assert_close(gap, other_gap)
        anchor.backward(retain_graph=True)
        torch.testing.assert_close(q.grad, torch.full((3,), -2/3))
        with self.assertRaises(ValueError):
            bank_components(q, y.requires_grad_(), .5, .2)

    def test_standard_td_control_and_polyak_after_optimizer(self):
        config = Config(device="cpu", batch_size=2)
        critic = build_critic(8)
        before = deepcopy(critic.state_dict())
        learner = BalancedCriticLearner(critic, self.policy.actor, self.policy.buffer_policy, config, .01, .001)
        batch = make_batch([(indexed_episode(5), 0), (indexed_episode(5), 4)])
        expected = (critic(batch.states)-td3_targets(batch, learner.target, self.policy.actor, self.policy.buffer_policy)).square().mean()
        from srl.large_scale_coaml import learning
        real = learning.polyak_update
        with patch.object(learning, "polyak_update", wraps=real) as polyak:
            result = learner.update(batch)
            self.assertEqual(polyak.call_count, 1)
        self.assertAlmostEqual(result["loss"], float(expected.detach()), places=6)
        self.assertEqual(result["anchor_loss"], 0.)
        self.assertEqual(result["weighted_gap_loss"], 0.)
        for key, value in learner.target.state_dict().items():
            if value.is_floating_point():
                torch.testing.assert_close(value, before[key].lerp(critic.state_dict()[key], config.polyak), rtol=0, atol=0)
        self.assertTrue(all(not p.requires_grad and p.grad is None for p in learner.target.parameters()))
        self.assertTrue(all(p.grad is None for p in self.policy.actor.parameters()))
        self.assertTrue(all(p.grad is None for p in self.policy.buffer_policy.parameters()))

    def test_actor_updates_only_actor_and_uses_shared_samples(self):
        critic = build_critic(8)
        before = _digest(dict(critic.state_dict()))
        buffers = _digest(dict(self.policy.buffer_policy.state_dict()))
        actor = ActorLearner(self.policy.actor, critic, self.policy.buffer_policy,
            n_candidates=4, n_fy_samples=4, backward_noise=.1, fy_noise=.1, target_estimator="shared_samples")
        episode = indexed_episode(5)
        actor.update(batch_graph_states([episode.states[0], episode.states[1]]))
        self.assertEqual(before, _digest(dict(critic.state_dict())))
        self.assertEqual(buffers, _digest(dict(self.policy.buffer_policy.state_dict())))
        self.assertTrue(all(p.grad is None for p in critic.parameters()))
        self.assertTrue(all(p.grad is None for p in self.policy.buffer_policy.parameters()))
        self.assertTrue(any(p.grad is not None for p in self.policy.actor.parameters()))

    def test_episode_shard_roundtrip_and_tamper_detection(self):
        episode = indexed_episode(5)
        path = Path(self.temporary.name)/"episode.pt"
        publish_tensors(path, episode.payload())
        restored = EpisodeRecord.restore(read_tensors(path))
        self.assertEqual(_digest(episode.payload()), _digest(restored.payload()))
        self.assertEqual(episode.nbytes, restored.nbytes)
        with self.assertRaises(FileExistsError):
            publish_tensors(path, {"changed": True})
        with tempfile.TemporaryDirectory() as directory:
            path2 = Path(directory)/"bad.pt"
            torch.save({"version": "wrong", "sha256": "bad", "payload": {}}, path2)
            with self.assertRaises(ValueError):
                read_tensors(path2)

    def test_protected_project_replay_limits(self):
        episode = indexed_episode(5)
        # Only n_jobs 32/62 are sampled in production; storage validation is generic.
        replay = EpisodeReplay({episode.instance_id: episode.n_jobs}, 5, 1024**3, 0)
        replay.add(episode)
        newer = deepcopy(episode)
        newer.episode_id = 2
        self.assertEqual(replay.add(newer), [1])
        self.assertEqual(replay.entries, 5)
        insufficient = EpisodeReplay({episode.instance_id: episode.n_jobs}, 1, 1024**3, 0)
        with self.assertRaises(ValueError):
            insufficient.add(episode)
        self.assertEqual(insufficient.entries, 0)

    def test_configs_preserve_factorial_and_main_budget(self):
        config = Config()
        self.assertEqual(len(config.tasks), 12)
        self.assertEqual(ARMS, {"A": ("sparse", False), "B": ("dense", False), "C": ("sparse", True), "D": ("dense", True)})
        self.assertEqual(config.critic_warmup_updates+(config.episodes-200)*config.critic_updates_per_episode, 58600)
        for kwargs in ({"gamma": .99}, {"alpha": 2.}, {"reward_scale": 1.}, {"batch_size": 3}, {"actor_lr": float("nan")}):
            with self.assertRaises(ValueError):
                Config(**kwargs)


class CounterfactualTests(InstanceFixture):
    def setUp(self):
        super().setUp()
        self.threads = torch.get_num_threads()
        torch.set_num_threads(1)
        self.source_path = write_checkpoint(self.root/"source.pth")
        self.policy = build_policy("coaml", "pretrained", 0, self.source_path)
        self.observed, self.source = self.build()
        self.config = Config(device="cpu", bank_scenarios=32, bank_max_actions=4, bank_max_proposals=16)
        self.episode, _ = collect_episode(self.observed, self.source, self.policy, 1, 0, "dense", 16, 19)

    def tearDown(self):
        torch.set_num_threads(self.threads)
        super().tearDown()

    def bank(self, **kwargs):
        return collect_bank(self.observed, self.source, self.policy, self.episode,
            min(2, len(self.episode.states)-1), self.config, seed=17, bank_id="unit", **kwargs)

    def test_paired_labels_prefix_buffers_and_reproducibility(self):
        before = self.observed.to_dict()
        a, b = self.bank(), self.bank()
        self.assertEqual(_digest(a.payload()["actions"]), _digest(b.payload()["actions"]))
        torch.testing.assert_close(a.objectives, b.objectives, rtol=0, atol=0)
        torch.testing.assert_close(a.prefix_costs, b.prefix_costs, rtol=0, atol=0)
        expected = -(a.objectives.mean(1)-a.prefix_costs.mean())/100
        torch.testing.assert_close(a.targets("dense").double(), expected, rtol=1e-6, atol=1e-8)
        torch.testing.assert_close(a.targets("sparse").double(), -a.objectives.mean(1)/100, rtol=1e-6, atol=1e-8)
        self.assertEqual(a.provenance["n_scenarios"], 32)
        self.assertEqual(a.provenance["continuation_actor_sha256"], self.policy.fingerprints()["actor"])
        for control in a.buffers:
            torch.testing.assert_close(control, self.policy.buffer_policy.predict(a.state.actor))
        self.assertEqual(self.observed.to_dict(), before)
        self.assertNotIn("scenario", " ".join(a.state.actor.keys()))
        self.assertEqual(len(a.actions), len({tuple(action.tolist()) for action in a.actions}))

    def test_bank_age_and_validation_training_exclusion(self):
        bank = self.bank()
        pool = BankPool(4, 2, 0)
        pool.add(bank)
        self.assertEqual(pool.sample(2)[0].bank_id, bank.bank_id)
        with self.assertRaises(ValueError):
            pool.sample(3)
        heldout = deepcopy(bank)
        heldout.provenance["role"] = "validation"
        with self.assertRaises(ValueError):
            pool.add(heldout)

    def test_different_future_scenario_draws_do_not_enter_observation(self):
        a, _ = collect_episode(self.observed, self.source, self.policy, 1, 0, "dense", 16, 7)
        b, _ = collect_episode(self.observed, self.source, self.policy, 1, 0, "dense", 16, 8)
        self.assertEqual(_digest([s.actor.to_dict() for s in a.states]), _digest([s.actor.to_dict() for s in b.states]))
        self.assertEqual(_digest(a.actions), _digest(b.actions))
        self.assertNotEqual(a.provenance["scenario_bank_sha256"], b.provenance["scenario_bank_sha256"])

    def test_reused_scenarios_record_the_actual_index_without_generation_cost(self):
        from rl.duration_samplers import derive_seed
        bank = self.source.sample_execution(32, stream="reward", draw_index=901)
        result = self.bank(scenarios=bank, scenario_draw_index=901)
        self.assertEqual(result.provenance["scenario_draw_index"], 901)
        self.assertEqual(result.provenance["scenario_seed"], derive_seed(dict(self.source.stream_seeds)["reward"], "execution-bank", 901))
        self.assertEqual(result.provenance["calls"]["joint_scenarios_generated"], 0)
        self.assertEqual(result.provenance["calls"]["scenario_banks_generated"], 0)
        anonymous = self.bank(scenarios=bank)
        self.assertIsNone(anonymous.provenance["scenario_seed"])
        self.assertEqual(anonymous.provenance["scenario_stream"], "provided")


class PairedStatisticsTests(unittest.TestCase):
    def test_project_clusters_preserve_seed_pairing(self):
        rows = [{"instance_id": str(i), "n_jobs": 32 if i < 2 else 62, "seed": s,
            "J": 9., "C": 8., "D": 1., "baseline_J": 10., "delta_J": -1.}
            for i in range(4) for s in range(3)]
        summary = cluster_summary(rows, 100, 0)["all"]
        self.assertEqual(summary["projects"], 4)
        self.assertEqual(summary["delta_J_CI95"], [-1., -1.])
        self.assertEqual(summary["percent_improvement"], 10.)
        self.assertTrue(summary["supported_reduction"])


class ActualProtocolTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from rl.graph_dataset import PROJECT_ROOT
        from srl.large_scale_coaml.common import load_config
        from srl.large_scale_coaml.data import SelectedDataset
        cls.config = load_config()
        path = PROJECT_ROOT/cls.config.directory/"dataset/selection.json"
        if not path.exists():
            raise unittest.SkipTest("Prepare the isolated main selection for actual-project checks")
        cls.dataset = SelectedDataset(path)
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(1)
        cls.policy = build_policy("coaml", "pretrained", 0)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def test_actual_splits_counts_and_authoritative_relabel_rejection(self):
        from collections import Counter
        from srl.large_scale_coaml.data import SelectedDataset
        counts = Counter((r["split"], r["n_jobs"]) for r in self.dataset.rows.values())
        for size in (32, 62):
            self.assertEqual(counts[("train", size)], 100)
            self.assertEqual(counts[("validation", size)], 32)
            self.assertEqual(counts[("test", size)], 32)
        with self.assertRaises(ValueError):
            self.dataset.load(self.dataset.test_ids[0], role="train")
        with self.assertRaises(ValueError):
            self.dataset.load(self.dataset.validation_ids[0], role="train")
        value = deepcopy(self.dataset.value)
        next(r for r in value["records"] if r["split"] == "validation")["split"] = "train"
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/"selection.json"
            path.write_text(json.dumps(value), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "authoritative"):
                SelectedDataset(path)

    def test_actual_projects_multi_bank_parity_and_original_checkpoint_regression(self):
        from srl.construct_srl_schedule import construct_schedule
        from experiments.use_coaml_model_for_sch import solve_problem_with_coaml_nn
        for size in (32, 62):
            identifiers = [i for i in self.dataset.train_ids if self.dataset.rows[i]["n_jobs"] == size][:6]
            for index, identifier in enumerate(identifiers):
                observed, source = self.dataset.load(identifier, role="train")
                episode, schedule = collect_episode(observed, source, self.policy, index+1, 0, "dense", 17, 11)
                if index == 0:
                    legacy = solve_problem_with_coaml_nn(self.policy.actor.model, observed.problem, device="cpu", use_buffers=True)
                    self.assertEqual(schedule.get_execution_orders(), legacy.get_execution_orders())
                    self.assertEqual([schedule.get_scheduled_start_time(j) for j in range(size)],
                                     [legacy.get_scheduled_start_time(j) for j in range(size)])
                for draw in (71, 72, 73):
                    bank = source.sample_execution(37, stream="reward", draw_index=draw)
                    evaluation = evaluate_execution_schedule(schedule, bank)
                    dense, _ = decompose_rewards(schedule, evaluation, episode.step_jobs)
                    sparse, _ = decompose_rewards(schedule, evaluation, episode.step_jobs, "sparse")
                    self.assertLess(abs(sum(dense)+(evaluation.makespan+evaluation.mean_start_delay)/100), 1e-10)
                    self.assertAlmostEqual(sum(dense), sum(sparse), places=12)

    def test_all_four_arms_exposure_warmup_and_matched_control(self):
        from srl.large_scale_coaml.trainer import Session
        from srl.large_scale_coaml.common import read_tensors
        selected = self.dataset.subset(1, 1)
        trajectories, initial = {}, []
        with tempfile.TemporaryDirectory(prefix="coaml200_factorial_") as temporary:
            source = write_checkpoint(Path(temporary)/"tiny.pth")
            cfg = replace(self.config.profile("smoke"), checkpoint=str(source), train_per_size=1,
                replay_warmup_projects=2, critic_warmup_updates=2, critic_updates_per_episode=2,
                episodes=4, bank_max_actions=2, bank_max_proposals=8, bank_scenarios=4, train_scenarios=4,
                n_candidates=8, diagnostic_projects_per_size=0)
            for arm in ARMS:
                session = Session(cfg, selected, arm, 0, Path(temporary)/arm,
                    scale=.01, gap_weight=.001, calibration_identity="UNIT_ONLY")
                initial.append(_digest(dict(session.critic.state_dict())))
                records = []
                for episode in range(4):
                    session.train_episode()
                    if episode == 0:
                        self.assertEqual(session.learner.update_count, 0)
                        self.assertEqual(session.actor.update_count, 0)
                    if episode == 1:
                        self.assertEqual(session.learner.update_count, 2)
                        self.assertEqual(session.actor.update_count, 0)
                    records.append(read_tensors(session.directory/f"shards/episodes/{episode+1}.pt"))
                trajectories[arm] = records
                self.assertEqual(set(session.project_visits.values()), {2})
                self.assertEqual(session.learner.update_count, 6)
                self.assertEqual(len(session.shards["banks"]), 2 if arm in ("C", "D") else 0)
                if session.first_actor_update:
                    self.assertEqual(session.first_actor_update["episode"], 3)
                    self.assertEqual(session.first_actor_update["preceding_critic_updates"], 4)
                last = json.loads((session.directory/"progress/episode_000004.json").read_bytes())
                if arm in ("A", "B"):
                    self.assertTrue(all(r["anchor_loss"] == r["weighted_gap_loss"] == 0 for r in last["critic"]))
                for record in records:
                    if arm in ("A", "C"):
                        self.assertTrue(all(r == 0 for r in record["rewards"][:-1]))
            self.assertEqual(len(set(initial)), 1)
            for t in range(2):
                reference = trajectories["A"][t]
                for arm in ("B", "C", "D"):
                    other = trajectories[arm][t]
                    self.assertEqual(reference["provenance"]["scenario_bank_sha256"], other["provenance"]["scenario_bank_sha256"])
                    self.assertEqual(_digest(reference["actions"]), _digest(other["actions"]))
                    self.assertAlmostEqual(sum(reference["rewards"]), sum(other["rewards"]), places=12)

    def test_test_seal_checked_before_loading_test_scenarios(self):
        from srl.large_scale_coaml import evaluation
        fake = [(self.config.tasks[0], Path("unused"), {"dataset": {"selection_sha256": self.dataset.sha256}})]
        with tempfile.TemporaryDirectory() as directory:
            with patch.object(evaluation, "discover_trials", return_value=fake), \
                 patch.object(self.dataset, "load", side_effect=AssertionError("test opened before seal")):
                with self.assertRaisesRegex(ValueError, "Seal"):
                    evaluation.evaluate_policies(self.config, self.dataset, Path(directory), split="test")

    def test_resume_replays_orphaned_episode_without_overwriting_it(self):
        from srl.large_scale_coaml.trainer import Session
        from srl.large_scale_coaml.evaluation import training_report
        selected = self.dataset.subset(1, 1)
        with tempfile.TemporaryDirectory(prefix="coaml200_orphan_") as temporary:
            source = write_checkpoint(Path(temporary)/"tiny.pth")
            cfg = replace(self.config.profile("smoke"), checkpoint=str(source), train_per_size=1,
                replay_warmup_projects=2, critic_warmup_updates=2, critic_updates_per_episode=2,
                episodes=4, bank_max_actions=2, bank_max_proposals=8, bank_scenarios=4, train_scenarios=4,
                n_candidates=8, diagnostic_projects_per_size=0)
            directory = Path(temporary)/"run"
            session = Session(cfg, selected, "D", 0, directory,
                scale=.01, gap_weight=.001, calibration_identity="UNIT_ONLY")
            session.run(until=2, progress=False)
            training_report(directory)
            checkpoint = directory/session.last_checkpoint
            session.train_episode()
            orphan = directory/session.progress_files["3"]
            old_bytes = orphan.read_bytes()
            expected_actor = session.policy.fingerprints()
            expected_bytes = session.replay.size_bytes
            resumed = Session.resume(checkpoint, selected, expected_config=cfg)
            resumed.train_episode()
            self.assertEqual(resumed.policy.fingerprints(), expected_actor)
            self.assertEqual(resumed.replay.size_bytes, expected_bytes)
            self.assertNotEqual(directory/resumed.progress_files["3"], orphan)
            self.assertEqual(orphan.read_bytes(), old_bytes)
            resumed.run(progress=False)
            report = training_report(directory)
            self.assertEqual(report["episodes"], 4)

    def test_completed_factorial_validation_report_and_selection_seal(self):
        from srl.large_scale_coaml.trainer import Session
        from srl.large_scale_coaml.evaluation import evaluate_policies, seal_protocol
        selected = self.dataset.subset(1, 1)
        with tempfile.TemporaryDirectory(prefix="coaml200_evaluation_") as temporary:
            root = Path(temporary)
            source = write_checkpoint(root/"tiny.pth")
            cfg = replace(self.config.profile("smoke"), checkpoint=str(source), train_per_size=1,
                replay_warmup_projects=2, critic_warmup_updates=2, critic_updates_per_episode=2,
                episodes=4, bank_max_actions=2, bank_max_proposals=8, bank_scenarios=4, train_scenarios=4,
                validation_scenarios=4, n_candidates=8, diagnostic_projects_per_size=0, bootstrap_replicates=20)
            for task in cfg.tasks:
                session = Session(cfg, selected, task["arm"], task["seed"], root/cfg.directory/"trials"/task["trial_id"],
                    scale=.01, gap_weight=.001, calibration_identity="UNIT_ONLY")
                session.run(progress=False)
            report = evaluate_policies(cfg, selected, root, split="validation")
            self.assertFalse(report["partial_factorial"])
            self.assertEqual(len(report["summaries"]), 8)
            self.assertIn("selected:D-C-B+A", report["factorial_contrasts"])
            self.assertTrue((Path(report["directory"])/"per_seed.csv").exists())
            sealed = seal_protocol(cfg, selected, root)
            self.assertEqual(len(sealed["policies"]), 4)
            self.assertFalse(sealed["partial_factorial"])
            path = root/cfg.directory/"trials/A_seed0/policies/selected.pt"
            with path.open("ab") as handle:
                handle.write(b"changed")
            with self.assertRaisesRegex(ValueError, "changed"):
                seal_protocol(cfg, selected, root)


if __name__ == "__main__":
    unittest.main()
