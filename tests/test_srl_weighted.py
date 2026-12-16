"""Weighted objective, variance reduction, repeatability and staged-study integration."""

from copy import deepcopy
from dataclasses import replace
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from rl.actor_learning import ActorLearner, MatchingSampler, actor_surrogate, build_actor_targets
from rl.critic import build_critic
from rl.diagnostics import critic_probe, ranking_metrics, repeatability_probe, verify_ranking_gate
from rl.experiment_config import ExperimentConfig, load_experiment_config
from rl.objectives import ObjectiveConfig
from rl.policy_comparison import compare_trained_policies, paired_statistics
from rl.policy_factory import build_policy, clone_policy, load_policy, save_policy
from rl.state_batching import batch_graph_states
from rl.training_checkpoint import load_training_checkpoint, save_training_checkpoint
from srl.analyze_weighted_results import nondominated, summarize_reports
from srl.prepare_weighted_study import (ALPHAS, RATES, TEMPERATURES, prepare, select_confirmation_alphas,
                                        select_estimator, select_hyperparameters)
from srl.run_srl_experiment import main
from tests.test_srl_actor_learning import q_probe
from tests.test_srl_policy_factory import write_checkpoint
from tests.test_srl_replay_buffer import episode_fixture
from tests.test_srl_stochastic_instances import InstanceFixture
from tests.test_srl_training_checkpoint import assert_tree
from tests.test_srl_trainer import without_times


class ObjectiveTests(unittest.TestCase):
    def test_raw_mean_deviation_alpha_and_global_reward_scale(self):
        a, b = SimpleNamespace(makespan=100, mean_start_delay=5), SimpleNamespace(makespan=102, mean_start_delay=4)
        one = ObjectiveConfig(kind="weighted_sum")
        four = ObjectiveConfig(kind="weighted_sum", alpha=4)
        self.assertLess(one.value(a), one.value(b))
        self.assertGreater(four.value(a), four.value(b))
        self.assertEqual(one.reward(a), -1.05)
        self.assertEqual(ObjectiveConfig(kind="weighted_sum", alpha=0).value(a), 100)
        rows = [{"objective_value": 105}, {"objective_value": 205}]
        self.assertEqual(one.selection_key(rows), (155,))

    def test_invalid_settings_are_rejected(self):
        for settings in ({"alpha": -1}, {"alpha": True}, {"alpha": float("nan")},
                         {"reward_scale": 0}, {"kind": "unknown"}, {"surprise": 1}):
            with self.subTest(settings=settings), self.assertRaises(ValueError):
                ObjectiveConfig.parse(settings)

    def test_paired_outcomes_use_weighted_score_instead_of_makespan(self):
        records = []
        for method, c, d in (("coaml_zero_shot", 100, 5), ("scratch_srl", 102, 1)):
            records.append({"method": method, "buffer_mode": "zero", "seed": 0, "instance_id": "a",
                            "graph_fingerprint": "a", "evaluation": {"makespan": c, "mean_start_delay": d},
                            "normalized_delay": d/1000, "objective_value": c+d})
        pairs, stats = paired_statistics(records, 32, weighted=True)
        self.assertEqual(pairs[0]["outcome"], "win")
        self.assertEqual(pairs[0]["objective_delta"], -2)
        self.assertEqual(stats[0]["topology_bootstrap_95pct"]["objective_delta"], [-2, -2])

    def test_ranking_metric_direction_ties_and_regret(self):
        self.assertEqual(ranking_metrics([1, 2, 3], [-3, -2, -1])["pairwise_accuracy"], 1)
        self.assertEqual(ranking_metrics([3, 2, 1], [-3, -2, -1])["chosen_return_regret"], 2)
        self.assertEqual(ranking_metrics([0, 0], [-2, -1])["pairwise_accuracy"], .5)
        self.assertIsNone(ranking_metrics([1, 2], [0, 0])["pairwise_accuracy"])


class SharedTargetTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.previous = torch.get_num_threads()
        torch.set_num_threads(1)
        cls.addClassCleanup(torch.set_num_threads, cls.previous)
        cls.directory = tempfile.TemporaryDirectory(prefix="srl_weighted_targets_")
        cls.addClassCleanup(cls.directory.cleanup)
        cls.source = write_checkpoint(Path(cls.directory.name)/"source.pth")

    def setUp(self):
        self.policy = build_policy("scratch", "zero", 3, self.source)
        self.batch = batch_graph_states([episode_fixture()[0].state, episode_fixture(5, 3)[1].state])
        self.critic = build_critic(3)

    def test_shared_samples_have_zero_direction_for_flat_q_and_leave_fy_rng_untouched(self):
        scores = self.policy.actor.edge_scores(self.batch.actor)
        sampler = MatchingSampler(3, backward_noise=.1, fy_noise=.1)
        before = sampler.get_rng_state()
        with patch.object(self.critic, "forward", side_effect=lambda b: torch.zeros(b.num_graphs)):
            targets = build_actor_targets(self.batch, scores, self.critic, self.policy.buffer_policy, sampler,
                                          n_candidates=8, target_estimator="shared_samples")
        torch.testing.assert_close(targets.fy_actions, targets.weighted_actions, atol=0, rtol=0)
        torch.testing.assert_close(before["fy"], sampler.get_rng_state()["fy"], atol=0, rtol=0)
        self.assertFalse(torch.equal(before["backward"], sampler.get_rng_state()["backward"]))

    def test_flat_q_skips_adam_even_when_optimizer_has_momentum(self):
        learner = ActorLearner(self.policy.actor, self.critic, self.policy.buffer_policy,
                               backward_noise=.1, fy_noise=.1, target_estimator="shared_samples",
                               skip_flat_updates=True, n_candidates=8)
        with patch.object(self.critic, "forward", side_effect=q_probe):
            learner.update(self.batch)
        before = deepcopy(learner.optimizer.state_dict())
        weights = deepcopy(self.policy.actor.state_dict())
        count = learner.update_count
        with patch.object(self.critic, "forward", side_effect=lambda b: torch.zeros(b.num_graphs)):
            record = learner.update(self.batch)
        self.assertTrue(record.skipped)
        self.assertEqual(learner.update_count, count)
        assert_tree(self, before, learner.optimizer.state_dict())
        assert_tree(self, weights, self.policy.actor.state_dict())

    def test_shared_surrogate_gradient_favours_critic_weighted_candidates(self):
        scores = torch.zeros(int(self.batch.pair_ptr[-1]), requires_grad=True)
        with patch.object(self.critic, "forward", side_effect=q_probe):
            targets = build_actor_targets(self.batch, scores, self.critic, self.policy.buffer_policy,
                                          MatchingSampler(9, backward_noise=.1, fy_noise=.1),
                                          n_candidates=8, target_estimator="shared_samples")
        actor_surrogate(scores, targets, self.batch.num_graphs).backward()
        expected = (targets.fy_actions-targets.weighted_actions).float()/self.batch.num_graphs
        torch.testing.assert_close(scores.grad, expected, atol=0, rtol=0)
        self.assertGreater(float(expected.abs().sum()), 0)

    def test_inference_copy_and_threshold_roundtrip_preserve_rng_and_storage(self):
        policy = build_policy("coaml", "pretrained", 0, self.source, buffer_threshold=.75)
        before = torch.get_rng_state().clone()
        copied = clone_policy(policy)
        torch.testing.assert_close(before, torch.get_rng_state(), atol=0, rtol=0)
        self.assertEqual(copied.fingerprints(), policy.fingerprints())
        self.assertEqual(copied.buffer_policy.threshold, .75)
        self.assertNotEqual(next(copied.actor.parameters()).data_ptr(), next(policy.actor.parameters()).data_ptr())
        with tempfile.TemporaryDirectory() as directory:
            loaded = load_policy(save_policy(policy, Path(directory)/"policy.pt"))
        self.assertEqual(loaded.buffer_policy.threshold, .75)


class StudySelectionTests(unittest.TestCase):
    def test_complete_screen_selects_each_initialization_under_equal_budgets(self):
        base = ExperimentConfig(objective={"kind": "weighted_sum"},
                                training={"backward_noise": .1, "fy_noise": .1,
                                          "actor_target_estimator": "shared_samples"})
        reports = []
        for lr in RATES:
            for temperature in TEMPERATURES:
                config = replace(base, training={**base.training, "actor_learning_rate": lr, "temperature": temperature})
                summaries = []
                for init, desired_lr in (("scratch", 1e-5), ("coaml", 1e-6)):
                    for seed in (0, 1):
                        summaries.append({"n_jobs": None, "policy_id": f"{init}_srl:pretrained:{seed}",
                                          "mean_objective_value": 100+10*(lr != desired_lr)+5*(temperature != .01)})
                reports.append({"config": config.to_dict(), "objective": config.objective, "summaries": summaries})
        estimator, chosen = select_hyperparameters(reports)
        self.assertEqual(estimator, "shared_samples")
        self.assertEqual(chosen["scratch"], {"actor_learning_rate": 1e-5, "temperature": .01})
        self.assertEqual(chosen["coaml"], {"actor_learning_rate": 1e-6, "temperature": .01})
        configs = prepare("alpha", base, reports=reports, gate_path="gate.json")
        self.assertEqual(len(configs), 7)
        self.assertTrue(all(len(c.tasks) == 12 for c in configs))
        self.assertEqual(configs[0].training_config(0, "coaml").actor_learning_rate, 1e-6)
        with self.assertRaises(ValueError):
            select_hyperparameters(reports[:-1])

    def test_confirmation_chooses_validation_tradeoffs_instead_of_changing_objective(self):
        reports = []
        for alpha in ALPHAS:
            summaries = [{"n_jobs": None, "policy_id": "coaml_zero_shot:zero:0", "total_planned_makespan": 400, "instances": 4}]
            for method in ("scratch_srl", "coaml_srl"):
                for mode in ("pretrained", "zero"):
                    summaries.append({"n_jobs": None, "policy_id": f"{method}:{mode}:0",
                                      "total_planned_makespan": 400*(1+alpha*.01), "instances": 4,
                                      "mean_start_delay": 10/(1+alpha)})
            reports.append({"objective": {"alpha": alpha}, "summaries": summaries})
        self.assertEqual(select_confirmation_alphas(reports), [1.0, 2, 4])

    def test_analysis_keeps_banks_separate_and_averages_seed_changes_correctly(self):
        records = []
        for method, seed, c, d in (("coaml_zero_shot", 0, 120, 10), ("scratch_srl", 0, 180, 8), ("scratch_srl", 1, 60, 4)):
            records.append({"policy_id": f"{method}:zero:{seed}", "method": method, "buffer_mode": "zero", "seed": seed,
                            "instance_id": "case", "graph_fingerprint": "graph", "n_jobs": 8,
                            "scenario_bank_sha256": "bank", "evaluation": {"makespan": c, "mean_start_delay": d}})
        report = {"objective": {"kind": "weighted_sum", "alpha": 1}, "records": records}
        other = deepcopy(report)
        for row in other["records"]:
            row["scenario_bank_sha256"] = "different"
        cohorts = summarize_reports([report, other])
        self.assertEqual(len(cohorts), 2)
        point = next(p for p in next(iter(cohorts.values()))["seed_aggregates"]
                     if p["method"] == "scratch_srl" and p["n_jobs"] is None)
        self.assertEqual(point["seeds"], 2)
        self.assertEqual(point["makespan_change_pct"], 0)
        self.assertAlmostEqual(point["deviation_change_pct"], -40)
        self.assertEqual(point["objective_delta_vs_zero"], -4)


class WeightedWorkflowTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.previous = torch.get_num_threads()
        torch.set_num_threads(1)
        cls.addClassCleanup(torch.set_num_threads, cls.previous)
        cls.fixture = InstanceFixture()
        cls.fixture.setUp()
        cls.addClassCleanup(cls.fixture.tearDown)
        cls.fixture.prepare()
        cls.root = cls.fixture.root
        write_checkpoint(cls.root/"source.pth")
        cls.config = ExperimentConfig(name="weighted_tiny", dataset_manifest_path="data/instances/instance_manifest.json",
                                      checkpoint_path="source.pth", job_counts=(8,), seeds=(3,), episodes=2,
                                      train_instances_per_size=1, validation_instances_per_size=1,
                                      evaluation_instances_per_size=1, diagnostic_instances_per_size=1,
                                      diagnostic_repetitions=2, device="cpu", evaluation_device="cpu",
                                      torch_threads=1, interop_threads=None, checkpoint_every=1,
                                      objective={"kind": "weighted_sum", "alpha": 1, "reward_scale": 100},
                                      validation_scenarios=8, test_scenarios=8, bootstrap_samples=32,
                                      training={"batch_size": 2, "train_scenarios": 8, "validation_scenarios": 8,
                                                "warmup_episodes": 0, "warmup_critic_updates": 0,
                                                "validate_every": 1, "n_candidates": 4, "n_fy_samples": 4,
                                                "backward_noise": .1, "fy_noise": .1,
                                                "actor_target_estimator": "shared_samples", "skip_flat_actor_updates": True})
        cls.config_path = cls.root/"weighted.json"
        cls.config_path.write_text(json.dumps({"schema_version": 1, **cls.config.to_dict()}), encoding="utf-8")
        cls.results = [main(cls.config_path, stage="train", execute=True, task_index=i,
                            progress=False, project_root=cls.root) for i in range(4)]

    def test_training_selection_comparison_and_reward_agree(self):
        report = compare_trained_policies(self.config, project_root=self.root)
        for row in report["records"]:
            j = row["evaluation"]["makespan"]+row["evaluation"]["mean_start_delay"]
            self.assertEqual(row["objective_value"], j)
            self.assertEqual(row["reward"], -j/100)
        for result in self.results:
            training = json.loads((self.root/result["training_report"]).read_bytes())
            for validation in training["validations"]:
                self.assertEqual(validation["selection_key"], [sum(r["objective_value"] for r in validation["records"])/len(validation["records"])])
                self.assertEqual(validation["evaluation_device"], "cpu")
        cohorts = summarize_reports([report])
        self.assertEqual(len(cohorts), 1)
        for point in next(iter(cohorts.values()))["seed_aggregates"]:
            self.assertEqual(point["seeds"], 1)
            self.assertIsNone(point["objective_value_seed_std"])

    def test_weighted_resume_matches_uninterrupted_learning(self):
        saved = load_training_checkpoint(self.root/self.results[0]["last_checkpoint"], project_root=self.root)
        uninterrupted = load_training_checkpoint(self.root/self.results[0]["last_checkpoint"], project_root=self.root)
        saved.run(1)
        path = save_training_checkpoint(saved, self.root/"extra.pt")
        resumed = load_training_checkpoint(path, project_root=self.root)
        resumed.run(1)
        uninterrupted.run(2)
        self.assertEqual(resumed.policy.fingerprints(), uninterrupted.policy.fingerprints())
        assert_tree(self, resumed.actor_learner.sampler.get_rng_state(), uninterrupted.actor_learner.sampler.get_rng_state())
        self.assertEqual(without_times(resumed.report()), without_times(uninterrupted.report()))

    def test_repeatability_checks_saved_and_reloaded_policies(self):
        report = repeatability_probe(self.config, root=self.root, repetitions=2,
                                     policy_paths=[self.results[0]["best_policy"]])
        self.assertTrue(report["passed"])
        self.assertTrue(all(r["first_difference"] is None for r in report["records"]))

    def test_critic_probes_are_training_only_excluded_from_replay_and_do_not_mutate_checkpoint(self):
        path = self.root/self.results[0]["last_checkpoint"]
        before = path.read_bytes()
        report = critic_probe(self.config, path, root=self.root)
        self.assertEqual(path.read_bytes(), before)
        self.assertGreater(report["probe_states"], 0)
        self.assertFalse(report["passed"])  # A tiny fixture cannot certify 32 production probes.
        data = self.config.dataset(self.root)
        self.assertFalse(set(data.train_ids) & {r["instance_id"] for r in report["records"]})
        self.assertTrue(all(r["instance_id"] in data.diagnostic_ids for r in report["records"]))

    def test_gates_and_selection_reject_incomplete_or_failed_inputs(self):
        path = self.root/"failed_gate.json"
        path.write_text(json.dumps({"diagnostic": "critic", "passed": False}), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "gate failed"):
            verify_ranking_gate(replace(self.config, ranking_gate_path=str(path)), self.root)
        with self.assertRaises(ValueError):
            prepare("screen", self.config)
        with self.assertRaises(ValueError):
            prepare("alpha", self.config)

    def test_per_initialization_settings_and_original_pilot_hash(self):
        config = replace(self.config, training_overrides={"coaml": {"actor_learning_rate": 1e-6}})
        self.assertEqual(config.training_config(3, "coaml").actor_learning_rate, 1e-6)
        self.assertEqual(config.training_config(3, "scratch").actor_learning_rate, 1e-5)
        original = load_experiment_config("srl/configs/cluster_pilot.json")
        self.assertEqual(original.sha256, "43d49813624e17cb3b4599e96e1bc875f5f7db20b4b7a0b80fcf079e94565ab6")


if __name__ == "__main__":
    unittest.main()
