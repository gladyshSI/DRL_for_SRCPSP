"""Finite-trajectory indexing, matched three-arm fitting and Stage A identity."""

from dataclasses import asdict
import io
import json
from unittest.mock import patch
import unittest

import torch

from rl import critic_learning as learning
from rl.critic import build_critic
from rl.policy_factory import build_policy, state_fingerprint
from srl import fit_frozen_trajectory_critics as stage_a
from srl import fit_multistep_trajectory_critics as multi
from srl import diagnose_critic_ranking as ranking
from tests.test_frozen_trajectory_fitting import FitFixture


class TargetTests(unittest.TestCase):
    def tensors(self, length):
        values = torch.arange(length, dtype=torch.float32, requires_grad=True)+10.
        rewards = torch.zeros(length)
        rewards[-1] = -2.
        done = torch.zeros(length, dtype=torch.bool)
        done[-1] = True
        return values, rewards, done

    def test_lengths_one_two_three_four_and_longer(self):
        for length in (1, 2, 3, 4, 8):
            values, rewards, done = self.tensors(length)
            result = multi.targets_from_values(values, rewards, done, 3)
            expected = [float(values.detach()[i+3]) if i+3 < length else -2. for i in range(length)]
            torch.testing.assert_close(result, torch.tensor(expected), rtol=0, atol=0)
            self.assertFalse(result.requires_grad)
        self.assertEqual([r["bootstrap_index"] for r in multi.dependency_map(4, 3)], [3, None, None, None])

    def test_full_horizon_is_mc_and_one_step_boundary(self):
        for length in (1, 4, 7):
            values, rewards, done = self.tensors(length)
            for horizon in (length, length+5):
                self.assertTrue(torch.equal(multi.targets_from_values(values, rewards, done, horizon), torch.full((length,), -2.)))
            expected = torch.cat((values.detach()[1:], torch.tensor([-2.])))
            self.assertTrue(torch.equal(multi.targets_from_values(values, rewards, done, 1), expected))

    def test_invalid_rewards_masks_horizons_and_discount_are_rejected(self):
        values, rewards, done = self.tensors(5)
        for horizon in (0, -1, True):
            with self.assertRaises(ValueError):
                multi.targets_from_values(values, rewards, done, horizon)
        with self.assertRaisesRegex(ValueError, "gamma"):
            multi.targets_from_values(values, rewards, done, 3, gamma=.99)
        rewards[0] = 1.
        with self.assertRaisesRegex(ValueError, "zero intermediate"):
            multi.targets_from_values(values, rewards, done, 3)
        rewards[0] = 0.
        done[1] = True
        with self.assertRaises(ValueError):
            multi.targets_from_values(values, rewards, done, 3)

    def test_transition_count_is_independent_of_matching_cardinality(self):
        cardinalities = [4, 1, 3, 2, 4]
        values, rewards, done = self.tensors(len(cardinalities))
        result = multi.targets_from_values(values, rewards, done, 3)
        self.assertEqual(float(result[0]), float(values.detach()[3]))
        self.assertEqual(sum(cardinalities[:3]), 8)
        self.assertEqual(multi.dependency_map(5, 3)[0]["bootstrap_index"], 3)

    def test_fitted_suffix(self):
        self.assertEqual(multi.suffix_length([.2, .005, -.004], .01), 2)
        self.assertEqual(multi.suffix_length([0., 0., .2], .01), 0)
        self.assertEqual(multi.suffix_length([0., 0., 0.], .01), 3)


class MultiFixture(FitFixture):
    def setUp(self):
        super().setUp()
        self.triple = multi.initialize_triple(self.fit_bundle, self.source_critic, self.fit_meta)

    def case(self):
        return stage_a.prepare_case(self.observed, self.source, self.triple.controls, self.fit_meta, self.root)

    def create_source(self, name="stage_a", episode=100):
        original = self.stable_discovery()
        with patch.object(stage_a, "JOB_COUNT", 8), patch.object(stage_a, "UPDATES", 3), patch.object(
                stage_a, "EVALUATE_EVERY", 1), patch.object(stage_a, "discover_checkpoint", side_effect=original), patch("sys.stdout", new_callable=io.StringIO):
            result = stage_a.main(self.config_path, stage="run", episode=episode, output_dir=name, project_root=self.root)
        self.assertTrue(result["valid"])
        return name

    def run_new(self, source="stage_a", output="multistep", stage="run"):
        original = self.stable_discovery()
        with patch.object(multi, "JOB_COUNT", 8), patch.object(multi, "UPDATES", 3), patch.object(
                multi, "EVALUATE_EVERY", 1), patch.object(stage_a, "discover_checkpoint", side_effect=original), patch("sys.stdout", new_callable=io.StringIO):
            return multi.main(source, stage=stage, output_dir=output if stage == "run" else None, project_root=self.root)


class UpdateTests(MultiFixture):
    def test_all_models_and_targets_match_but_do_not_alias(self):
        self.assertEqual(len(set(self.triple.initialization["fingerprints"].values())), 1)
        models = [self.source_critic, *self.triple.models().values(), self.triple.controls.td.target, self.triple.three.target]
        for i, model in enumerate(models):
            for previous in models[:i]:
                self.assertFalse(learning._storage_keys(model) & learning._storage_keys(previous))
        self.assertFalse(self.triple.three.optimizer.state)
        self.assertFalse(any(p.requires_grad for p in self.triple.three.target.parameters()))

    def test_horizon_one_matches_native_td(self):
        case, batch, label, _ = self.case()
        self.assertTrue(case["mechanics_passed"])
        candidate = multi.compute_nstep_targets(batch, self.triple.controls.td.target, 1)
        native = learning.compute_td_targets(batch, self.triple.controls.td.target, self.fit_bundle.actor, self.fit_bundle.buffer_policy)
        torch.testing.assert_close(candidate, native, atol=1e-6, rtol=1e-5)

    def test_three_step_optimizer_then_polyak_and_frozen_target(self):
        case, batch, label, _ = self.case()
        target_before = {k: v.detach().clone() for k, v in self.triple.three.target.state_dict().items()}
        events = []
        original_step, original_polyak = self.triple.three.optimizer.step, learning.polyak_update

        def step(*args, **kwargs):
            result = original_step(*args, **kwargs)
            events.append("optimizer")
            return result

        def polyak(*args, **kwargs):
            events.append("polyak")
            return original_polyak(*args, **kwargs)

        with patch.object(self.triple.three.optimizer, "step", side_effect=step), patch.object(learning, "polyak_update", side_effect=polyak):
            result = self.triple.three.update(batch)
        self.assertEqual(events, ["optimizer", "polyak"])
        self.assertEqual(result.bootstrap_count, max(0, len(case["rows"])-3))
        self.assertTrue(all(not p.requires_grad and p.grad is None for p in self.triple.three.target.parameters()))
        for name, after in self.triple.three.target.state_dict().items():
            expected = (1-.005)*target_before[name].double()+.005*self.triple.three.critic.state_dict()[name].double()
            torch.testing.assert_close(after.double(), expected, atol=5e-7, rtol=1e-6)

    def test_three_arms_equal_budgets_and_stage_a_control_parity(self):
        case, batch, label, _ = self.case()
        other = stage_a.initialize_pair(self.fit_bundle, self.source_critic, self.fit_meta)
        original = stage_a.fit_pair(other, batch, label, case["rows"], updates=3, evaluate_every=1)
        result = multi.fit(self.triple, batch, label, case["rows"], updates=3, evaluate_every=1)
        self.assertEqual(self.triple.counters(), {"TD1": 3, "TD3": 3, "MC": 3})
        self.assertEqual(len(result["history"]), 9)
        self.assertTrue(result["training_batch_unchanged"])
        for old, new in ((other.td.critic, self.triple.controls.td.critic), (other.mc, self.triple.controls.mc)):
            for name, value in old.state_dict().items():
                torch.testing.assert_close(value, new.state_dict()[name], atol=1e-6, rtol=1e-5)
        self.assertEqual([s["update"] for s in result["snapshots"]], [0, 1, 2, 3])

    def test_direct_return_rows_loss_weights_and_per_step_errors(self):
        case, batch, label, _ = self.case()
        snapshot = multi.evaluate(self.triple, batch, label, case["rows"], 0, dict.fromkeys(multi.ARMS, 0))
        count = len(case["rows"])
        for metrics in snapshot["metrics"]:
            expected = 1 if metrics["critic"] == "TD1" else min(3, count) if metrics["critic"] == "TD3" else count
            self.assertEqual(metrics["direct_return_rows"], expected)
            self.assertAlmostEqual(metrics["direct_return_loss_weight"], expected/count)
            self.assertGreaterEqual(metrics["terminal_loss_fraction"], 0)
        self.assertEqual(len(snapshot["profiles"]), 3*count)
        terminal = [p for p in snapshot["profiles"] if p["terminal"]]
        self.assertTrue(all(p["learning_target"] == float(label) and p["bootstrap_index"] is None for p in terminal))


class ArtifactTests(MultiFixture):
    def test_source_required_and_tampering_rejected(self):
        with self.assertRaises(OSError):
            self.run_new(source="missing")
        source = self.create_source()
        (self.root/source/"scenario_banks.npz").write_bytes(b"bad")
        with self.assertRaisesRegex(ValueError, "checksum/path"):
            self.run_new()

    def test_episode200_source_rejected(self):
        self.create_source(episode=200)
        with self.assertRaisesRegex(ValueError, "episode-100"):
            self.run_new()

    def test_plan_read_only_no_step_or_sampling(self):
        self.create_source()
        before = {p.relative_to(self.root) for p in self.root.rglob("*")}
        with patch("torch.optim.Adam.step", side_effect=AssertionError("No optimizer in plan")), patch.object(
                stage_a.audit, "make_banks", side_effect=AssertionError("No sampling")):
            result = self.run_new(stage="plan")
        self.assertTrue(result["read_only"])
        self.assertEqual(before, {p.relative_to(self.root) for p in self.root.rglob("*")})

    def test_end_to_end_exact_source_reuse_without_scenario_sampling(self):
        self.create_source()
        original_files = {p: p.read_bytes() for p in (self.root/"stage_a").rglob("*") if p.is_file()}
        checkpoint_bytes = self.paths[0].read_bytes()
        with patch.object(stage_a.audit, "make_banks", side_effect=AssertionError("No new bank")), patch(
                "rl.stochastic_instances.HiddenScenarioSource.sample_execution", side_effect=AssertionError("No new execution samples")):
            result = self.run_new()
        self.assertTrue(result["valid"])
        self.assertTrue(result["experiment_complete"])
        self.assertEqual(checkpoint_bytes, self.paths[0].read_bytes())
        self.assertTrue(all(path.read_bytes() == data for path, data in original_files.items()))
        directory = self.root/"multistep"
        summary = ranking.read_artifact(directory/"summary.json")
        self.assertEqual(summary["completed_updates"], {"TD1": 3, "TD3": 3, "MC": 3})
        self.assertFalse(summary["target_sync_test_authorized"])
        self.assertTrue(all(r["q_values_match_within_tolerance"] for r in summary["control_reproduction"].values()))
        weights = torch.load(directory/"final_disposable_critics.pt", weights_only=True)
        for arm in multi.ARMS:
            self.assertEqual(state_fingerprint(weights[arm]), summary["final_fingerprints"][arm])
        for target in ("TD1_target", "TD3_target"):
            self.assertEqual(state_fingerprint(weights[target]), summary["final_target_fingerprints"][target])
        for name in ("per_step_q_errors.csv", "three_step_dependencies.csv", "per_step_error_heatmaps.html", "q_progress.html", "learning_curves.html", "report.md"):
            self.assertTrue((directory/name).is_file())
        index = ranking.read_artifact(directory/"artifact_index.json")
        self.assertTrue(all(ranking.file_sha256(directory/name) == sha for name, sha in index["files"].items()))

    def test_failed_mechanics_never_fits(self):
        self.create_source()
        original = multi.replay_source

        def failure(*args):
            case, batch = original(*args)
            case["mechanics_passed"] = False
            case["checks"].append({"name": "injected", "passed": False})
            return case, batch

        with patch.object(multi, "replay_source", side_effect=failure), patch.object(multi, "fit", side_effect=AssertionError("Must not fit")):
            result = self.run_new()
        self.assertFalse(result["valid"])
        self.assertFalse(result["experiment_complete"])

    def test_numerical_failure_is_incomplete_not_nonconvergence(self):
        self.create_source()
        with patch.object(multi.ThreeStepLearner, "update", side_effect=ValueError("injected nonfinite")):
            with self.assertRaisesRegex(ValueError, "nonfinite"):
                self.run_new()
        failure = ranking.read_artifact(self.root/"multistep"/"failure.json")
        self.assertEqual(failure["completed_updates"], {"TD1": 1, "TD3": 0, "MC": 0})
        self.assertFalse((self.root/"multistep"/"summary.json").exists())


class InterpretationTests(unittest.TestCase):
    def snapshots(self):
        result = []
        for update in (0, 50, 100, 150):
            metrics = []
            for arm in multi.ARMS:
                good = arm != "TD1"
                metrics.append({"update": update, "critic": arm, "mc_max_abs_error": .001 if good else .2,
                                "terminal_abs_error": .001, "tail3_max_abs_error": .001, "early_prefix_max_abs_error": .001 if good else .2,
                                "mc_rmse": .001 if good else .1, "early_prefix_rmse": .001 if good else .15,
                                "fitted_suffix_length": 6 if good else 3})
            result.append({"update": update, "metrics": metrics})
        return result

    def test_delayed_propagation_and_terminal_failure_are_distinguished(self):
        snapshots = self.snapshots()
        outcome = multi.outcomes(snapshots, -1., 150)
        self.assertTrue(outcome["arms"]["TD1"]["delayed_propagation_signature"])
        self.assertTrue(outcome["arms"]["TD3"]["fitted_at_end"])
        reproduction = {arm: {"fit_outcome_matches": True, "q_values_match_within_tolerance": True} for arm in ("TD1", "MC")}
        self.assertIn("delayed", " ".join(multi.interpretation(outcome, reproduction)))
        for snapshot in snapshots:
            snapshot["metrics"][0]["terminal_abs_error"] = .2
        outcome = multi.outcomes(snapshots, -1., 150)
        self.assertFalse(outcome["arms"]["TD1"]["delayed_propagation_signature"])
        self.assertIn("terminal transition remains inaccurate", " ".join(multi.interpretation(outcome, reproduction)))

    def test_completed_nonconvergence_exits_zero(self):
        with patch.object(multi, "main", return_value={"valid": True, "experiment_complete": True}), patch(
                "sys.argv", ["multistep", "--stage-a-dir", "source"]), patch("sys.stdout", new_callable=io.StringIO):
            self.assertEqual(multi.cli(), 0)

    def test_transient_early_threshold_crossing_is_not_strong_propagation_signature(self):
        snapshots = self.snapshots()
        snapshots[-1]["metrics"][0]["early_prefix_max_abs_error"] = .001
        outcome = multi.outcomes(snapshots, -1., 150)
        self.assertFalse(outcome["arms"]["TD1"]["early_prefix_fitted_at_end"])
        self.assertFalse(outcome["arms"]["TD1"]["early_prefix_persistently_inaccurate"])
        self.assertFalse(outcome["arms"]["TD1"]["delayed_propagation_signature"])


class RealProjectTests(unittest.TestCase):
    @unittest.skipUnless((ranking.PROJECT_ROOT/"data/structured_rl/stochastic_instances_v2/instance_manifest.json").is_file()
                         and (ranking.PROJECT_ROOT/"checkpoints/SimpleLinkValuePredictor_Coaml.pth").is_file(),
                         "Prepared local data/original COAML weights unavailable")
    def test_real_32_job_three_arm_short_fit(self):
        previous = torch.get_num_threads()
        torch.set_num_threads(1)
        self.addCleanup(torch.set_num_threads, previous)
        config = stage_a.load_experiment_config(ranking.DEFAULT_CONFIG)
        data = config.dataset(ranking.PROJECT_ROOT)
        manifest = json.loads((ranking.PROJECT_ROOT/config.dataset_manifest_path).read_bytes())
        sizes = {r["instance_id"]: r["n_jobs"] for r in manifest["records"]}
        observed, source = data.load(next(i for i in data.train_ids if sizes[i] == 32), split="train")
        bundle = build_policy("coaml", "pretrained", 0, ranking.PROJECT_ROOT/config.checkpoint_path)
        bundle.actor.requires_grad_(False)
        critic = build_critic(0)
        template = learning.CriticLearner(critic, bundle.actor, bundle.buffer_policy)
        metadata = {"episode": 100, "training_config": asdict(config.training_config(0, "coaml")), "reward_draws": {},
                    "critic_learning_config": template.config, "saved_adam_groups": template.optimizer.state_dict()["param_groups"]}
        triple = multi.initialize_triple(bundle, critic, metadata)
        case, batch, label, _ = stage_a.prepare_case(observed, source, triple.controls, metadata, ranking.PROJECT_ROOT)
        self.assertTrue(case["mechanics_passed"], [c for c in case["checks"] if not c["passed"]])
        result = multi.fit(triple, batch, label, case["rows"], updates=3, evaluate_every=1)
        self.assertEqual(triple.counters(), dict.fromkeys(multi.ARMS, 3))
        self.assertEqual(len(result["history"]), 9)
        self.assertTrue(result["actor_buffers_unchanged"])


if __name__ == "__main__":
    unittest.main()
