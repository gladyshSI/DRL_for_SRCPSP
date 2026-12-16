"""Stage A controls, two optimizer paths, prior-audit reuse and cluster outputs."""

from dataclasses import asdict
import io
import json
from unittest.mock import patch
import unittest

import numpy as np
import torch

from rl import critic_learning as learning
from rl.critic import build_critic
from rl.policy_factory import build_policy, state_fingerprint
from rl.training_checkpoint import _digest, _implementations
from srl import audit_td_trajectory as audit
from srl import diagnose_critic_ranking as ranking
from srl import fit_frozen_trajectory_critics as fitting
from tests.test_td_trajectory_audit import TDAuditFixture


def distinct_fixture_scores(bundle):
    """Integer utilities remove idle-worker numerical ties in success fixtures."""
    def scores(graph):
        source = graph.edges_eval_index[0]
        offsets = graph.ptr[graph.batch[source]] if getattr(graph, "ptr", None) is not None else 0
        return 100.-(source-offsets).double()
    bundle.actor.edge_scores = scores
    return bundle


class FitFixture(TDAuditFixture):
    def setUp(self):
        super().setUp()
        self.fit_bundle, self.source_critic, self.fit_meta = fitting.discover_checkpoint(self.config, self.root, 100)
        distinct_fixture_scores(self.fit_bundle)
        distinct_fixture_scores(self.bundle)
        self.pair = fitting.initialize_pair(self.fit_bundle, self.source_critic, self.fit_meta)

    def prepare(self):
        # InstanceFixture.setUp invokes prepare() before Stage A fields exist.
        if not hasattr(self, "pair"):
            return super().prepare()
        return fitting.prepare_case(self.observed, self.source, self.pair, self.fit_meta, self.root)

    def stable_discovery(self):
        original = fitting.discover_checkpoint

        def wrapped(*args, **kwargs):
            bundle, critic, meta = original(*args, **kwargs)
            return distinct_fixture_scores(bundle), critic, meta
        return wrapped


class InitializationTests(FitFixture):
    def test_matched_weights_independent_storage_fresh_adam_and_target(self):
        fingerprints = self.pair.initialization["fingerprints"]
        self.assertEqual(len(set(fingerprints.values())), 1)
        self.assertEqual(fingerprints["source"], state_fingerprint(self.source_critic.state_dict()))
        self.assertNotEqual(fingerprints["A_target"], self.meta["target_sha256"])
        self.assertFalse(self.pair.td.optimizer.state)
        self.assertFalse(self.pair.mc_optimizer.state)
        self.assertEqual(self.pair.td.update_count, 0)
        self.assertEqual(self.pair.mc_updates, 0)
        self.assertTrue(self.saved_optimizer["state"])  # Saved momentum intentionally unused.
        models = (self.source_critic, self.pair.td.critic, self.pair.mc, self.pair.td.target)
        for i, model in enumerate(models):
            for previous in models[:i]:
                self.assertFalse(learning._storage_keys(model) & learning._storage_keys(previous))

    def test_episode100_does_not_require_episode200(self):
        self.paths[1].unlink()
        _, _, meta = fitting.discover_checkpoint(self.config, self.root, 100)
        self.assertEqual(meta["episode"], 100)

    def test_explicit_episode200_does_not_require_episode100(self):
        self.paths[0].unlink()
        _, _, meta = fitting.discover_checkpoint(self.config, self.root, 200)
        self.assertEqual(meta["episode"], 200)
        with self.assertRaisesRegex(ValueError, "differs from the checkpoint"):
            fitting.discover_checkpoint(self.config, self.root, 100, self.paths[1])

    def test_plan_is_read_only_without_fitting_or_scenario_generation(self):
        before = {p.relative_to(self.root) for p in self.root.rglob("*")}
        with patch.object(fitting, "JOB_COUNT", 8), patch("torch.optim.Adam.step", side_effect=AssertionError("No plan step")), patch.object(
                audit, "make_banks", side_effect=AssertionError("No plan bank")):
            result = fitting.main(self.config_path, project_root=self.root)
        self.assertTrue(result["read_only"])
        self.assertEqual(result["identity"]["updates_per_critic"], 2000)
        self.assertEqual(before, {p.relative_to(self.root) for p in self.root.rglob("*")})

    def test_rejects_validation_project_and_wrong_size(self):
        with self.assertRaisesRegex(ValueError, "32-job"):
            fitting.choose_project(self.config, self.root, self.fit_meta, self.observed.instance_id)
        with patch.object(fitting, "JOB_COUNT", 8):
            with self.assertRaisesRegex(ValueError, "actual training pool"):
                fitting.choose_project(self.config, self.root, self.fit_meta, self.config.dataset(self.root).validation_ids[0])


class FittingPathTests(FitFixture):
    def test_shared_float32_label_and_preserved_collected_reward(self):
        case, batch, label, _ = self.prepare()
        self.assertTrue(case["mechanics_passed"], [c for c in case["checks"] if not c["passed"]])
        self.assertEqual(label.dtype, torch.float32)
        self.assertFalse(label.requires_grad)
        self.assertTrue(torch.equal(batch.rewards[batch.done], label.reshape(1)))
        self.assertTrue(torch.equal(batch.rewards[~batch.done], torch.zeros_like(batch.rewards[~batch.done])))
        self.assertTrue(torch.equal(label.expand(batch.num_transitions), torch.full((batch.num_transitions,), float(label))))
        self.assertEqual(case["rows"][-1]["collected_reward"], case["reference"]["terminal_reward_expected"])
        self.assertEqual(case["rows"][-1]["fitting_reward"], float(label))
        self.assertFalse(self.pair.td.optimizer.state)
        self.assertFalse(self.pair.mc_optimizer.state)

    def test_mc_gradient_flow_changes_only_mc_critic(self):
        case, batch, label, _ = self.prepare()
        before_mc = state_fingerprint(self.pair.mc.state_dict())
        before_td = state_fingerprint(self.pair.td.critic.state_dict())
        policy = self.fit_bundle.fingerprints()
        update = fitting.mc_update(self.pair, batch, label)
        self.assertGreater(update["grad_norm"], 0)
        self.assertIsNotNone(self.pair.mc.q_mlp[-1].bias.grad)
        self.assertNotEqual(before_mc, state_fingerprint(self.pair.mc.state_dict()))
        self.assertEqual(before_td, state_fingerprint(self.pair.td.critic.state_dict()))
        self.assertEqual(policy, self.fit_bundle.fingerprints())

    def test_equal_fixed_updates_use_native_td_polyak_and_whole_batch(self):
        case, batch, label, _ = self.prepare()
        initial = self.fit_bundle.fingerprints()
        observed_sizes = []
        original_td = self.pair.td.update

        def update(native_batch):
            observed_sizes.append((native_batch.num_transitions, int(native_batch.done.sum())))
            return original_td(native_batch)

        with patch.object(self.pair.td, "update", side_effect=update) as td_spy, patch.object(
                learning, "polyak_update", wraps=learning.polyak_update) as polyak_spy, patch.object(
                self.pair.mc_optimizer, "step", wraps=self.pair.mc_optimizer.step) as mc_spy:
            result = fitting.fit_pair(self.pair, batch, label, case["rows"], updates=4, evaluate_every=1)
        self.assertEqual(td_spy.call_count, 4)
        self.assertEqual(polyak_spy.call_count, 4)
        self.assertEqual(mc_spy.call_count, 4)
        self.assertEqual(observed_sizes, [(batch.num_transitions, 1)]*4)
        self.assertEqual(len(result["history"]), 8)
        self.assertEqual([x["update"] for x in result["evaluations"]], [0, 1, 2, 3, 4])
        self.assertEqual(self.fit_bundle.fingerprints(), initial)
        self.assertEqual(self.pair.td.update_count, self.pair.mc_updates)

    def test_fixed_batch_mutation_is_rejected(self):
        case, batch, label, _ = self.prepare()

        def mutate(snapshot, history):
            if snapshot["update"] == 1:
                batch.states.context[0, 0] += .001

        with self.assertRaisesRegex(ValueError, "Fixed training batch changed"):
            fitting.fit_pair(self.pair, batch, label, case["rows"], updates=1, evaluate_every=1, on_evaluation=mutate)

    def test_numerical_failure_is_not_convergence_failure(self):
        original = self.stable_discovery()
        with patch.object(fitting, "JOB_COUNT", 8), patch.object(fitting, "UPDATES", 3), patch.object(
                fitting, "EVALUATE_EVERY", 1), patch.object(fitting, "discover_checkpoint", side_effect=original), patch.object(
                fitting, "mc_update", side_effect=ValueError("injected nonfinite loss")):
            with self.assertRaisesRegex(ValueError, "nonfinite"):
                fitting.main(self.config_path, stage="run", output_dir="numerical", project_root=self.root)
        failure = ranking.read_artifact(self.root/"numerical"/"failure.json")
        self.assertFalse(failure["valid"])
        self.assertEqual(failure["completed_updates"], {"A_TD": 1, "B_MC": 0})
        self.assertFalse((self.root/"numerical"/"summary.json").exists())


class OutcomeTests(unittest.TestCase):
    def evaluations(self, a, b):
        return [{"update": index*50, "metrics": [{"update": index*50, "critic": arm, "mc_max_abs_error": error,
                                                  "mc_rmse": error/2} for arm, error in zip(fitting.ARMS, pair)]}
                for index, pair in enumerate(zip(a, b))]

    def test_all_four_interpretations_and_final_three_criterion(self):
        good, bad = [.5, .005, .004, .003], [.5, .2, .1, .05]
        for a, b, name in ((good, good, "both_fit"), (bad, good, "mc_only"), (good, bad, "td_only"), (bad, bad, "neither_fit")):
            result = fitting.convergence(self.evaluations(a, b), -1., 150)
            self.assertEqual(result["classification"], name)
            self.assertAlmostEqual(result["tolerance"], .01)
        result = fitting.convergence(self.evaluations(good+[.1], good+[.1]), -1., 200)
        self.assertEqual(result["classification"], "neither_fit")
        self.assertEqual(result["arms"]["A_TD"]["first_sustained_fit_update"], 150)

    def test_already_fitted_case_and_absolute_tolerance_floor(self):
        result = fitting.convergence(self.evaluations([.0001]*4, [.0001]*4), -.001, 150)
        self.assertTrue(result["initially_fitted_case"])
        self.assertEqual(result["tolerance"], .001)
        self.assertIn("already", " ".join(fitting.interpretation(result)))

    def test_completed_neither_fit_exits_successfully(self):
        with patch.object(fitting, "main", return_value={"valid": True, "classification": "neither_fit"}), patch(
                "sys.argv", ["fit_frozen_trajectory_critics"]), patch("sys.stdout", new_callable=io.StringIO):
            self.assertEqual(fitting.cli(), 0)


class ArtifactTests(FitFixture):
    def run_small(self, output, **kwargs):
        original = self.stable_discovery()
        with patch.object(fitting, "JOB_COUNT", 8), patch.object(fitting, "UPDATES", 3), patch.object(
                fitting, "EVALUATE_EVERY", 1), patch.object(fitting, "discover_checkpoint", side_effect=original):
            return fitting.main(self.config_path, stage="run", output_dir=output, project_root=self.root, **kwargs)

    def test_end_to_end_reports_final_weights_and_input_immutability(self):
        before = [p.read_bytes() for p in self.paths]
        result = self.run_small("stage_a")
        self.assertTrue(result["valid"])
        self.assertTrue(result["experiment_complete"])
        self.assertEqual(before, [p.read_bytes() for p in self.paths])
        output = self.root/"stage_a"
        summary = ranking.read_artifact(output/"summary.json")
        self.assertEqual(summary["updates_per_critic"], 3)
        self.assertFalse(summary["stage_b_authorized"])
        self.assertFalse(summary["full_study_authorized"])
        weights = torch.load(output/"final_disposable_critics.pt", weights_only=True)
        for arm in ("A_TD", "A_target", "B_MC"):
            self.assertEqual(state_fingerprint(weights[arm]), summary["final_fingerprints"][arm])
        for file in ("report.md", "predictions.csv", "evaluation_metrics.csv", "training_steps.csv", "predictions_vs_progress.html", "learning_curves.html"):
            self.assertTrue((output/file).is_file())
        index = ranking.read_artifact(output/"artifact_index.json")
        self.assertTrue(all(ranking.file_sha256(output/name) == sha for name, sha in index["files"].items()))
        self.assertEqual(len(index["progress_files"]), 4)

    def test_failed_preflight_never_calls_fitting(self):
        original_inspect = audit.inspect_td

        def fail(*args):
            checks, batch = original_inspect(*args)
            return checks+[{"name": "injected_mismatch", "passed": False}], batch

        with patch.object(audit, "inspect_td", side_effect=fail), patch.object(fitting, "fit_pair", side_effect=AssertionError("Must not fit")):
            result = self.run_small("failed_preflight")
        self.assertFalse(result["valid"])
        self.assertFalse(result["experiment_complete"])
        self.assertTrue((self.root/"failed_preflight"/"preflight.json").is_file())

    def create_prior_audit(self):
        result = audit.audit_checkpoint(self.observed, self.source, self.bundle, self.learner, self.meta,
                                        (self.reward_bank, self.mc_bank), self.bank_meta)
        self.assertTrue(result["mechanics_passed"])
        directory = self.root/"prior"
        directory.mkdir()
        project = {"instance_id": self.observed.instance_id, "graph_fingerprint": self.observed.graph_fingerprint,
                   "split": "train", "n_jobs": 8}
        identity = {"project": project, "config_sha256": self.config.sha256, "core_implementation_sha256": _implementations(),
                    "audit_implementation_sha256": audit.implementation_hashes()}
        ranking.save_artifact(directory/"manifest.json", {"identity": identity, "identity_sha256": ranking.digest_json(identity)})
        ranking.save_artifact(directory/"episode_100.json", result)
        ranking.save_artifact(directory/"scenario_banks.json", self.bank_meta)
        ranking.publish(directory/"scenario_banks.npz", ranking._npz_bytes(reward=self.reward_bank, reference=self.mc_bank))
        ranking.save_artifact(directory/"artifact_index.json", {"files": {p.name: ranking.file_sha256(p) for p in directory.iterdir()}})
        return directory

    def test_verified_priority1_bank_trajectory_and_reference_reuse(self):
        self.create_prior_audit()
        result = self.run_small("reuse", audit_dir="prior")
        self.assertTrue(result["valid"])
        case = ranking.read_artifact(self.root/"reuse"/"preflight.json")
        self.assertEqual(case["bank_metadata"]["origin"], "verified_priority1_audit")
        self.assertEqual(case["bank_metadata"]["reference_sha256"], self.bank_meta["reference_sha256"])

    def test_priority1_tamper_is_rejected(self):
        directory = self.create_prior_audit()
        (directory/"scenario_banks.npz").write_bytes(b"bad archive")
        with self.assertRaisesRegex(ValueError, "checksum/path mismatch"):
            self.run_small("tampered", audit_dir="prior")


class RealProjectTests(unittest.TestCase):
    @unittest.skipUnless((ranking.PROJECT_ROOT/"data/structured_rl/stochastic_instances_v2/instance_manifest.json").is_file()
                         and (ranking.PROJECT_ROOT/"checkpoints/SimpleLinkValuePredictor_Coaml.pth").is_file(),
                         "Prepared local data/original COAML weights unavailable")
    def test_real_32_job_short_paired_fit(self):
        previous = torch.get_num_threads()
        torch.set_num_threads(1)
        self.addCleanup(torch.set_num_threads, previous)
        config = fitting.load_experiment_config(ranking.DEFAULT_CONFIG)
        data = config.dataset(ranking.PROJECT_ROOT)
        manifest = json.loads((ranking.PROJECT_ROOT/config.dataset_manifest_path).read_bytes())
        sizes = {r["instance_id"]: r["n_jobs"] for r in manifest["records"]}
        observed, source = data.load(next(i for i in data.train_ids if sizes[i] == 32), split="train")
        bundle = build_policy("coaml", "pretrained", 0, ranking.PROJECT_ROOT/config.checkpoint_path)
        bundle.actor.requires_grad_(False)
        critic = build_critic(0)
        template = learning.CriticLearner(critic, bundle.actor, bundle.buffer_policy)
        metadata = {"episode": 100, "training_config": asdict(config.training_config(0, "coaml")),
                    "critic_learning_config": template.config, "saved_adam_groups": template.optimizer.state_dict()["param_groups"], "reward_draws": {}}
        pair = fitting.initialize_pair(bundle, critic, metadata)
        case, batch, label, _ = fitting.prepare_case(observed, source, pair, metadata, ranking.PROJECT_ROOT)
        self.assertTrue(case["mechanics_passed"], [c for c in case["checks"] if not c["passed"]])
        result = fitting.fit_pair(pair, batch, label, case["rows"], updates=10, evaluate_every=5)
        self.assertEqual(pair.td.update_count, 10)
        self.assertEqual(pair.mc_updates, 10)
        self.assertEqual(len(result["history"]), 20)
        self.assertTrue(result["actor_buffers_unchanged"])


if __name__ == "__main__":
    unittest.main()
