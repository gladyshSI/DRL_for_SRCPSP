"""Frozen TD trajectory mechanics, copied optimization and cluster artifacts."""

from dataclasses import replace
import json
import random
import unittest
from unittest.mock import patch

import numpy as np
import torch

from rl import critic_learning as learning
from rl.critic import build_critic
from rl.policy_factory import build_policy, state_fingerprint
from rl.training_checkpoint import _digest
from srl import audit_td_trajectory as audit
from srl import diagnose_critic_ranking as ranking
from tests.test_critic_ranking_diagnostic import DiagnosticFixture


class TDAuditFixture(DiagnosticFixture):
    def setUp(self):
        super().setUp()
        learner = learning.CriticLearner(self.critic, self.bundle.actor, self.bundle.buffer_policy)
        with torch.no_grad():
            for parameter in learner.target.parameters():
                parameter.add_(.02)
        optimizer = learner.optimizer.state_dict()
        parameters = [p for group in learner.optimizer.param_groups for p in group["params"]]
        ids = [i for group in optimizer["param_groups"] for i in group["params"]]
        for parameter, key in zip(parameters, ids):
            optimizer["state"][key] = {"step": torch.tensor(7.), "exp_avg": torch.full_like(parameter, .001),
                                       "exp_avg_sq": torch.full_like(parameter, .002)}
        self.saved_target = dict(learner.target.state_dict())
        self.saved_optimizer = optimizer

        def complete(payload):
            payload.update(target=self.saved_target, critic_optimizer=optimizer, critic_config=learner.config)
            payload["counters"]["critic"] = 7

        for path in self.paths:
            self.rewrite(path, complete)
        data = self.config.dataset(self.root)
        self.observed, self.source = data.load(data.train_ids[0], split="train")
        self.bundle, self.learner, self.meta = audit.load_learner(self.paths[0], self.config, self.root)
        self.checkpoints = ranking.discover_checkpoints(self.config, self.root)
        self.reward_bank, self.mc_bank, self.bank_meta = audit.make_banks(self.source, self.checkpoints)

    def trajectory(self):
        return audit.collect_trajectory(self.observed, self.source, self.bundle,
                                        self.meta["training_config"]["objective"], self.reward_bank,
                                        self.bank_meta["reward"]["draw_index"])


class LoadingAndScenarioTests(TDAuditFixture):
    def test_restores_actual_target_and_saved_adam_moments(self):
        self.assertNotEqual(state_fingerprint(self.learner.critic.state_dict()), state_fingerprint(self.learner.target.state_dict()))
        self.assertEqual(state_fingerprint(self.saved_target), self.meta["target_sha256"])
        self.assertEqual(_digest(self.saved_optimizer), _digest(self.learner.optimizer.state_dict()))
        self.assertEqual(self.learner.update_count, 7)
        self.assertFalse(any(p.requires_grad for p in self.bundle.actor.parameters()))
        self.assertTrue(all(not p.requires_grad and p.grad is None for p in self.learner.target.parameters()))

    def test_reward_and_reference_banks_are_fresh_distinct_and_shared(self):
        reward, mc, meta = audit.make_banks(self.source, self.checkpoints)
        np.testing.assert_array_equal(reward, self.reward_bank)
        np.testing.assert_array_equal(mc, self.mc_bank)
        self.assertEqual(len(reward), self.meta["training_config"]["train_scenarios"])
        self.assertEqual(len(mc), 4096)
        self.assertEqual(len(meta["reference_blocks"]), 8)
        indices = [meta["reward"]["draw_index"]]+[b["draw_index"] for b in meta["reference_blocks"]]
        self.assertEqual(len(set(indices)), 9)
        self.assertGreater(min(indices), ranking.scenario_draw_base(self.checkpoints)+8)

    def test_plan_is_read_only_and_does_not_step_optimizer(self):
        before = {p.relative_to(self.root) for p in self.root.rglob("*")}
        with patch.object(audit, "JOB_COUNT", 8), patch("torch.optim.Adam.step", side_effect=AssertionError("No step in plan")):
            plan = audit.main(self.config_path, project_root=self.root)
        self.assertEqual(before, {p.relative_to(self.root) for p in self.root.rglob("*")})
        self.assertTrue(plan["read_only"])
        self.assertEqual(plan["identity"]["project"]["n_jobs"], 8)

    def test_instance_override_rejects_nontraining_and_wrong_size(self):
        with self.assertRaisesRegex(ValueError, "32-job"):
            audit.choose_project(self.config, self.root, self.checkpoints, self.observed.instance_id)
        with patch.object(audit, "JOB_COUNT", 8):
            data = self.config.dataset(self.root)
            with self.assertRaisesRegex(ValueError, "actual training pool"):
                audit.choose_project(self.config, self.root, self.checkpoints, data.validation_ids[0])

    def test_missing_target_and_optimizer_state_are_rejected(self):
        self.rewrite(self.paths[0], lambda p: p.pop("target"))
        with self.assertRaisesRegex(ValueError, "saved target/Adam"):
            audit.load_learner(self.paths[0], self.config, self.root)
        self.rewrite(self.paths[1], lambda p: p["critic_optimizer"]["param_groups"][0].update(lr=99.))
        with self.assertRaisesRegex(ValueError, "Optimizer parameter"):
            audit.load_learner(self.paths[1], self.config, self.root)


class TrajectoryAndUpdateTests(TDAuditFixture):
    def test_trace_reward_mask_next_controls_and_replay_representation(self):
        transitions, rows, states, schedule, checks = self.trajectory()
        self.assertTrue(all(c["passed"] for c in checks))
        self.assertTrue(all(r["reward_raw"] == 0 for r in rows[:-1]))
        self.assertEqual([r["done"] for r in rows], [False]*(len(rows)-1)+[True])
        self.assertIsNone(transitions[-1].next_state)
        self.assertLess(rows[-1]["reward_raw"], 0)
        td_checks, batch = audit.inspect_td(transitions, self.bundle, self.learner, rows)
        self.assertTrue(all(c["passed"] for c in td_checks), [c for c in td_checks if not c["passed"]])
        self.assertEqual(rows[-1]["bootstrap_contribution"], 0.)
        self.assertIsNone(rows[-1]["q_target_next"])
        self.assertIsNone(rows[-1]["next_action"])
        self.assertEqual(rows[-1]["td_target"], float(torch.tensor(rows[-1]["reward_raw"], dtype=torch.float32)))
        self.assertEqual(len(states), batch.num_transitions)
        for i in range(len(rows)-1):
            self.assertEqual(rows[i]["next_action"], rows[i+1]["action"])
            self.assertEqual(rows[i]["next_buffers"], rows[i+1]["buffers"])

    def test_mc_reference_has_separate_bank_uncertainty(self):
        _, rows, _, schedule, _ = self.trajectory()
        ref = audit.return_reference(schedule, self.reward_bank, self.mc_bank)
        self.assertEqual(ref["terminal_reward_expected"], rows[-1]["reward_raw"])
        self.assertEqual(ref["mc_return"]["n_scenarios"], 4096)
        self.assertEqual(ref["reward_bank_return"]["n_scenarios"], len(self.reward_bank))
        self.assertGreaterEqual(ref["mc_return"]["upper"], ref["mc_return"]["lower"])
        self.assertEqual(ref["reward_minus_mc_return"]["method"], "independent-bank-Welch-t")

    def test_one_update_uses_restored_moments_and_polyak_after_optimizer(self):
        transitions, rows, _, _, _ = self.trajectory()
        _, batch = audit.inspect_td(transitions, self.bundle, self.learner, rows)
        before_files = [p.read_bytes() for p in self.paths]
        policy = self.bundle.fingerprints()
        result = audit.copied_update(self.bundle, self.learner, batch)
        self.assertTrue(result["performed"])
        self.assertTrue(all(c["passed"] for c in result["checks"]), [c for c in result["checks"] if not c["passed"]])
        self.assertEqual(self.learner.update_count, 8)
        self.assertEqual(before_files, [p.read_bytes() for p in self.paths])
        self.assertEqual(self.bundle.fingerprints(), policy)
        self.assertEqual(result["optimizer_before_sha256"], _digest(self.saved_optimizer))
        self.assertGreater(result["online_delta_l2"], 0)

    def test_wrong_discount_or_terminal_mask_is_detected_and_update_skipped(self):
        original_targets = learning.compute_td_targets

        def incorrect(batch, *args):
            return .99*original_targets(batch, *args)

        before = state_fingerprint(self.learner.critic.state_dict())
        with patch.object(learning, "compute_td_targets", side_effect=incorrect):
            result = audit.audit_checkpoint(self.observed, self.source, self.bundle, self.learner,
                                            self.meta, (self.reward_bank, self.mc_bank), self.bank_meta)
        self.assertFalse(result["mechanics_passed"])
        self.assertFalse(result["copied_update"]["performed"])
        self.assertTrue(any(not c["passed"] and "target_arithmetic" in c["name"] for c in result["checks"]))
        self.assertEqual(state_fingerprint(self.learner.critic.state_dict()), before)

    def test_incorrect_next_buffer_is_detected(self):
        transitions, rows, _, _, _ = self.trajectory()
        original_decode = learning.decode_next_actions

        def wrong_buffers(*args):
            decoded = original_decode(*args)
            return replace(decoded, buffers=1-decoded.buffers)

        with patch.object(learning, "decode_next_actions", side_effect=wrong_buffers):
            checks, _ = audit.inspect_td(transitions, self.bundle, self.learner, rows)
        self.assertTrue(any(not c["passed"] and "next_buffers" in c["name"] for c in checks))

    def test_incorrect_next_matching_is_detected_with_score_evidence(self):
        transitions, rows, _, _, _ = self.trajectory()
        original_decode = learning.decode_next_actions

        def wrong_action(*args):
            decoded = original_decode(*args)
            changed = torch.zeros_like(decoded.actions)
            for edge in decoded.actions.nonzero().flatten().tolist():
                graph_id = int(decoded.pair_batch[edge])
                worker = (int(decoded.pair_worker_ids[edge])+1) % int(decoded.n_workers[graph_id])
                mask = ((decoded.pair_batch == graph_id) & (decoded.pair_worker_ids == worker)
                        & (decoded.pair_job_ids == decoded.pair_job_ids[edge]))
                changed[mask.nonzero().flatten()[0]] = 1
            return replace(decoded, actions=changed)

        with patch.object(learning, "decode_next_actions", side_effect=wrong_action):
            checks, _ = audit.inspect_td(transitions, self.bundle, self.learner, rows)
        mismatch = next(c for c in checks if not c["passed"] and "next_action" in c["name"])
        self.assertIn("batch_scores", mismatch)
        self.assertIn("trajectory_scores", mismatch)
        self.assertIn("near_tie", mismatch)

    def test_nonterminal_reward_bug_is_a_mechanical_failure(self):
        original_step = audit.HiddenRewardSchedulingEnv.step

        def bad_reward(env, *args, **kwargs):
            graph, reward, done, info = original_step(env, *args, **kwargs)
            return graph, reward if done else 1., done, info

        with patch.object(audit.HiddenRewardSchedulingEnv, "step", bad_reward):
            result = audit.audit_checkpoint(self.observed, self.source, self.bundle, self.learner,
                                            self.meta, (self.reward_bank, self.mc_bank), self.bank_meta)
        self.assertFalse(result["mechanics_passed"])
        self.assertFalse(result["copied_update"]["performed"])
        self.assertFalse(next(c["passed"] for c in result["checks"] if c["name"] == "nonterminal_rewards_exactly_zero"))

    def test_representation_mismatch_reports_the_first_field(self):
        transitions, rows, _, _, _ = self.trajectory()
        original_batch = audit.batch_transitions

        def incorrect(items):
            batch = original_batch(items)
            return replace(batch, states=replace(batch.states, context=batch.states.context+.001))

        with patch.object(audit, "batch_transitions", side_effect=incorrect):
            checks, _ = audit.inspect_td(transitions, self.bundle, self.learner, rows)
        mismatch = next(c for c in checks if not c["passed"] and "current_state" in c["name"])
        self.assertEqual(mismatch["first_difference"], "context")

    def test_missing_polyak_update_is_detected(self):
        transitions, rows, _, _, _ = self.trajectory()
        _, batch = audit.inspect_td(transitions, self.bundle, self.learner, rows)
        with patch.object(learning, "polyak_update", side_effect=lambda *args: None):
            result = audit.copied_update(self.bundle, self.learner, batch)
        self.assertFalse(next(c["passed"] for c in result["checks"] if c["name"] == "polyak_independent_equation"))

    def test_end_to_end_reports_and_checkpoint_immutability(self):
        before = [p.read_bytes() for p in self.paths]
        rng = torch.get_rng_state().clone(), random.getstate(), np.random.get_state()
        original_load = audit.load_learner

        def load_with_unambiguous_fixture_actor(*args):
            # The tiny chain fixture can have mathematically symmetric idle
            # workers. Use integer utilities for the success-path artifact test;
            # other tests exercise the saved neural actor and mismatch detection.
            bundle, learner, metadata = original_load(*args)

            def scores(graph):
                source = graph.edges_eval_index[0]
                offsets = graph.ptr[graph.batch[source]] if getattr(graph, "ptr", None) is not None else 0
                return 100.-(source-offsets).double()

            bundle.actor.edge_scores = scores
            return bundle, learner, metadata

        with patch.object(audit, "JOB_COUNT", 8), patch.object(audit, "load_learner", side_effect=load_with_unambiguous_fixture_actor):
            result = audit.main(self.config_path, stage="run", output_dir="td_audit", project_root=self.root)
        self.assertTrue(result["audit_complete"])
        output = self.root/"td_audit"
        failures = [c for episode in (100, 200) for c in ranking.read_artifact(output/f"episode_{episode}.json")["checks"] if not c["passed"]]
        self.assertTrue(result["mechanics_passed"], failures)
        self.assertEqual(before, [p.read_bytes() for p in self.paths])
        self.assertTrue((output/"transitions.csv").is_file())
        self.assertTrue((output/"q_progress.html").is_file())
        self.assertIn("Limits and next action", (output/"report.md").read_text(encoding="utf-8"))
        summary = ranking.read_artifact(output/"summary.json")
        self.assertFalse(summary["full_study_authorized"])
        self.assertFalse(summary["historical_polyak_verified"])
        for episode in (100, 200):
            report = ranking.read_artifact(output/f"episode_{episode}.json")
            self.assertTrue(report["copied_update"]["performed"])
            self.assertEqual(len(report["observable_states"]), len(report["rows"]))
        index = ranking.read_artifact(output/"artifact_index.json")
        self.assertTrue(all(ranking.file_sha256(output/name) == checksum for name, checksum in index["files"].items()))
        torch.testing.assert_close(torch.get_rng_state(), rng[0], rtol=0, atol=0)
        self.assertEqual(random.getstate(), rng[1])
        np.testing.assert_array_equal(np.random.get_state()[1], rng[2][1])


class RealProjectTests(unittest.TestCase):
    @unittest.skipUnless((ranking.PROJECT_ROOT/"data/structured_rl/stochastic_instances_v2/instance_manifest.json").is_file()
                         and (ranking.PROJECT_ROOT/"checkpoints/SimpleLinkValuePredictor_Coaml.pth").is_file(),
                         "Prepared local data/original COAML weights unavailable")
    def test_real_32_job_training_path_with_one_disposable_update(self):
        previous = torch.get_num_threads()
        torch.set_num_threads(1)
        self.addCleanup(torch.set_num_threads, previous)
        config = audit.load_experiment_config(ranking.DEFAULT_CONFIG)
        data = config.dataset(ranking.PROJECT_ROOT)
        manifest = json.loads((ranking.PROJECT_ROOT/config.dataset_manifest_path).read_bytes())
        sizes = {r["instance_id"]: r["n_jobs"] for r in manifest["records"]}
        observed, source = data.load(next(i for i in data.train_ids if sizes[i] == 32), split="train")
        bundle = build_policy("coaml", "pretrained", 0, ranking.PROJECT_ROOT/config.checkpoint_path)
        bundle.actor.requires_grad_(False)
        learner = learning.CriticLearner(build_critic(0), bundle.actor, bundle.buffer_policy)
        metadata = {"episode": 100, "training_config": {"objective": config.objective},
                    "critic_learning_config": learner.config}
        checkpoint_meta = [{"reward_draws": {}, "training_config": {"train_scenarios": 256}}]
        reward, mc, bank_meta = audit.make_banks(source, checkpoint_meta)
        result = audit.audit_checkpoint(observed, source, bundle, learner, metadata, (reward, mc), bank_meta)
        self.assertTrue(result["mechanics_passed"], [c for c in result["checks"] if not c["passed"]])
        self.assertEqual(result["n_jobs"], 32)
        self.assertTrue(result["copied_update"]["performed"])


if __name__ == "__main__":
    unittest.main()
