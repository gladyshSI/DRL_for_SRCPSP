"""Scratch initialization, matched budgets, objective direction and persistence."""

import ast
from dataclasses import replace
import inspect
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from rl.graph_dataset import PROJECT_ROOT
from rl.policy_factory import build_policy, load_policy, state_fingerprint
from rl.critic import build_critic
from rl.training_checkpoint import _digest
from srl.large_scale_coaml.common import load_config
from srl.large_scale_coaml.learning import td3_targets
from srl.large_scale_coaml.replay import make_batch
from srl.large_scale_coaml.banks import collect_bank
from srl.large_scale_coaml.trainer import collect_episode, Session as OriginalSession
from srl.large_scale_scratch.common import load_spec, ScratchSpec, publish_json, read_tensors, require_smoke
from srl.large_scale_scratch.__main__ import local_fixture
from srl.large_scale_scratch.trainer import Session
from srl.large_scale_scratch.diagnostics import fixed_action_test
from srl.large_scale_scratch.reporting import pair_rows, training_report
from tests.test_srl_policy_factory import write_checkpoint
from tests.test_large_scale_coaml import indexed_episode
from tests.test_srl_critic_learning import constant_q


class ProtocolTests(unittest.TestCase):
    def test_exact_main_budget_and_single_seed_spec(self):
        spec, cfg = load_spec(), load_config()
        self.assertEqual(spec.source_config_sha256, cfg.sha256)
        self.assertEqual((spec.arm, spec.seed, spec.partition), ("D", 0, "RTX6000Node"))
        self.assertEqual(cfg.episodes, 2000)
        self.assertEqual(cfg.critic_warmup_updates+(cfg.episodes-cfg.replay_warmup_projects)*cfg.critic_updates_per_episode, 58600)
        self.assertEqual((cfg.actor_lr, cfg.critic_lr, cfg.n_candidates, cfg.gamma, cfg.reward_scale), (3e-6, 1e-3, 16, 1, 100))
        for change in ({"seed": 1}, {"arm": "A"}, {"actor_init": "coaml"}, {"partition": "RTX8000Nodes"}):
            with self.assertRaises(ValueError):
                ScratchSpec(**{**spec.to_dict(), **change})

    def test_algorithm_and_update_schedule_are_identical_to_original(self):
        import textwrap
        for name in ("_critic_step", "train_episode", "drift"):
            original = ast.parse(textwrap.dedent(inspect.getsource(getattr(OriginalSession, name))))
            scratch = ast.parse(textwrap.dedent(inspect.getsource(getattr(Session, name))))
            self.assertEqual(ast.dump(original), ast.dump(scratch), name)

    def test_three_step_signs_and_terminal_boundaries(self):
        ep = indexed_episode()
        ep.rewards = [-.1, -.2, -.3, -.4, -.5]
        batch = make_batch([(ep, t) for t in range(5)])
        critic = build_critic(0)
        with patch("srl.large_scale_coaml.learning.decode_next_actions", return_value=batch.bootstrap_states), \
                patch.object(critic, "forward", return_value=torch.full((2,), -2.)):
            actual = td3_targets(batch, critic, None, None)
        torch.testing.assert_close(actual, torch.tensor([-2.6, -2.9, -1.2, -.9, -.5]))

    def test_pairing_rejects_different_scenarios(self):
        row = {"instance_id": "x", "n_jobs": 32, "scenario_bank_sha256": "a", "n_scenarios": 1024, "J": 12}
        self.assertEqual(pair_rows([row], [{**row, "J": 15}])[0]["delta_J"], -3)
        for change in ({"scenario_bank_sha256": "b"}, {"n_scenarios": 512}, {"instance_id": "y"}):
            with self.assertRaises(ValueError):
                pair_rows([row], [{**row, **change}])

    def test_local_smoke_cannot_authorize_production(self):
        from rl.training_checkpoint import _environment
        from srl.large_scale_scratch.common import smoke_identity
        spec = load_spec()
        proof = {"scope": "local_fixture_not_production"}
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            path = root/spec.directory/"smoke/one/smoke_result.json"
            publish_json(path, {"passed": True, "identity": smoke_identity(spec, proof),
                "environment": _environment(), "production_eligible": False,
                "cuda_probe": {"passed": True}})
            with patch("srl.large_scale_scratch.common.PROJECT_ROOT", root), self.assertRaises(ValueError):
                require_smoke(spec, proof)

    def test_missing_authoritative_selection_is_not_regenerated(self):
        from srl.large_scale_scratch.common import bind_protocol
        cfg = load_config()
        spec = replace(load_spec(), source_config="source.json")
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root/"source.json").write_text(json.dumps({"schema_version": 1, **cfg.to_dict()}))
            with patch("srl.large_scale_scratch.common.PROJECT_ROOT", root), \
                    patch("srl.large_scale_coaml.data.select_data", side_effect=AssertionError("regenerated")), \
                    self.assertRaises(FileNotFoundError):
                bind_protocol(spec)

    def test_additions_installer_preserves_shared_files_and_rejects_collisions(self):
        from srl.install_large_scale_scratch_bundle import install
        with tempfile.TemporaryDirectory() as temporary:
            root, stage = Path(temporary)/"root", Path(temporary)/"stage"
            (root/"rl").mkdir(parents=True)
            (root/"rl/existing.py").write_bytes(b"existing")
            name = "srl/large_scale_scratch/example.py"
            (stage/name).parent.mkdir(parents=True)
            (stage/name).write_bytes(b"new")
            manifest = {"format": "scratch200-addon-v1", "files": {name: hashlib.sha256(b"new").hexdigest()},
                "required_shared_sha256": {"rl/existing.py": hashlib.sha256(b"existing").hexdigest()}}
            (stage/"scratch200_transfer_manifest.json").write_text(json.dumps(manifest))
            result = install(root, stage)
            self.assertEqual(result["shared_files_modified"], 0)
            self.assertEqual((root/"rl/existing.py").read_bytes(), b"existing")
            self.assertEqual(install(root, stage)["added_files"], 0)
            (root/name).write_bytes(b"different")
            with self.assertRaises(FileExistsError):
                install(root, stage)
            self.assertEqual((root/name).read_bytes(), b"different")
            (root/name).write_bytes(b"new")
            second = "srl/large_scale_scratch/second.py"
            (stage/second).write_bytes(b"second")
            manifest["files"][second] = hashlib.sha256(b"second").hexdigest()
            (stage/"scratch200_transfer_manifest.json").write_text(json.dumps(manifest))
            (root/"rl/existing.py").write_bytes(b"changed shared file")
            with self.assertRaises(ValueError):
                install(root, stage)
            self.assertFalse((root/second).exists())


class ScratchReportingTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix="scratch200_report_")
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.scratch = self.root/"scratch"
        self.source = self.root/"production/trials/D_seed0"
        self.rows = [{"instance_id": f"project_{size}", "n_jobs": size,
            "scenario_bank_sha256": f"bank_{size}", "n_scenarios": 32,
            "J": 12., "C": 10., "D": 2., "baseline_J": 15., "delta_J": -3.}
            for size in (32, 62)]
        self.write_run(self.scratch, self.rows)

    def write_run(self, directory, rows, *, selection="same_selection"):
        validation = {"episode": 0, "rows": rows, "critic_diagnostics": [],
            "mean_J": 12., "mean_C": 10., "mean_D": 2., "mean_delta_J": -3.}
        state = {"status": "complete", "best": {"episode": 0},
            "dataset": {"selection_sha256": selection},
            "run_identity": {"comparison_directory": "production"},
            "config": {"bootstrap_replicates": 20}, "progress_files": {},
            "validation_files": {"0": "validation.json"},
            "baseline": {r["instance_id"]: {"C": 13., "D": 2.} for r in rows}}
        directory.mkdir(parents=True, exist_ok=True)
        (directory/"result.json").write_text(json.dumps(state), encoding="utf-8")
        (directory/"validation.json").write_text(json.dumps(validation), encoding="utf-8")

    def test_smoke_report_ignores_existing_production_context(self):
        production_rows = [{**r, "instance_id": "production_"+r["instance_id"],
            "n_scenarios": 1024, "scenario_bank_sha256": "production_bank"} for r in self.rows]
        self.write_run(self.source, production_rows)
        from srl.large_scale_scratch.reporting import load_run
        def own_run_only(directory, *, source=False):
            self.assertFalse(source, "Smoke report tried to load production context")
            return load_run(directory)
        with patch("srl.large_scale_scratch.reporting.PROJECT_ROOT", self.root), \
                patch("srl.large_scale_scratch.reporting.load_run", side_effect=own_run_only), \
                patch("srl.large_scale_coaml.rewards.scenario_objectives", side_effect=AssertionError("report simulated")):
            result = training_report(self.scratch, include_context=False)
        output = Path(result["directory"])
        summary = json.loads((output/"summary.json").read_bytes())
        self.assertFalse(summary["include_context"])
        self.assertFalse(summary["identity"]["include_context"])
        self.assertEqual(summary["comparison_sources"], {})
        self.assertFalse(summary["pretrained_D_seed0_available"])
        for metrics in summary["summaries"].values():
            self.assertEqual(set(metrics), {"COAML", "random_initial"})
            self.assertEqual(metrics["COAML"]["all"]["mean_delta_J"], -3.)
            self.assertEqual(metrics["random_initial"]["all"]["mean_delta_J"], 0.)
        self.assertIn("intentionally excluded", (output/"report.md").read_text(encoding="utf-8"))
        self.assertTrue((output/"training_curves.html").is_file())
        self.assertTrue((output/"paired_summary.csv").is_file())

    def test_production_report_includes_matching_context(self):
        self.write_run(self.source, self.rows)
        with patch("srl.large_scale_scratch.reporting.PROJECT_ROOT", self.root):
            result = training_report(self.scratch)
            smoke = training_report(self.scratch, include_context=False)
        self.assertNotEqual(result["directory"], smoke["directory"])
        summary = json.loads((Path(result["directory"])/"summary.json").read_bytes())
        self.assertTrue(summary["include_context"])
        self.assertTrue(summary["pretrained_D_seed0_available"])
        self.assertIn("D_seed0", summary["comparison_sources"])
        self.assertIn("D_seed0_final", summary["summaries"])
        self.assertIn("pretrained_D_seed0_selected", summary["summaries"]["scratch_final"])

    def test_production_report_rejects_unpaired_context(self):
        for change, message in (({"instance_id": "other"}, "projects differ"),
                ({"n_scenarios": 1024}, "scenarios are not paired"),
                ({"scenario_bank_sha256": "other"}, "scenarios are not paired")):
            with self.subTest(change=change):
                self.write_run(self.source, [{**self.rows[0], **change}, self.rows[1]])
                with patch("srl.large_scale_scratch.reporting.PROJECT_ROOT", self.root), \
                        self.assertRaisesRegex(ValueError, message):
                    training_report(self.scratch)


class ScratchIntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(1)
        cls.config, cls.dataset, _, _ = local_fixture(load_spec())
        cls.dataset = cls.dataset.subset(1, 1)
        cls.temp = tempfile.TemporaryDirectory(prefix="scratch200_test_")
        cls.root = Path(cls.temp.name)
        cls.checkpoint = write_checkpoint(cls.root/"tiny.pth")
        cls.cfg = replace(cls.config.profile("smoke"), checkpoint=str(cls.checkpoint), train_per_size=1,
            replay_warmup_projects=2, critic_warmup_updates=2, critic_updates_per_episode=2,
            episodes=4, bank_max_actions=3, bank_max_proposals=16, bank_scenarios=8,
            train_scenarios=8, validation_scenarios=8, n_candidates=8, bootstrap_replicates=20)
        cls.identity = {"scope": "unit_only", "initialization": "scratch", "arm": "D", "seed": 0}

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()
        torch.set_num_threads(cls.threads)

    def session(self, name, **changes):
        return Session(replace(self.cfg, **changes), self.dataset, "D", 0, self.root/name,
            scale=.01, gap_weight=.020113658235405587, calibration_identity="UNIT_ONLY", run_identity=self.identity)

    def test_scratch_factory_and_frozen_buffers(self):
        session = self.session("initial")
        scratch = build_policy("scratch", "pretrained", 0, checkpoint_path=self.checkpoint)
        coaml = build_policy("coaml", "pretrained", 0, checkpoint_path=self.checkpoint)
        self.assertEqual(session.policy.fingerprints(), scratch.fingerprints())
        self.assertNotEqual(session.policy.fingerprints()["actor"], coaml.fingerprints()["actor"])
        self.assertEqual(session.policy.fingerprints()["buffers"], coaml.fingerprints()["buffers"])
        self.assertEqual(session.initial_critic_sha256, state_fingerprint(build_critic(0).state_dict()))
        self.assertEqual(session.policy.buffer_policy.threshold, .5)
        self.assertTrue(all(not p.requires_grad for p in session.policy.buffer_policy.parameters()))
        self.assertEqual(load_policy(session.directory/"policies/initial.pt").metadata["init_mode"], "scratch")

    def test_dense_parity_and_remaining_targets_on_real_projects(self):
        session = self.session("parity")
        for identifier in self.dataset.train_ids:
            observed, source = self.dataset.load(identifier, role="train")
            episode, _ = collect_episode(observed, source, session.policy, 1, 0, "dense", 16, 11)
            self.assertLessEqual(max(episode.rewards), 1e-12)
            self.assertLess(abs(sum(episode.rewards)+episode.prefix_costs[-1]/100), 1e-10)
            step = len(episode.states)//2
            bank = collect_bank(observed, source, session.policy, episode, step, self.cfg,
                seed=81, bank_id="unit_bank", role="training_monitor")
            expected = -(bank.objectives-bank.prefix_costs[None, :]).mean(1)/100
            torch.testing.assert_close(bank.targets("dense").double(), expected, rtol=1e-6, atol=1e-6)
            self.assertGreater(float(bank.prefix_costs.mean()), 0)
            self.assertNotEqual(bank.provenance["scenario_bank_sha256"], episode.provenance["scenario_bank_sha256"])

    def test_updates_have_correct_gradient_isolation_and_polyak(self):
        session = self.session("gradients")
        episodes = []
        for index, identifier in enumerate(self.dataset.train_ids):
            observed, source = self.dataset.load(identifier, role="train")
            episode, _ = collect_episode(observed, source, session.policy, index, 0, "dense", 8, 3)
            episodes.append(episode)
        batch = make_batch([(e, 0) for e in episodes])
        target_before = {k: v.clone() for k, v in session.learner.target.state_dict().items()}
        session.learner.update(batch)
        self.assertTrue(all(p.grad is None for p in session.policy.actor.parameters()))
        self.assertTrue(all(p.grad is None for p in session.policy.buffer_policy.parameters()))
        for key, value in session.learner.target.state_dict().items():
            torch.testing.assert_close(value, .995*target_before[key]+.005*session.critic.state_dict()[key])
        critic_before = _digest(dict(session.critic.state_dict()))
        grad_before = [None if p.grad is None else p.grad.clone() for p in session.critic.parameters()]
        from rl.matching_adapter import solve_progress_matching
        requires_grad = []
        def solver(src, dst, scores):
            requires_grad.append(scores.requires_grad)
            return solve_progress_matching(src, dst, scores)
        with patch("rl.actor_learning.solve_progress_matching", side_effect=solver):
            stats = session.actor.update(batch.states)
        self.assertTrue(np.isfinite(stats.grad_norm))
        self.assertTrue(requires_grad and not any(requires_grad))
        self.assertEqual(_digest(dict(session.critic.state_dict())), critic_before)
        for old, parameter in zip(grad_before, session.critic.parameters()):
            if old is None:
                self.assertIsNone(parameter.grad)
            else:
                torch.testing.assert_close(parameter.grad, old, rtol=0, atol=0)

    def test_fixed_action_direction_and_preference_are_separate(self):
        session = self.session("sign")
        observed, source = self.dataset.load(self.dataset.train_ids[0], role="train")
        initial = session.policy.fingerprints()
        result = fixed_action_test(observed, source, session.policy, self.cfg, .01, .020113658235405587, fitting_steps=10)
        self.assertTrue(result["passed"], result)
        self.assertFalse(result["direction"]["true_J_improvement_guaranteed"])
        self.assertEqual(session.policy.fingerprints(), initial)
        self.assertEqual(session.actor.update_count, 0)

    def test_resume_warmup_reference_and_report(self):
        uninterrupted, resumed = self.session("whole"), self.session("resume")
        uninterrupted.run(progress=False)
        resumed.run(until=3, progress=False)
        checkpoint = resumed.directory/resumed.last_checkpoint
        with self.assertRaises(ValueError):
            Session.resume(checkpoint, self.dataset, expected_identity={"wrong": True})
        resumed = Session.resume(checkpoint, self.dataset, expected_config=self.cfg, expected_identity=self.identity)
        resumed.run(progress=False)
        for name in ("critic",):
            self.assertEqual(_digest(dict(getattr(uninterrupted, name).state_dict())), _digest(dict(getattr(resumed, name).state_dict())))
        self.assertEqual(uninterrupted.policy.fingerprints(), resumed.policy.fingerprints())
        self.assertEqual(_digest(uninterrupted.actor.optimizer.state_dict()), _digest(resumed.actor.optimizer.state_dict()))
        self.assertEqual(_digest(uninterrupted.learner.optimizer.state_dict()), _digest(resumed.learner.optimizer.state_dict()))
        self.assertEqual(_digest(dict(uninterrupted.learner.target.state_dict())), _digest(dict(resumed.learner.target.state_dict())))
        self.assertEqual(uninterrupted.replay.sample_visits, resumed.replay.sample_visits)
        self.assertEqual(uninterrupted.banks.visits, resumed.banks.visits)
        self.assertEqual(uninterrupted.first_actor_update, {"episode": 3, "preceding_critic_updates": 4, "distinct_projects": 2})
        self.assertEqual(uninterrupted.learner.update_count, 6)
        self.assertTrue(all(v == 2 for v in uninterrupted.project_visits.values()))
        self.assertTrue(all(v["baseline_kind"] == "frozen_COAML" for v in uninterrupted.validations))
        for validation in uninterrupted.validations:
            for row in validation["rows"]:
                self.assertAlmostEqual(row["delta_J"], row["J"]-row["baseline_J"])
                self.assertAlmostEqual(row["delta_initial_J"], row["J"]-row["initial_J"])
        with patch("srl.large_scale_coaml.rewards.scenario_objectives", side_effect=AssertionError("report simulated")):
            result = training_report(uninterrupted.directory)
        self.assertTrue((Path(result["directory"])/"training_curves.html").exists())
        self.assertTrue((Path(result["directory"])/"paired_summary.csv").exists())
        self.assertFalse(json.loads((Path(result["directory"])/"summary.json").read_bytes())["test_scenarios_opened"])

    def test_fixed_probes_never_enter_optimizer_banks(self):
        session = self.session("probes", diagnostic_projects_per_size=1)
        session.validate()
        self.assertEqual(len(session.fixed_probes), 2)
        self.assertEqual(len(session.banks.banks), 0)
        before = _digest(session.fixed_probes)
        session.train_episode()
        session.validate()
        self.assertEqual(before, _digest(session.fixed_probes))
        self.assertTrue(all(d["never_used_for_optimizer"] for d in session.validations[-1]["critic_diagnostics"] if d.get("fixed_state_probe")))

    def test_orphan_progress_is_retained_but_not_reused(self):
        session = self.session("orphan")
        session.run(until=2, progress=False)
        checkpoint = session.directory/session.last_checkpoint
        session.train_episode()
        orphan = session.directory/session.progress_files["3"]
        contents = orphan.read_bytes()
        expected = session.policy.fingerprints()
        resumed = Session.resume(checkpoint, self.dataset, expected_config=self.cfg, expected_identity=self.identity)
        resumed.train_episode()
        self.assertEqual(resumed.policy.fingerprints(), expected)
        self.assertEqual(orphan.read_bytes(), contents)
        self.assertNotEqual(resumed.directory/resumed.progress_files["3"], orphan)


if __name__ == "__main__":
    unittest.main()
