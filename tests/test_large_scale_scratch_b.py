"""Scratch B protocol, TD-only updates, continuation, reports and deployment."""

import ast
from dataclasses import replace
import hashlib
import inspect
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import textwrap
import unittest
from unittest.mock import patch

import torch

from rl.critic import build_critic
from rl.policy_factory import load_policy, state_fingerprint
from rl.training_checkpoint import _digest
from srl.large_scale_coaml.common import load_config
from srl.large_scale_coaml.learning import td3_targets
from srl.large_scale_coaml.replay import make_batch
from srl.large_scale_coaml.trainer import Session as PostSession
from srl.large_scale_scratch.common import load_spec as load_d_spec
from srl.large_scale_scratch.trainer import Session as DSession
from srl.large_scale_scratch_b.common import ScratchSpec, load_spec, bind_protocol, publish_json, require_smoke, smoke_identity
from srl.large_scale_scratch_b.__main__ import local_fixture
from srl.large_scale_scratch_b.trainer import Session
from srl.large_scale_scratch_b.reporting import pair_rows, training_report
from srl.large_scale_scratch_b.diagnostics import fixed_action_test
from tests.test_srl_policy_factory import write_checkpoint
from tests.test_large_scale_coaml import indexed_episode


class ProtocolTests(unittest.TestCase):
    def test_single_seed_spec_and_matched_budget(self):
        spec, config = load_spec(), load_config()
        self.assertEqual((spec.arm, spec.seed, spec.partition), ("B", 0, "RTX8000Nodes"))
        self.assertEqual(spec.source_config_sha256, config.sha256)
        self.assertNotEqual(spec.directory, load_d_spec().directory)
        self.assertEqual(config.episodes, 2000)
        self.assertEqual(config.critic_warmup_updates+(config.episodes-config.replay_warmup_projects)*config.critic_updates_per_episode, 58600)
        self.assertEqual((config.episodes-config.replay_warmup_projects)*config.critic_updates_per_episode//config.actor_update_every, 28800)
        for changes in ({"arm": "D"}, {"seed": 1}, {"partition": "RTX6000Node"}, {"buffer_init": "scratch"}):
            with self.assertRaises(ValueError):
                ScratchSpec(**{**spec.to_dict(), **changes})

    def test_learning_loop_matches_existing_arm_implementation(self):
        for name in ("_critic_step", "train_episode", "drift"):
            original = ast.parse(textwrap.dedent(inspect.getsource(getattr(PostSession, name))))
            scratch = ast.parse(textwrap.dedent(inspect.getsource(getattr(Session, name))))
            self.assertEqual(ast.dump(original), ast.dump(scratch), name)

    def test_three_step_terminal_boundaries(self):
        ep = indexed_episode()
        ep.rewards = [-.1, -.2, -.3, -.4, -.5]
        batch = make_batch([(ep, t) for t in range(5)])
        critic = build_critic(0)
        with patch("srl.large_scale_coaml.learning.decode_next_actions", return_value=batch.bootstrap_states), \
                patch.object(critic, "forward", return_value=torch.full((2,), -2.)):
            torch.testing.assert_close(td3_targets(batch, critic, None, None), torch.tensor([-2.6, -2.9, -1.2, -.9, -.5]))

    def test_smoke_login_and_gpu_checks(self):
        from rl.training_checkpoint import _environment
        spec, proof = load_spec(), {"binding": "unit"}
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            path = root/spec.directory/"smoke/one/smoke_result.json"
            value = {"passed": True, "identity": smoke_identity(spec, proof), "environment": {"torch_build": "GPU"},
                "production_eligible": True, "cuda_probe": {"passed": True, "gpu": "Quadro RTX 8000"}}
            publish_json(path, value)
            with patch("srl.large_scale_scratch_b.common.PROJECT_ROOT", root):
                self.assertEqual(require_smoke(spec, proof), path)
                with patch("torch.cuda.is_available", return_value=True), \
                        patch("torch.cuda.get_device_name", return_value="Quadro RTX 8000"):
                    with self.assertRaises(ValueError):
                        require_smoke(spec, proof, check_device=True)
                    path.write_text(json.dumps({**value, "environment": _environment()}))
                    self.assertEqual(require_smoke(spec, proof, check_device=True), path)
                with self.assertRaises(ValueError):
                    require_smoke(spec, {"binding": "changed"})
                for change in ({"production_eligible": False}, {"cuda_probe": {"passed": False}}, {"passed": False}):
                    path.write_text(json.dumps({**value, **change}))
                    with self.assertRaises(ValueError):
                        require_smoke(spec, proof)

    def test_authoritative_selection_is_never_regenerated(self):
        config, spec = load_config(), replace(load_spec(), source_config="source.json")
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root/"source.json").write_text(json.dumps({"schema_version": 1, **config.to_dict()}))
            with patch("srl.large_scale_scratch_b.common.PROJECT_ROOT", root), \
                    patch("srl.large_scale_coaml.data.select_data", side_effect=AssertionError("regenerated")), \
                    self.assertRaises(FileNotFoundError):
                bind_protocol(spec)

    def test_pairing_rejects_different_scenarios_and_duplicates(self):
        row = {"instance_id": "x", "n_jobs": 32, "scenario_bank_sha256": "a", "n_scenarios": 1024, "J": 12}
        self.assertEqual(pair_rows([row], [{**row, "J": 15}])[0]["delta_J"], -3)
        for changes in ({"instance_id": "y"}, {"n_scenarios": 64}, {"scenario_bank_sha256": "b"}):
            with self.assertRaises(ValueError):
                pair_rows([row], [{**row, **changes}])
        with self.assertRaises(ValueError):
            pair_rows([row, row], [row, row])


class IntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(1)
        cls.config, cls.dataset, _, _ = local_fixture(load_spec())
        cls.dataset = cls.dataset.subset(1, 1)
        cls.temp = tempfile.TemporaryDirectory(prefix="scratch_B_test_")
        cls.root = Path(cls.temp.name)
        cls.checkpoint = write_checkpoint(cls.root/"tiny.pth")
        cls.cfg = replace(cls.config.profile("smoke"), checkpoint=str(cls.checkpoint), train_per_size=1,
            replay_warmup_projects=2, critic_warmup_updates=2, critic_updates_per_episode=2,
            episodes=4, bank_max_actions=3, bank_max_proposals=16, bank_scenarios=8,
            train_scenarios=8, validation_scenarios=8, n_candidates=8, bootstrap_replicates=20)
        cls.identity = {"scope": "unit_only", "initialization": "scratch", "arm": "B", "seed": 0}

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()
        torch.set_num_threads(cls.threads)

    def session(self, name, **changes):
        return Session(replace(self.cfg, **changes), self.dataset, "B", 0, self.root/name,
            scale=.01, gap_weight=.020113658235405587, calibration_identity="UNIT_ONLY", run_identity=self.identity)

    def test_initialization_matches_scratch_d(self):
        b = self.session("initial_B")
        d = DSession(self.cfg, self.dataset, "D", 0, self.root/"initial_D", scale=.01,
            gap_weight=.020113658235405587, calibration_identity="UNIT_ONLY", run_identity={"arm": "D"})
        self.assertEqual(b.initial_fingerprints, d.initial_fingerprints)
        self.assertEqual(b.initial_critic_sha256, d.initial_critic_sha256)
        self.assertFalse(b.balanced)
        self.assertEqual(b.mode, "dense")
        self.assertTrue(all(not p.requires_grad for p in b.policy.buffer_policy.parameters()))
        self.assertEqual(load_policy(b.directory/"policies/initial.pt").metadata["init_mode"], "scratch")

    def test_td_only_updates_reward_refresh_and_gradient_isolation(self):
        session = self.session("td_only")
        with patch("srl.large_scale_coaml.learning.bank_components", side_effect=AssertionError("balanced loss")), \
                patch("srl.large_scale_scratch_b.trainer.collect_bank", side_effect=AssertionError("training bank")):
            result = session.run(progress=False)
        self.assertEqual(result["critic_updates"], 6)
        self.assertGreater(result["actor_updates"], 0)
        self.assertEqual(session.banks.banks, [])
        self.assertTrue(all(v == 2 for v in session.project_visits.values()))
        hashes = {}
        for ep in session.replay.episodes:
            self.assertLess(abs(sum(ep.rewards)+ep.prefix_costs[-1]/100), 1e-10)
            self.assertLessEqual(max(ep.rewards), 1e-12)
            hashes.setdefault(ep.instance_id, set()).add(ep.provenance["scenario_bank_sha256"])
        self.assertTrue(all(len(values) == 2 for values in hashes.values()))
        for path in session.progress_files.values():
            for metric in json.loads((session.directory/path).read_bytes())["critic"]:
                self.assertEqual(metric["bank_ids"], [])
                self.assertEqual(metric["loss"], metric["td3_loss"])
                self.assertEqual([metric[k] for k in ("anchor_loss", "gap_loss", "weighted_gap_loss")], [0, 0, 0])
        batch = session.replay.sample(2)
        with self.assertRaises(ValueError):
            session.learner.update(batch, [object()])
        session.actor.optimizer.zero_grad(set_to_none=True)
        session.learner.update(batch)
        self.assertTrue(all(p.grad is None for p in session.policy.actor.parameters()))
        self.assertTrue(all(p.grad is None for p in session.policy.buffer_policy.parameters()))
        before = state_fingerprint(session.critic.state_dict())
        session.actor.update(batch.states)
        self.assertEqual(before, state_fingerprint(session.critic.state_dict()))

    def test_exact_resume_and_standalone_report(self):
        whole, continued = self.session("whole"), self.session("continued")
        whole.run(progress=False)
        continued.run(until=2, progress=False)
        checkpoint = continued.directory/continued.last_checkpoint
        with self.assertRaises(ValueError):
            Session.resume(checkpoint, self.dataset, expected_identity={"arm": "D"})
        continued = Session.resume(checkpoint, self.dataset, expected_config=self.cfg, expected_identity=self.identity)
        continued.run(progress=False)
        self.assertEqual(whole.policy.fingerprints(), continued.policy.fingerprints())
        for left, right in ((whole.critic.state_dict(), continued.critic.state_dict()),
                (whole.learner.target.state_dict(), continued.learner.target.state_dict()),
                (whole.actor.optimizer.state_dict(), continued.actor.optimizer.state_dict()),
                (whole.learner.optimizer.state_dict(), continued.learner.optimizer.state_dict()),
                (whole.replay.rng.getstate(), continued.replay.rng.getstate())):
            self.assertEqual(_digest(dict(left) if hasattr(left, "keys") else left),
                             _digest(dict(right) if hasattr(right, "keys") else right))
        self.assertEqual(whole.project_visits, continued.project_visits)
        self.assertEqual(whole.replay.sample_visits, continued.replay.sample_visits)
        self.assertEqual({k: v for k, v in whole.best.items() if k != "seconds"},
                         {k: v for k, v in continued.best.items() if k != "seconds"})
        with patch("srl.large_scale_scratch_b.reporting._context", return_value=({}, {}, {})), \
                patch("srl.large_scale_coaml.rewards.scenario_objectives", side_effect=AssertionError("new simulation")):
            report = training_report(whole.directory)
        output = Path(report["directory"])
        summary = json.loads((output/"summary.json").read_bytes())
        self.assertFalse(summary["balanced_training"])
        self.assertFalse(summary["test_scenarios_opened"])
        self.assertEqual(summary["comparison_sources"], {})
        self.assertIn("scratch_B_final", summary["summaries"])
        text = (output/"report.md").read_text(encoding="utf-8")
        for expected in ("three-step TD only", "One-seed", "Per-project", "RTX8000Nodes", "64 calibration"):
            self.assertIn(expected, text)
        self.assertTrue((output/"training_curves.html").exists())
        self.assertTrue((output/"paired_summary.csv").exists())

    def test_fixed_diagnostics_are_observations_only(self):
        session = self.session("diagnostics", diagnostic_projects_per_size=1)
        initial = session.policy.fingerprints()
        session.validate()
        self.assertEqual(len(session.fixed_probes), 2)
        self.assertEqual(session.banks.banks, [])
        self.assertEqual(initial, session.policy.fingerprints())
        self.assertEqual(session.learner.update_count, 0)
        observed, source = self.dataset.load(self.dataset.train_ids[0], role="train")
        with patch("srl.large_scale_coaml.learning.bank_components", side_effect=AssertionError("balanced fitting")):
            result = fixed_action_test(observed, source, session.policy, self.cfg, .01, .02)
        self.assertTrue(result["passed"], result)
        self.assertEqual(result["disposable_critic_updates"], 0)
        self.assertFalse(result["direction"]["true_J_improvement_guaranteed"])
        self.assertEqual(initial, session.policy.fingerprints())


class ContextTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="scratch_B_report_")
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.config = {**load_config().to_dict(), "bootstrap_replicates": 20}
        self.rows = [{"instance_id": f"project_{size}", "n_jobs": size, "n_scenarios": 1024,
            "scenario_bank_sha256": f"bank_{size}", "C": 10., "D": 2., "J": 12., "baseline_J": 15.}
            for size in (32, 62)]
        self.scratch = self.root/"own/trials/B_seed0"
        self.state = self.write_run(self.scratch)
        spec_path = self.root/"srl/configs/large_scale_scratch/seed0.json"
        spec_path.parent.mkdir(parents=True)
        spec_path.write_text(json.dumps({"schema_version": 1, **load_d_spec().to_dict()}))
        self.post = self.root/"production/trials/B_seed0"
        self.d = self.root/load_d_spec().directory/"trials/D_seed0"

    def write_run(self, directory, *, arm="B", scratch=True):
        directory.mkdir(parents=True, exist_ok=True)
        records = [{"episode": ep, "rows": self.rows, "critic_diagnostics": [], "mean_J": 12., "mean_C": 10.,
            "mean_D": 2., "mean_delta_J": -3., "mean_delta_initial_J": 0., "relative_parameter_l2": .01}
            for ep in (0, 2000)]
        state = {"status": "complete", "arm": arm, "seed": 0, "actor_init": "scratch" if scratch else "coaml",
            "best": {"episode": 0}, "dataset": {"selection_sha256": "unit"}, "config": self.config,
            "calibration_identity": "unit", "initial_fingerprints": {"actor": "random" if scratch else "pretrained", "buffers": "frozen"},
            "run_identity": {"comparison_directory": "production"}, "progress_files": {},
            "validation_files": {str(v["episode"]): f"validation_{v['episode']}.json" for v in records},
            "baseline": {r["instance_id"]: {"C": 13., "D": 2., "J": 15., "scenario_bank_sha256": r["scenario_bank_sha256"]}
                         for r in self.rows}}
        (directory/"result.json").write_text(json.dumps(state))
        for v in records:
            (directory/f"validation_{v['episode']}.json").write_text(json.dumps(v))
        return state

    def test_optional_completed_context_is_paired_and_missing_runs_do_not_block(self):
        with patch("srl.large_scale_scratch_b.reporting.PROJECT_ROOT", self.root):
            empty = training_report(self.scratch)
            self.assertFalse(json.loads((Path(empty["directory"])/"summary.json").read_bytes())["comparison_sources"])
            self.write_run(self.post, scratch=False)
            self.write_run(self.d, arm="D")
            result = training_report(self.scratch)
        summary = json.loads((Path(result["directory"])/"summary.json").read_bytes())
        self.assertEqual(set(summary["comparison_sources"]), {"pretrained_B_seed0", "scratch_D_seed0"})
        refs = summary["summaries"]["scratch_B_final"]
        self.assertIn("pretrained_B_seed0_selected", refs)
        self.assertIn("scratch_D_seed0_selected", refs)

    def test_context_mismatch_and_smoke_context_exclusion(self):
        self.write_run(self.post, scratch=False)
        path = self.post/"validation_0.json"
        value = json.loads(path.read_bytes())
        value["rows"][0]["scenario_bank_sha256"] = "unpaired"
        path.write_text(json.dumps(value))
        with patch("srl.large_scale_scratch_b.reporting.PROJECT_ROOT", self.root), self.assertRaises(ValueError):
            training_report(self.scratch)
        with patch("srl.large_scale_scratch_b.reporting._context", side_effect=AssertionError("smoke context")):
            result = training_report(self.scratch, include_context=False)
        self.assertFalse(json.loads((Path(result["directory"])/"summary.json").read_bytes())["include_context"])


class DeploymentTests(unittest.TestCase):
    def test_installer_checks_prerequisites_and_collisions_before_writing(self):
        from srl.install_large_scale_scratch_b_bundle import install
        with tempfile.TemporaryDirectory() as temporary:
            root, stage = Path(temporary)/"root", Path(temporary)/"stage"
            (root/"rl").mkdir(parents=True)
            (root/"rl/existing.py").write_bytes(b"protected")
            names = ["srl/large_scale_scratch_b/one.py", "srl/large_scale_scratch_b/two.py"]
            for name in names:
                (stage/name).parent.mkdir(parents=True, exist_ok=True)
                (stage/name).write_bytes(b"new")
            manifest = {"format": "scratch-b-seed0-addon-v1", "files": {n: hashlib.sha256(b"new").hexdigest() for n in names},
                "required_shared_sha256": {"rl/existing.py": hashlib.sha256(b"protected").hexdigest()}}
            (stage/"scratch_b_transfer_manifest.json").write_text(json.dumps(manifest))
            (root/names[1]).parent.mkdir(parents=True)
            (root/names[1]).write_bytes(b"collision")
            with self.assertRaises(FileExistsError):
                install(root, stage)
            self.assertFalse((root/names[0]).exists())
            (root/names[1]).unlink()
            self.assertEqual(install(root, stage)["added_files"], 2)
            self.assertEqual(install(root, stage)["added_files"], 0)
            self.assertEqual((root/"rl/existing.py").read_bytes(), b"protected")
            (root/"rl/existing.py").write_bytes(b"different")
            with self.assertRaises(ValueError):
                install(root, stage)

    def test_submission_helper_with_fake_slurm_and_container(self):
        from rl.graph_dataset import PROJECT_ROOT
        bash = shutil.which("bash")
        git_bash = Path("C:/Program Files/Git/bin/bash.exe")
        if os.name == "nt" and git_bash.exists():
            bash = str(git_bash)
        if not bash:
            self.skipTest("Bash is unavailable")
        with tempfile.TemporaryDirectory(prefix="scratch_B_slurm_") as temporary:
            root = Path(temporary)
            fakebin = root/"bin"
            fakebin.mkdir()
            run = root/"data/structured_rl/large_scale_scratch_b/unit"
            env = {**os.environ, "PATH": str(fakebin)+os.pathsep+os.environ["PATH"],
                "MOCK_RUN": run.as_posix(), "MOCK_READY": (root/"ready").as_posix(),
                "MOCK_ACTIVE": (root/"active").as_posix(), "MOCK_CALLS": (root/"sbatch_calls").as_posix(), "USER": "unit"}
            scripts = {"singularity": 'case "$*" in *--print-directory*) echo "$MOCK_RUN";; *--verify-smoke*) test -f "$MOCK_READY";; *) echo "{}";; esac',
                "scontrol": 'exit 0', "squeue": 'if [[ -f "$MOCK_ACTIVE" ]]; then cat "$MOCK_ACTIVE"; fi',
                "sbatch": 'printf "%s\\n" "$*" >> "$MOCK_CALLS"; echo 5100', "srun": 'exit 0'}
            for name, body in scripts.items():
                path = fakebin/name
                path.write_text("#!/bin/bash\n"+body+"\n", encoding="utf-8")
                path.chmod(0o755)
            helper = root/"submit.sh"
            helper.write_text((PROJECT_ROOT/"srl/cluster/submit_large_scale_scratch_b.sh").read_text().replace(
                "/projects/rcpspst/SRL_models", root.as_posix()), encoding="utf-8")
            def invoke(*args):
                return subprocess.run([bash, str(helper), *args], env=env, capture_output=True, text=True, timeout=30)
            self.assertEqual(invoke("--dry-run").returncode, 0)
            self.assertFalse((root/"sbatch_calls").exists())
            self.assertNotEqual(invoke("--submit").returncode, 0)
            self.assertFalse((root/"sbatch_calls").exists())
            smoke = invoke("--smoke")
            self.assertEqual(smoke.returncode, 0, smoke.stdout+smoke.stderr)
            self.assertIn("smoke job 5100", smoke.stdout)
            (root/"active").write_text("5100\n")
            self.assertNotEqual(invoke("--submit").returncode, 0)
            (root/"active").unlink()
            (root/"ready").touch()
            production = invoke("--submit")
            self.assertEqual(production.returncode, 0, production.stdout+production.stderr)
            self.assertIn("train job 5100", production.stdout)
            self.assertNotEqual(invoke("--submit").returncode, 0)
            checkpoint = run/"trials/B_seed0/checkpoints/episode_000100.pt"
            checkpoint.parent.mkdir(parents=True)
            checkpoint.touch()
            self.assertEqual(invoke("--resume", str(checkpoint)).returncode, 0)
            other = root/"D.pt"
            other.touch()
            self.assertNotEqual(invoke("--resume", str(other)).returncode, 0)
            calls = (root/"sbatch_calls").read_text()
            self.assertIn("--stage smoke --cuda-probe --execute", calls)
            self.assertIn("--resume-from", calls)
            wrapper = PROJECT_ROOT/"srl/cluster/large_scale_scratch_b.sh"
            for partition, array in (("RTX6000Node", ""), ("RTX8000Nodes", "0")):
                bad = subprocess.run([bash, str(wrapper)], env={**env, "SLURM_JOB_PARTITION": partition,
                    "SLURM_ARRAY_TASK_ID": array}, capture_output=True, text=True, timeout=30)
                self.assertNotEqual(bad.returncode, 0)


if __name__ == "__main__":
    unittest.main()
