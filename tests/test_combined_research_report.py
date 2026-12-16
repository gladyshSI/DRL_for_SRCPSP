"""Identical physical evaluation, coverage, input isolation, and standalone dossier."""

import builtins
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from srl.combined_research.inputs import CONFIGS, EVALUATION_CODE, NAMESPACE, Snapshot, digest, inspect
from srl.combined_research.evaluate import atomic_text, cached_metrics, evaluate_common
from srl.combined_research.analysis import paired_statistics, performance_tables
from srl.combined_research_report import build


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")
    return hashlib.sha256(path.read_bytes()).hexdigest()


class EvaluationTests(unittest.TestCase):
    def test_policy_schedule_and_CP_import_use_identical_physical_evaluation(self):
        from tests.test_srl_rewards import make_problem
        from lib.schedule import Schedule
        from srl.cplex_scratch_comparison.solutions import schedule_from_snapshot
        problem = make_problem((0, 2, 3, 0), workers=2, edges=[(0, 1), (0, 2), (1, 3), (2, 3)])
        schedule = Schedule(problem)
        for worker, job, start in ((0, 0, 0), (0, 1, 0), (1, 2, 0), (0, 3, 3)):
            schedule.schedule_job(worker, job, start)
        imported, _ = schedule_from_snapshot(problem, {"starts": [0, 0, 0, 3], "workers": [0, 0, 1, 0],
                                                       "worker_orders": [[0, 1, 3], [2]]})
        bank = np.array([[0, 2, 3, 0], [0, 4, 1, 0], [0, 1, 5, 0]], dtype=np.int64)
        before = bank.copy()
        left, right = evaluate_common(schedule, bank), evaluate_common(imported, bank)
        self.assertEqual(left, right)
        self.assertEqual(left["C"], 3)
        self.assertEqual(left["J"], left["C"]+left["D"])
        np.testing.assert_array_equal(bank, before)

    def test_cache_is_verified_and_reused_without_reconstruction(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            identity = {"scenario_bank_sha256": "bank", "policy": "actor"}
            self.assertEqual(cached_metrics(root, identity, lambda: {"J": 12.}), {"J": 12.})
            with patch("srl.combined_research.evaluate.evaluate_common", side_effect=AssertionError("reevaluated")):
                self.assertEqual(cached_metrics(root, identity, lambda: self.fail("cache not used")), {"J": 12.})
            path = root/(digest(identity)+".json")
            value = json.loads(path.read_bytes())
            value["metrics"]["J"] = 999
            write_json(path, value)
            with self.assertRaisesRegex(ValueError, "cache identity/integrity"):
                cached_metrics(root, identity, lambda: {"J": 0.})

    def test_actual_CPU_inference_and_CP_replay_need_no_solver_or_test_stream(self):
        import sys
        from types import SimpleNamespace
        from tests.test_srl_policy_factory import write_checkpoint
        from tests.test_srl_rewards import make_problem
        from rl.baselines import scenario_fingerprint
        from srl.cplex_scratch_comparison.solutions import replay_audit
        from srl.combined_research.evaluate import run_evaluation
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            tracker = Snapshot(root)
            write_checkpoint(root/"source.pth")
            tracker.file("source.pth")
            problem = make_problem((0, *([5]*30), 0), workers=4,
                                   edges=[(j, j+1) for j in range(31)])
            nominal = np.array([j.get_duration() for j in problem.jobs])
            optimization = np.tile(nominal, (30, 1))
            validation_bank = np.tile(nominal, (1024, 1))
            validation_bank[::2, 1] = 8
            buffers = [0, *([1]*20), *([0]*11)]
            starts = [0]
            for j in range(31):
                starts.append(starts[-1]+int(nominal[j])+buffers[j])
            point = {"starts": starts, "workers": [0]*32, "buffers": buffers,
                "worker_orders": [list(range(32)), [], [], []], "scenario_starts": [starts]*29}
            audit = replay_audit(SimpleNamespace(problem=problem, durations=optimization), point)
            native = {"objective_values": [29*32*starts[-1]], "objective_bounds": [29*32*starts[-1]],
                      "objective_gaps": [0.], "optimal": True}
            incumbent = {"snapshot": point, "native": native, "audit": audit}
            bank_sha = write_json(root/"cp/banks/toy.json", {"durations": optimization.tolist(),
                                 "duration_bank_sha256": scenario_fingerprint(optimization)})
            artifacts = {}
            for name in ("observable.json", "calibration.npy", "hidden.json"):
                sha = write_json(root/"data"/name, {"fixture": name})
                artifacts[name] = {"path": name, "sha256": sha}
            write_json(root/"graph.json", {})
            write_json(root/"data/manifest.json", {})
            row = {"instance_id": "toy", "n_jobs": 32, "graph_fingerprint": "graph", "graph_path": "graph.json", "artifacts": artifacts}
            def sample(count, *, stream, draw_index):
                self.assertEqual((count, stream, draw_index), (1024, "validation", 0))
                return validation_bank.copy()
            observed = SimpleNamespace(problem=problem, graph_fingerprint="graph", calibration_samples=np.tile(nominal, (64, 1)))
            hidden = SimpleNamespace(sample_execution=sample, sampler=SimpleNamespace(sigma_ratio=.2, beta_ratio=.3))
            dataset = SimpleNamespace(validation_ids=["toy"], rows={"toy": row}, load=lambda identifier, role: (observed, hidden))
            tasks = [{"task": {"instance_id": "toy", "objective": obj}, "incumbent": incumbent,
                "result": {"identity": {"bank_sha256": bank_sha}, "best_incumbent_sha256": "same_incumbent",
                           "native_final": native, "status": "complete"}} for obj in ("LEX", "J")]
            inv = SimpleNamespace(snapshot=tracker, resolved={"checkpoint": "source.pth"}, runs=[], tasks=tasks,
                configs=[{}, {"source_selection_sha256": "selection"}], selection_path="selection.json",
                selection={"source_manifest": "data/manifest.json"}, cp_base=Path("cp"))
            with patch.dict(sys.modules, {"docplex": None}), \
                    patch("srl.large_scale_coaml.data.SelectedDataset", return_value=dataset), \
                    patch("torch.optim.Adam.step", side_effect=AssertionError("optimizer called")):
                result = run_evaluation(inv, {"generator": "fixture"})
            self.assertEqual({r["method"] for r in result["rows"]}, {"COAML_initial", "CP-LEX", "CP-J"})
            self.assertTrue(all(r["n_scenarios"] == 1024 for r in result["rows"]))
            self.assertEqual(len({r["scenario_bank_sha256"] for r in result["rows"]}), 1)
            cp_rows = [r for r in result["rows"] if r["method"].startswith("CP-")]
            self.assertEqual(cp_rows[0]["J"], cp_rows[1]["J"])
            self.assertGreater(result["projects"][0]["outside_empirical_support_fraction"], 0.)

    def test_paired_seeds_are_project_clusters_and_mismatches_are_rejected(self):
        def row(project, size, j):
            return {"project": project, "n_jobs": size, "J": j, "C": j-1, "D": 1.,
                    "scenario_bank_sha256": project, "n_scenarios": 1024, "status": "complete"}
        left = [row(p, n, j) for p, n in (("v1", 32), ("v2", 62)) for j in (8., 10., 12.)]
        right = [row("v1", 32, 12.), row("v2", 62, 12.)]
        summary = paired_statistics(left, right, label="arm", reference_name="reference", replicates=50)[0]
        self.assertEqual(summary["paired_projects"], 2)
        self.assertEqual(summary["mean_delta_J"], -2.)
        self.assertEqual(summary["delta_J_CI95_low"], -2.)
        broken = deepcopy(right)
        broken[0]["scenario_bank_sha256"] = "wrong"
        with self.assertRaisesRegex(ValueError, "Unpaired"):
            paired_statistics(left, broken, label="arm", reference_name="reference", replicates=10)


class FullFixtureTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from srl.large_scale_coaml.common import Config
        cls.temporary = tempfile.TemporaryDirectory(prefix="combined_report_fixture_")
        cls.root = Path(cls.temporary.name)
        cls.cfg = Config().to_dict()
        cls.config_sha = digest(cls.cfg)
        cls.coaml = Path("data/structured_rl/large_scale_coaml")/(cls.cfg["name"]+"_"+cls.config_sha[:12])
        records = []
        for split, count in (("train", 100), ("validation", 32), ("test", 32)):
            for size in (32, 62):
                for number in range(count):
                    identifier = f"{split}_{size}_{number:03d}"
                    records.append({"instance_id": identifier, "graph_fingerprint": identifier, "split": split,
                        "n_jobs": size, "n_workers": 4 if size == 32 else 5,
                        "distribution_configuration": {"sigma_ratio": .2, "beta_ratio": .3}})
        manifest_sha = write_json(cls.root/cls.cfg["source_manifest"], {"fixture": True})
        graph_sha = write_json(cls.root/"data/graphs.json", {"fixture": True})
        selection = {"records": records, "source_manifest": cls.cfg["source_manifest"],
            "source_manifest_sha256": manifest_sha, "graph_manifest_path": "data/graphs.json",
            "graph_manifest_sha256": graph_sha, "prior_use_exclusions": []}
        cls.selection_sha = write_json(cls.root/cls.coaml/"dataset/selection.json", selection)
        scratch = {"name": "scratch_D_seed0_v1", "source_config": CONFIGS[0], "source_config_sha256": cls.config_sha,
            "source_selection_sha256": cls.selection_sha, "arm": "D", "seed": 0, "actor_init": "scratch",
            "buffer_init": "pretrained", "partition": "RTX6000Node"}
        reference_sha = write_json(cls.root/"srl/cplex_scratch_comparison/reference_model.txt", {"fixture": True})
        cp = {"name": "cp_scratch_64_lex_J_v1", "source_config": CONFIGS[0], "source_config_sha256": cls.config_sha,
            "selection_sha256": cls.selection_sha, "scratch_spec": CONFIGS[1], "reference_sha256": reference_sha,
            "scenario_slots": 30, "validation_scenarios": 1024, "search_seconds": 7200, "seed": 0,
            "solver_workers": 2, "partition": "24CPUNodes", "memory": "24G", "execfile": "/fake/cpoptimizer"}
        cls.scratch = Path("data/structured_rl/large_scale_scratch")/(scratch["name"]+"_"+digest(scratch)[:12])
        cls.cp = Path("data/structured_rl/cplex_scratch_comparison")/(cp["name"]+"_"+digest(cp)[:12])
        for name, value in zip(CONFIGS, (cls.cfg, scratch, cp)):
            write_json(cls.root/name, {"schema_version": 1, **value})
        code = {}
        for name in EVALUATION_CODE:
            if name.endswith("solutions.py"):
                continue  # The actual trainer implementation inventory does not include this CP-only file.
            code[name] = write_json(cls.root/name, {"fixture_code": name})
        code["srl/cplex_scratch_comparison/solutions.py"] = write_json(cls.root/"srl/cplex_scratch_comparison/solutions.py", {"fixture_code": "solutions"})
        cls.code = code
        relevant = {k: v for k, v in code.items() if k.startswith("rl/") or
            k.rsplit("/", 1)[-1] in ("calibration.py", "banks.py", "learning.py", "replay.py", "rewards.py", "trainer.py")}
        cal_identity = {"config_sha256": cls.config_sha, "dataset_sha256": cls.selection_sha, "code": relevant}
        cal = {"identity": cal_identity, "production_ready": True, "scale": .01, "gap_weight": .02, "beta": 1.}
        cal_sha = write_json(cls.root/cls.coaml/"calibration"/digest(cal_identity)[:12]/"constants.json", cal)
        checkpoint = cls.root/cls.cfg["checkpoint"]
        checkpoint.parent.mkdir(parents=True, exist_ok=True)
        checkpoint.write_bytes(b"fixture checkpoint, never unpickled")
        cls.ids = sorted((r for r in records if r["split"] == "validation"), key=lambda r: (r["n_jobs"], r["instance_id"]))
        cls.labels = {r["instance_id"]: f"V{i+1:03d}" for i, r in enumerate(cls.ids)}
        dataset = {"selection_sha256": cls.selection_sha, "monitor_only": False,
            "train_ids": [r["instance_id"] for r in records if r["split"] == "train"],
            "validation_ids": [r["instance_id"] for r in cls.ids]}
        cls.run_directories = [(f"post_{a}_seed{s}", cls.coaml/f"trials/{a}_seed{s}", a, s) for a in "ABCD" for s in range(3)]
        cls.run_directories.append(("scratch_D_seed0", cls.scratch/"trials/D_seed0", "D", 0))
        for label, directory, arm, seed in cls.run_directories:
            validations = []
            validation_files = {}
            for episode in range(0, 2001, 100):
                actor = "COAML" if episode == 0 and label.startswith("post") else f"{label}_{episode}"
                change = episode/2000 if arm == "A" else -episode/2000
                initial_j = 25. if label.startswith("scratch") else 12.
                j = initial_j+change
                rows = [{"instance_id": r["instance_id"], "graph_fingerprint": r["graph_fingerprint"],
                    "n_jobs": r["n_jobs"], "scenario_stream": "validation", "scenario_draw_index": 0,
                    "n_scenarios": 1024, "scenario_bank_sha256": r["instance_id"], "actor_sha256": actor,
                    "C": 10., "D": j-10., "J": j, "baseline_J": 12., "delta_J": j-12.} for r in cls.ids]
                diagnostic = [{"role": "validation", "n_jobs": 32, "resolved_pairs": 1,
                    "ranking_accuracy": 1., "mean_q_bias": .1},
                    {"role": "validation", "n_jobs": 32, "resolved_pairs": 3,
                     "ranking_accuracy": 0., "mean_q_bias": .2}]
                validation = {"episode": episode, "actor_sha256": actor, "mean_J": j, "mean_C": 10., "mean_D": j-10.,
                    "rows": rows, "critic_diagnostics": diagnostic, "parameter_l2": episode/10000}
                name = f"validation/{episode}.json"
                write_json(cls.root/directory/name, validation)
                validation_files[str(episode)] = name
                validations.append(validation)
            progress_files = {}
            for episode in range(1, 2001):
                name = f"progress/{episode}.json"
                progress = {"episode": {"episode": episode, "n_jobs": 32 if episode % 2 else 62,
                    "critic_updates": max(0, episode-200)*32+1000 if episode >= 200 else 0,
                    "actor_updates": max(0, episode-200)*16, "actor_attempts": max(0, episode-200)*16,
                    "J": 15., "C": 12., "D": 3., "telescoping_error": 0., "parameter_l2": episode/10000},
                    "critic": [{"td3_loss": 1., "pre_clip_norm": 2., "clipped": True}],
                    "actor": [{"grad_norm": .5, "mean_unique_candidates": 4.}] if episode > 200 else []}
                write_json(cls.root/directory/name, progress)
                progress_files[str(episode)] = name
            best = min(validations, key=lambda v: v["mean_J"])
            state = {"status": "complete", "episodes": 2000, "config": cls.cfg, "arm": arm, "seed": seed,
                "dataset": dataset, "calibration_identity": cal_sha, "best": {k: best[k] for k in ("episode", "mean_J", "actor_sha256")},
                "initial_fingerprints": {"actor": validations[0]["actor_sha256"], "buffers": "frozen"},
                "final_fingerprints": {"actor": validations[-1]["actor_sha256"], "buffers": "frozen"},
                "progress_files": progress_files, "validation_files": validation_files, "code": code,
                "critic_updates": 58600, "actor_updates": 28800, "actor_attempts": 28800, "skipped_actor_updates": 0,
                "first_actor_update": {"episode": 201, "preceding_critic_updates": 1002}, "compute": {"training_seconds": 123},
                "environment": {"torch_build": "GPU_build"}, "project_visits": {i: 10 for i in dataset["train_ids"]},
                "bank_visits": {}, "expired_banks": 0, "scale": .01, "gap_weight": .02}
            selections = ("initial", "selected", "final") if label.startswith("scratch") else ("selected", "final")
            for selection_name in selections:
                relative = f"policies/{selection_name}.pt"
                path = cls.root/directory/relative
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes((label+selection_name).encode())
                state[selection_name+"_policy"] = relative
                state[selection_name+"_policy_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
            if label.startswith("scratch"):
                state.update(actor_init="scratch", baseline_kind="frozen_COAML")
            write_json(cls.root/directory/"result.json", state)
        cls.proof = {"protocol": cp, "dataset": dataset, "code": code, "test_scenarios_opened": False}
        write_json(cls.root/cls.cp/"protocol.json", cls.proof)
        cls.tasks = [{"index": 2*i+j, "instance_id": row["instance_id"], "n_jobs": row["n_jobs"], "objective": obj}
                     for i, row in enumerate(cls.ids) for j, obj in enumerate(("LEX", "J"))]
        write_json(cls.root/cls.cp/"matrix.json", cls.tasks)
        for task in cls.tasks:
            bank_sha = write_json(cls.root/cls.cp/f"banks/{task['instance_id']}.json", {"fixture": task["instance_id"]})
            result = {"status": "no_incumbent", "task": task, "identity": {"task": task,
                "protocol_sha256": digest(cls.proof), "bank_sha256": bank_sha}, "best_incumbent": None,
                "best_incumbent_sha256": None, "native_final": None, "solver_failure": None,
                "budget": {"charged_seconds": 7200., "uncertain_hard_kill": False}, "test_scenarios_opened": False}
            write_json(cls.root/cls.cp/f"tasks/{task['index']:03d}_{task['objective']}/result.json", result)

    @classmethod
    def tearDownClass(cls):
        cls.temporary.cleanup()

    def test_readiness_without_Torch_and_rejects_missing_or_smoke_or_wrong_data(self):
        original_import = builtins.__import__
        def no_torch(name, *args, **kwargs):
            if name.split(".")[0] in ("torch", "docplex"):
                raise AssertionError("Readiness imported training/solver runtime")
            return original_import(name, *args, **kwargs)
        with patch("builtins.__import__", side_effect=no_torch):
            inv = inspect(self.root)
        self.assertEqual(inv.errors, [])
        self.assertTrue(inv.readiness()["ready"])
        self.assertEqual(len(inv.runs), 13)
        path = self.root/self.run_directories[0][1]/"result.json"
        original = path.read_bytes()
        self.addCleanup(path.write_bytes, original)
        for change, expected in (({"episodes": 8}, "incomplete"), ({"dataset": {"selection_sha256": "wrong"}}, "dataset")):
            value = json.loads(original)
            value.update(change)
            write_json(path, value)
            self.assertTrue(any(expected in e.lower() for e in inspect(self.root).errors))
        path.write_bytes(original)
        cp_path = self.root/self.cp/"tasks/127_J/result.json"
        cp_original = cp_path.read_bytes()
        cp_path.unlink()
        try:
            self.assertTrue(any("CP task 127" in e for e in inspect(self.root).errors))
        finally:
            cp_path.write_bytes(cp_original)

    def fake_evaluator(self, inv, code):
        rows, projects, discrepancies = [], [], []
        for original in self.ids:
            p = self.labels[original["instance_id"]]
            common = {"project": p, "n_jobs": original["n_jobs"], "scenario_bank_sha256": original["instance_id"], "n_scenarios": 1024}
            projects.append({**common, **original})
            rows.append({**common, "method": "COAML_initial", "J": 12., "C": 10., "D": 2., "status": "complete"})
            for run in inv.runs:
                for selection in (("initial", "selected", "final") if run["label"].startswith("scratch") else ("selected", "final")):
                    episode = 0 if selection == "initial" else (2000 if selection == "final" else run["state"]["best"]["episode"])
                    value = next(v for v in run["validations"] if v["episode"] == episode)["mean_J"]
                    rows.append({**common, "method": run["label"]+"_"+selection, "J": value, "C": 10., "D": value-10., "status": "complete"})
                    discrepancies.append({"method": run["label"]+"_"+selection, "project": p, "unified_minus_saved_J": 0.})
            for obj in ("LEX", "J"):
                rows.append({**common, "method": "CP-"+obj, "J": None, "C": None, "D": None, "status": "no_incumbent"})
        return {"rows": rows, "projects": projects, "discrepancies": discrepancies,
                "project_labels": self.labels, "runtime": {"torch_build": "CPU_build"}, "policy_metadata": {"fixture": True}}

    def test_entire_dossier_is_deterministic_self_contained_and_read_only(self):
        input_before = {str(p.relative_to(self.root)): hashlib.sha256(p.read_bytes()).hexdigest()
                        for p in self.root.rglob("*") if p.is_file() and not p.is_relative_to(self.root/NAMESPACE)}
        with patch("subprocess.Popen", side_effect=AssertionError("launched an external process")):
            first = build(self.root, evaluator=self.fake_evaluator, replicates=30)
            second = build(self.root, evaluator=self.fake_evaluator, replicates=30)
        self.assertEqual(first, second)
        text = Path(first["report"]).read_text(encoding="utf-8")
        self.assertIn("not deployable ensemble policies", text)
        self.assertIn("All 128 solver outcomes", text)
        self.assertIn("Complete historical validation curves", text)
        self.assertIn("Optimizer, replay, drift", text)
        self.assertIn("no_incumbent", text)
        self.assertIn("scratch_D_seed0", text)
        self.assertIn("COAML_initial", text)
        self.assertNotIn("![](", text)
        self.assertIn("resolved_pair_weighted_ranking_accuracy", text)
        self.assertGreater(first["bytes"], 10000)
        input_after = {str(p.relative_to(self.root)): hashlib.sha256(p.read_bytes()).hexdigest()
                       for p in self.root.rglob("*") if p.is_file() and not p.is_relative_to(self.root/NAMESPACE)}
        self.assertEqual(input_before, input_after)

    def test_failed_CP_rows_never_enter_primary_pairs_and_coverage_is_explicit(self):
        rows = self.fake_evaluator(inspect(self.root), {})["rows"]
        for row in rows:
            if row["method"] == "CP-LEX":
                row.update(J=10., C=9., D=1., status="complete")
            if row["method"] == "CP-J":
                row.update(J=9., C=8., D=1., status="solver_error")
        tables = performance_tables(rows, replicates=30)
        lex = next(r for r in tables["paired"] if r["method"] == "COAML_initial" and r["reference"] == "CP-LEX" and r["size"] == "all")
        self.assertEqual(lex["paired_projects"], 64)
        self.assertEqual(lex["mean_delta_J"], 2.)
        cpj = next(r for r in tables["paired"] if r["method"] == "COAML_initial" and r["reference"] == "CP-J" and r["size"] == "all")
        self.assertEqual(cpj["paired_projects"], 0)
        self.assertTrue(all(r["projects"] == 0 for r in tables["common_coverage_performance"]))


class SnapshotAndInstallTests(unittest.TestCase):
    def test_reference_and_sampling_metadata_are_embedded_without_external_files(self):
        from types import SimpleNamespace
        from srl.combined_research.document import render
        from srl.combined_research.analysis import solver_table
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            reference = root/"srl/cplex_scratch_comparison/reference_model.txt"
            reference.parent.mkdir(parents=True)
            reference.write_text("exact reference constraints", encoding="utf-8")
            inv = SimpleNamespace(snapshot=Snapshot(root), resolved={}, configs=[{}, {}, {}],
                selection={"records": [], "source_settings": {"calibration_size": 64}, "selection_seed": 20261103},
                calibration={}, runs=[], tasks=[])
            evaluated = {"policy_metadata": {}, "runtime": {}, "projects": [], "rows": [], "discrepancies": []}
            statistics = {k: [] for k in ("performance", "paired", "common_coverage_performance", "seed_variability", "factorial_contrasts")}
            training = {k: [] for k in ("run_metadata", "learning", "validation_curves", "scratch_vs_post_alignment", "training_windows", "critic_diagnostics")}
            text = render(inv, evaluated, statistics, training, [], {})
            self.assertIn("exact reference constraints", text)
            self.assertIn('"selection_seed": 20261103', text)
            self.assertIn("worker assignment and sequence match", text)
            inv.tasks = [{"task": {"index": 0}, "directory": Path("task0"), "incumbent": None,
                "result": {"status": "no_incumbent", "budget": {"charged_seconds": 7200, "uncertain_hard_kill": False},
                    "native_final": {"solver_infos": {"EffectiveWorkers": 2, "PeakMemoryUsage": 123., "NumberOfFails": 5}}}}]
            row = solver_table(inv)[0]
            self.assertEqual(row["native_search_resource_info"]["PeakMemoryUsage"], 123.)
            self.assertEqual(row["effective_search_workers"], 2)

    def test_snapshot_detects_input_mutation_and_atomic_write_does_not_replace(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            write_json(root/"input.json", {"value": 1})
            snapshot = Snapshot(root)
            snapshot.json("input.json")
            write_json(root/"input.json", {"value": 2})
            with self.assertRaisesRegex(ValueError, "changed before publication"):
                snapshot.verify()
            atomic_text(root/"out.md", "report\n")
            atomic_text(root/"out.md", "report\n")
            with self.assertRaises(FileExistsError):
                atomic_text(root/"out.md", "different\n")
            with self.assertRaises(ValueError):
                snapshot.path("../outside.json")

    def test_additive_installer_refuses_collisions_before_installing_anything(self):
        from srl.install_combined_research_report_bundle import install
        with tempfile.TemporaryDirectory() as temporary:
            root, stage = Path(temporary)/"root", Path(temporary)/"stage"
            root.mkdir()
            paths = {"srl/combined_research_report.py": b"report", "srl/combined_research/inputs.py": b"inputs"}
            for name, data in paths.items():
                (stage/name).parent.mkdir(parents=True, exist_ok=True)
                (stage/name).write_bytes(data)
            manifest = {"format": "combined-research-report-addon-v1", "files": {
                name: hashlib.sha256(data).hexdigest() for name, data in paths.items()}, "required_shared_sha256": {}}
            write_json(stage/"combined_report_transfer_manifest.json", manifest)
            target = root/"srl/combined_research/inputs.py"
            target.parent.mkdir(parents=True)
            target.write_bytes(b"unexpected")
            with self.assertRaises(FileExistsError):
                install(root, stage)
            self.assertFalse((root/"srl/combined_research_report.py").exists())
            target.write_bytes(b"inputs")
            self.assertEqual(install(root, stage)["added_files"], 1)
            self.assertEqual(install(root, stage)["added_files"], 0)


if __name__ == "__main__":
    unittest.main()
