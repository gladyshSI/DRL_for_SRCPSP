"""Fixed action-bank selection, gap-sensitive fits, normalization and production gates."""

from copy import deepcopy
from dataclasses import replace
from itertools import combinations
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from rl import critic_learning
from rl.matching_adapter import solve_progress_matching
from rl.policy_comparison import file_sha256
from rl.policy_factory import build_policy, state_fingerprint
from rl.scheduling_env import SchedulingEnv
from rl.stochastic_instances import HiddenScenarioSource
from rl.training_checkpoint import _digest, _state
from srl import action_capacity_data as data
from srl import action_capacity_analysis as analysis
from srl import action_capacity_fitting as fitting
from srl import fit_action_capacity as entry
from srl import stage_b_common as stage_b
from tests.test_srl_graph_state import observed_fixture
from tests.test_srl_policy_factory import write_checkpoint


def write_source_fixture(root, *, per_size=3, sizes=(32, 62), n_candidates=8):
    """Synthetic scheduling features + stand-in objective labels; never production input."""
    root = Path(root)
    checkpoint = root/"checkpoints"/"SimpleLinkValuePredictor_Coaml.pth"
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    write_checkpoint(checkpoint)
    config_path = root/data.DEFAULT_CONFIG
    config_path.parent.mkdir(parents=True, exist_ok=True)
    config_path.write_text(json.dumps({"schema_version": 1, **data.CapacityConfig().to_dict()}), encoding="utf-8")
    source = root/"stage_b_fixture"
    policy = build_policy("coaml", "pretrained", 0, checkpoint)
    policy.actor.eval().requires_grad_(False)
    projects = []
    for size in sizes:
        for number in range(per_size):
            observed = replace(observed_fixture(size, 2), instance_id=f"fixture-{size}-{number}", graph_fingerprint=f"fixture-graph-{size}-{number}")
            project = {"instance_id": observed.instance_id, "graph_fingerprint": observed.graph_fingerprint,
                       "n_jobs": size, "split": "train", "role": "heldout"}
            projects.append(project)
            env = SchedulingEnv()
            graph = env.reset(observed.problem)
            state = env.graph_state(observed)
            with torch.no_grad():
                default = solve_progress_matching(*graph.edges_eval_index, policy.actor.edge_scores(graph))
                buffers = policy.buffer_policy.predict(graph).cpu()
            actions = [default.clone()]
            for edge in range(state.pair_count):
                action = torch.zeros(state.pair_count, dtype=torch.long)
                action[edge] = 1
                if not any(torch.equal(action, existing) for existing in actions):
                    actions.append(action)
                if len(actions) == n_candidates:
                    break
            state_hash = _digest(_state(state))
            cid = f"fixture_{size}_{number}"
            selected = {"state_id": cid, "state_sha256": state_hash, "phase": "early", "progress": 0.,
                        "draw_ids": {"sigma_0.1": list(range(n_candidates))*2}, "candidates": []}
            trajectories, schedules, labels, losses = {}, {}, {}, {}
            objective_base = (100 if size == 32 else 180)+number
            offsets = [0, -3, -2, -1, *range(1, n_candidates-3)]
            for i, action in enumerate(actions):
                trajectory_id = cid+f"_a{i}"
                schedule_hash = stage_b.shared.digest_json({"validation_fixture": cid, "action": i})
                active = action.bool()
                assignments = [[int(w), int(j)] for w, j in zip(state.pair_worker_ids[active], state.pair_job_ids[active])]
                candidate = {"candidate_id": i, "trajectory_id": trajectory_id, "schedule_sha256": schedule_hash,
                    "makespan": objective_base-10, "action": action.tolist(), "assignments": assignments,
                    "selected_buffers": buffers[active].tolist(), "cardinality": int(action.sum()),
                    "multiplicity_main": 2, "multiplicity_probe": 0}
                selected["candidates"].append(candidate)
                trajectories[trajectory_id] = {"transitions": [{"state": state_hash, "action": action,
                    "buffers": buffers.clone(), "forced": True}], "schedule_sha256": schedule_hash}
                schedules[schedule_hash] = {"validation_fixture": True}
                j = float(objective_base+offsets[i])
                labels[schedule_hash] = {"C": objective_base-10, "D": j-(objective_base-10), "J": j,
                    "return_float64": -j/100., "return_float32": float(torch.tensor(-j/100., dtype=torch.float32)),
                    "mc_q_se": 0., "n_scenarios": 4096}
                losses[schedule_hash] = np.full(4096, j, dtype=np.float64)
            collection = {"project": project, "states": {state_hash: _state(state)}, "selected_states": [selected],
                          "trajectories": trajectories, "schedules": schedules}
            project_dir = source/"dataset"/"projects"/observed.instance_id
            stage_b.save_tensors(project_dir/"collection.pt", collection)
            stage_b.shared.publish(project_dir/"blocks"/"losses_0000.npz", stage_b.shared._npz_bytes(**losses))
            reference = {"labels": labels, "scenario_count": 4096, "family_comparisons": n_candidates*(n_candidates-1)//2,
                "planned_looks": 4, "blocks": [{"loss_file": "losses_0000.npz", "loss_file_sha256": file_sha256(project_dir/"blocks"/"losses_0000.npz"),
                                                "sampling": {"derived_seed": 0, "n_scenarios": 4096}}]}
            stage_b.shared.save_artifact(project_dir/"reference.json", reference)
    source_config = stage_b.StageBConfig()
    identity = {"version": stage_b.VERSION, "validation_fixture": True, "settings": source_config.settings(),
                "config": source_config.to_dict(), "config_sha256": source_config.sha256,
                "implementations": stage_b.implementations(), "checkpoint_path": source_config.checkpoint_path,
                "checkpoint_sha256": file_sha256(checkpoint), "policy_fingerprints": policy.fingerprints(),
                "projects": projects, "source_dataset": {"validation_fixture": True}}
    stage_b.shared.save_artifact(source/"manifest.json", {"identity": identity, "identity_sha256": stage_b.shared.digest_json(identity)})
    stage_b.shared.save_artifact(source/"summary.json", {"version": stage_b.VERSION, "valid": True, "complete": True, "smoke": False})
    stage_b.shared.save_artifact(source/"dataset"/"artifact_index.json", {"files": stage_b.file_index(source/"dataset")})
    stage_b.shared.save_artifact(source/"artifact_index.json", {"files": stage_b.file_index(source)})
    return source.relative_to(root).as_posix()


def passing_gate_fixture(directory, case, source_metadata, config, *, constant_predictions=False, smoke=False):
    """Fabricate gate evidence for unit tests only, without executing 2,000 updates."""
    cases = [case]
    identity = {"version": data.VERSION, "experiment": "single", "smoke": smoke, "source": source_metadata,
                "config": config.to_dict(), "implementations": data.implementations(), "case_sha256": _digest(cases)}
    stage_b.shared.save_artifact(directory/"manifest.json", {"identity": identity, "identity_sha256": stage_b.shared.digest_json(identity)})
    data.save_tensors(directory/"frozen_cases.pt", {"cases": cases})
    for update in (1800, 1900, 2000):
        predictions = np.full(len(case["candidate_ids"]), float(case["targets"].mean())) if constant_predictions else case["targets"].double().numpy()
        metrics, candidates, _ = analysis.value_metrics(case, predictions, "MC_MSE", update)
        metrics["fitted"] = True  # Recomputed predictions must catch fabricated success.
        stage_b.shared.save_artifact(directory/"fit"/"progress"/f"update_{update:06d}.json",
                                    {"update": update, "metrics": [metrics], "candidates": candidates})
    stage_b.shared.save_artifact(directory/"summary.json", {"valid": True, "complete": True, "memorization_success": True,
        "version": data.VERSION, "case_sha256": _digest(cases), "last_update": 2000, "smoke": smoke,
        "experiment": "single", "completed_updates": {"MC_MSE": 2000}})
    stage_b.shared.save_artifact(directory/"artifact_index.json", {"files": stage_b.file_index(directory)})


class CapacityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.previous_threads = torch.get_num_threads()
        torch.set_num_threads(1)
        cls.temporary = tempfile.TemporaryDirectory(prefix="capacity_tests_")
        cls.root = Path(cls.temporary.name)
        cls.source_path = write_source_fixture(cls.root)
        cls.config = data.CapacityConfig()
        cls.source = data.read_source(cls.source_path, cls.root, allow_fixture=True)
        cls.inventory, cls.eligible = data.case_inventory(cls.source, cls.config)
        if len(cls.eligible) != 6:
            raise AssertionError(cls.inventory)
        cls.case = cls.eligible[0]

    @classmethod
    def tearDownClass(cls):
        cls.temporary.cleanup()
        torch.set_num_threads(cls.previous_threads)

    def test_protocol_preserves_fixed_budgets_units_and_loss_parameters(self):
        for changes in ({"max_updates": 2000}, {"learning_rate": .01}, {"normalization_floor": 0}, {"critic_seed": 1}, {"min_updates": 2000.0}):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                data.CapacityConfig(**changes)

    def test_selection_is_fixed_mixed_and_uses_4096_variable_labels(self):
        self.assertTrue(self.case["mixed_vs_default"])
        self.assertEqual(self.case["reference_scenarios"], 4096)
        self.assertEqual(self.case["targets"].shape, (8,))
        self.assertGreater(self.case["targets"].unique().numel(), 1)
        self.assertEqual(data.choose_cases(self.eligible)[0]["case_id"], self.case["case_id"])
        self.assertEqual(_digest(data.choose_cases(self.eligible)[0]), _digest(self.case))
        self.assertTrue(all(row["eligible"] for row in self.inventory))

    def test_mixed_actions_have_priority_and_followup_balances_distinct_projects(self):
        weaker = deepcopy(self.case)
        weaker["mixed_vs_default"] = False
        self.assertLess(data.selection_key(self.case), data.selection_key(weaker))
        selected = data.choose_cases(self.eligible, primary_case=self.case)
        self.assertEqual(len(selected), 4)
        self.assertEqual(len({c["project"]["graph_fingerprint"] for c in selected}), 4)
        self.assertEqual([sum(c["project"]["n_jobs"] == s for c in selected) for s in (32, 62)], [2, 2])
        with self.assertRaisesRegex(ValueError, "shortage"):
            data.choose_cases(self.eligible[:1], primary_case=self.case)

    def test_absent_case_and_empty_inventory_do_not_generate_replacements(self):
        with self.assertRaisesRegex(ValueError, "No eligible"):
            data.choose_cases([])
        with self.assertRaisesRegex(ValueError, "absent"):
            data.choose_cases(self.eligible, case_id="missing")

    def test_seventeen_candidates_are_capped_before_training_by_original_id(self):
        with tempfile.TemporaryDirectory(prefix="capacity_17_") as temporary:
            root = Path(temporary)
            path = write_source_fixture(root, per_size=1, sizes=(32,), n_candidates=17)
            source = data.read_source(path, root, allow_fixture=True)
            _, cases = data.case_inventory(source, self.config)
            self.assertEqual(cases[0]["candidate_ids"], list(range(16)))
            self.assertEqual(cases[0]["excluded_main_candidate_ids"], [16])

    def test_production_rejects_validation_source_before_any_optimizer(self):
        with patch.object(fitting, "fit", side_effect=AssertionError("No production fixture fitting")):
            with self.assertRaisesRegex(ValueError, "Synthetic validation"):
                entry.main(self.source_path, stage="run", output_dir="data/structured_rl/action_capacity/forbidden", project_root=self.root)

    def test_read_only_plan_never_constructs_schedules_samples_or_creates_optimizer(self):
        before = stage_b.file_index(self.source["directory"])
        with patch("torch.optim.Adam", side_effect=AssertionError("No optimizer")), patch.object(
                HiddenScenarioSource, "sample_execution", side_effect=AssertionError("No sample")), patch(
                "srl.construct_srl_schedule.construct_schedule", side_effect=AssertionError("No construction")):
            result = entry.main(self.source_path, stage="plan", project_root=self.root)
        self.assertTrue(result["valid"])
        self.assertTrue(result["read_only"])
        self.assertEqual(before, stage_b.file_index(self.source["directory"]))

    def test_source_files_and_state_buffer_alignment_are_verified(self):
        project = self.case["project"]
        project_dir = self.source["directory"]/"dataset"/"projects"/project["instance_id"]
        collection = stage_b.read_tensors(project_dir/"collection.pt")
        reference = stage_b.shared.read_artifact(project_dir/"reference.json")
        losses = data.ranking.load_losses(project_dir, reference, collection)
        malformed = deepcopy(collection)
        malformed["selected_states"][0]["candidates"][1]["selected_buffers"] = [99]
        with self.assertRaisesRegex(ValueError, "assignments"):
            data.extract_case(malformed, malformed["selected_states"][0], reference, losses, self.source["policy"], self.config)
        malformed = deepcopy(reference)
        next(iter(malformed["labels"].values()))["return_float32"] = -999.
        with self.assertRaisesRegex(ValueError, "terminal objective"):
            data.extract_case(collection, collection["selected_states"][0], malformed, losses, self.source["policy"], self.config)

    def test_constant_and_precision_limited_target_banks_are_ineligible(self):
        result = data.qualification(np.ones(8), self.case["pairs"], self.config)
        self.assertFalse(result["eligible"])
        self.assertIn("constant_float32_targets", result["reasons"])
        tiny = -1.+np.arange(8)*1e-8
        result = data.qualification(tiny, self.case["pairs"], self.config)
        self.assertFalse(result["eligible"])
        self.assertIn("float32_resolution_limit", result["reasons"])

    def test_mean_only_prediction_never_passes_gap_sensitive_fit(self):
        q = np.full(8, float(self.case["targets"].double().mean()))
        metrics, _, _ = analysis.value_metrics(self.case, q, "MC_MSE", 0)
        self.assertAlmostEqual(metrics["centered_normalized_rmse"], 1.)
        self.assertEqual(metrics["resolved_accuracy"], .5)
        self.assertEqual(metrics["gap_calibration_slope"], 0.)
        self.assertFalse(metrics["fitted"])

    def test_perfect_values_fit_but_wrong_gap_magnitude_does_not(self):
        y = self.case["targets"].double().numpy()
        exact, _, _ = analysis.value_metrics(self.case, y, "MC_MSE", 2000)
        self.assertTrue(exact["fitted"])
        self.assertEqual(exact["resolved_accuracy"], 1.)
        q = y.mean()+1.5*(y-y.mean())
        wrong, _, _ = analysis.value_metrics(self.case, q, "MC_MSE", 2000)
        self.assertEqual(wrong["resolved_accuracy"], 1.)
        self.assertAlmostEqual(wrong["gap_calibration_slope"], 1.5)
        self.assertFalse(wrong["fitted"])

    def test_bias_and_unresolved_pairs_are_reported_separately(self):
        y = self.case["targets"].double().numpy()
        biased, _, _ = analysis.value_metrics(self.case, y+.2, "MC_MSE", 0)
        self.assertAlmostEqual(biased["centered_normalized_rmse"], 0., places=10)
        self.assertFalse(biased["fitted"])
        case = deepcopy(self.case)
        case["pairs"][0]["resolved"] = False
        case["criteria"] = data.qualification(case["targets"].numpy(), case["pairs"], self.config)
        metrics, _, pairs = analysis.value_metrics(case, y, "MC_MSE", 0)
        self.assertEqual(metrics["resolved_pairs"], 27)
        self.assertIsNone(pairs[0]["correct_credit"])

    def test_stable_fit_requires_three_complete_consecutive_evaluations(self):
        good = {"metrics": [{"critic": "MC_MSE", "case_id": self.case["case_id"], "fitted": True}]}
        bad = deepcopy(good)
        bad["metrics"][0]["fitted"] = False
        self.assertFalse(analysis.stable_fit([good, good], "MC_MSE", [self.case["case_id"]]))
        self.assertFalse(analysis.stable_fit([good, bad, good], "MC_MSE", [self.case["case_id"]]))
        self.assertTrue(analysis.stable_fit([bad, good, good, good], "MC_MSE", [self.case["case_id"]]))

    def test_engine_records_2000_before_stopping_even_if_fitted_immediately(self):
        # Control-flow test only: simulate updates/predictions, not a 2,000-step experiment.
        case = self.case
        def simulated_update(model, optimizer, batch, targets, config, arm, scale=None, counter=None):
            counter[arm] += 1
            return {"loss": 0., "seconds": 0.}
        def simulated_measure(model, measured_case, batch, arm, update):
            metrics, candidates, pairs = analysis.value_metrics(measured_case, measured_case["targets"].double().numpy(), arm, update)
            return {"metrics": metrics, "candidates": candidates, "pairs": pairs, "representations": []}
        with tempfile.TemporaryDirectory(prefix="capacity_stop_") as temporary, patch.object(
                fitting, "optimizer_update", side_effect=simulated_update) as spy, patch.object(
                analysis, "measure_model", side_effect=simulated_measure):
            result = fitting.fit(Path(temporary), [case], self.config, "single", False)
            self.assertEqual(spy.call_count, 2000)
            self.assertEqual(result["last_update"], 2000)
            self.assertTrue(result["memorization_success"])

    def test_full_batch_digest_covers_state_features_and_controls(self):
        batch = analysis.batch_case(self.case)
        original = fitting.frozen_batch_digest(batch)
        batch.context[0, 0] += .001
        try:
            changed = fitting.frozen_batch_digest(batch)
        except ValueError:
            return  # Native graph validation also rejects inconsistent mutation.
        self.assertNotEqual(changed, original)

    def test_non4096_label_is_rejected_without_new_scenarios(self):
        project_dir = self.source["directory"]/"dataset"/"projects"/self.case["project"]["instance_id"]
        collection = stage_b.read_tensors(project_dir/"collection.pt")
        reference = stage_b.shared.read_artifact(project_dir/"reference.json")
        losses = data.ranking.load_losses(project_dir, reference, collection)
        reference["labels"][collection["selected_states"][0]["candidates"][0]["schedule_sha256"]]["n_scenarios"] = 512
        with patch.object(HiddenScenarioSource, "sample_execution", side_effect=AssertionError("No new scenarios")), self.assertRaises(ValueError):
            data.extract_case(collection, collection["selected_states"][0], reference, losses, self.source["policy"], self.config)

    def test_training_scale_has_absolute_and_uncertainty_floors(self):
        case = deepcopy(self.case)
        case["targets"] = -1.+torch.arange(8)*1e-5
        for p in case["pairs"]:
            p["delta_j_lower"] = p["delta_j"]-2.
            p["delta_j_upper"] = p["delta_j"]+2.
        result = analysis.training_scales([case], .001)[case["case_id"]]
        self.assertAlmostEqual(result["scale"], .02)
        for p in case["pairs"]:
            p["delta_j_lower"] = p["delta_j_upper"] = p["delta_j"]
        self.assertEqual(analysis.training_scales([case], .001)[case["case_id"]]["scale"], .001)

    def test_normalization_uses_only_selected_training_data_and_keeps_raw_q_units(self):
        selected = data.choose_cases(self.eligible, primary_case=self.case)
        scales = analysis.training_scales(selected, .001)
        self.assertEqual(set(scales), {c["case_id"] for c in selected})
        y = self.case["targets"].clone()
        q = (y+.25).requires_grad_()
        original = q.detach().clone()
        loss = analysis.normalized_gap_loss(q, y, .01)
        self.assertAlmostEqual(float(loss.detach()), .25**2, places=6)
        loss.backward()
        torch.testing.assert_close(q.detach(), original, rtol=0, atol=0)
        self.assertIsNone(y.grad)
        self.assertIsNotNone(q.grad)
        with self.assertRaises(ValueError):
            analysis.normalized_gap_loss(q, y, 0.)

    def test_matched_fresh_models_optimizer_and_storage(self):
        models, optimizers, initial = fitting.initialize(self.config, "multi-gap")
        self.assertEqual(len(set(initial["fingerprints"].values())), 1)
        self.assertFalse(any(o.state for o in optimizers.values()))
        self.assertFalse(critic_learning._storage_keys(models["MC_MSE"]) & critic_learning._storage_keys(models["GAP_ANCHORED"]))
        self.assertTrue(all(p.requires_grad for m in models.values() for p in m.parameters()))
        self.assertFalse(initial["target_network_created"])

    def test_internal_representations_and_gradients_are_exposed(self):
        models, optimizers, _ = fitting.initialize(self.config, "single")
        batch = analysis.batch_case(self.case)
        measured = analysis.measure_model(models["MC_MSE"], self.case, batch, "MC_MSE", 0)
        self.assertEqual(len(measured["representations"]), 28)
        self.assertTrue(all(r["input_action_hamming"] > 0 for r in measured["representations"]))
        self.assertTrue(any(r["worker_tokens_max_abs"] > 0 for r in measured["representations"]))
        before = _digest(self.case)
        policy = self.source["policy"].fingerprints()
        result = fitting.optimizer_update(models["MC_MSE"], optimizers["MC_MSE"], batch, self.case["targets"], self.config, "MC_MSE")
        self.assertGreater(result["encoder_grad_norm"], 0.)
        self.assertGreater(result["q_head_grad_norm"], 0.)
        self.assertEqual(before, _digest(self.case))
        self.assertEqual(policy, self.source["policy"].fingerprints())

    def test_single_smoke_fitting_and_completed_resume_do_no_new_work(self):
        with tempfile.TemporaryDirectory(prefix="capacity_fit_") as temporary:
            root = Path(temporary)
            summary = fitting.fit(root, [self.case], self.config, "single", True)
            self.assertEqual(summary["completed_updates"], {"MC_MSE": 20})
            self.assertFalse(summary["memorization_success"])
            self.assertEqual(summary["scales"], {})
            before = stage_b.file_index(root)
            with patch("torch.optim.Adam.step", side_effect=AssertionError("No extra updates")):
                fitting.fit(root, [self.case], self.config, "single", True, resume=True)
            self.assertEqual(before, stage_b.file_index(root))

    def test_multi_state_matched_exposure_round_robin_and_loss_only_normalization(self):
        cases = data.choose_cases(self.eligible, primary_case=self.case)
        with tempfile.TemporaryDirectory(prefix="capacity_multi_") as temporary:
            root = Path(temporary)
            summary = fitting.fit(root, cases, self.config, "multi-gap", True)
            self.assertEqual(summary["completed_updates"], {"MC_MSE": 20, "GAP_ANCHORED": 20})
            self.assertTrue(all(n == 5 for n in summary["case_visits_per_critic"].values()))
            for update in (10, 20):
                snapshot = stage_b.shared.read_artifact(root/"fit"/"progress"/f"update_{update:06d}.json")
                history = snapshot["recent_training_history"]
                for a, b in zip(history[::2], history[1::2]):
                    self.assertEqual((a["update"], a["case_id"], a["n_candidates"]), (b["update"], b["case_id"], b["n_candidates"]))
            analysis.report_outputs(root, cases, summary, {"source": {"validation_fixture": True}})
            self.assertIn("Four-state stable fit by arm", (root/"report.md").read_text(encoding="utf-8"))

    def test_partial_resume_preserves_adam_and_final_parameters(self):
        with tempfile.TemporaryDirectory(prefix="capacity_resume_") as temporary:
            root = Path(temporary)
            native = fitting.optimizer_update
            def interrupt(*args, **kwargs):
                counter = kwargs["counter"]
                if counter["MC_MSE"] == 10:
                    raise ValueError("injected interruption")
                return native(*args, **kwargs)
            with patch.object(fitting, "optimizer_update", side_effect=interrupt), self.assertRaisesRegex(ValueError, "interruption"):
                fitting.fit(root/"interrupted", [self.case], self.config, "single", True)
            fitting.fit(root/"interrupted", [self.case], self.config, "single", True, resume=True)
            fitting.fit(root/"control", [self.case], self.config, "single", True)
            restored = data.read_tensors(root/"interrupted"/"fit"/"checkpoints"/"update_000020.pt")
            control = data.read_tensors(root/"control"/"fit"/"checkpoints"/"update_000020.pt")
            self.assertEqual(_digest(restored["models"]), _digest(control["models"]))
            self.assertEqual(_digest(restored["optimizers"]), _digest(control["optimizers"]))

    def test_multi_gate_rejects_smoke_failure_and_fabricated_mean_only_fit(self):
        metadata = data.source_metadata(self.source, self.root)
        metadata["validation_fixture"] = False
        with tempfile.TemporaryDirectory(prefix="capacity_gate_") as temporary:
            root = Path(temporary)
            passing_gate_fixture(root/"pass", self.case, metadata, self.config)
            result = fitting.successful_primary(root/"pass", metadata, self.config)
            self.assertEqual(result["case_id"], self.case["case_id"])
            passing_gate_fixture(root/"smoke", self.case, metadata, self.config, smoke=True)
            with self.assertRaisesRegex(ValueError, "non-smoke"):
                fitting.successful_primary(root/"smoke", metadata, self.config)
            passing_gate_fixture(root/"false_success", self.case, metadata, self.config, constant_predictions=True)
            with self.assertRaisesRegex(ValueError, "predictions"):
                fitting.successful_primary(root/"false_success", metadata, self.config)

    def test_public_smoke_report_integrity_and_frozen_source(self):
        output = "data/structured_rl/action_capacity/public_smoke"
        before = stage_b.file_index(self.source["directory"])
        with patch.object(HiddenScenarioSource, "sample_execution", side_effect=AssertionError("No new scenarios")), patch(
                "srl.construct_srl_schedule.construct_schedule", side_effect=AssertionError("No new rollout")):
            result = entry.main(self.source_path, stage="smoke", output_dir=output, project_root=self.root)
        self.assertTrue(result["valid"])
        self.assertFalse(result["memorization_success"])
        self.assertEqual(before, stage_b.file_index(self.source["directory"]))
        directory = self.root/output
        self.assertTrue((directory/"report.md").exists())
        self.assertIn("Synthetic validation", (directory/"report.md").read_text(encoding="utf-8"))
        stage_b.verify_index(directory)
        old = stage_b.file_index(directory)
        with patch("torch.optim.Adam.step", side_effect=AssertionError("No resume update")):
            entry.main(self.source_path, stage="smoke", output_dir=output, project_root=self.root, resume=True)
        self.assertEqual(old, stage_b.file_index(directory))

    def test_source_tampering_is_rejected(self):
        native = stage_b.shared.read_artifact
        original = native(self.source["directory"]/"manifest.json")
        altered = deepcopy(original)
        altered["identity"]["settings"]["smoke"] = True
        altered["identity_sha256"] = stage_b.shared.digest_json(altered["identity"])
        def read(path):
            return altered if Path(path) == self.source["directory"]/"manifest.json" else native(path)
        with patch.object(stage_b.shared, "read_artifact", side_effect=read), self.assertRaisesRegex(ValueError, "non-smoke"):
            data.read_source(self.source_path, self.root, allow_fixture=True)


if __name__ == "__main__":
    unittest.main()
