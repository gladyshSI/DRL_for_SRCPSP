"""Cached multi-state loss comparison, exclusion integrity and exact continuation."""

from copy import deepcopy
from dataclasses import replace
from pathlib import Path
import json
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from rl.matching_adapter import solve_progress_matching
from rl.policy_comparison import file_sha256
from rl.policy_factory import build_policy, state_fingerprint
from rl.scheduling_env import SchedulingEnv
from rl.stochastic_instances import HiddenScenarioSource
from rl.training_checkpoint import _digest, _state
from srl import action_capacity_data as capacity
from srl import compare_mc_objectives as entry
from srl import mc_objective_data as data
from srl import mc_objective_fitting as fitting
from srl import mc_objective_reporting as reporting
from tests.test_srl_graph_state import observed_fixture
from tests.test_srl_policy_factory import write_checkpoint


def write_fixture(root, *, n_main=3, probe=True, banks_per_project=2):
    """Real GNN observation shapes; synthetic cached MC stand-ins, never science."""
    root = Path(root)
    checkpoint = root/"checkpoints"/"SimpleLinkValuePredictor_Coaml.pth"
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    write_checkpoint(checkpoint)
    config = data.ComparisonConfig(torch_threads=1)
    config_path = root/data.DEFAULT_CONFIG
    config_path.parent.mkdir(parents=True, exist_ok=True)
    config_path.write_text(json.dumps({"schema_version": 1, **config.to_dict()}), encoding="utf-8")
    source = root/"stage_b_fixture"
    policy = build_policy("coaml", "pretrained", 0, checkpoint)
    policy.actor.eval().requires_grad_(False)
    projects = []
    for size in (32, 62):
        for role, count in (("train", 1), ("heldout", 2)):
            for number in range(count):
                observed = replace(observed_fixture(size, 2), instance_id=f"fixture-{role}-{size}-{number}",
                                   graph_fingerprint=f"fixture-graph-{role}-{size}-{number}")
                project = {"instance_id": observed.instance_id, "graph_fingerprint": observed.graph_fingerprint,
                           "n_jobs": size, "n_workers": 2, "split": "train", "role": role}
                projects.append(project)
                env = SchedulingEnv()
                graph = env.reset(observed.problem)
                state = env.graph_state(observed)
                with torch.no_grad():
                    default = solve_progress_matching(*graph.edges_eval_index, policy.actor.edge_scores(graph))
                    buffers = policy.buffer_policy.predict(graph).cpu()
                total = n_main+int(probe)
                actions = [default.clone()]
                for edge in range(state.pair_count):
                    if len(actions) == total:
                        break
                    action = torch.zeros(state.pair_count, dtype=torch.long)
                    action[edge] = 1
                    if not any(torch.equal(action, old) for old in actions):
                        actions.append(action)
                    if len(actions) == total:
                        break
                if len(actions) != total:
                    raise AssertionError("Fixture cannot provide requested matching bank")
                packed, state_hash = _state(state), _digest(_state(state))
                trajectories, schedules, labels, losses, selected = {}, {}, {}, {}, []
                n_scenarios = 512 if role == "train" else 4096
                base = (100 if size == 32 else 180)+number
                for step in range(banks_per_project):
                    state_id = f"fixture_{role}_{size}_{number}_{step}"
                    draws = list(range(1, 17)) if n_main == 17 else [i % n_main for i in range(16)]
                    record = {"state_id": state_id, "state_sha256": state_hash,
                              "phase": "early" if step == 0 else "late", "progress": step*.8,
                              "draw_ids": {"sigma_0.1": draws}, "candidates": []}
                    if probe:
                        record["draw_ids"]["sigma_0.2"] = [n_main]*16
                    for index, action in enumerate(actions):
                        trajectory_id = state_id+f"_a{index}"
                        schedule_hash = data.common.shared.digest_json({"validation_fixture": state_id, "candidate": index})
                        active = action.bool()
                        assignments = [[int(w), int(j)] for w, j in zip(state.pair_worker_ids[active], state.pair_job_ids[active])]
                        candidate = {"candidate_id": index, "trajectory_id": trajectory_id,
                            "schedule_sha256": schedule_hash, "makespan": base-10, "action": action.tolist(),
                            "assignments": assignments, "selected_buffers": buffers[active].tolist(),
                            "cardinality": int(action.sum()), "multiplicity_main": draws.count(index),
                            "multiplicity_probe": 16 if probe and index == n_main else 0}
                        record["candidates"].append(candidate)
                        trajectories[trajectory_id] = {"transitions": [{"state": state_hash,
                            "action": action, "buffers": buffers.clone(), "forced": True}], "schedule_sha256": schedule_hash}
                        schedules[schedule_hash] = {"validation_fixture": True}
                        j = float(base+(-2 if index == 1 else index-1 if index >= 2 else 0))
                        labels[schedule_hash] = {"C": base-10, "D": j-(base-10), "J": j,
                            "return_float64": -j/100, "return_float32": float(torch.tensor(-j/100, dtype=torch.float32)),
                            "mc_q_se": 0., "n_scenarios": n_scenarios}
                        losses[schedule_hash] = np.full(n_scenarios, j, dtype=np.float64)
                    selected.append(record)
                collection = {"project": project, "states": {state_hash: packed}, "selected_states": selected,
                              "trajectories": trajectories, "schedules": schedules}
                directory = source/"dataset"/"projects"/observed.instance_id
                data.common.save_tensors(directory/"collection.pt", collection)
                data.common.shared.publish(directory/"blocks"/"losses_0000.npz", data.common.shared._npz_bytes(**losses))
                reference = {"labels": labels, "scenario_count": n_scenarios,
                    "family_comparisons": banks_per_project*total*(total-1)//2 or 1,
                    "planned_looks": 1 if role == "train" else 4,
                    "blocks": [{"loss_file": "losses_0000.npz",
                        "loss_file_sha256": file_sha256(directory/"blocks"/"losses_0000.npz"),
                        "sampling": {"derived_seed": 0, "n_scenarios": n_scenarios}}]}
                data.common.shared.save_artifact(directory/"reference.json", reference)
    source_config = data.common.StageBConfig()
    identity = {"version": data.common.VERSION, "validation_fixture": True,
        "settings": source_config.settings(), "config": source_config.to_dict(), "config_sha256": source_config.sha256,
        "implementations": data.common.implementations(), "checkpoint_path": source_config.checkpoint_path,
        "checkpoint_sha256": file_sha256(checkpoint), "policy_fingerprints": policy.fingerprints(),
        "projects": projects, "source_dataset": {"validation_fixture": True}}
    data.common.shared.save_artifact(source/"manifest.json", {"identity": identity,
        "identity_sha256": data.common.shared.digest_json(identity)})
    data.common.shared.save_artifact(source/"summary.json", {"version": data.common.VERSION,
        "valid": True, "complete": True, "smoke": False})
    data.common.shared.save_artifact(source/"dataset"/"artifact_index.json", {"files": data.common.file_index(source/"dataset")})
    data.common.shared.save_artifact(source/"artifact_index.json", {"files": data.common.file_index(source)})
    source_rel = source.relative_to(root).as_posix()
    loaded = capacity.read_source(source_rel, root, allow_fixture=True)
    prior = root/"single_nonfit_fixture"
    prior_project = next(p for p in projects if p["role"] == "heldout" and p["n_jobs"] == 32)
    cases = [{"case_id": "fixture_heldout_32_0_0", "project": prior_project}]
    prior_identity = {"version": capacity.VERSION, "experiment": "single", "smoke": False,
                      "case_sha256": _digest(cases), "source": capacity.source_metadata(loaded, root)}
    data.common.shared.save_artifact(prior/"manifest.json", {"identity": prior_identity,
        "identity_sha256": data.common.shared.digest_json(prior_identity)})
    capacity.save_tensors(prior/"frozen_cases.pt", {"cases": cases})
    data.common.shared.save_artifact(prior/"summary.json", {"valid": True, "complete": True,
        "smoke": False, "experiment": "single", "memorization_success": False, "case_sha256": _digest(cases)})
    data.common.shared.save_artifact(prior/"artifact_index.json", {"files": data.common.file_index(prior)})
    return source_rel, prior.relative_to(root).as_posix()


class ObjectiveTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.previous_threads = torch.get_num_threads()
        torch.set_num_threads(1)
        cls.temporary = tempfile.TemporaryDirectory(prefix="mc_objectives_tests_")
        cls.root = Path(cls.temporary.name)
        cls.source_path, cls.prior_path = write_fixture(cls.root)
        cls.config = data.load_config(data.DEFAULT_CONFIG, cls.root)
        cls.source = capacity.read_source(cls.source_path, cls.root, allow_fixture=True)
        cls.prior = data.read_prior(cls.prior_path, cls.source, cls.root)
        cls.banks, cls.inventory = data.load_banks(cls.source, cls.prior)
        cls.train = [b for b in cls.banks if b["role"] == "train"]

    @classmethod
    def tearDownClass(cls):
        cls.temporary.cleanup()
        torch.set_num_threads(cls.previous_threads)

    def test_controlled_defaults_and_rejected_protocol_changes(self):
        for changes in ({"updates": 2000}, {"normalization_floor": 0}, {"anchor_weight": 0}, {"critic_seed": 1}):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                replace(self.config, **changes)
        self.assertEqual(self.config.settings()["updates"], 10000)
        self.assertEqual(self.config.settings()["evaluate_every"], 250)

    def test_centered_loss_zero_at_labels_and_correct_gap_magnitude(self):
        y = torch.tensor([-1., -1.02, -.99], dtype=torch.float64)
        zero = fitting.objective_components(y.clone(), y, .01)
        self.assertEqual(float(zero["gap_anchored"]), 0.)
        mean = torch.full_like(y, y.mean())
        components = fitting.objective_components(mean, y, .01)
        self.assertGreater(float(components["gap_loss"]), 0.)
        self.assertAlmostEqual(float(components["anchor_loss"]), 0.)
        doubled = y.mean()+2*(y-y.mean())
        self.assertGreater(float(fitting.objective_components(doubled, y, .01)["gap_loss"]), 0.)

    def test_gap_shift_invariance_anchor_and_candidate_order(self):
        y = torch.tensor([-1., -1.03, -.99], dtype=torch.float64)
        q = y+torch.tensor([.001, -.002, .003], dtype=torch.float64)
        a = fitting.objective_components(q, y, .02)
        b = fitting.objective_components(q+.2, y, .02)
        self.assertAlmostEqual(float(a["gap_loss"]), float(b["gap_loss"]))
        self.assertGreater(float(b["anchor_loss"]), float(a["anchor_loss"]))
        order = torch.tensor([2, 0, 1])
        c = fitting.objective_components(q[order], y[order], .02)
        for key in a:
            self.assertAlmostEqual(float(a[key]), float(c[key]))

    def test_centered_loss_is_not_unscaled_pairwise_loss(self):
        y = torch.tensor([-1., -.9, -.8, -.7], dtype=torch.float64)
        q = torch.tensor([-.99, -.92, -.82, -.66], dtype=torch.float64)
        error = q-y
        pairs = torch.triu_indices(4, 4, 1)
        pair_loss = ((error[pairs[0]]-error[pairs[1]])/.1).square().mean()
        centered = fitting.objective_components(q, y, .1)["gap_loss"]
        self.assertAlmostEqual(float(centered), float(pair_loss*3/8))

    def test_single_action_constant_labels_and_invalid_loss_inputs(self):
        result = fitting.objective_components(torch.tensor([-.7]), torch.tensor([-1.]), .001)
        self.assertEqual(float(result["gap_loss"]), 0.)
        self.assertAlmostEqual(float(result["anchor_loss"]), .09, places=6)
        q, y = torch.tensor([-.7, -.7]), torch.tensor([-1., -1.])
        self.assertEqual(float(fitting.objective_components(q, y, .001)["gap_loss"]), 0.)
        for scale in (0, float("nan"), -1):
            with self.assertRaises(ValueError):
                fitting.objective_components(q, y, scale)
        with self.assertRaises(ValueError):
            fitting.objective_components(q, y.requires_grad_(), .01)

    def test_nonfit_primary_is_valid_exclusion_and_whole_project_is_secondary(self):
        self.assertFalse(self.prior["memorization_success"])
        inspected = [b for b in self.banks if b["role"] == "inspected"]
        self.assertEqual(len(inspected), 2)
        fp = self.prior["graph_fingerprint"]
        self.assertTrue(all(b["project"]["graph_fingerprint"] == fp for b in inspected))
        self.assertTrue(all(b["project"]["graph_fingerprint"] != fp for b in self.banks if b["role"] != "inspected"))
        self.assertEqual(len(self.train), 4)
        self.assertEqual({b["reference_scenarios"] for b in self.train}, {512})

    def test_splits_and_required_evidence_are_verified(self):
        bad = {**self.prior, "graph_fingerprint": self.train[0]["project"]["graph_fingerprint"]}
        # Relabeling a training project would remove all 32-job training projects.
        with self.assertRaisesRegex(ValueError, "No 32-job train"):
            data.project_roles(self.source, bad)
        source = {**self.source, "identity": deepcopy(self.source["identity"])}
        source["identity"]["projects"][0]["graph_fingerprint"] = source["identity"]["projects"][1]["graph_fingerprint"]
        with self.assertRaisesRegex(ValueError, "unique graph"):
            data.project_roles(source, self.prior)

    def test_training_normalization_floor_uncertainty_and_no_heldout_or_probe_leakage(self):
        bank = deepcopy(self.train[0])
        ids = data.bank_ids(bank)
        bank["targets"][ids] = -1
        for p in bank["pairs"]:
            p["delta_j_lower"], p["delta_j_upper"] = -.4, .4
        scale = data.training_scales([bank], .001)[bank["bank_id"]]
        self.assertAlmostEqual(scale["scale"], .004)
        bank["pairs"] = []
        self.assertEqual(data.training_scales([bank], .001)[bank["bank_id"]]["scale"], .001)
        original = data.training_scales(self.train, .001)
        probe_bank = deepcopy(self.train[0])
        probe_bank["targets"][-1] = 10000
        self.assertEqual(data.training_scales([probe_bank], .001)[probe_bank["bank_id"]], original[probe_bank["bank_id"]])
        with self.assertRaises(ValueError):
            data.training_scales([next(b for b in self.banks if b["role"] == "heldout")], .001)

    def test_all_main_candidates_including_seventeen_and_low_diversity_are_retained(self):
        for count in (1, 17):
            with self.subTest(count=count), tempfile.TemporaryDirectory(prefix="mc_banks_") as temporary:
                root = Path(temporary)
                source_path, prior_path = write_fixture(root, n_main=count, probe=False, banks_per_project=1)
                source = capacity.read_source(source_path, root, allow_fixture=True)
                prior = data.read_prior(prior_path, source, root)
                banks, inventory = data.load_banks(source, prior)
                self.assertTrue(all(len(data.bank_ids(b)) == count for b in banks))
                self.assertEqual(len(banks), 6)

    def test_cached_actions_buffers_and_mc_labels_are_aligned(self):
        project = self.train[0]["project"]
        directory = self.source["directory"]/"dataset"/"projects"/project["instance_id"]
        collection = data.common.read_tensors(directory/"collection.pt")
        reference = data.common.shared.read_artifact(directory/"reference.json")
        losses = data.reference.load_losses(directory, reference, collection)
        selected = collection["selected_states"][0]
        bad = deepcopy(reference)
        bad["labels"][selected["candidates"][1]["schedule_sha256"]]["J"] += 1
        with self.assertRaisesRegex(ValueError, "terminal objective"):
            data.extract_bank(collection, selected, bad, losses, self.source["policy"], "train")
        altered = deepcopy(collection)
        row = altered["trajectories"][selected["candidates"][0]["trajectory_id"]]["transitions"][0]
        row["buffers"][0] = 1-row["buffers"][0]
        with self.assertRaisesRegex(ValueError, "buffers"):
            data.extract_bank(altered, selected, reference, losses, self.source["policy"], "train")

    def test_batch_contains_only_original_observations_and_controls(self):
        cache = data.BatchCache(2)
        for bank in self.banks:
            batch = cache.get(bank)
            self.assertLessEqual(len(cache.cache), 2)
            self.assertFalse(hasattr(batch, "targets"))
            for observed in batch.unbatch():
                self.assertEqual(_digest(_state(observed)), bank["state_sha256"])
            self.assertTrue(torch.equal(batch.actions, torch.cat(bank["actions"])))
            self.assertTrue(torch.equal(batch.buffers, torch.cat(bank["buffers"])))

    def test_fresh_matched_critics_optimizers_and_balanced_bank_order(self):
        models, optimizers, initial = fitting.initialize(self.config)
        self.assertEqual(len(set(initial["fingerprints"].values())), 1)
        self.assertTrue(initial["fresh_adam_states"])
        self.assertTrue(initial["independent_storage"])
        self.assertTrue(all(p.requires_grad for m in models.values() for p in m.parameters()))
        sequence = fitting.sampling_sequence(self.train, 101, self.config.sampling_seed)
        self.assertEqual(sequence, fitting.sampling_sequence(self.train, 101, self.config.sampling_seed))
        visits = [sequence.count(b["bank_id"]) for b in self.train]
        self.assertLessEqual(max(visits)-min(visits), 1)
        with self.assertRaises(ValueError):
            fitting.sampling_sequence(self.banks, 10, 0)

    def test_real_gradient_update_keeps_labels_actor_and_inputs_unchanged(self):
        models, optimizers, initial = fitting.initialize(self.config)
        bank = self.train[0]
        batch = data.BatchCache().get(bank, main=True)
        before = fitting.batch_signature(batch)
        source_before = _digest(self.banks)
        actor_before = self.source["policy"].fingerprints()
        scale = data.training_scales([bank], .001)[bank["bank_id"]]["scale"]
        for arm in data.ARMS:
            row = fitting.optimizer_update(models[arm], optimizers[arm], batch, bank["targets"][data.bank_ids(bank)], scale, self.config, arm)
            self.assertGreater(row["gradient_norm_before_clip"], 0)
            self.assertLessEqual(row["gradient_norm_after_clip"], 1.00001)
            self.assertNotEqual(state_fingerprint(models[arm].state_dict()), initial["fingerprints"][arm])
        self.assertEqual(before, fitting.batch_signature(batch))
        self.assertEqual(_digest(self.banks), source_before)
        self.assertEqual(actor_before, self.source["policy"].fingerprints())

    def test_paired_project_bootstrap_and_endpoint_only_intervals(self):
        rows = []
        for update in (0, 10000):
            for project, size in (("a", 32), ("b", 62), ("c", 62)):
                for index, arm in enumerate(data.ARMS):
                    rows.append({"update": update, "role": "heldout", "bank": "sigma_0.1", "size_group": "all",
                        "phase_group": "all", "instance_id": project, "n_jobs": size, "critic": arm,
                        "accuracy": .6+.1*index, "regret_q": .03-.02*index, "regret_j": 3-2*index,
                        "improvement_j": 4., "achieved_improvement_j": 1.+index,
                        "mc_rmse": .1, "mc_bias": 0., "centered_rmse": .01})
        summaries, contrasts = reporting.project_bootstrap(rows, 100, 0, 10000)
        a = next(r for r in contrasts if r["update"] == 10000 and r["metric"] == "accuracy")
        self.assertAlmostEqual(a["estimate"], .1)
        self.assertAlmostEqual(a["lower"], .1)
        self.assertTrue(all(r["lower"] is None for r in summaries if r["update"] == 0))
        self.assertEqual(data.common.ARMS, ("TD3", "MC"))

    def test_project_means_do_not_weight_candidate_pair_counts(self):
        rows = []
        for project, pairs, accuracy in (("few_pairs", 2, 0.), ("many_pairs", 200, 1.)):
            for arm in data.ARMS:
                rows.append({"update": 10000, "critic": arm, "role": "heldout", "bank": "sigma_0.1",
                    "n_jobs": 32, "phase": "early", "instance_id": project, "actionable": True,
                    "pairwise_accuracy": accuracy, "regret_q": .01, "regret_j": 1., "improvement_j": 2.,
                    "achieved_improvement_j": 1., "mc_rmse": .01, "mc_bias": 0., "centered_rmse": .001,
                    "resolved_pairs": pairs, "unresolved_pairs": 0, "critic_tie_pairs": 0})
        projects = reporting.project_metrics(rows)
        summaries, _ = reporting.project_bootstrap(projects, 100, 0, 10000)
        overall = [r for r in summaries if r["size_group"] == r["phase_group"] == "all" and r["metric"] == "accuracy"]
        self.assertTrue(all(r["estimate"] == .5 for r in overall))
        single = {**rows[0], "actionable": False, "pairwise_accuracy": None, "regret_q": 0., "regret_j": 0.}
        project = reporting.project_metrics([single])[0]
        self.assertIsNone(project["accuracy"])
        self.assertIsNone(project["regret_j"])
        self.assertEqual(project["mc_rmse"], .01)

    def test_read_only_plan_and_production_fixture_rejection(self):
        before = data.common.file_index(self.source["directory"])
        with patch("torch.optim.Adam", side_effect=AssertionError("no optimizer")), patch.object(
                HiddenScenarioSource, "sample_execution", side_effect=AssertionError("no execution")), patch(
                "srl.construct_srl_schedule.construct_schedule", side_effect=AssertionError("no rollout")):
            result = entry.main(self.source_path, self.prior_path, project_root=self.root)
        self.assertTrue(result["read_only"])
        self.assertFalse(result["identity"]["requires_single_state_success"])
        self.assertEqual(result["counts"]["train"]["states"], 4)
        self.assertEqual(before, data.common.file_index(self.source["directory"]))
        with self.assertRaisesRegex(ValueError, "Synthetic validation"):
            entry.main(self.source_path, self.prior_path, stage="run", output_dir="data/structured_rl/mc_objectives/forbidden", project_root=self.root)

    def test_smoke_end_to_end_and_completed_resume_are_immutable(self):
        output = "data/structured_rl/mc_objectives/smoke"
        before = data.common.file_index(self.source["directory"])
        actor_hash = file_sha256(self.root/"checkpoints"/"SimpleLinkValuePredictor_Coaml.pth")
        with patch.object(HiddenScenarioSource, "sample_execution", side_effect=AssertionError("no execution")), patch(
                "srl.construct_srl_schedule.construct_schedule", side_effect=AssertionError("no rollout")), patch.object(
                data.common.shared, "scenario_losses", side_effect=AssertionError("no evaluator")):
            result = entry.main(self.source_path, self.prior_path, stage="smoke", output_dir=output, project_root=self.root)
        self.assertTrue(result["valid"] and result["complete"])
        self.assertEqual(result["completed_updates"], dict.fromkeys(data.ARMS, 20))
        self.assertIsNone(result["conclusion"]["preferred_objective"])
        directory = self.root/output
        index = data.common.file_index(directory)
        with patch.object(fitting, "optimizer_update", side_effect=AssertionError("completed resume must not train")):
            again = entry.main(self.source_path, self.prior_path, stage="smoke", output_dir=output, resume=True, project_root=self.root)
        self.assertEqual(result, again)
        self.assertEqual(index, data.common.file_index(directory))
        self.assertEqual(before, data.common.file_index(self.source["directory"]))
        self.assertEqual(actor_hash, file_sha256(self.root/"checkpoints"/"SimpleLinkValuePredictor_Coaml.pth"))
        self.assertTrue((directory/"report.md").is_file())
        self.assertTrue((directory/"q_scatter.html").is_file())
        with self.assertRaises(FileExistsError):
            entry.main(self.source_path, self.prior_path, stage="smoke", output_dir=output, project_root=self.root)

    def test_interrupted_adam_resume_matches_uninterrupted_training(self):
        banks, _ = data.load_banks(self.source, self.prior, smoke=True)
        full, interrupted = self.root/"direct_full", self.root/"direct_interrupted"
        fitting.fit(full, banks, self.config, smoke=True, identity_sha256="fixture")
        original = fitting.optimizer_update
        calls = 0
        def stop(*args, **kwargs):
            nonlocal calls
            calls += 1
            if calls == 23:
                raise RuntimeError("planned interruption")
            return original(*args, **kwargs)
        with patch.object(fitting, "optimizer_update", side_effect=stop), self.assertRaisesRegex(RuntimeError, "planned interruption"):
            fitting.fit(interrupted, banks, self.config, smoke=True, identity_sha256="fixture")
        fitting.fit(interrupted, banks, self.config, smoke=True, resume=True, identity_sha256="fixture")
        a = data.read_tensors(full/"fit"/"checkpoints"/"update_000020.pt")
        b = data.read_tensors(interrupted/"fit"/"checkpoints"/"update_000020.pt")
        for name in ("models", "optimizers", "completed_updates", "sequence_sha256", "next_sampling_position"):
            self.assertEqual(_digest(a[name]), _digest(b[name]))
        self.assertEqual(_digest(a["measurement"]["metrics"]), _digest(b["measurement"]["metrics"]))

    def test_partial_report_resume_recovers_without_additional_updates(self):
        output = "data/structured_rl/mc_objectives/partial_report"
        original = data.common.shared.publish
        def stop(path, content):
            if Path(path).name == "q_scatter.html":
                raise RuntimeError("planned report interruption")
            return original(path, content)
        with patch.object(data.common.shared, "publish", side_effect=stop), self.assertRaisesRegex(RuntimeError, "planned report interruption"):
            entry.main(self.source_path, self.prior_path, stage="smoke", output_dir=output, project_root=self.root)
        with patch.object(fitting, "optimizer_update", side_effect=AssertionError("no repeated training")):
            result = entry.main(self.source_path, self.prior_path, stage="smoke", output_dir=output, resume=True, project_root=self.root)
        self.assertTrue(result["complete"])
        data.common.verify_index(self.root/output)

    def test_final_index_publication_interruption_can_resume(self):
        output = "data/structured_rl/mc_objectives/partial_index"
        original = data.common.shared.save_artifact
        def stop(path, payload):
            if Path(path) == self.root/output/"artifact_index.json":
                raise RuntimeError("planned index interruption")
            return original(path, payload)
        with patch.object(data.common.shared, "save_artifact", side_effect=stop), self.assertRaisesRegex(RuntimeError, "planned index interruption"):
            entry.main(self.source_path, self.prior_path, stage="smoke", output_dir=output, project_root=self.root)
        with patch.object(fitting, "optimizer_update", side_effect=AssertionError("no repeated fitting")), patch.object(
                reporting, "report_outputs", side_effect=AssertionError("no repeated reporting")):
            result = entry.main(self.source_path, self.prior_path, stage="smoke", output_dir=output, resume=True, project_root=self.root)
        self.assertTrue(result["complete"])
        data.common.verify_index(self.root/output)


if __name__ == "__main__":
    unittest.main()
