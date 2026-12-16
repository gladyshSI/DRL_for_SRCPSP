"""Stage B targets, frozen counterfactuals, matched exposure and ranking integrity."""

from copy import deepcopy
from dataclasses import replace
import json
from pathlib import Path
from types import SimpleNamespace
import tempfile
import shutil
import unittest
from unittest.mock import patch

import numpy as np
import torch

from rl import critic_learning as learning
from rl.duration_samplers import NormalExponentialSampler
from rl.policy_factory import build_policy, state_fingerprint
from rl.graph_dataset import PROJECT_ROOT
from rl.rewards import evaluate_execution_schedule
from rl.stochastic_instances import HiddenScenarioSource
from rl.training_checkpoint import _digest, _restore_state, _state
from srl import stage_b_common as common
from srl import stage_b_data as data
from srl import stage_b_fitting as fitting
from srl import stage_b_reporting as reporting
from tests.test_srl_graph_state import observed_fixture
from tests.test_srl_policy_factory import write_checkpoint


class ProtocolTests(unittest.TestCase):
    @unittest.skipUnless((PROJECT_ROOT/"checkpoints/SimpleLinkValuePredictor_Coaml.pth").exists() and
                         (PROJECT_ROOT/"data/structured_rl/stochastic_instances_v2/instance_manifest.json").exists(),
                         "Original checkpoint/prepared data are not installed")
    def test_public_plan_is_read_only_and_never_samples_or_creates_optimizer(self):
        from srl import stage_b_critic_diagnostic as entry
        proposed = "data/structured_rl/stage_b/plan_must_not_create_a_run"
        self.assertFalse((PROJECT_ROOT/proposed).exists())
        with patch("torch.optim.Adam", side_effect=AssertionError("No optimizer in plan")), patch.object(
                HiddenScenarioSource, "sample_execution", side_effect=AssertionError("No scenario in plan")), patch.object(
                data, "collect_project", side_effect=AssertionError("No rollout in plan")):
            result = entry.main(stage="plan", run_dir=proposed)
        self.assertTrue(result["read_only"])
        self.assertEqual(result["identity"]["state_counts"], {"train": 120, "heldout": 36})
        self.assertFalse((PROJECT_ROOT/proposed).exists())

    def test_protocol_rejects_uncontrolled_changes(self):
        for setting in ({"gamma": .99}, {"polyak_rate": 0.}, {"updates": 3000}, {"device": "cuda:0"},
                        {"batch_size": 32}, {"buffer_threshold": .6}, {"master_seed": True}):
            with self.subTest(setting=setting), self.assertRaises(ValueError):
                common.StageBConfig(**setting)
        self.assertEqual(common.StageBConfig().settings()["probe_training"], False)

    def test_exact_fingerprint_split_is_deterministic_and_disjoint(self):
        rows = [{"instance_id": f"{size}-{i}", "graph_fingerprint": f"graph-{size}-{i}", "n_jobs": size, "split": "train"}
                for size in (32, 62) for i in range(16)]
        config = common.StageBConfig()
        result = data.select_projects(rows, config)
        self.assertEqual(result, data.select_projects(list(reversed(rows)), config))
        for size in (32, 62):
            self.assertEqual(sum(r["n_jobs"] == size and r["role"] == "train" for r in result), 10)
            self.assertEqual(sum(r["n_jobs"] == size and r["role"] == "heldout" for r in result), 6)
        a = {r["graph_fingerprint"] for r in result if r["role"] == "train"}
        b = {r["graph_fingerprint"] for r in result if r["role"] == "heldout"}
        self.assertFalse(a & b)
        self.assertEqual(len(data.select_projects(rows, config, smoke=True)), 4)

    def test_missing_duplicate_and_nontraining_projects_are_rejected(self):
        rows = [{"instance_id": str(i), "graph_fingerprint": str(i), "n_jobs": 32 if i < 16 else 62, "split": "train"} for i in range(32)]
        for malformed in (rows[:-1], [*rows[:-1], rows[0]], [{**r, "split": "test"} for r in rows]):
            with self.assertRaises(ValueError):
                data.select_projects(malformed, common.StageBConfig())

    def test_phase_selection_covers_predeclared_progress_and_fails_if_missing(self):
        trace = [{"progress": i/12} for i in range(12)]
        indices = data.selected_steps(trace, common.PHASES, 2)
        self.assertEqual(len(indices), 6)
        self.assertEqual(len(set(indices)), 6)
        self.assertEqual([sum(data.phase_of(trace[i]["progress"]) == p for i in indices) for p in common.PHASES], [2, 2, 2])
        with self.assertRaisesRegex(ValueError, "Insufficient"):
            data.selected_steps([{"progress": .2}], common.PHASES, 2)

    def test_balanced_minibatches_are_identical_reproducible_unique_and_unweighted(self):
        examples = [{"n_jobs": size, "forced": forced, "phase": phase, "instance_id": f"{size}-{project}", "multiplicity": 999}
                    for size in (32, 62) for forced in (True, False) for phase in common.PHASES for project in range(5)]
        dataset = SimpleNamespace(role="train", examples=examples)
        config = common.StageBConfig()
        settings = {**config.settings(), "updates": 6}
        plan = fitting.sampling_plan(dataset, config, settings)
        np.testing.assert_array_equal(plan, fitting.sampling_plan(dataset, config, settings))
        for batch in plan:
            self.assertEqual(len(set(batch)), 16)
            for size in (32, 62):
                for forced in (True, False):
                    self.assertEqual(sum(examples[i]["n_jobs"] == size and examples[i]["forced"] == forced for i in batch), 4)
        for size in (32, 62):
            for forced in (True, False):
                counts = [sum(examples[i]["n_jobs"] == size and examples[i]["forced"] == forced and examples[i]["phase"] == phase
                              for batch in plan for i in batch) for phase in common.PHASES]
                self.assertEqual(counts, [8, 8, 8])
        dataset.role = "heldout"
        with self.assertRaisesRegex(ValueError, "held-out"):
            fitting.sampling_plan(dataset, config, settings)

    def test_output_namespace_and_atomic_artifacts(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            with self.assertRaises(ValueError):
                common.run_path("checkpoints/overwrite", root)
            path = root/"data.csv"
            common.save_csv(path, [{"a": 1, "b": [2, 3]}])
            old = path.read_bytes()
            common.save_csv(path, [{"a": 1, "b": [2, 3]}])
            with self.assertRaises(ValueError):
                common.save_csv(path, [{"a": 9, "b": []}])
            self.assertEqual(path.read_bytes(), old)
            common.save_tensors(root/"tensor.pt", {"values": torch.arange(3)})
            original_tensors = (root/"tensor.pt").read_bytes()
            common.save_tensors(root/"tensor.pt", {"values": torch.arange(3)})
            self.assertEqual((root/"tensor.pt").read_bytes(), original_tensors)
            value = torch.load(root/"tensor.pt", weights_only=True)
            value["payload"]["values"][0] = 99
            torch.save(value, root/"tensor.pt")
            with self.assertRaisesRegex(ValueError, "integrity"):
                common.read_tensors(root/"tensor.pt")

    def test_completed_stage_resume_still_verifies_its_input_dataset(self):
        with tempfile.TemporaryDirectory(prefix="stage_b_integrity_") as temporary:
            root = Path(temporary)
            for name in ("dataset", "training", "evaluation"):
                common.shared.save_artifact(root/name/"summary.json", {"complete": True})
                common.shared.save_artifact(root/name/"artifact_index.json", {"files": common.file_index(root/name)})
            (root/"dataset"/"summary.json").write_text("changed", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "changed"):
                fitting.train(root, {}, common.StageBConfig(), resume=True)
            with self.assertRaisesRegex(ValueError, "changed"):
                reporting.evaluate(root, {}, common.StageBConfig(), resume=True)


class FrozenTrajectoryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.old_threads = torch.get_num_threads()
        torch.set_num_threads(1)
        cls.temporary = tempfile.TemporaryDirectory(prefix="stage_b_unit_")
        cls.root = Path(cls.temporary.name)
        cls.config = common.StageBConfig()
        checkpoint = write_checkpoint(cls.root/"original.pth")
        cls.bundle = build_policy("coaml", "pretrained", 0, checkpoint)
        cls.bundle.actor.requires_grad_(False)
        # Tiny synthetic tests only: exact utilities avoid incidental worker ties.
        cls.bundle.actor.edge_scores = lambda graph: torch.ones(graph.edges_eval_index.shape[1], dtype=torch.float64)
        cls.observed = observed_fixture(10, 1)
        cls.project = {"instance_id": cls.observed.instance_id, "graph_fingerprint": cls.observed.graph_fingerprint,
                       "n_jobs": 10, "split": "train", "role": "train"}
        cls.settings = {**cls.config.settings(True), "phases": list(common.PHASES), "n_candidates": 2}
        cls.collection = data.collect_project(cls.observed, cls.bundle, cls.project, cls.config, cls.settings)
        nominal = tuple(j.get_duration() for j in cls.observed.problem.jobs)
        cls.source = HiddenScenarioSource(cls.observed.instance_id, NormalExponentialSampler(nominal, .2, .3),
                                          tuple((name, 100+i) for i, name in enumerate(("reward", "validation", "test"))), {})
        cls.project_dir = cls.root/"dataset"/"projects"/cls.observed.instance_id
        cls.reference = data.label_project(cls.project_dir, cls.observed, cls.source, cls.collection, cls.config, cls.settings)
        cls.offline = data.make_offline_index(cls.collection, cls.reference)
        common.save_tensors(cls.project_dir/"collection.pt", cls.collection)
        common.save_tensors(cls.project_dir/"offline_index.pt", cls.offline)
        common.shared.save_artifact(cls.root/"dataset"/"artifact_index.json", {"files": common.file_index(cls.root/"dataset")})
        cls.identity = {"projects": [cls.project]}

    @classmethod
    def tearDownClass(cls):
        cls.temporary.cleanup()
        torch.set_num_threads(cls.old_threads)

    def dataset(self):
        return fitting.OfflineDataset(self.root, self.identity)

    def test_prefix_is_provenance_and_default_repeats_original(self):
        self.assertTrue(self.collection["prefix_is_provenance_only"])
        for state in self.collection["selected_states"]:
            self.assertGreater(len(state["prefix"]), 0)
            candidate = state["candidates"][0]
            trajectory = self.collection["trajectories"][candidate["trajectory_id"]]
            self.assertEqual(trajectory["transitions"][0]["state"], state["state_sha256"])
            self.assertEqual(self.collection["schedules"][candidate["schedule_sha256"]]["schedule"], self.collection["baseline_schedule"])
            self.assertTrue(trajectory["transitions"][0]["forced"])
            self.assertFalse(any(r["forced"] for r in trajectory["transitions"][1:]))
            self.assertIn("planned_partial_schedule", state)

    def test_determinism_and_no_execution_data_in_collection(self):
        before = self.bundle.fingerprints()
        with patch.object(HiddenScenarioSource, "sample_execution", side_effect=AssertionError("No scenario during construction")):
            repeated = data.collect_project(self.observed, self.bundle, self.project, self.config, self.settings)
        self.assertEqual(_digest(repeated["states"]), _digest(self.collection["states"]))
        self.assertEqual(repeated["schedules"], self.collection["schedules"])
        self.assertEqual(self.bundle.fingerprints(), before)
        self.assertFalse(any(p.requires_grad for p in self.bundle.actor.parameters()))

    def test_return_label_matches_canonical_objective_and_only_final_reward(self):
        with np.load(self.project_dir/"blocks"/"bank_0000.npz", allow_pickle=False) as arrays:
            bank = arrays["scenarios"]
        for key, schedule in self.collection["schedules"].items():
            restored = common.shared.replay_schedule(self.observed, schedule["construction"])
            evaluation = evaluate_execution_schedule(restored, bank)
            label = self.reference["labels"][key]
            self.assertAlmostEqual(label["J"], evaluation.makespan+evaluation.mean_start_delay)
            self.assertEqual(label["return_float32"], float(torch.tensor(-label["J"]/100.)))
        for row in self.offline["transitions"]:
            self.assertEqual(row["reward"], row["mc_label"] if row["done"] else 0.)

    def test_probe_trajectories_do_not_enter_sampling_and_multiplicities_survive(self):
        for example in self.offline["examples"]:
            self.assertTrue(self.collection["trajectories"][example["trajectory_id"]]["training_eligible"])
        self.assertTrue(any(not t["training_eligible"] for t in self.collection["trajectories"].values()))
        self.assertTrue(any(r["multiplicity"] > 1 for r in self.offline["examples"]))
        for state in self.collection["selected_states"]:
            self.assertEqual(len(state["draw_ids"]["sigma_0.1"]), 2)
            self.assertIn("sigma_0.2", state["draw_ids"])

    def test_three_step_boundaries_use_trajectory_not_minibatch_order(self):
        dataset = self.dataset()
        indices = list(reversed(range(len(dataset.examples))))
        batch = fitting.make_batch(dataset, indices)
        expected = []
        for index in indices:
            row = dataset.examples[index]
            collection, trajectory, _ = dataset.record(row)
            bootstrap = row["step"]+3 if row["step"]+3 < len(trajectory["transitions"]) else None
            expected.append(bootstrap)
        self.assertEqual(batch.bootstrap_indices.tolist(), [i for i, step in enumerate(expected) if step is not None])
        for batch_index, future in zip(batch.bootstrap_indices.tolist(), batch.bootstrap_states.unbatch()):
            row = dataset.examples[indices[batch_index]]
            collection, trajectory, _ = dataset.record(row)
            target = trajectory["transitions"][expected[batch_index]]
            self.assertEqual(_digest(_state(future)), _digest(collection["states"][target["state"]]))
        self.assertTrue(any(step is None for step in expected))
        self.assertTrue(any(step is not None for step in expected))
        torch.testing.assert_close(batch.reward_sums[batch.bootstrap_indices], torch.zeros(len(batch.bootstrap_indices)))

    def test_no_bootstrap_after_terminal_or_for_last_three_transitions(self):
        dataset = self.dataset()
        indices = [i for i, row in enumerate(dataset.examples) if row["bootstrap_step"] is None]
        batch = fitting.make_batch(dataset, indices)
        self.assertIsNone(batch.bootstrap_states)
        target = fitting.initialize_pair(self.config).target
        with patch.object(target, "forward", side_effect=AssertionError("No terminal bootstrap")):
            values = fitting.td3_targets(batch, target)
        torch.testing.assert_close(values, batch.mc_targets, rtol=0, atol=0)

    def test_target_values_are_detached_and_bootstrap_correct_recorded_controls(self):
        dataset = self.dataset()
        batch = fitting.make_batch(dataset, range(min(8, len(dataset.examples))))
        pair = fitting.initialize_pair(self.config)
        values = fitting.td3_targets(batch, pair.target)
        self.assertFalse(values.requires_grad)
        with torch.no_grad():
            expected = batch.reward_sums.clone()
            if batch.bootstrap_states is not None:
                expected[batch.bootstrap_indices] += pair.target(batch.bootstrap_states)
        torch.testing.assert_close(values, expected, rtol=0, atol=0)
        self.assertTrue(all(p.grad is None and not p.requires_grad for p in pair.target.parameters()))

    def test_fresh_weights_storage_optimizer_and_post_step_polyak(self):
        pair = fitting.initialize_pair(self.config)
        self.assertEqual(len(set(pair.initialization["fingerprints"].values())), 1)
        self.assertFalse(pair.td3_optimizer.state)
        self.assertFalse(pair.mc_optimizer.state)
        old_target = {k: v.clone() for k, v in pair.target.state_dict().items()}
        events = []
        native_step, native_polyak = pair.td3_optimizer.step, learning.polyak_update
        def step():
            events.append("optimizer")
            return native_step()
        def polyak(*args):
            events.append("polyak")
            return native_polyak(*args)
        batch = fitting.make_batch(self.dataset(), range(4))
        with patch.object(pair.td3_optimizer, "step", side_effect=step), patch.object(learning, "polyak_update", side_effect=polyak):
            fitting.update_pair(pair, batch, self.config)
        self.assertEqual(events, ["optimizer", "polyak"])
        self.assertEqual(pair.completed_updates, {"TD3": 1, "MC": 1})
        for name, value in pair.target.state_dict().items():
            expected = old_target[name].lerp(pair.td3.state_dict()[name], .005) if value.is_floating_point() else pair.td3.state_dict()[name]
            torch.testing.assert_close(value, expected, rtol=0, atol=0)

    def test_checkpoint_restore_preserves_next_update_and_both_adam_states(self):
        pair = fitting.initialize_pair(self.config)
        batch = fitting.make_batch(self.dataset(), range(4))
        fitting.update_pair(pair, batch, self.config)
        payload = deepcopy(fitting.checkpoint_payload(pair, 1, "dataset", "sequence", {}))
        restored = fitting.initialize_pair(self.config)
        fitting.restore_pair(restored, payload, "dataset", "sequence")
        fitting.update_pair(pair, batch, self.config)
        fitting.update_pair(restored, batch, self.config)
        for a, b in ((pair.td3, restored.td3), (pair.mc, restored.mc), (pair.target, restored.target)):
            self.assertEqual(state_fingerprint(a.state_dict()), state_fingerprint(b.state_dict()))
        self.assertEqual(_digest(pair.td3_optimizer.state_dict()), _digest(restored.td3_optimizer.state_dict()))

    def test_actor_and_input_tensors_unchanged_after_matched_updates(self):
        before = self.bundle.fingerprints()
        dataset = self.dataset()
        original = _digest(self.collection)
        pair = fitting.initialize_pair(self.config)
        for _ in range(3):
            fitting.update_pair(pair, fitting.make_batch(dataset, range(4)), self.config)
        self.assertEqual(self.bundle.fingerprints(), before)
        self.assertEqual(_digest(self.collection), original)

    def test_representation_and_buffer_alignment_audit(self):
        pair = fitting.initialize_pair(self.config)
        state = next(s for s in self.collection["selected_states"] if len(s["candidates"]) > 1)
        q, tokens, pooled = reporting.predict_state(pair.td3.eval(), self.collection, state, 4)
        self.assertEqual(len(q), len(state["candidates"]))
        self.assertEqual(tokens.shape[1:], (1, 130))
        self.assertEqual(pooled.shape[1], 264)
        self.assertGreater(np.max(np.ptp(tokens, axis=0)), 0.)
        self.assertGreater(np.ptp(q), 0.)
        bad = deepcopy(state)
        bad["candidates"][0]["selected_buffers"] = [99]
        with self.assertRaisesRegex(ValueError, "mapping"):
            reporting.predict_state(pair.td3.eval(), self.collection, bad, 4)

    def test_hidden_extra_feature_fields_are_rejected(self):
        malformed = deepcopy(self.collection)
        for state in malformed["states"].values():
            state["actor"]["execution_scenarios"] = torch.ones(3)
        with self.assertRaisesRegex(ValueError, "observable tensor"):
            data.make_offline_index(malformed, self.reference)

    def test_scenario_blocks_resume_without_resampling_and_reject_tampering(self):
        with patch.object(HiddenScenarioSource, "sample_execution", side_effect=AssertionError("No new draw on resume")):
            repeated = data.label_project(self.project_dir, self.observed, self.source, self.collection, self.config, self.settings)
        self.assertEqual(repeated["labels"], self.reference["labels"])
        self.assertEqual(self.reference["right_shift_scenario_schedule_evaluations"], 2*self.reference["logical_scenario_schedule_evaluations"])

    def test_partial_preparation_reuses_completed_labels_without_overwrite(self):
        with tempfile.TemporaryDirectory(prefix="stage_b_resume_") as temporary:
            root = Path(temporary)
            project_dir = root/"dataset"/"projects"/self.project["instance_id"]
            common.save_tensors(project_dir/"collection.pt", self.collection)
            shutil.copytree(self.project_dir/"blocks", project_dir/"blocks")
            common.shared.save_artifact(project_dir/"reference.json", self.reference)
            old_reference = (project_dir/"reference.json").read_bytes()
            identity = {"projects": [self.project], "settings": self.settings, "state_counts": {"train": 3, "heldout": 0},
                        "policy_fingerprints": self.bundle.fingerprints(), "dataset_manifest_path": "unused.json"}
            with patch.object(data, "frozen_policy", return_value=self.bundle), patch.object(
                    data, "load_prepared_instance", return_value=(self.observed, self.source)), patch.object(
                    data, "label_project", side_effect=AssertionError("Do not relabel completed reference")):
                data.prepare(root, identity, self.config, root, resume=True)
            self.assertEqual((project_dir/"reference.json").read_bytes(), old_reference)
            self.assertTrue(common.shared.read_artifact(root/"dataset"/"summary.json")["complete"])

    def test_training_cache_reuses_project_tensors_across_minibatches(self):
        dataset = self.dataset()
        native_read = common.read_tensors
        with patch.object(common, "read_tensors", wraps=native_read) as spy:
            fitting.make_batch(dataset, range(4))
            fitting.make_batch(dataset, range(4))
        self.assertEqual(spy.call_count, 1)

    def test_original_buffer_threshold_is_strictly_greater_than_half(self):
        from rl import actor
        graph = _restore_state(next(iter(self.collection["states"].values()))).actor
        count = graph.edges_eval_index.shape[1]
        values = torch.full((count,), .5)
        if count > 1:
            values[1] = .50001
        with patch.object(actor, "_score_and_value", return_value=(torch.zeros(count), values)):
            result = self.bundle.buffer_policy.predict(graph)
        self.assertEqual(result[0].item(), 0)
        if count > 1:
            self.assertEqual(result[1].item(), 1)

    def test_numerical_failure_records_actual_completed_optimizer_counts(self):
        pair = fitting.initialize_pair(self.config)
        batch = fitting.make_batch(self.dataset(), range(4))
        with patch.object(pair.mc, "forward", side_effect=ValueError("injected MC failure")):
            with self.assertRaisesRegex(ValueError, "injected MC failure"):
                fitting.update_pair(pair, batch, self.config)
        self.assertEqual(pair.completed_updates, {"TD3": 1, "MC": 0})


def statistical_case():
    candidates = [{"candidate_id": i, "trajectory_id": str(i), "schedule_sha256": str(i), "makespan": 10,
                   "action": [int(j == i) for j in range(3)], "assignments": [[0, i+1]], "selected_buffers": [0],
                   "cardinality": 1, "multiplicity_main": 8 if i else 0, "multiplicity_probe": 0} for i in range(3)]
    state = {"state_id": "state", "phase": "middle", "progress": .5, "candidates": candidates,
             "draw_ids": {"sigma_0.1": [1, 2]*8}}
    collection = {"project": {"instance_id": "p", "n_jobs": 32, "role": "heldout"}, "selected_states": [state]}
    noise = np.arange(32, dtype=float)/10-1.55
    losses = {str(i): noise+value for i, value in enumerate((30., 20., 10.))}
    reference = {"family_comparisons": 3, "planned_looks": 4, "labels": {
        str(i): {"C": 10, "D": value-10, "J": value, "mc_q_se": .01, "n_scenarios": 32}
        for i, value in enumerate((30., 20., 10.))}}
    return state, collection, reference, losses


class RankingTests(unittest.TestCase):
    def test_perfect_reversed_and_tied_rankings_improvement_regret_signs(self):
        state, collection, reference, losses = statistical_case()
        truth = reporting.reference_state(state, collection, reference, losses)
        for q, accuracy, achieved, regret in (([-.3, -.2, -.1], 1., 20., 0.), ([-.1, -.2, -.3], 0., 0., .2), ([0., 0., 0.], .5, 0., .2)):
            metrics, _ = reporting.analyze_predictions(state, collection, reference, truth, np.array(q), "TD3", 0)
            result = metrics[0]
            self.assertEqual(result["pairwise_accuracy"], accuracy)
            self.assertEqual(result["achieved_improvement_j"], achieved)
            self.assertAlmostEqual(result["regret_q"], regret)
            self.assertEqual(result["improvement_j"], 20.)
            self.assertEqual(result["resolved_pairs"], 3)

    def test_within_state_centering_removes_only_project_offset(self):
        state, collection, reference, losses = statistical_case()
        truth = reporting.reference_state(state, collection, reference, losses)
        metrics, _ = reporting.analyze_predictions(state, collection, reference, truth, np.array([-.3, -.2, -.1])+9., "MC", 0)
        self.assertAlmostEqual(metrics[0]["mc_rmse"], 9.)
        self.assertLess(metrics[0]["centered_rmse"], 1e-12)

    def test_unresolved_pairs_and_identical_schedules_are_excluded(self):
        state, collection, reference, losses = statistical_case()
        state["candidates"][2]["schedule_sha256"] = "1"
        losses = {"0": np.full(32, 20.), "1": np.tile([0., 40.], 16)}
        reference["labels"]["0"]["J"] = reference["labels"]["1"]["J"] = 20.
        truth = reporting.reference_state(state, collection, reference, losses)
        metrics, _ = reporting.analyze_predictions(state, collection, reference, truth, np.array([1., 2., 3.]), "TD3", 0)
        self.assertIsNone(metrics[0]["pairwise_accuracy"])
        self.assertEqual(metrics[0]["unresolved_pairs"], 2)
        self.assertEqual(metrics[0]["exact_tie_pairs"], 1)

    def test_project_bootstrap_keeps_paired_arms_and_project_count(self):
        state, collection, reference, losses = statistical_case()
        truth = reporting.reference_state(state, collection, reference, losses)
        rows = []
        for project in range(4):
            for arm in common.ARMS:
                metrics, _ = reporting.analyze_predictions(state, collection, reference, truth, np.array([-.3, -.2, -.1]), arm, 0)
                rows.extend({**r, "instance_id": str(project), "n_jobs": 32 if project < 2 else 62} for r in metrics)
        summaries, contrasts = reporting.project_bootstrap(reporting.project_metrics(rows), 100, 0)
        primary = [r for r in summaries if r["size_group"] == r["phase_group"] == "all" and r["metric"] == "accuracy"]
        self.assertEqual([r["projects"] for r in primary], [4, 4])
        self.assertTrue(all(r["estimate"] == 0 for r in contrasts))

    def test_nested_scenario_bootstrap_preserves_paired_choices(self):
        vectors = {str(i): {"n_jobs": 32 if i < 2 else 62, "values": np.stack([np.arange(32), np.arange(32)+2], axis=1)} for i in range(4)}
        result = reporting.nested_improvement_bootstrap(vectors, 100, 7)
        self.assertAlmostEqual(result["MC_minus_TD3"]["estimate"], 2.)
        self.assertAlmostEqual(result["MC_minus_TD3"]["lower"], 2.)
        self.assertAlmostEqual(result["MC_minus_TD3"]["upper"], 2.)

    def test_smoke_cannot_claim_scientific_usefulness(self):
        summaries = [{"update": 20, "role": "heldout", "bank": "sigma_0.1", "size_group": "all", "phase_group": "all",
                      "critic": arm, "metric": "accuracy", "estimate": .9, "lower": .8, "upper": 1.} for arm in common.ARMS]
        nested = {arm: {"estimate": 2., "lower": 1., "upper": 3.} for arm in common.ARMS}
        nested["MC_minus_TD3"] = {"estimate": 0., "lower": -1., "upper": 1.}
        result = reporting.conclusions(summaries, nested, 20, True)
        self.assertFalse(any(r["useful_signal"] for r in result["arms"].values()))


if __name__ == "__main__":
    unittest.main()
