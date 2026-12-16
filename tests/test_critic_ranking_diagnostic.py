"""Inference-only ranking, scenario pairing, provenance and cluster workflow tests."""

from dataclasses import asdict
import json
from pathlib import Path
import random
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from rl.critic import build_critic
from lib.distribution import DiscreteDistribution
from lib.graph import PrecedenceGraph
from lib.job import Job
from lib.problem import Problem
from rl.experiment_config import ExperimentConfig
from rl.policy_factory import build_policy, state_fingerprint
from rl.rewards import evaluate_execution_schedule
from rl.stochastic_instances import ObservableInstance
from rl.training_checkpoint import (TRAINING_CHECKPOINT_VERSION, _VERSIONS, _digest, _environment,
                                    _implementations, _policy_payload)
from srl.construct_srl_schedule import construct_schedule
from srl.critic_ranking_analysis import analyze_state, paired_interval, softmax_diagnostics
from srl import diagnose_critic_ranking as diagnostic
from tests.test_srl_policy_factory import write_checkpoint
from tests.test_srl_stochastic_instances import InstanceFixture


def synthetic_state(q=(0., 1., 2.), hashes=("a", "b", "c")):
    return {"state_id": "state", "episode": 100, "instance_id": "project", "n_jobs": 32,
            "phase": "early", "progress": .1,
            "candidates": [{"candidate_id": i, "critic_q": float(value), "schedule_sha256": hashes[i],
                            "cardinality": i+1, "makespan": 10} for i, value in enumerate(q)],
            "draw_ids": {"sigma_0.1": [1]*8+[2]*8}}


class RankingStatisticsTests(unittest.TestCase):
    def test_pairing_cancels_shared_noise_and_signs_match_objective(self):
        noise = np.arange(512, dtype=float)*100
        state = synthetic_state()
        result = analyze_state(state, {"a": noise+30, "b": noise+20, "c": noise+10})
        main = result["banks"]["sigma_0.1"]
        self.assertEqual(main["pairwise_accuracy"], 1.)
        self.assertEqual(main["improvement_j"], 20)
        self.assertEqual(main["improvement_j_lower"], 20)
        self.assertEqual(main["regret_q"], 0)
        self.assertTrue(main["supported_improvement"])
        self.assertEqual(result["candidates"][2]["delta_default_j"], -20)
        pair = next(p for p in result["pairs"] if p["left"] == 2 and p["right"] == 0)
        self.assertEqual(pair["delta_q_mc"], .2)
        self.assertEqual(pair["paired_se"], 0)

    def test_reversed_critic_positive_regret_and_tied_predictions(self):
        state = synthetic_state(q=(2, 1, 0))
        losses = {"a": np.full(512, 30.), "b": np.full(512, 20.), "c": np.full(512, 10.)}
        result = analyze_state(state, losses)["banks"]["sigma_0.1"]
        self.assertEqual(result["pairwise_accuracy"], 0)
        self.assertEqual(result["critic_choice"], 0)
        self.assertEqual(result["regret_q"], .2)
        self.assertEqual(result["regret_q_lower"], .2)
        state = synthetic_state(q=(0, 0, 0))
        result = analyze_state(state, losses)["banks"]["sigma_0.1"]
        self.assertEqual(result["pairwise_accuracy"], .5)
        self.assertEqual(result["critic_choice"], 0)
        self.assertEqual(result["critic_top_ties"], 3)

    def test_unresolved_pairs_are_not_ranked_and_exact_schedules_are_ties(self):
        state = synthetic_state(hashes=("a", "b", "b"))
        alternating = np.tile([-100., 100.], 256)
        result = analyze_state(state, {"a": np.full(512, 200.), "b": 200.+alternating})
        m = result["banks"]["sigma_0.1"]
        self.assertEqual(m["resolved_pairs"], 0)
        self.assertEqual(m["unresolved_pairs"], 2)
        self.assertEqual(m["exact_tie_pairs"], 1)
        self.assertIsNone(m["pairwise_accuracy"])
        self.assertFalse(m["supported_improvement"])
        self.assertTrue(result["needs_refinement"])
        self.assertEqual(m["improvement_j_lower"], 0)
        self.assertGreater(m["improvement_j_upper"], 0)

    def test_simultaneous_look_correction_and_winner_envelope(self):
        values = np.arange(512, dtype=float)
        nominal = paired_interval(values, comparisons=1, looks=1)
        corrected = paired_interval(values, comparisons=136, looks=4)
        self.assertLess(corrected["lower"], nominal["lower"])
        self.assertGreater(corrected["upper"], nominal["upper"])
        with self.assertRaises(ValueError):
            paired_interval([1])

    def test_multiplicities_in_softmax_and_unique_action_ess(self):
        state = synthetic_state(q=(0, 0, 0))
        same = softmax_diagnostics(state["candidates"], [0]*16)
        self.assertAlmostEqual(same["draw_ess"], 16)
        self.assertAlmostEqual(same["matching_ess"], 1)
        self.assertAlmostEqual(same["matching_entropy"], 0)
        mixed = softmax_diagnostics(state["candidates"], [0]*12+[1]*4)
        self.assertEqual(mixed["matching_probability"], {"0": .75, "1": .25})
        self.assertAlmostEqual(mixed["matching_ess"], 1/(.75**2+.25**2))

    def test_probe_is_separate_but_part_of_confidence_family(self):
        state = synthetic_state()
        state["draw_ids"] = {"sigma_0.1": [0]*8+[1]*8, "sigma_0.2": [2]*16}
        losses = {"a": np.full(512, 30.), "b": np.full(512, 30.), "c": np.full(512, 10.)}
        result = analyze_state(state, losses)
        self.assertFalse(result["banks"]["sigma_0.1"]["supported_improvement"])
        self.assertTrue(result["banks"]["sigma_0.2"]["supported_improvement"])
        self.assertEqual(result["family_comparisons"], 3)


class DiagnosticFixture(InstanceFixture):
    def setUp(self):
        super().setUp()
        self.previous_threads = torch.get_num_threads()
        torch.set_num_threads(1)
        self.addCleanup(torch.set_num_threads, self.previous_threads)
        self.prepare()
        self.source_checkpoint = write_checkpoint(self.root/"source.pth")
        self.config = ExperimentConfig(name="ranking_fixture", checkpoint_path="source.pth",
                                      dataset_manifest_path="data/instances/instance_manifest.json",
                                      job_counts=(8,), seeds=(0,), buffer_modes=("pretrained",),
                                      train_instances_per_size=2, validation_instances_per_size=1,
                                      diagnostic_instances_per_size=0, device="cpu", evaluation_device="cpu",
                                      torch_threads=1, interop_threads=None,
                                      objective={"kind": "weighted_sum", "alpha": 1, "reward_scale": 100},
                                      training={"actor_target_estimator": "independent", "forward_noise": .1,
                                                "backward_noise": .1, "fy_noise": .1, "skip_flat_actor_updates": True})
        self.config_path = self.root/"config.json"
        self.config_path.write_text(json.dumps({"schema_version": 1, **self.config.to_dict()}), encoding="utf-8")
        self.paths = []
        self.bundle = build_policy("coaml", "pretrained", 0, self.source_checkpoint)
        self.critic = build_critic(0)
        for episode in (100, 200):
            payload = {"format_version": TRAINING_CHECKPOINT_VERSION, "versions": dict(_VERSIONS),
                       "environment": _environment(), "implementation": _implementations(),
                       "config": asdict(self.config.training_config(0, "coaml")),
                       "dataset": self.config.dataset(self.root).metadata(),
                       "policy": _policy_payload(self.bundle), "critic": dict(self.critic.state_dict()),
                       "critic_config": {"gamma": 1., "critic_config": self.critic.config},
                       "episodes": [{"episode": i} for i in range(1, episode+1)],
                       "counters": {"episodes": episode, "reward_draws": {"used": 12}},
                       "initial_fingerprints": self.bundle.fingerprints(),
                       # Deliberately invalid best/target/optimizers prove these are unused.
                       "best_actor": "not-the-online-actor", "target": "not-the-online-critic",
                       "actor_optimizer": "must-not-restore", "critic_optimizer": "must-not-restore"}
            payload["sha256"] = _digest(payload)
            path = self.root/self.config.directory/"coaml_pretrained_seed0"/"attempts"/"first"/f"training_episode_{episode:08d}.pt"
            path.parent.mkdir(parents=True, exist_ok=True)
            torch.save(payload, path)
            self.paths.append(path)

    def rewrite(self, path, edit):
        payload = torch.load(path, weights_only=True)
        payload.pop("sha256")
        edit(payload)
        payload["sha256"] = _digest(payload)
        torch.save(payload, path)


class CheckpointTests(DiagnosticFixture):
    def test_inference_restores_online_actor_and_critic_without_global_rng_changes(self):
        rng_before = torch.get_rng_state().clone(), random.getstate(), np.random.get_state()
        original = [p.read_bytes() for p in self.paths]
        with patch("torch.optim.Adam", side_effect=AssertionError("No optimizer allowed")):
            bundle, critic, meta = diagnostic.load_checkpoint(self.paths[0], self.config, self.root)
        self.assertEqual(bundle.fingerprints(), self.bundle.fingerprints())
        self.assertEqual(state_fingerprint(critic.state_dict()), state_fingerprint(self.critic.state_dict()))
        self.assertEqual(meta["episode"], 100)
        torch.testing.assert_close(torch.get_rng_state(), rng_before[0], rtol=0, atol=0)
        self.assertEqual(random.getstate(), rng_before[1])
        np.testing.assert_array_equal(np.random.get_state()[1], rng_before[2][1])
        self.assertEqual(original, [p.read_bytes() for p in self.paths])

    def test_checksum_source_and_format_mismatches_are_rejected(self):
        payload = torch.load(self.paths[0], weights_only=True)
        payload["config"]["backward_noise"] = .2
        torch.save(payload, self.paths[0])
        with self.assertRaisesRegex(ValueError, "checksum"):
            diagnostic.load_checkpoint(self.paths[0], self.config, self.root)
        self.paths[0].write_bytes(self.paths[1].read_bytes())
        self.rewrite(self.paths[0], lambda p: p["implementation"].update({"rl/actor.py": "changed"}))
        with self.assertRaisesRegex(ValueError, "implementation mismatch"):
            diagnostic.load_checkpoint(self.paths[0], self.config, self.root)
        torch.save({"format_version": "structured-policy-v1"}, self.paths[0])
        with self.assertRaisesRegex(ValueError, "full v2"):
            diagnostic.load_checkpoint(self.paths[0], self.config, self.root)

    def test_wrong_seed_objective_and_dataset_are_rejected(self):
        original = self.paths[0].read_bytes()
        mutations = [lambda p: p["policy"]["metadata"].update(seed=1),
                     lambda p: p["config"]["objective"].update(alpha=2),
                     lambda p: p["dataset"].update(dataset_manifest_sha256="changed")]
        for mutation in mutations:
            self.paths[0].write_bytes(original)
            self.rewrite(self.paths[0], mutation)
            with self.assertRaises(ValueError):
                diagnostic.load_checkpoint(self.paths[0], self.config, self.root)

    def test_ambiguous_attempts_need_explicit_paths_and_missing_episodes_stop(self):
        duplicate = self.paths[0].parent.parent/"second"/self.paths[0].name
        duplicate.parent.mkdir()
        duplicate.write_bytes(self.paths[0].read_bytes())
        self.assertEqual(len(diagnostic.discover_checkpoints(self.config, self.root)), 2)
        self.rewrite(duplicate, lambda p: p["environment"].update(platform="different"))
        with self.assertRaisesRegex(ValueError, "Ambiguous"):
            diagnostic.discover_checkpoints(self.config, self.root)
        self.assertEqual(len(diagnostic.discover_checkpoints(self.config, self.root, self.paths)), 2)
        duplicate.unlink()
        self.paths[1].unlink()
        with self.assertRaisesRegex(ValueError, "Missing full episode-200"):
            diagnostic.discover_checkpoints(self.config, self.root)

    def test_plan_is_read_only_and_uses_actual_training_topologies(self):
        before = {p.relative_to(self.root) for p in self.root.rglob("*")}
        plan = diagnostic.main(self.config_path, project_root=self.root)
        after = {p.relative_to(self.root) for p in self.root.rglob("*")}
        self.assertEqual(before, after)
        self.assertTrue(plan["read_only"])
        self.assertEqual(plan["expected_states"], 12)  # One fixture size, two projects, two checkpoints.
        ids = {p["instance_id"] for p in plan["identity"]["projects"]}
        self.assertTrue(ids <= set(self.config.dataset(self.root).train_ids))
        self.assertTrue(all(p["split"] == "train" for p in plan["identity"]["projects"]))


class ContinuationAndArtifactTests(DiagnosticFixture):
    def observed(self):
        return self.config.dataset(self.root).load(self.config.dataset(self.root).train_ids[0], split="train")

    def test_original_continuation_pairing_buffers_and_model_immutability(self):
        observed, source = self.observed()
        bundle, critic, _ = diagnostic.load_checkpoint(self.paths[0], self.config, self.root)
        before = bundle.fingerprints(), state_fingerprint(critic.state_dict())
        states = diagnostic.build_states(observed, bundle, critic, 100)
        self.assertEqual([s["phase"] for s in states], ["early", "middle", "late"])
        baseline = diagnostic.schedule_payload(construct_schedule(observed.problem, bundle.actor, bundle.buffer_policy))
        for state in states:
            self.assertEqual(len(state["draw_ids"]["sigma_0.1"]), 16)
            for c in state["candidates"]:
                indices = [i for i, a in enumerate(c["action"]) if a]
                self.assertEqual(c["selected_buffers"], [state["buffers"][i] for i in indices])
            self.assertEqual(state["schedules"][state["candidates"][0]["schedule_sha256"]]["schedule"], baseline)
            schedule = diagnostic.replay_schedule(observed, state["schedules"][state["candidates"][0]["schedule_sha256"]]["construction"])
            bank, _ = diagnostic.sample_block(source, base=2_000_000, index=0, block_size=512)
            loss = diagnostic.scenario_losses(schedule, bank)
            reference = evaluate_execution_schedule(schedule, bank)
            self.assertAlmostEqual(float(loss.mean()), reference.makespan+reference.mean_start_delay)
            for i in (0, 100, 511):
                one = evaluate_execution_schedule(schedule, bank[i:i+1])
                self.assertAlmostEqual(loss[i], one.makespan+one.mean_start_delay)
        self.assertEqual(before, (bundle.fingerprints(), state_fingerprint(critic.state_dict())))

    def test_low_diversity_probe_keeps_duplicates_and_sigma_banks_separate(self):
        observed, _ = self.observed()
        original_sample = diagnostic.MatchingSampler.sample

        def repeat_one(sampler, states, scores, **kwargs):
            one = original_sample(sampler, states, scores, stream=kwargs["stream"], n_samples=1)[0]
            return (one.repeat(kwargs["n_samples"], 1),)

        with patch.object(diagnostic.MatchingSampler, "sample", repeat_one):
            states = diagnostic.build_states(observed, self.bundle, self.critic, 100)
        for state in states:
            self.assertEqual(set(state["draw_ids"]), {"sigma_0.1", "sigma_0.2"})
            self.assertEqual(len(set(state["draw_ids"]["sigma_0.1"])), 1)
            self.assertEqual(sum(c["multiplicity_main"] for c in state["candidates"]), 16)
            self.assertEqual(sum(c["multiplicity_probe"] for c in state["candidates"]), 16)

    def test_parallel_jobs_generate_different_cardinalities_with_aligned_buffers(self):
        nominal = (0, 5, 5, 5, 5, 5, 5, 0)
        graph = PrecedenceGraph.set_from_edges_list([(0, 1), (0, 2), (0, 3), (1, 4), (2, 5),
                                                     (3, 6), (4, 7), (5, 7), (6, 7)])
        problem = Problem(3, 8, graph, [Job(j, d, DiscreteDistribution.set_uniform(d, d)) for j, d in enumerate(nominal)])
        observed = ObservableInstance("parallel_jobs", "parallel_graph", "train", problem,
                                      np.tile(np.array(nominal, dtype=np.int64), (64, 1)))

        def small_scores(graph):
            return torch.full((graph.edges_eval_index.shape[1],), .05)

        with patch.object(self.bundle.actor, "edge_scores", side_effect=small_scores):
            states = diagnostic.build_states(observed, self.bundle, self.critic, 100)
        early = states[0]
        cardinalities = {c["cardinality"] for c in early["candidates"]}
        self.assertGreater(len(cardinalities), 1)
        self.assertEqual(early["candidates"][0]["cardinality"], 3)
        for c in early["candidates"]:
            selected = [i for i, bit in enumerate(c["action"]) if bit]
            self.assertEqual(c["selected_buffers"], [early["buffers"][i] for i in selected])

    def test_scenario_expansion_uses_fresh_blocks_and_preserves_prefix(self):
        _, source = self.observed()
        one, meta = diagnostic.sample_block(source, base=2_000_000, index=0, block_size=512)
        two, other = diagnostic.sample_block(source, base=2_000_000, index=1, block_size=512)
        expanded = np.concatenate((one, two))
        np.testing.assert_array_equal(expanded[:512], one)
        self.assertNotEqual(meta["derived_seed"], other["derived_seed"])
        self.assertNotEqual(meta["scenario_bank_sha256"], other["scenario_bank_sha256"])
        self.assertGreater(diagnostic.scenario_draw_base([{"reward_draws": {"id": 3_000_000}}]), 3_000_000)

    def test_exact_schedule_duplicates_share_work_and_stop_after_first_look(self):
        observed, source = self.observed()
        state = diagnostic.build_states(observed, self.bundle, self.critic, 100, smoke=True)[0]
        state["candidates"] = state["candidates"][:1]
        state["draw_ids"] = {"sigma_0.1": [0]*16}
        key = state["candidates"][0]["schedule_sha256"]
        state["schedules"] = {key: state["schedules"][key]}
        duplicate_state = {**state, "state_id": "same_schedule_other_state", "episode": 200}
        with patch.object(diagnostic, "scenario_losses", wraps=diagnostic.scenario_losses) as evaluate:
            result = diagnostic.evaluate_project(observed, source, [state, duplicate_state], self.root/"one_look", base=2_000_000)
        self.assertEqual(evaluate.call_count, 1)
        self.assertEqual(result["scenario_count"], 512)
        self.assertEqual(result["unique_completed_schedules"], 1)
        self.assertEqual(result["scenario_schedule_evaluations"], 512)
        self.assertFalse(result["states"][0]["needs_refinement"])

    def test_partial_block_publication_is_recoverable(self):
        original_publish = diagnostic.publish

        def interrupt_after_bank(path, data):
            original_publish(path, data)
            if Path(path).name == "bank_0000.npz":
                raise RuntimeError("simulated interruption inside block")

        with patch.object(diagnostic, "publish", interrupt_after_bank):
            with self.assertRaisesRegex(RuntimeError, "inside block"):
                diagnostic.main(self.config_path, stage="smoke", output_dir="partial_block", project_root=self.root)
        result = diagnostic.main(self.config_path, stage="smoke", output_dir="partial_block", resume=True, project_root=self.root)
        self.assertTrue(result["diagnostic_complete"])

    def test_smoke_exports_resume_and_analysis_validate_saved_artifacts(self):
        with patch("torch.optim.Adam", side_effect=AssertionError("No training allowed")):
            result = diagnostic.main(self.config_path, stage="smoke", output_dir="diagnostic", project_root=self.root)
        self.assertEqual(result["states"], 2)
        output = self.root/"diagnostic"
        for name in ("candidates.csv", "paired_comparisons.csv", "state_rankings.csv", "summary.csv", "report.md", "critic_vs_mc.html"):
            self.assertTrue((output/name).is_file())
        before = {p: p.read_bytes() for p in output.rglob("*") if p.is_file()}
        with patch.object(diagnostic, "build_states", side_effect=AssertionError("Must reuse states")), patch.object(
                diagnostic, "scenario_losses", side_effect=AssertionError("Must reuse evaluations")):
            repeated = diagnostic.main(self.config_path, stage="smoke", output_dir="diagnostic", resume=True, project_root=self.root)
        self.assertEqual(repeated, result)
        self.assertEqual(before, {p: p.read_bytes() for p in before})
        analyzed = diagnostic.main(stage="analyze", output_dir="diagnostic", project_root=self.root)
        self.assertEqual(analyzed, result)
        (output/"candidates.csv").write_text("tampered", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "checksum mismatch"):
            diagnostic.main(stage="analyze", output_dir="diagnostic", project_root=self.root)

    def test_interruption_reuses_completed_state_shards_and_blocks(self):
        original_save = diagnostic.save_artifact

        def interrupt(path, payload):
            if Path(path).name == "result.json":
                raise RuntimeError("simulated preemption after published block")
            return original_save(path, payload)

        with patch.object(diagnostic, "save_artifact", interrupt):
            with self.assertRaisesRegex(RuntimeError, "simulated preemption"):
                diagnostic.main(self.config_path, stage="smoke", output_dir="interrupted", project_root=self.root)
        self.assertFalse((self.root/"interrupted"/".running").exists())
        with patch.object(diagnostic, "scenario_losses", side_effect=AssertionError("Must reuse block")):
            result = diagnostic.main(self.config_path, stage="smoke", output_dir="interrupted", resume=True, project_root=self.root)
        self.assertTrue(result["diagnostic_complete"])

    def test_run_lock_and_artifact_integrity(self):
        directory = self.root/"artifacts"
        directory.mkdir()
        with diagnostic.run_lock(directory):
            with self.assertRaisesRegex(ValueError, "locked"):
                with diagnostic.run_lock(directory):
                    pass
        diagnostic.save_artifact(directory/"state.json", {"value": 1})
        diagnostic.save_artifact(directory/"state.json", {"value": 1})
        with self.assertRaisesRegex(ValueError, "differs"):
            diagnostic.save_artifact(directory/"state.json", {"value": 2})
        payload = json.loads((directory/"state.json").read_bytes())
        payload["payload"]["value"] = 9
        (directory/"state.json").write_text(json.dumps(payload), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "integrity mismatch"):
            diagnostic.read_artifact(directory/"state.json")

    def test_full_run_uses_all_progress_strata_and_refines_shared_blocks(self):
        result = diagnostic.main(self.config_path, stage="run", output_dir="full", project_root=self.root)
        self.assertEqual(result["states"], 12)
        manifest = diagnostic.read_artifact(self.root/"full"/"manifest.json")
        for project in manifest["identity"]["projects"]:
            directory = self.root/"full"/"projects"/project["instance_id"]
            record = diagnostic.read_artifact(directory/"result.json")
            self.assertEqual({s["episode"] for s in record["states"]}, {100, 200})
            self.assertEqual({s["phase"] for s in record["states"]}, {"early", "middle", "late"})
            self.assertIn(record["scenario_count"], (512, 1024, 2048, 4096))
            self.assertTrue(all(s["n_scenarios"] == record["scenario_count"] for s in record["states"]))
            for index, block in enumerate(record["blocks"]):
                self.assertEqual(block["sampling"]["draw_index"], manifest["identity"]["scenario_draw_base"]+index)
            self.assertTrue(all(s["planned_looks"] == 4 for s in record["states"]))
        with self.assertRaises(FileExistsError):
            diagnostic.main(self.config_path, stage="run", output_dir="full", project_root=self.root)


class RealDataAdapterTests(unittest.TestCase):
    @unittest.skipUnless((diagnostic.PROJECT_ROOT/"data/structured_rl/stochastic_instances_v2/instance_manifest.json").is_file()
                         and (diagnostic.PROJECT_ROOT/"checkpoints/SimpleLinkValuePredictor_Coaml.pth").is_file(),
                         "Prepared local 32/62-job data and original COAML weights are unavailable")
    def test_32_and_62_job_continuations_and_evaluator_parity(self):
        # Infrastructure check only: unchanged COAML plus an untrained critic.
        # Actual episode-100/200 ranking evidence must come from cluster snapshots.
        previous = torch.get_num_threads()
        torch.set_num_threads(1)
        self.addCleanup(torch.set_num_threads, previous)
        config = diagnostic.load_experiment_config(diagnostic.DEFAULT_CONFIG)
        data = config.dataset(diagnostic.PROJECT_ROOT)
        manifest = json.loads((diagnostic.PROJECT_ROOT/config.dataset_manifest_path).read_bytes())
        sizes = {r["instance_id"]: r["n_jobs"] for r in manifest["records"]}
        bundle = build_policy("coaml", "pretrained", 0, diagnostic.PROJECT_ROOT/config.checkpoint_path)
        critic = build_critic(0)
        for size in (32, 62):
            observed, source = data.load(next(i for i in data.train_ids if sizes[i] == size), split="train")
            states = diagnostic.build_states(observed, bundle, critic, 100, smoke=True)
            self.assertEqual(len(states), 1)
            bank, _ = diagnostic.sample_block(source, base=2_000_000, index=0, block_size=512)
            for candidate in states[0]["candidates"][:2]:
                saved = states[0]["schedules"][candidate["schedule_sha256"]]
                schedule = diagnostic.replay_schedule(observed, saved["construction"])
                losses = diagnostic.scenario_losses(schedule, bank)
                reference = evaluate_execution_schedule(schedule, bank)
                self.assertAlmostEqual(float(losses.mean()), reference.makespan+reference.mean_start_delay)


if __name__ == "__main__":
    unittest.main()
