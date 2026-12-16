"""Unknown-law sampling, observable separation, graph inheritance, and storage."""

from copy import deepcopy
from dataclasses import fields
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

from rl.duration_samplers import NormalExponentialSampler, derive_seed
from rl.graph_dataset import APPROVED_GRAPH_FOLDERS, DEFAULT_MANIFEST, PROJECT_ROOT, build_graph_manifest, save_graph_manifest
from rl.instance_dataset import load_prepared_instance, prepare_stochastic_dataset
from rl.matching_adapter import solve_progress_matching
from rl.scheduling_env import SchedulingEnv
from rl.stochastic_instances import (
    DEFAULT_WORKERS_BY_SIZE, ObservableInstance, TEST_PROFILE, TRAIN_PROFILES, VALIDATION_PROFILE,
    build_stochastic_instance, restore_stochastic_instance,
)
from tests.test_srl_graph_dataset import fixture_graph


class DurationSamplerTests(unittest.TestCase):
    def test_formula_rounding_zero_boundary_and_no_upper_clipping(self):
        fake = SimpleNamespace(
            normal=lambda size: np.array([[0.0, -10.0], [1.0, -1.0]]),
            exponential=lambda size: np.array([[1.0, 1.0], [0.0, 1_000_000.0]]),
        )
        sampler = NormalExponentialSampler((0, 10, 10, 0), 0.2, 0.5)
        with patch("rl.duration_samplers.np.random.default_rng", return_value=fake):
            result = sampler.sample(2, seed=0)
        np.testing.assert_array_equal(result, [[0, 10, 0, 0], [0, 7, 5_000_003, 0]])
        self.assertEqual(result.dtype, np.dtype(np.int64))

    def test_repeatability_and_global_rng_independence(self):
        sampler = NormalExponentialSampler((1, 10, 8, 1), 0.2, 0.5)
        before = np.random.get_state()
        a, b = sampler.sample(64, seed=4), sampler.sample(64, seed=4)
        np.testing.assert_array_equal(a, b)
        after = np.random.get_state()
        self.assertEqual(before[0], after[0])
        np.testing.assert_array_equal(before[1], after[1])
        self.assertEqual(before[2:], after[2:])
        rng_a, rng_b = np.random.default_rng(5), np.random.default_rng(5)
        first, second = sampler.sample(64, rng=rng_a), sampler.sample(64, rng=rng_a)
        np.testing.assert_array_equal(first, sampler.sample(64, rng=rng_b))
        np.testing.assert_array_equal(second, sampler.sample(64, rng=rng_b))
        self.assertFalse(np.array_equal(first, second))

    def test_moments_when_lower_rounding_boundary_is_negligible(self):
        sampler = NormalExponentialSampler((1, 1000, 1), 0.1, 0.1)
        samples = sampler.sample(50_000, seed=12)[:, 1]
        self.assertAlmostEqual(float(samples.mean()), 1000, delta=5)
        self.assertAlmostEqual(float(samples.var()), 20_000, delta=1000)

    def test_source_sink_and_metadata_roundtrip(self):
        for durations in ((0, 0), (1, 1), (0, 2), (3, 0)):
            with self.subTest(durations=durations):
                sampler = NormalExponentialSampler(durations, 0.2, 0.5)
                np.testing.assert_array_equal(sampler.sample(3, seed=0), np.tile(durations, (3, 1)))
                self.assertEqual(NormalExponentialSampler.from_dict(sampler.to_dict()), sampler)
        self.assertEqual(derive_seed(0, "graph", "calibration"), derive_seed(0, "graph", "calibration"))
        self.assertNotEqual(derive_seed(0, "graph", "calibration"), derive_seed(0, "graph", "reward"))

    def test_zero_nominal_productive_jobs_and_all_zero_samples(self):
        sampler = NormalExponentialSampler((0, 0, 5, 0, 0), 0.3, 0.5)
        samples = sampler.sample(256, seed=3)
        np.testing.assert_array_equal(samples[:, [0, 1, 3, 4]], np.zeros((256, 4)))
        self.assertTrue((samples[:, 2] > 0).any())
        np.testing.assert_array_equal(NormalExponentialSampler((0, 0, 0), 0.2, 0.5).sample(3, seed=0),
                                      np.zeros((3, 3)))

    def test_invalid_parameters_and_sampling_inputs(self):
        for nominal, sigma, beta in (((1,), 0.2, 0.5), ((0, -1, 0), 0.2, 0.5),
                                     ((1, 2.5, 1), 0.2, 0.5), ((1, 5, 1), -1, 0.5),
                                     ((1, 5, 1), float("nan"), 0.5), ((1, 5, 1), 0.2, 0)):
            with self.assertRaises(ValueError):
                NormalExponentialSampler(nominal, sigma, beta)
        sampler = NormalExponentialSampler((1, 5, 1), 0.2, 0.5)
        for count in (0, -1, True, 1.5):
            with self.assertRaises(ValueError):
                sampler.sample(count)
        with self.assertRaises(ValueError):
            sampler.sample(2, seed=0, rng=np.random.default_rng(0))
        with self.assertRaises(TypeError):
            sampler.sample(2, rng=object())
        with self.assertRaises(ValueError):
            NormalExponentialSampler((1, 10, 1), 1e308, 0.5).sample(2, seed=0)


class InstanceFixture(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix="srl_instances_")
        self.root = Path(self.temporary.name)
        for folder in APPROVED_GRAPH_FOLDERS:
            (self.root / folder).mkdir(parents=True)
        for variant in range(12):
            (self.root / APPROVED_GRAPH_FOLDERS[0] / f"graph_{variant}.txt").write_text(
                fixture_graph(8, variant), encoding="utf-8")
        self.graph_manifest = build_graph_manifest(seed=3, project_root=self.root)
        self.graph_path = save_graph_manifest(self.graph_manifest, project_root=self.root)
        self.record = next(record for record in self.graph_manifest["records"] if record["split"] == "train")

    def tearDown(self):
        self.temporary.cleanup()

    def build(self, record=None, workers=3, **kwargs):
        return build_stochastic_instance(self.record if record is None else record, workers,
                                         project_root=self.root, **kwargs)

    def prepare(self, **kwargs):
        return prepare_stochastic_dataset(self.graph_path, "data/instances", workers_by_size={8: 3},
                                          project_root=self.root, **kwargs)


class StochasticInstanceTests(InstanceFixture):
    def test_repeatable_calibration_histograms_and_unchanged_nominals(self):
        observed, source = self.build()
        again, source_again = self.build()
        self.assertEqual(observed.to_dict(), again.to_dict())
        self.assertEqual(source.to_dict(), source_again.to_dict())
        calibration = observed.calibration_samples
        self.assertEqual(calibration.shape, (64, 8))
        problem = observed.problem
        self.assertEqual(problem.n_workers, 3)
        np.testing.assert_array_equal(calibration[:, [0, -1]], np.zeros((64, 2)))
        for j, job in enumerate(problem.jobs):
            self.assertEqual(job.get_duration(), source.sampler.nominal_durations[j])
            if 0 < j < 7:
                self.assertIn(job.get_duration(), range(5, 11))
            values, counts = np.unique(calibration[:, j], return_counts=True)
            distribution = job.get_distribution()
            np.testing.assert_array_equal(distribution.values, values)
            np.testing.assert_array_equal(distribution.probs, counts / 64)

    def test_true_execution_exceeds_observed_extrema_without_mutating_observations(self):
        observed, source = self.build(calibration_size=1, profile=(0.1, 0.5))
        before = observed.to_dict()
        execution = source.sample_execution(4096)
        self.assertTrue((execution[:, 1:-1] > observed.calibration_samples.max(axis=0)[1:-1]).any())
        self.assertEqual(observed.to_dict(), before)
        self.assertTrue((execution >= 0).all())

    def test_zero_productive_calibration_and_configurable_dummy_durations(self):
        observed, source = self.build(nominal_range=(0, 0), dummy_durations=(1, 0))
        np.testing.assert_array_equal(observed.calibration_samples[:, 1:], np.zeros((64, 7)))
        np.testing.assert_array_equal(source.sample_execution(16)[:, 1:], np.zeros((16, 7)))
        self.assertEqual([job.get_duration() for job in observed.problem.jobs], [1, 0, 0, 0, 0, 0, 0, 0])
        for job in observed.problem.jobs[1:]:
            np.testing.assert_array_equal(job.get_distribution().values, [0])
            np.testing.assert_array_equal(job.get_distribution().probs, [1])
        restored, restored_source = restore_stochastic_instance(
            observed.to_dict(), observed.calibration_samples, source.to_dict(), project_root=self.root)
        self.assertEqual(restored.to_dict(), observed.to_dict())
        self.assertEqual(restored_source.to_dict(), source.to_dict())

    def test_invalid_dummy_or_negative_duration_settings_are_rejected(self):
        for kwargs in ({"dummy_durations": (-1, 0)}, {"dummy_durations": (0,)},
                       {"dummy_durations": (0, 1.5)}, {"nominal_range": (-1, 5)}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                self.build(**kwargs)

    def test_policy_object_and_serialization_have_no_hidden_parameters(self):
        observed, source = self.build()
        self.assertNotIn("sampler", {field.name for field in fields(ObservableInstance)})
        text = json.dumps(observed.to_dict())
        for key in ("sigma_ratio", "beta_ratio", "family", "stream_seeds", "provenance", "profile"):
            self.assertNotIn(f'"{key}"', text)
        self.assertIn("sampler", source.to_dict())
        original = observed.to_dict()
        snapshot = observed.problem
        snapshot.jobs[1].set_id(100)
        samples = observed.calibration_samples
        samples[:, 1] = 999
        self.assertEqual(observed.to_dict(), original)
        self.assertFalse((observed.calibration_samples[:, 1] == 999).any())

    def test_stream_separation_and_execution_draw_indices(self):
        observed, source = self.build()
        seeds = dict(source.stream_seeds)
        self.assertEqual(len(set(seeds.values())), 6)
        np.testing.assert_array_equal(source.sampler.sample(64, seed=seeds["calibration"]), observed.calibration_samples)
        first = source.sample_execution(64, stream="reward", draw_index=0)
        np.testing.assert_array_equal(first, source.sample_execution(64, stream="reward", draw_index=0))
        for stream, draw in (("reward", 1), ("validation", 0), ("test", 0)):
            self.assertFalse(np.array_equal(first, source.sample_execution(64, stream=stream, draw_index=draw)))
        with self.assertRaises(ValueError):
            source.sample_execution(stream="calibration")
        with self.assertRaises(ValueError):
            source.sample_execution(draw_index=-1)

    def test_worker_variants_share_calibration_and_inherit_split(self):
        a, hidden_a = self.build(workers=1)
        b, hidden_b = self.build(workers=4)
        self.assertNotEqual(a.instance_id, b.instance_id)
        self.assertEqual(a.split, self.record["split"])
        self.assertEqual(b.split, a.split)
        self.assertEqual(a.graph_fingerprint, b.graph_fingerprint)
        np.testing.assert_array_equal(a.calibration_samples, b.calibration_samples)
        self.assertEqual(hidden_a.sampler, hidden_b.sampler)
        self.assertEqual(hidden_a.stream_seeds, hidden_b.stream_seeds)

    def test_profile_holdouts_follow_graph_split(self):
        for split, allowed in (("train", TRAIN_PROFILES), ("validation", (VALIDATION_PROFILE,)), ("test", (TEST_PROFILE,))):
            record = next(row for row in self.graph_manifest["records"] if row["split"] == split)
            observed, source = self.build(record)
            self.assertEqual(observed.split, split)
            self.assertIn((source.sampler.sigma_ratio, source.sampler.beta_ratio), allowed)
        with self.assertRaisesRegex(ValueError, "not allowed"):
            self.build(profile=VALIDATION_PROFILE)

    def test_legacy_environment_constructs_complete_empirical_schedule(self):
        for kwargs in ({}, {"nominal_range": (0, 0), "dummy_durations": (1, 0)}):
            with self.subTest(kwargs=kwargs):
                self.check_complete_schedule(self.build(**kwargs)[0])

    def check_complete_schedule(self, observed):
        env = SchedulingEnv()
        graph = env.reset(observed.problem)
        self.assertEqual(graph.x.shape[1], 12)
        self.assertEqual(graph.edge_attr.shape[1], 6)
        done, steps = False, 0
        while not done:
            src, dst = graph.edges_eval_index
            action = solve_progress_matching(src, dst, torch.ones(src.numel()))
            graph, done, _ = env.step(action)
            steps += 1
            self.assertLessEqual(steps, 7)
        self.assertEqual(env.schedule.get_scheduled(), set(range(8)))
        self.assertIsNone(graph)
        for j in range(8):
            for pred in observed.problem.graph.get_predecessors(j):
                self.assertLessEqual(env.schedule.get_scheduled_end_time(pred), env.schedule.get_scheduled_start_time(j))

    def test_restore_detects_calibration_or_observation_tampering(self):
        observed, source = self.build()
        restored, hidden = restore_stochastic_instance(observed.to_dict(), observed.calibration_samples,
                                                      source.to_dict(), project_root=self.root)
        self.assertEqual(restored.to_dict(), observed.to_dict())
        self.assertEqual(hidden.to_dict(), source.to_dict())
        samples = observed.calibration_samples
        samples[0, 1] += 1
        with self.assertRaisesRegex(ValueError, "calibration"):
            restore_stochastic_instance(observed.to_dict(), samples, source.to_dict(), project_root=self.root)
        changed = deepcopy(observed.to_dict())
        changed["split"] = "test"
        with self.assertRaisesRegex(ValueError, "metadata"):
            restore_stochastic_instance(changed, observed.calibration_samples, source.to_dict(), project_root=self.root)


class InstanceDatasetTests(InstanceFixture):
    def test_zero_durations_persist_and_changed_dummy_configuration_cannot_overwrite(self):
        manifest = self.prepare(nominal_range=(0, 0), dummy_durations=(0, 0), limit_per_split=1)
        self.assertEqual(manifest["settings"]["dummy_durations"], [0, 0])
        dataset_path = self.root / "data/instances/instance_manifest.json"
        for row in manifest["records"]:
            observed, source = load_prepared_instance(dataset_path, row["instance_id"], project_root=self.root)
            self.assertTrue((observed.calibration_samples == 0).all())
            self.assertTrue((source.sample_execution(16) == 0).all())
        with self.assertRaises(FileExistsError):
            self.prepare(nominal_range=(0, 0), dummy_durations=(1, 1), limit_per_split=1)

    def test_roundtrip_manifest_split_inheritance_and_owned_observations(self):
        manifest = self.prepare()
        self.assertEqual(manifest["summary"]["instances"], 12)
        self.assertEqual(manifest["summary"]["split_counts"], self.graph_manifest["summary"]["split_counts"])
        source_index = {row["path"]: row for row in self.graph_manifest["records"]}
        dataset_path = self.root / "data/instances/instance_manifest.json"
        for record in manifest["records"]:
            self.assertEqual(record["split"], source_index[record["graph_path"]]["split"])
            observed, hidden = load_prepared_instance(dataset_path, record["instance_id"], project_root=self.root)
            self.assertEqual(observed.instance_id, hidden.instance_id)
            self.assertEqual(observed.graph_fingerprint, record["graph_fingerprint"])
            self.assertEqual(observed.problem.n_jobs, 8)
            self.assertEqual(set(record["artifacts"]), {"observable.json", "calibration.npy", "hidden.json"})

    def test_idempotent_save_no_overwrite_and_pilot_selection(self):
        first = self.prepare(limit_per_split=1)
        self.assertEqual(first["summary"]["split_counts"], {"train": 1, "validation": 1, "test": 1})
        before = {path: path.read_bytes() for path in (self.root / "data/instances").rglob("*") if path.is_file()}
        self.assertEqual(self.prepare(limit_per_split=1), first)
        self.assertEqual(before, {path: path.read_bytes() for path in before})
        with self.assertRaises(FileExistsError):
            self.prepare(limit_per_split=1, seed=100)
        self.assertEqual(before, {path: path.read_bytes() for path in before})

    def test_bad_configuration_is_rejected(self):
        with self.assertRaises(ValueError):
            prepare_stochastic_dataset(self.graph_path, "data/instances", workers_by_size={}, project_root=self.root)
        for kwargs in ({"splits": ("bad",)}, {"splits": ()}, {"limit_per_split": 0}, {"calibration_size": 0},
                       {"nominal_range": (10, 5)}, {"nominal_range": (-1, 5)},
                       {"dummy_durations": (-1, 0)}, {"dummy_durations": (0,)},
                       {"dummy_durations": (0, 1.5)}):
            with self.assertRaises(ValueError):
                self.prepare(**kwargs)
        with self.assertRaises(ValueError):
            prepare_stochastic_dataset(self.graph_path, APPROVED_GRAPH_FOLDERS[0], project_root=self.root)

    def test_graph_split_tampering_is_rejected_before_instance_preparation(self):
        tampered = deepcopy(self.graph_manifest)
        tampered["records"][0]["split"] = "test" if tampered["records"][0]["split"] == "train" else "train"
        self.graph_path.write_text(json.dumps(tampered), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "inconsistent"):
            self.prepare()
        self.assertFalse((self.root / "data/instances").exists())

    def test_saved_artifact_changes_are_rejected(self):
        manifest = self.prepare(limit_per_split=1)
        record = manifest["records"][0]
        path = self.root / "data/instances" / record["artifacts"]["calibration.npy"]["path"]
        path.write_bytes(path.read_bytes() + b"changed")
        with self.assertRaisesRegex(ValueError, "checksum"):
            load_prepared_instance(self.root / "data/instances/instance_manifest.json", record["instance_id"], project_root=self.root)

    def test_changed_graph_file_or_graph_manifest_cannot_be_silently_reused(self):
        manifest = self.prepare(limit_per_split=1)
        record = manifest["records"][0]
        path = self.root / record["graph_path"]
        path.write_text(path.read_text(encoding="utf-8") + "\n", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "Source file changed"):
            load_prepared_instance(self.root / "data/instances/instance_manifest.json", record["instance_id"], project_root=self.root)


@unittest.skipUnless((PROJECT_ROOT / DEFAULT_MANIFEST).is_file(), "Prepared repository graph manifest is unavailable")
class RepositoryInstanceTests(unittest.TestCase):
    def test_real_32_job_graph_with_empirical_duration_features(self):
        manifest = json.loads((PROJECT_ROOT / DEFAULT_MANIFEST).read_bytes())
        record = next(row for row in manifest["records"] if row["status"] == "accepted" and row["split"] == "train" and row["n_jobs"] == 32)
        observed, source = build_stochastic_instance(record, DEFAULT_WORKERS_BY_SIZE[record["n_jobs"]])
        self.assertEqual(observed.problem.n_workers, 4)
        env = SchedulingEnv()
        graph = env.reset(observed.problem)
        self.assertEqual(graph.x.shape[1], 12)
        self.assertEqual(observed.calibration_samples.shape, (64, 32))
        self.assertTrue(np.isfinite(graph.x.numpy()).all())
        self.assertTrue((source.sample_execution(512).max(axis=0)[1:-1] > observed.calibration_samples.max(axis=0)[1:-1]).any())


if __name__ == "__main__":
    unittest.main()
