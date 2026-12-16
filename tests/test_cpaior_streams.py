"""Deterministic checks for private laws, physical streams, and bank recipes."""

from collections import Counter
from dataclasses import replace
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from srl.cpaior.cohort import generate_graph, publish_cohort
from srl.cpaior.fixtures import two_worker_fixture
from srl.cpaior.laws import HISTOGRAM_DRAWS, PmfCache, allocate_classes, build_case_pmfs
from srl.cpaior.manifest import GraphSettings, load_manifest
from srl.cpaior.streams import DurationSampler, HeldOutBank, PhysicalStream, prepare_streams
from srl.duration_law_comparison.laws import GROUPS


class DurationLawTests(unittest.TestCase):
    def test_class_counts_and_tie_order(self):
        self.assertEqual(Counter(allocate_classes(400, 19)),
                         {None: 2, "stable": 80, "medium": 200, "uncertain": 120})
        self.assertEqual(Counter(allocate_classes(5, 19)),
                         {None: 2, "stable": 1, "medium": 3, "uncertain": 1})
        self.assertEqual(allocate_classes(400, 19), allocate_classes(400, 19))

    def test_pmf_rounding_moments_and_disk_cache(self):
        with TemporaryDirectory() as folder:
            cache = PmfCache(folder, 17)
            _, merged = cache.get("two_point", 2, group=GROUPS[0])
            self.assertEqual((merged["support"], merged["mass"]), ([2], [1.0]))
            self.assertTrue(merged["merged"])
            self.assertEqual(merged["extension_ratio"], 1.0)
            _, two_point = cache.get("two_point", 8, group=GROUPS[2])
            low, high = two_point["raw_support"]
            self.assertAlmostEqual(0.6 * low + 0.4 * high, 8)
            keys = []
            for family in ("lognormal", "gamma"):
                key, pmf = cache.get(family, 8, group=GROUPS[2])
                keys.append(key)
                self.assertEqual(pmf["spec"]["draws"], HISTOGRAM_DRAWS)
                self.assertEqual(pmf["raw_mean"], two_point["raw_mean"])
                self.assertAlmostEqual(pmf["raw_cv"], two_point["raw_cv"])
                self.assertAlmostEqual(sum(pmf["mass"]), 1)
                self.assertTrue(all(type(value) is int and value > 0 for value in pmf["support"]))
                np.testing.assert_allclose(np.array(pmf["mass"]) * HISTOGRAM_DRAWS,
                                           np.rint(np.array(pmf["mass"]) * HISTOGRAM_DRAWS))
                fresh = PmfCache(folder, 17)
                with patch.object(fresh, "_build", side_effect=AssertionError("expected cache hit")):
                    self.assertEqual(fresh.get(family, 8, group=GROUPS[2]), (key, pmf))
            self.assertNotEqual(cache.records[keys[0]]["spec"]["construction_seed"],
                                cache.records[keys[1]]["spec"]["construction_seed"])
        self.assertEqual(sum(two_worker_fixture().base.buffers), 1)
        self.assertLessEqual(set(two_worker_fixture().moved.buffers), {0, 1})

    def test_row_major_draws_match_seeded_reference(self):
        records = {"d": {"support": [0], "mass": [1]},
                   "p": {"support": [2, 6], "mass": [0.25, 0.75]}}
        sampler = DurationSampler(["d", "p", "p", "d"], records, 123)
        reference = np.random.default_rng(123).random((20, 2))
        expected = np.where(reference < 0.25, 2, 6)[4:19]
        rows = np.concatenate(list(sampler.iter_rows(4, 19, 3)))
        np.testing.assert_array_equal(rows[:, 1:-1], expected)
        np.testing.assert_array_equal(rows[:, [0, -1]], 0)
        np.testing.assert_array_equal(rows, np.concatenate(list(sampler.iter_rows(4, 19, 7))))


class StreamArtifactTests(unittest.TestCase):
    def test_prepare_share_reload_and_reproduce_a_case(self):
        manifest = replace(load_manifest(), graphs_by_size=((8, 1),),
                           graph_settings_by_size=((8, GraphSettings(2, (1, 2), (1, 2))),),
                           max_history=4, held_out_scenarios=23)
        with TemporaryDirectory() as folder:
            root = Path(folder)
            cohort = publish_cohort(manifest, root / "cohort", historical_manifest=None)
            private = root / "private"
            paths = prepare_streams(manifest, cohort, private)
            self.assertEqual(len(paths), 4)
            project = generate_graph(manifest.graphs()[0]).project
            class_allocations = []
            for path in paths:
                data = json.loads(path.read_bytes())
                physical = PhysicalStream(project, path)
                prefix = physical.initial_prefix()
                self.assertEqual(prefix.h, 1)
                self.assertEqual(set(prefix.to_dict()), {"schema_version", "series_id", "project_hash", "rows"})
                self.assertEqual(physical.observation(4).observation_index, 4)
                with self.assertRaises(IndexError):
                    physical.observation(5)
                bank = HeldOutBank(path.parent / "held-out.json", private / "pmfs")
                self.assertEqual(bank.ref.scenario_count, 23)
                self.assertNotEqual(bank.ref.seed, data["seed"])
                rows = np.concatenate(list(bank.iter_rows(chunk_size=5)))
                self.assertEqual(rows.shape, (23, 10))
                np.testing.assert_array_equal(rows[-2:], next(bank.iter_rows(21)))
                np.testing.assert_array_equal(rows[:, [0, -1]], 0)
                case = json.loads((path.parent / "case.json").read_bytes())
                class_allocations.append(case["classes"])
            self.assertTrue(all(classes == class_allocations[0] for classes in class_allocations))
            chosen = paths[0]
            case_id = chosen.parent.name
            isolated, = prepare_streams(manifest, cohort, root / "isolated", case_ids=(case_id,))
            for filename in ("case.json", "held-out.json", chosen.name, chosen.with_suffix(".npy").name):
                self.assertEqual((chosen.parent / filename).read_bytes(), (isolated.parent / filename).read_bytes())
            replica, = prepare_streams(manifest, cohort, private, replicate=1, case_ids=(case_id,))
            self.assertNotEqual(PhysicalStream(project, chosen).initial_prefix().series_id,
                                PhysicalStream(project, replica).initial_prefix().series_id)
            records = json.loads((chosen.parent / "case.json").read_bytes())
            self.assertEqual(len(records["pmfs_by_job"]), project.n_jobs)
            # Cache entries used in the manifest can be reconstructed exactly.
            spec = next(case for case in manifest.cases() if case.case_id == case_id)
            cache = PmfCache(private / "pmfs", manifest.seed)
            self.assertEqual(build_case_pmfs(spec, generate_graph(spec.graph).target_means,
                                            records["classes"], cache), records["pmfs_by_job"])
