"""Verify distance calculations, archive pairing, and trajectory rendering."""

from dataclasses import replace
import json
from pathlib import Path
from shutil import copytree
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from srl.cpaior.analysis import analyze
from srl.cpaior.analysis_distance import history_distances
from srl.cpaior.analysis_fixture import build_fixture, fixture_manifest
from srl.cpaior.analysis_plots import _distance_objective
from srl.cpaior.analysis_report import render
from srl.cpaior.runner import CP_DET, FROZEN, METHODS, read_json


class DistanceTests(unittest.TestCase):
    def test_union_of_supports_and_equal_job_weights(self):
        truth = ({1: 0.75, 3: 0.25}, {2: 0.5, 4: 0.5})
        rows = [(1, 4), (2, 4), (1, 2)]
        np.testing.assert_allclose(list(history_distances(rows, truth)), [0.375, 0.5, 0.25])
        unobserved = list(history_distances([(1,), (2,)], ({1: 0.25, 2: 0.25, 3: 0.5},)))
        self.assertEqual(unobserved[-1], 0.5)
        self.assertEqual(list(history_distances([(4,), (4,)], ({4: 1.0},))), [0.0, 0.0])

    def test_plot_connects_distances_in_history_order(self):
        rows = [{"history": h, "distance": gap, "method": FROZEN, "kind": "deployment", "external_cost": h + 10}
                for h, gap in enumerate([0.375, 0.5, 0.25], 1)]
        rows.append({"history": 5, "distance": 0.12, "method": FROZEN, "kind": "prospective", "external_cost": 11})
        figure = _distance_objective(rows[::-1], (1, 3, 5), {1, 3})
        history, distance = figure.axes
        np.testing.assert_array_equal(distance.lines[0].get_xdata(), [0.375, 0.5, 0.25, 0.12])
        self.assertGreater(history.get_xlim()[1], 5)


class ArchiveDistanceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        fixture = TemporaryDirectory()
        cls.addClassCleanup(fixture.cleanup)
        cls.root = Path(fixture.name)
        cls.manifest = replace(fixture_manifest(), laws=("uniform",), max_history=5)
        cls.case, = cls.manifest.cases()
        build_fixture(cls.root, cls.manifest, replicates=(0, 1), seeds=(0, 1), episodes=1, with_distributions=True)

    def analyze_fixture(self, **kwargs):
        return analyze(self.manifest, protocol_path=self.root / "protocol-lock.json",
                       deployment_path=self.root / "deployment-lock.json",
                       offline_root=kwargs.pop("offline_root", self.root / "offline"),
                       streams_root=kwargs.pop("streams_root", self.root / "streams"), **kwargs)

    def test_score_join_preserves_every_history_and_archived_cost(self):
        status, tables = self.analyze_fixture(runs_root=self.root / "runs")
        distances, joined = tables["distribution_distance"], tables["objective_vs_distance"]
        coverage, = status["distribution_distance"]["cases"]
        self.assertEqual((coverage["status"], coverage["objective_status"]), ("verified", "verified"), coverage)
        self.assertEqual(len(distances), 2 * self.manifest.max_history)
        self.assertEqual(len(joined), 4 * (1 + len(METHODS) * self.manifest.max_history))
        by_prefix = {(row["series_id"], row["history"], row["prefix_id"]): row["distance"] for row in distances}
        self.assertEqual({row["history"] for row in distances}, set(range(1, self.manifest.max_history + 1)))
        first, = [row for row in distances if row["history"] == 1 and row["replicate"] == 0]
        self.assertAlmostEqual(first["distance"], sum(1 - 1 / size for size in (3, 4, 5, 3)) / 4)
        names = ("series_id", "learner_seed", "method", "kind", "history")
        costs = {tuple(row[name] for name in names): row for row in tables["scores"]}
        for row in joined:
            expected = costs[tuple(row[name] for name in names)]
            self.assertEqual(row["external_cost"], expected["external_cost"])
            self.assertEqual(row["plan_hash"], expected["plan_hash"])
            self.assertEqual(row["distance"], by_prefix[row["series_id"], row["history"], row["prefix_id"]])
        first_cp, carried = [row for row in joined if row["method"] == CP_DET and row["replicate"] == 0
                             and row["learner_seed"] == 0 and row["history"] in (1, 2)]
        self.assertEqual(carried["plan_hash"], first_cp["plan_hash"])
        self.assertEqual(carried["external_cost"], first_cp["external_cost"])
        self.assertEqual(carried["plan_built_prefix_id"], first_cp["prefix_id"])
        self.assertNotEqual(carried["prefix_id"], carried["plan_built_prefix_id"])
        self.assertNotEqual(carried["distance"], first_cp["distance"])

        with TemporaryDirectory() as directory:
            output = Path(directory)
            render(output, status, tables)
            self.assertTrue((output / "distribution_distance.pdf").read_bytes().startswith(b"%PDF"))
            self.assertTrue((output / "objective_vs_distance.pdf").read_bytes().startswith(b"%PDF"))
            claim = read_json(output / "claims.json")
            self.assertIn("scores.csv", claim["figures"]["objective_vs_distance.pdf"])

    def test_distances_are_available_before_held_out_scores(self):
        status, tables = self.analyze_fixture(offline_root=self.root / "pending")
        coverage, = status["distribution_distance"]["cases"]
        self.assertEqual((coverage["status"], coverage["objective_status"]), ("verified", "pending"), coverage)
        self.assertEqual(len(tables["distribution_distance"]), 10)
        self.assertEqual(tables["objective_vs_distance"], [])

    def test_mismatched_and_missing_recipes_preserve_existing_scores(self):
        with TemporaryDirectory() as directory:
            streams = Path(directory) / "streams"
            copytree(self.root / "streams", streams)
            recipe_path = streams / "cases" / self.case.case_id / "held-out.json"
            recipe = read_json(recipe_path)
            recipe["sampler"] = "different bank recipe"
            recipe_path.write_text(json.dumps(recipe), encoding="utf-8")
            status, tables = self.analyze_fixture(streams_root=streams)
            coverage, = status["distribution_distance"]["cases"]
            self.assertEqual(status["cases"][0]["status"], "verified")
            self.assertEqual(coverage["status"], "invalid")
            self.assertIn("archived scoring bank", coverage["detail"])
            self.assertEqual(tables["distribution_distance"], [])
            self.assertTrue(tables["scores"])
            recipe_path.unlink()
            status, tables = self.analyze_fixture(streams_root=streams)
            coverage, = status["distribution_distance"]["cases"]
            self.assertEqual((coverage["status"], coverage["objective_status"]), ("missing", "unavailable"))
            self.assertEqual(tables["objective_vs_distance"], [])
