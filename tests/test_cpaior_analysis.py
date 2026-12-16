"""Regression coverage for the archived pairs and distinct analysis horizons."""

from dataclasses import replace
from pathlib import Path
from shutil import copytree
from statistics import mean
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from srl.cpaior.analysis import BUFFER, JOINT, _cohort_statistics, analyze, first_positive_suffix
from srl.cpaior.analysis_fixture import build_fixture, fixture_manifest
from srl.cpaior.analysis_report import _tex_results, render
from srl.cpaior.runner import FIXED, FROZEN, METHODS, read_json


class ArchiveAnalysisTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        temporary = TemporaryDirectory()
        cls.addClassCleanup(temporary.cleanup)
        cls.root = Path(temporary.name)
        cls.manifest = replace(fixture_manifest(), laws=("uniform",), max_history=3)
        build_fixture(cls.root, cls.manifest, replicates=(0, 1), seeds=(0, 1), episodes=1)
        cls.case, = cls.manifest.cases()

    def analyze_archive(self, **kwargs):
        return analyze(self.manifest, protocol_path=self.root / "protocol-lock.json",
                       deployment_path=self.root / "deployment-lock.json",
                       offline_root=kwargs.pop("offline_root", self.root / "offline"), **kwargs)

    def archived_gains(self, method):
        root = self.root / "offline" / self.case.case_id
        index = read_json(root / "index.json")
        scores = index["scores"]
        plans = {(link["history"], link["series_id"], link["learner_seed"], link["method"]): link["plan_hash"]
                 for link in index["links"] if link["kind"] in ("deployment", "prospective")}

        def vector(digest):
            with np.load(root / scores[digest]["cost_path"]) as payload:
                return payload["costs"]

        return {
            (h, series, seed): vector(digest) - vector(plans[h, series, seed, method])
            for (h, series, seed, name), digest in plans.items() if name == FROZEN
        }

    def test_primary_averages_checkpoint_vectors_before_computing_precision(self):
        status, tables = self.analyze_archive(runs_root=self.root / "runs")
        self.assertEqual(status["cases"][0]["status"], "verified", status["cases"])
        self.assertEqual(status["checkpoints"], (1, 3))
        self.assertFalse(status["final_claims_ready"])
        expected = self.archived_gains(BUFFER)
        vector = np.mean([values for (h, _, _), values in expected.items()
                          if h in status["checkpoints"]], axis=0)
        primary, = [row for row in tables["case_statistics"] if row["contrast"] == "primary_buffer_ppo"]
        self.assertAlmostEqual(primary["estimate"], float(vector.mean()))
        self.assertGreater(primary["paired_mc_se"], 0)
        self.assertAlmostEqual(primary["paired_mc_se"], float(vector.std(ddof=1) / np.sqrt(len(vector))))
        self.assertEqual((primary["series_count"], primary["stream_count"]), (4, 2))
        self.assertIsNotNone(primary["between_stream_sd"])
        self.assertIsNotNone(primary["within_stream_seed_sd"])
        self.assertNotAlmostEqual(primary["estimate"], mean(v.mean() for key, v in expected.items() if key[0] == 1))
        graph, = [row for row in tables["cohort_statistics"] if row["scope"] == "graph"
                  and row["contrast"] == "primary_buffer_ppo"]
        self.assertIsNone(graph["graph_bootstrap_low"])
        self.assertEqual(graph["expected_cases"], 1)

    def test_payoff_stops_before_prospective_and_controls_keep_exact_parent(self):
        status, tables = self.analyze_archive()
        self.assertEqual(status["cases"][0]["status"], "verified", status["cases"])
        gains = self.archived_gains(BUFFER)
        self.assertEqual({row["history"] for row in tables["payoff"]}, {1, 2})
        for endpoint in tables["endpoints"]:
            if endpoint["method"] == BUFFER:
                key = endpoint["series_id"], endpoint["learner_seed"]
                self.assertAlmostEqual(endpoint["expected_total"], sum(gains[(h, *key)].mean() for h in (1, 2)))
        prospective = [row for row in tables["scores"] if row["kind"] == "prospective"]
        self.assertEqual(len(prospective), 4 * len(METHODS))
        self.assertTrue(all("realized_cost" not in row for row in prospective))
        references = [row for row in tables["scores"] if row["kind"] == "reference"]
        self.assertEqual(len(references), 4)
        self.assertTrue(all(row["phase"] == "pre_training" for row in references))
        self.assertTrue(all(row["external_cost"] == row["planned_length"] + row["external_start_delay"]
                            for row in tables["scores"]))
        for row in tables["empirical_external"]:
            self.assertAlmostEqual(row["empirical_cost"] - row["external_cost"],
                                   row["empirical_start_delay"] - row["external_start_delay"])
            self.assertNotEqual(row["empirical_bank_id"], row["external_bank_id"])
        interaction = next(row for row in tables["contrasts"] if row["contrast"] == "interaction")
        self.assertEqual({row["method"]: row["weight"] for row in interaction["terms"]},
                         {JOINT: 1, "assignment_srl": -1, BUFFER: -1, FROZEN: 1})
        unavailable = [row for row in tables["fixed_order"] if row["variant"] == "optimized"
                       and row["history"] == 1 and row["replicate"] == 0]
        self.assertEqual(len(unavailable), 2)
        self.assertTrue(all(row["status"] == "unavailable" and row["plan_hash"] is None for row in unavailable))
        self.assertTrue(any(row["fallback"] for row in tables["coverage"] if row["method"] == FIXED))
        self.assertTrue(any(row["timeout"] for row in tables["coverage"] if row["method"] == FIXED))

    def test_missing_or_invalid_offline_evidence_is_visible(self):
        with TemporaryDirectory() as directory:
            offline = Path(directory) / "offline"
            copytree(self.root / "offline", offline)
            root = offline / self.case.case_id
            index = read_json(root / "index.json")
            (root / next(iter(index["scores"].values()))["cost_path"]).write_bytes(b"invalid")
            status, tables = self.analyze_archive(offline_root=offline)
            self.assertEqual(status["cases"][0]["status"], "invalid")
            self.assertTrue(all(row["status"] == "invalid" for row in tables["coverage"]))
            self.assertEqual(tables["case_statistics"], [])
            (root / "index.json").unlink()
            status, _ = self.analyze_archive(offline_root=offline)
            self.assertEqual(status["cases"][0]["status"], "partial")

    def test_render_exports_pending_claims_and_episode_plots(self):
        status, tables = self.analyze_archive()
        with TemporaryDirectory() as directory:
            output = Path(directory)
            render(output, status, tables)
            self.assertIn(r"\finalresultsfalse", (output / "results.tex").read_text(encoding="utf-8"))
            self.assertEqual(read_json(output / "claims.json")["claims"], {})
            self.assertTrue((output / "history.pdf").read_bytes().startswith(b"%PDF"))
            self.assertTrue((output / "payback.pdf").read_bytes().startswith(b"%PDF"))
            self.assertEqual(len(list((output / "episodes").rglob("*.pdf"))), 12)
            claims = {}
            _tex_results(output / "format-check.tex", {**status, "final_claims_ready": True}, tables, claims)
            fragment = (output / "format-check.tex").read_text(encoding="utf-8")
            self.assertIn(r"\newcommand{\CPAIORPrimaryResult}", fragment)
            self.assertIn(r"\newcommand{\CPAIORFixedResult}", fragment)
            self.assertIn(r"\newcommand{\CPAIORDeploymentTable}", fragment)
            primary, = claims["primary_buffer_gain"]["row_ids"]
            self.assertTrue(any(row["row_id"] == primary for row in tables["cohort_statistics"]))

    def test_positive_suffix_is_strict_and_retrospective(self):
        self.assertEqual(first_positive_suffix([(1, 1), (3, -1), (7, 2), (15, 2)]), 7)
        self.assertIsNone(first_positive_suffix([(1, 1), (3, 0)]))
        self.assertIsNone(first_positive_suffix([]))

    def test_expanded_bootstrap_uses_whole_graphs_within_size(self):
        cases = fixture_manifest(expanded=True).cases()
        rows = [{"experiment": "C", "contrast": "primary_buffer_ppo", "history": None,
                 "productive_jobs": case.graph.productive_size, "case_id": case.case_id,
                 "graph_id": case.graph.graph_id, "law": case.law_id,
                 "estimate": 2 * case.graph.graph_index + i % 4, "paired_mc_se": 1.0,
                 "series_count": 1, "expected_series": 1} for i, case in enumerate(cases)]
        stats = list(_cohort_statistics(rows, cases, 1.0))
        two_graphs, = [row for row in stats if row["scope"] == "size" and row["productive_jobs"] == 4]
        self.assertEqual((two_graphs["cases"], two_graphs["graphs"]), (8, 2))
        self.assertEqual((two_graphs["graph_bootstrap_low"], two_graphs["graph_bootstrap_high"]), (1.5, 3.5))
        one_graph, = [row for row in stats if row["scope"] == "size" and row["productive_jobs"] == 6]
        self.assertIsNone(one_graph["between_graph_sd"])
        total, = [row for row in stats if row["scope"] == "cohort"]
        self.assertAlmostEqual(total["mc_se"], 1 / np.sqrt(12))
