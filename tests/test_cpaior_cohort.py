"""Reproducibility, privacy, and expansion checks for the CPAIOR cohort."""

from dataclasses import replace
import json
from pathlib import Path
import random
import tempfile
import unittest

import numpy as np

from lib.graph import PrecedenceGraph
from rl.graph_dataset import FINGERPRINT_VERSION, parse_precedence_graph
from srl.cpaior.cohort import diagnostics, generate_graph, publish_cohort
from srl.cpaior.manifest import DEFAULT_MANIFEST, GraphSettings, load_manifest
from srl.cpaior.protocol import PublicProject


def read_json(path):
    return json.loads(path.read_bytes())


class CohortTests(unittest.TestCase):
    def test_actual_default_graph_and_law_independence(self):
        manifest = load_manifest()
        spec, = manifest.graphs()
        graph = generate_graph(spec)
        self.assertEqual(graph, generate_graph(spec))
        project = graph.project
        self.assertEqual((project.productive_size, project.n_jobs, project.n_workers), (400, 402, 15))
        self.assertEqual(len(graph.target_means), 402)
        self.assertEqual((graph.target_means[0], graph.target_means[-1]), (0, 0))
        self.assertEqual(set(graph.target_means[1:-1]), {6, 8, 10})
        self.assertTrue(all(row == tuple(range(15)) for row in project.eligible_workers))
        self.assertEqual(len(manifest.cases()), 4)
        self.assertTrue(all(generate_graph(case.graph) == graph for case in manifest.cases()))
        self.assertEqual(generate_graph(replace(manifest, laws=("gamma",)).graphs()[0]), graph)
        self.assertNotEqual(graph.topology_seed, graph.target_means_seed)
        recovered = PrecedenceGraph.set_from_edges_list(project.edges)
        adjacency = recovered.get_copy_of_all_edges()
        text = "\n".join(f"{j}:" + ",".join(map(str, successors)) for j, successors in adjacency.items())
        self.assertEqual(graph.topology_hash, parse_precedence_graph(text).fingerprint)
        self.assertEqual(recovered.get_start_ids(), {0})
        self.assertEqual(recovered.get_end_ids(), {401})
        report = diagnostics(graph)
        self.assertEqual(report["target_mean_workload"], sum(graph.target_means))
        self.assertLessEqual(report["target_mean_critical_path"], report["target_mean_workload"])
        self.assertAlmostEqual(report["resource_pressure"],
                               sum(graph.target_means) / (15 * report["target_mean_critical_path"]))

    def test_generation_leaves_global_rngs_untouched(self):
        py_state = random.getstate()
        np_state = np.random.get_state()
        graph = PrecedenceGraph()
        graph.random_network(10, (1, 2), (1, 2), seed=123)
        self.assertTrue(callable(random.seed))
        self.assertEqual(random.getstate(), py_state)
        after = np.random.get_state()
        self.assertEqual(after[0], np_state[0])
        np.testing.assert_array_equal(after[1], np_state[1])
        self.assertEqual(after[2:], np_state[2:])

    def test_publication_expands_without_changing_existing_records(self):
        base = replace(load_manifest(), graphs_by_size=((8, 1),),
                       graph_settings_by_size=((8, GraphSettings(2, (1, 2), (1, 2))),))
        expanded = replace(base, graphs_by_size=((12, 1), (8, 2)),
                           graph_settings_by_size=(*base.graph_settings_by_size,
                                                   (12, GraphSettings(3, (1, 2), (1, 2)))),
                           laws=base.laws[::-1])
        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder)
            first_path = publish_cohort(base, out, historical_manifest=None)
            self.assertEqual(publish_cohort(base, out, historical_manifest=None), first_path)
            first = read_json(first_path)
            row, = first["graphs"]
            public_path, private_path = out / row["public_path"], out / row["private_path"]
            before = (public_path.read_bytes(), private_path.read_bytes())
            public = PublicProject.from_dict(read_json(public_path))
            self.assertEqual(public.project_hash, row["project_hash"])
            self.assertEqual(set(read_json(public_path)), set(public.to_dict()))
            self.assertNotIn("target_means", read_json(public_path))
            self.assertNotIn("seeds", read_json(public_path))
            self.assertTrue(read_json(private_path)["target_means"])
            second = read_json(publish_cohort(expanded, out, historical_manifest=None))
            self.assertEqual(len(second["graphs"]), 3)
            self.assertEqual(len(second["cases"]), 12)
            self.assertIn(row, second["graphs"])
            self.assertTrue(all(case in second["cases"] for case in first["cases"]))
            self.assertEqual((public_path.read_bytes(), private_path.read_bytes()), before)
            self.assertEqual({case["graph_id"] for case in first["cases"]}, {row["graph_id"]})
            private_path.write_text("conflicting record", encoding="utf-8")
            with self.assertRaisesRegex(FileExistsError, "Existing cohort record differs"):
                publish_cohort(base, out, historical_manifest=None)

    def test_invalid_settings_and_split_collisions(self):
        manifest = load_manifest(DEFAULT_MANIFEST)
        spec = manifest.graphs()[0]
        with self.assertRaisesRegex(ValueError, "ranges exceed"):
            generate_graph(replace(spec, productive_size=5))
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            graph = generate_graph(spec)
            historical = root / "historical.json"
            historical.write_text(json.dumps({
                "fingerprint_version": FINGERPRINT_VERSION,
                "records": [{"graph_fingerprint": graph.topology_hash, "path": "existing-test-graph"}],
            }), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, f"{spec.graph_id}.*existing-test-graph"):
                publish_cohort(manifest, root / "output", historical_manifest=historical)
            development = root / "development.json"
            development.write_text(json.dumps({
                "schema_version": 1, "fingerprint_version": FINGERPRINT_VERSION, "split": "development",
                "graphs": [{"graph_id": "development-graph", "topology_hash": graph.topology_hash}],
            }), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, f"{spec.graph_id}.*development-graph"):
                publish_cohort(manifest, root / "output", historical_manifest=None, development_cohorts=(development,))
            self.assertFalse((root / "output").exists())
