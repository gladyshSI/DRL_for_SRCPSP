"""Precedence preservation, source allowlisting, and group-safe split manifests."""

import json
from pathlib import Path
import random
import tempfile
import unittest
from unittest.mock import patch

from rl.graph_dataset import (
    APPROVED_GRAPH_FOLDERS,
    PROJECT_ROOT,
    build_graph_manifest,
    load_manifest_graph,
    load_precedence_graph,
    parse_precedence_graph,
    save_graph_manifest,
)


def fixture_graph(n_jobs, variant):
    """Small synthetic text strictly for isolated parser/split unit fixtures."""
    edges = {(j, j + 1) for j in range(n_jobs - 1)}
    optional = [(0, 2), (0, 3), (0, 4), (1, 3), (1, 4), (1, 5), (2, 4)]
    edges.update(edge for bit, edge in enumerate(optional) if variant & (1 << bit))
    rows = []
    for job in range(n_jobs - 1):
        successors = sorted(d for s, d in edges if s == job)
        rows.append(f"{job}:" + ",".join(map(str, successors)))
    return "\n".join(rows) + "\n"


class PrecedenceParserTests(unittest.TestCase):
    def test_formats_and_edge_order_have_the_same_fingerprint(self):
        a = parse_precedence_graph("0:1,2\n1:3\n2:3\n")
        b = parse_precedence_graph("\ufeff2: 3,\r\n\r\n0: 2, 1,\r\n3:\r\n1:3,3,\r\n")
        self.assertEqual(a, b)
        self.assertEqual(a.n_jobs, 4)
        self.assertEqual(a.edges, ((0, 1), (0, 2), (1, 3), (2, 3)))
        self.assertEqual(a.node_id_map, ((0, 0), (1, 1), (2, 2), (3, 3)))

    def test_noncontiguous_ids_have_an_exact_reversible_mapping(self):
        spec = parse_precedence_graph("90:30,20\n30:10\n20:10\n")
        mapping = dict(spec.node_id_map)
        self.assertEqual(mapping, {90: 0, 20: 1, 30: 2, 10: 3})
        inverse = {normalized: original for original, normalized in mapping.items()}
        restored = {(inverse[s], inverse[d]) for s, d in spec.edges}
        self.assertEqual(restored, {(90, 30), (90, 20), (30, 10), (20, 10)})
        self.assertEqual(spec.fingerprint, parse_precedence_graph("0:1,2\n1:3\n2:3").fingerprint)
        graph = spec.to_graph()
        self.assertEqual(graph.get_start_ids(), {0})
        self.assertEqual(graph.get_end_ids(), {3})
        self.assertEqual({(s, d) for s, ds in graph.get_copy_of_all_edges().items() for d in ds}, set(spec.edges))

    def test_bad_syntax_cycles_and_unsupported_endpoints_are_rejected(self):
        for text in ("", "0:", "0 1", "0:1:2", "0:-1", "0:1,,2", "0:1,,",
                     "0:0", "0:1\n1:0", "0:1\n1:2\n2:1", "0:1,2", "0:2\n1:2"):
            with self.subTest(text=text):
                with self.assertRaises(ValueError):
                    parse_precedence_graph(text)


class GraphManifestTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix="srl_graph_dataset_")
        self.root = Path(self.temporary.name)
        for folder in APPROVED_GRAPH_FOLDERS:
            (self.root / folder).mkdir(parents=True)

    def tearDown(self):
        self.temporary.cleanup()

    def write(self, folder, filename, text):
        path = self.root / APPROVED_GRAPH_FOLDERS[folder] / filename
        path.write_text(text, encoding="utf-8")
        return path

    def test_sources_outside_allowlist_are_rejected_before_reading(self):
        outside = self.root / "other.txt"
        outside.write_text("0:1", encoding="utf-8")
        for path in (outside, self.root / APPROVED_GRAPH_FOLDERS[0] / ".." / "other.txt"):
            with patch.object(Path, "read_bytes", side_effect=AssertionError("Must not read a denied source")):
                with self.assertRaisesRegex(ValueError, "outside"):
                    load_precedence_graph(path, project_root=self.root)

    def test_changed_source_is_rejected_on_manifest_reload(self):
        path = self.write(0, "graph_999_0.txt", "0:1\n1:2\n")
        manifest = build_graph_manifest(project_root=self.root)
        record = manifest["records"][0]
        self.assertEqual(record["n_jobs"], 3)  # Never trust the filename's count.
        self.assertEqual(load_manifest_graph(record, project_root=self.root).n_jobs, 3)
        path.write_text("0:2\n2:1\n", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "changed"):
            load_manifest_graph(record, project_root=self.root)

    def test_duplicate_files_across_folders_share_one_split(self):
        self.write(0, "a.txt", "0:1,2\n1:3\n2:3\n")
        self.write(1, "b.txt", "2:3,\n0:2,1,\n1:3,\n")
        self.write(2, "c.txt", "10:20,30\n20:40\n30:40\n")
        manifest = build_graph_manifest(project_root=self.root)
        self.assertEqual(manifest["summary"]["unique_graphs"], 1)
        self.assertEqual(manifest["summary"]["duplicate_files"], 2)
        self.assertEqual(manifest["summary"]["accepted_files"], 3)
        self.assertEqual(len({r["split"] for r in manifest["records"]}), 1)
        self.assertEqual(len(manifest["groups"][0]["source_paths"]), 3)
        self.assertEqual(len({r["content_sha256"] for r in manifest["records"]}), 3)
        for record in manifest["records"]:
            self.assertEqual(load_manifest_graph(record, project_root=self.root).n_jobs, 4)

    def test_stratified_rounding_and_reproducibility(self):
        for folder in range(3):
            for variant in range(80):
                self.write(folder, f"graph_{variant}.txt", fixture_graph(8 + folder, variant))
        source_bytes = {path: path.read_bytes() for path in self.root.rglob("*.txt")}
        global_state = random.getstate()
        first = build_graph_manifest(seed=9, project_root=self.root)
        second = build_graph_manifest(seed=9, project_root=self.root)
        self.assertEqual(first, second)
        self.assertEqual(global_state, random.getstate())
        self.assertEqual(first["summary"]["unique_graphs"], 240)
        self.assertEqual(first["summary"]["split_counts"], {"train": 159, "validation": 33, "test": 48})
        for stratum in first["strata"]:
            self.assertEqual(stratum["split_counts"], {"train": 53, "validation": 11, "test": 16})
        fingerprint_splits = {}
        for record in first["records"]:
            fingerprint_splits.setdefault(record["graph_fingerprint"], set()).add(record["split"])
        self.assertTrue(all(len(splits) == 1 for splits in fingerprint_splits.values()))
        changed = build_graph_manifest(seed=10, project_root=self.root)
        self.assertNotEqual([g["split"] for g in first["groups"]], [g["split"] for g in changed["groups"]])
        self.assertEqual(source_bytes, {path: path.read_bytes() for path in source_bytes})

    def test_exclusions_are_recorded_without_repair_or_fallback(self):
        self.write(0, "valid.txt", "0:1")
        self.write(0, "cycle.txt", "0:1\n1:0")
        self.write(1, "bad.txt", "this is not a graph")
        self.write(2, "notes.md", "Not a precedence file")
        manifest = build_graph_manifest(project_root=self.root)
        self.assertEqual(manifest["summary"]["files_scanned"], 4)
        self.assertEqual(manifest["summary"]["excluded_files"], 3)
        self.assertEqual(manifest["summary"]["unique_graphs"], 1)
        for record in manifest["records"]:
            if record["status"] == "excluded":
                self.assertTrue(record["exclusion_reason"])
                self.assertIsNone(record["split"])
                self.assertTrue(record["content_sha256"])
                with self.assertRaises(ValueError):
                    load_manifest_graph(record, project_root=self.root)

    def test_missing_folder_fails_and_empty_inventory_is_explicit(self):
        manifest = build_graph_manifest(project_root=self.root)
        self.assertEqual(manifest["summary"]["files_scanned"], 0)
        self.assertEqual(manifest["groups"], [])
        (self.root / APPROVED_GRAPH_FOLDERS[2]).rmdir()
        with self.assertRaises(FileNotFoundError):
            build_graph_manifest(project_root=self.root)

    def test_manifest_save_roundtrip_idempotence_and_no_overwrite(self):
        self.write(0, "a.txt", "0:1")
        manifest = build_graph_manifest(project_root=self.root)
        path = save_graph_manifest(manifest, project_root=self.root)
        self.assertEqual(json.loads(path.read_text(encoding="utf-8")), manifest)
        self.assertEqual(save_graph_manifest(manifest, project_root=self.root), path)
        original = path.read_bytes()
        with self.assertRaises(FileExistsError):
            save_graph_manifest({**manifest, "seed": -1}, project_root=self.root)
        self.assertEqual(path.read_bytes(), original)
        spec = load_manifest_graph(json.loads(original)["records"][0], project_root=self.root)
        self.assertEqual(spec.edges, ((0, 1),))

    def test_manifest_cannot_be_written_into_source_graphs_or_outside_project(self):
        manifest = build_graph_manifest(project_root=self.root)
        for path in (self.root / APPROVED_GRAPH_FOLDERS[0] / "manifest.json",
                     self.root.parent / "outside.json", "manifest.txt"):
            with self.assertRaises(ValueError):
                save_graph_manifest(manifest, path, project_root=self.root)

    def test_symlink_escape_is_not_read(self):
        outside = self.root / "outside.txt"
        outside.write_text("0:1", encoding="utf-8")
        link = self.root / APPROVED_GRAPH_FOLDERS[0] / "escape.txt"
        try:
            link.symlink_to(outside)
        except OSError:
            self.skipTest("Creating symlinks is not permitted on this platform")
        with patch.object(Path, "read_bytes", side_effect=AssertionError("Must not read escaped source")):
            with self.assertRaisesRegex(ValueError, "outside"):
                load_precedence_graph(link, project_root=self.root)
        manifest = build_graph_manifest(project_root=self.root)
        self.assertEqual(manifest["summary"]["excluded_files"], 1)

    def test_seed_type_is_validated(self):
        for seed in (True, 1.5, "one"):
            with self.assertRaises(ValueError):
                build_graph_manifest(seed=seed, project_root=self.root)


@unittest.skipUnless(all((PROJECT_ROOT / folder).is_dir() for folder in APPROVED_GRAPH_FOLDERS),
                     "Approved repository graph collections are not available")
class RepositoryGraphTests(unittest.TestCase):
    def test_actual_sources_and_manifest_graph_loading(self):
        manifest = build_graph_manifest()
        self.assertGreater(manifest["summary"]["unique_graphs"], 0)
        self.assertEqual(manifest["summary"]["files_scanned"],
                         sum(1 for folder in APPROVED_GRAPH_FOLDERS for p in (PROJECT_ROOT / folder).iterdir()
                             if p.is_file() or p.is_symlink()))
        self.assertEqual({row["source_folder"] for row in manifest["strata"]}, set(APPROVED_GRAPH_FOLDERS))
        for folder in APPROVED_GRAPH_FOLDERS:
            record = next(r for r in manifest["records"] if r["source_folder"] == folder and r["status"] != "excluded")
            spec = load_manifest_graph(record)
            self.assertEqual(spec.fingerprint, record["graph_fingerprint"])
        for group in manifest["groups"]:
            matching = [r for r in manifest["records"] if r.get("graph_fingerprint") == group["graph_fingerprint"]]
            self.assertEqual({r["split"] for r in matching}, {group["split"]})


if __name__ == "__main__":
    unittest.main()
