"""Select immutable, exposure-audited existing projects; never repartition them."""

from collections import OrderedDict, defaultdict
import json
from pathlib import Path

import networkx as nx

from rl.duration_samplers import derive_seed
from rl.graph_dataset import PROJECT_ROOT, load_manifest_graph
from rl.instance_dataset import load_prepared_instance, _read_graph_index
from srl.large_scale_coaml.common import file_hash, publish_json, digest_json


def exclusion_ledger(root, known):
    """Conservative prior-use ledger, excluding source inventories and fixtures."""
    roots = ["data/occidata_experiments", *["data/structured_rl/"+s for s in
             ("experiments", "baselines", "stage_b", "action_capacity", "mc_objectives", "analyses")]]
    used = defaultdict(set)
    by_fp = defaultdict(list)
    for row in known.values():
        by_fp[row["graph_fingerprint"]].append(row["instance_id"])

    def visit(value, path):
        if isinstance(value, dict):
            identifier = value.get("instance_id")
            if isinstance(identifier, str) and identifier in known:
                used[identifier].add(path)
            fp = value.get("graph_fingerprint")
            if isinstance(fp, str) and fp in by_fp:
                for identifier in by_fp[fp]:
                    used[identifier].add(path)
            for key, child in value.items():
                if key not in ("graph_manifest", "instance_manifest", "authoritative", "groups"):
                    visit(child, path)
        elif isinstance(value, list):
            for child in value:
                visit(child, path)

    for folder in roots:
        for path in sorted((root/folder).rglob("*.json")):
            if any("fixture" in part or part.startswith("validation_") and "fixture_root" in str(path)
                   for part in path.parts):
                continue
            try:
                visit(json.loads(path.read_bytes()), path.relative_to(root).as_posix())
            except (ValueError, UnicodeError):
                continue
    return [{"instance_id": i, "graph_fingerprint": known[i]["graph_fingerprint"], "artifacts": sorted(paths)}
            for i, paths in sorted(used.items())]


def select_data(config, root=PROJECT_ROOT):
    root = Path(root)
    destination = root/config.directory/"dataset/selection.json"
    if destination.exists():
        value = json.loads(destination.read_bytes())
        SelectedDataset(destination, root=root)
        if value["selection_seed"] != config.dataset_seed:
            raise ValueError("Selection seed differs")
        return destination
    source_path = root/config.source_manifest
    source = json.loads(source_path.read_bytes())
    if (source["settings"]["calibration_size"] != 64 or source["settings"]["dummy_durations"] != [0, 0]
            or source["settings"]["nominal_range"] != [5, 10]):
        raise ValueError("Unexpected source observation/duration protocol")
    known = {row["instance_id"]: row for row in source["records"]}
    graph_rows, graph_hash = _read_graph_index(root/source["graph_manifest_path"])
    authoritative = {r["graph_fingerprint"]: r for r in graph_rows}
    ledger = exclusion_ledger(root, known)
    excluded = {r["instance_id"] for r in ledger}
    records, buckets, available = [], defaultdict(list), {}
    for split, count in (("train", config.train_per_size), ("validation", config.validation_per_size), ("test", config.test_per_size)):
        for size in (32, 62):
            candidates = sorted((r for r in known.values() if r["split"] == split and r["n_jobs"] == size
                                 and (split == "train" or r["instance_id"] not in excluded)),
                key=lambda r: (derive_seed(config.dataset_seed, "selection", split, size, r["graph_fingerprint"]), r["instance_id"]))
            available[f"{split}_{size}"] = len(candidates)
            chosen = []
            for row in candidates:
                spec = load_manifest_graph(authoritative[row["graph_fingerprint"]], project_root=root)
                graph = nx.DiGraph()
                graph.add_nodes_from(range(size))
                graph.add_edges_from(spec.edges)
                signature = (size, graph.number_of_edges(), tuple(sorted((graph.in_degree(j), graph.out_degree(j)) for j in graph)))
                if any(nx.is_isomorphic(graph, other) for other in buckets[signature]):
                    continue
                buckets[signature].append(graph)
                observed, hidden = load_prepared_instance(source_path, row["instance_id"], project_root=root)
                if observed.problem.n_workers != {32: 4, 62: 5}[size]:
                    raise ValueError("Worker mapping differs")
                chosen.append({**row, "distribution_configuration": hidden.provenance["configuration"],
                    "stream_seeds": dict(hidden.stream_seeds), "sampler_family": hidden.sampler.to_dict()["family"],
                    "topology_generation_seed": None, "topology_origin": "existing PSPLib graph; source generation seed unavailable"})
                if len(chosen) == count:
                    break
            if len(chosen) != count:
                raise ValueError(f"Insufficient untouched unique {split}/{size} projects: {len(chosen)}/{count}")
            records.extend(chosen)
    value = {"schema_version": 1, "selection_seed": config.dataset_seed,
        "source_manifest": config.source_manifest, "source_manifest_sha256": file_hash(source_path),
        "graph_manifest_path": source["graph_manifest_path"], "graph_manifest_sha256": graph_hash,
        "source_settings": source["settings"], "records": records, "prior_use_exclusions": ledger,
        "available_before_isomorphism_audit": available, "isomorphism_audit": "all selected projects pairwise non-isomorphic within degree buckets",
        "scenario_seed_rule": "derive_seed(stream_seed, 'execution-bank', draw_index)", "networkx_version": nx.__version__}
    publish_json(destination, value)
    return destination


class SelectedDataset:
    def __init__(self, path, *, root=PROJECT_ROOT, train_ids=None, validation_ids=None):
        self.root, self.path = Path(root), Path(path)
        self.value = json.loads(self.path.read_bytes())
        self.sha256 = file_hash(self.path)
        self.verify()
        source = json.loads((self.root/self.value["source_manifest"]).read_bytes())
        authoritative = {r["instance_id"]: r for r in source["records"]}
        self.rows = {r["instance_id"]: r for r in self.value["records"]}
        if len(self.rows) != len(self.value["records"]):
            raise ValueError("Duplicate project identity")
        fingerprints = [r["graph_fingerprint"] for r in self.rows.values()]
        if len(set(fingerprints)) != len(fingerprints):
            raise ValueError("Duplicate topology across selected projects")
        for identifier, row in self.rows.items():
            original = authoritative.get(identifier)
            if original is None or any(row.get(k) != original.get(k) for k in
                    ("split", "graph_fingerprint", "graph_path", "n_jobs", "n_workers", "artifacts")):
                raise ValueError("Selected project does not inherit its authoritative split/provenance")
        excluded = {r["graph_fingerprint"] for r in self.value["prior_use_exclusions"]}
        if any(r["split"] != "train" and r["graph_fingerprint"] in excluded for r in self.rows.values()):
            raise ValueError("Previously inspected project enters held-out split")
        self.train_ids = tuple([i for i, r in self.rows.items() if r["split"] == "train"] if train_ids is None else train_ids)
        self.validation_ids = tuple([i for i, r in self.rows.items() if r["split"] == "validation"] if validation_ids is None else validation_ids)
        self.test_ids = tuple(i for i, r in self.rows.items() if r["split"] == "test")
        self.monitor_only = all(self.rows[i]["split"] == "train" for i in self.validation_ids)
        if (not self.train_ids or not self.validation_ids or
                any(self.rows[i]["split"] != "train" for i in self.train_ids) or set(self.train_ids) & set(self.validation_ids)):
            raise ValueError("Optimizer/monitor project selections overlap or use held-out training data")
        self.cache = OrderedDict()
        self.verify()

    def verify(self):
        if (file_hash(self.path) != self.sha256 or
            file_hash(self.root/self.value["source_manifest"]) != self.value["source_manifest_sha256"] or
            file_hash(self.root/self.value["graph_manifest_path"]) != self.value["graph_manifest_sha256"]):
            raise ValueError("Dataset provenance changed")

    def load(self, identifier, *, role):
        allowed = {"train": self.train_ids, "validation": self.validation_ids, "test": self.test_ids}
        if role not in allowed or identifier not in allowed[role]:
            raise ValueError(f"Project outside permitted {role} selection")
        if identifier not in self.cache:
            self.cache[identifier] = load_prepared_instance(self.root/self.value["source_manifest"], identifier, project_root=self.root)
            while len(self.cache) > 8:
                self.cache.popitem(last=False)
        self.cache.move_to_end(identifier)
        return self.cache[identifier]

    def subset(self, train_per_size, validation_per_size, *, training_monitor=False):
        train, monitor = [], []
        for size in (32, 62):
            ids = [i for i in self.train_ids if self.rows[i]["n_jobs"] == size]
            train.extend(ids[:train_per_size])
            candidates = ids[train_per_size:] if training_monitor else [i for i in self.validation_ids if self.rows[i]["n_jobs"] == size]
            monitor.extend(candidates[:validation_per_size])
            if len(ids) < train_per_size or len(candidates) < validation_per_size:
                raise ValueError("Insufficient subset projects")
        return SelectedDataset(self.path, root=self.root, train_ids=train, validation_ids=monitor)

    def metadata(self):
        return {"selection_path": self.path.relative_to(self.root).as_posix(), "selection_sha256": self.sha256,
                "train_ids": list(self.train_ids), "validation_ids": list(self.validation_ids), "monitor_only": self.monitor_only}
