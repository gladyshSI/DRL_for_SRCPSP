"""Generate and publish the CPAIOR graph cohort before duration-law sampling."""

import argparse
from collections import Counter
from dataclasses import asdict, dataclass
from graphlib import TopologicalSorter
import hashlib
import json
import os
from pathlib import Path
import tempfile

import numpy as np

from lib.graph import PrecedenceGraph
from rl import graph_dataset
from srl.cpaior.manifest import DEFAULT_MANIFEST, CohortManifest, GraphSpec, load_manifest
from srl.cpaior.protocol import PublicProject, fingerprint

DEFAULT_OUTPUT = Path("data/structured_rl/cpaior/cohort")
TARGET_MEAN_VALUES = (6, 8, 10)
GENERATOR_VERSION = "seeded-random-network-v1"


@dataclass(frozen=True)
class GeneratedGraph:
    project: PublicProject
    topology_hash: str
    target_means: tuple[int, ...]
    topology_seed: int
    target_means_seed: int


def generate_graph(spec: GraphSpec) -> GeneratedGraph:
    size = spec.productive_size
    settings = spec.settings
    topology_seed = spec.seed_for("topology")
    target_means_seed = spec.seed_for("target-means")
    if size == 1 and settings.start_n_node_range == settings.end_n_node_range == (1, 1):
        edges = ((0, 1), (1, 2))
    else:
        if settings.start_n_node_range[1] + settings.end_n_node_range[1] > size:
            raise ValueError(f"Start and end ranges exceed the productive size of {spec.graph_id}")
        graph = PrecedenceGraph()
        graph.random_network(size + 2, settings.start_n_node_range, settings.end_n_node_range,
                             seed=topology_seed)
        edges = tuple((left, right) for left, successors in graph.get_copy_of_all_edges().items()
                      for right in successors)
    eligible = tuple(range(settings.n_workers))
    project = PublicProject(spec.graph_id, settings.n_workers, edges, (eligible,) * (size + 2))
    rng = np.random.default_rng(target_means_seed)
    means = project.duration_row((0, *rng.choice(TARGET_MEAN_VALUES, size=size), 0))
    # Matches the historical graph manifest's labeled-edge fingerprint.
    topology_hash = fingerprint([project.n_jobs, project.edges])
    return GeneratedGraph(project, topology_hash, means, topology_seed, target_means_seed)


def diagnostics(graph: GeneratedGraph) -> dict:
    project = graph.project
    predecessors = {j: [] for j in range(project.n_jobs)}
    for left, right in project.edges:
        predecessors[right].append(left)
    levels, finish = [0] * project.n_jobs, [0] * project.n_jobs
    for job in TopologicalSorter(predecessors).static_order():
        preds = predecessors[job]
        levels[job] = max((levels[pred] + 1 for pred in preds), default=0)
        finish[job] = max((finish[pred] for pred in preds), default=0) + graph.target_means[job]
    critical_path = finish[-1]
    workload = sum(graph.target_means)
    work_per_worker = workload / project.n_workers
    return {
        "productive_jobs": project.productive_size,
        "total_jobs": project.n_jobs,
        "workers": project.n_workers,
        "edges": len(project.edges),
        "target_mean_workload": workload,
        "target_mean_critical_path": critical_path,
        "max_productive_topological_layer_width": max(Counter(levels[1:-1]).values()),
        "workload_per_worker": work_per_worker,
        "resource_pressure": work_per_worker / critical_path,
    }


def _read_inventory(path) -> tuple[dict, dict]:
    path = Path(path)
    payload = path.read_bytes()
    return json.loads(payload), {"path": path.as_posix(), "sha256": hashlib.sha256(payload).hexdigest()}


def _exclusions(manifest, historical_manifest, development_cohorts):
    hashes, sources = {}, []
    if historical_manifest is not None:
        historical, source = _read_inventory(historical_manifest)
        if historical["fingerprint_version"] != graph_dataset.FINGERPRINT_VERSION:
            raise ValueError("Unsupported historical topology fingerprints")
        hashes.update((record["graph_fingerprint"], record["path"])
                      for record in historical["records"] if record.get("graph_fingerprint"))
        sources.append(source)
    for path in development_cohorts:
        cohort, source = _read_inventory(path)
        if (cohort["schema_version"] != 1 or cohort["fingerprint_version"] != graph_dataset.FINGERPRINT_VERSION
                or cohort["split"] == manifest.split):
            raise ValueError(f"Expected a compatible cohort from a separate split: {path}")
        hashes.update((record["topology_hash"], record["graph_id"]) for record in cohort["graphs"])
        sources.append(source)
    return hashes, sources


def _publish_json(path: Path, data):
    payload = (json.dumps(data, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()
    _publish_bytes(path, payload)


def _publish_bytes(path: Path, payload: bytes):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=".cohort-", delete=False) as handle:
        temporary = Path(handle.name)
        try:
            handle.write(payload)
            handle.close()
            os.link(temporary, path)
        except FileExistsError:
            if path.read_bytes() != payload:
                raise FileExistsError(f"Existing cohort record differs: {path}") from None
        finally:
            handle.close()
            temporary.unlink()


def publish_cohort(manifest: CohortManifest, output: str | Path, *,
                   historical_manifest: str | Path | None = graph_dataset.DEFAULT_MANIFEST,
                   development_cohorts=()) -> Path:
    known_topologies, sources = _exclusions(manifest, historical_manifest, development_cohorts)
    output = Path(output)
    graph_rows, artifacts = [], {}
    for spec in manifest.graphs():
        graph = generate_graph(spec)
        graph_id = spec.graph_id
        if graph.topology_hash in known_topologies:
            conflict = known_topologies[graph.topology_hash]
            raise ValueError(f"Topology collision for {graph_id} with {conflict}")
        known_topologies[graph.topology_hash] = graph_id
        public_path = f"public/{graph_id}.json"
        private_path = f"private/{graph_id}.json"
        graph_row = {
            "graph_id": graph_id,
            "project_hash": graph.project.project_hash,
            "topology_hash": graph.topology_hash,
            "productive_size": spec.productive_size,
            "public_path": public_path,
            "private_path": private_path,
        }
        artifacts[public_path] = graph.project.to_dict()
        artifacts[private_path] = {
            "schema_version": 1,
            "graph_id": graph_id,
            "project_hash": graph.project.project_hash,
            "split": spec.split,
            "generator_version": GENERATOR_VERSION,
            "settings": asdict(spec.settings),
            "seeds": {"topology": graph.topology_seed, "target_means": graph.target_means_seed},
            "target_means": graph.target_means,
            "diagnostics": diagnostics(graph),
        }
        graph_rows.append(graph_row)
    index = {
        "schema_version": 1,
        "split": manifest.split,
        "fingerprint_version": graph_dataset.FINGERPRINT_VERSION,
        "source_inventories": sorted(sources, key=lambda source: source["path"]),
        "max_history": manifest.max_history,
        "checkpoints": manifest.checkpoints,
        "reward_scenarios": manifest.reward_scenarios,
        "held_out_scenarios": manifest.held_out_scenarios,
        "graphs": graph_rows,
        "cases": [{"case_id": case.case_id, "graph_id": case.graph.graph_id, "law_id": case.law_id}
                  for case in sorted(manifest.cases(), key=lambda case: case.case_id)],
    }
    for path, data in artifacts.items():
        _publish_json(output / path, data)
    index_path = output / "private" / f"cohort-{fingerprint(index)[:16]}.json"
    _publish_json(index_path, index)
    return index_path


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--historical-manifest", type=Path, default=graph_dataset.DEFAULT_MANIFEST)
    parser.add_argument("--development-cohort", type=Path, action="append", default=[])
    args = parser.parse_args(argv)
    path = publish_cohort(load_manifest(args.manifest), args.output,
                          historical_manifest=args.historical_manifest,
                          development_cohorts=args.development_cohort)
    print(path)


if __name__ == "__main__":
    main()
