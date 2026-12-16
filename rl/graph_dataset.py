"""Approved-source precedence loading, provenance, and reproducible graph splits."""

from collections import defaultdict, deque
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import random


PROJECT_ROOT = Path(__file__).resolve().parents[1]
APPROVED_GRAPH_FOLDERS = (
    "data/occidata/graphs/parsedPSPLib",
    "data/occidata/graphs/FasterGeneratedGraphs/200_notDummyVertices-80",
    "data/occidata/graphs/FasterGeneratedGraphs/400_notDummyVertices-80",
)
SPLIT_WEIGHTS = {"train": 10, "validation": 2, "test": 3}
DEFAULT_MANIFEST = Path("data/structured_rl/graph_manifest.json")
FINGERPRINT_VERSION = "normalized-edge-sha256-v1"


@dataclass(frozen=True)
class PrecedenceSpec:
    """Normalized graph plus the exact mapping of original job IDs."""

    n_jobs: int
    edges: tuple[tuple[int, int], ...]
    node_id_map: tuple[tuple[int, int], ...]
    fingerprint: str

    def to_graph(self):
        """Return a new legacy PrecedenceGraph with exactly these edges."""
        from lib.graph import PrecedenceGraph

        return PrecedenceGraph.set_from_edges_list(list(self.edges))


def parse_precedence_graph(text: str) -> PrecedenceSpec:
    """Parse adjacency text without adding or removing precedence constraints.

    Accept blank lines, an omitted sink row, and one optional trailing comma.
    Infer nodes from both row IDs and destinations. Require an acyclic graph
    with one source and one sink and at least two jobs. Normalize the source
    to 0, sink to n-1, and other IDs in ascending original-ID order.
    """
    nodes, edges = set(), set()
    for line_number, raw in enumerate(text.lstrip("\ufeff").splitlines(), 1):
        line = raw.strip()
        if not line:
            continue
        if line.count(":") != 1:
            raise ValueError(f"Line {line_number}: expected job_id:successor_ids")
        source_text, successors_text = (part.strip() for part in line.split(":"))
        tokens = successors_text.split(",") if successors_text else []
        if tokens and not tokens[-1].strip():
            tokens.pop()
        identifiers = [source_text] + [token.strip() for token in tokens]
        if any(not token.isascii() or not token.isdecimal() for token in identifiers):
            raise ValueError(f"Line {line_number}: job IDs must be nonnegative integers")
        source, *destinations = map(int, identifiers)
        nodes.add(source)
        nodes.update(destinations)
        for destination in destinations:
            if source == destination:
                raise ValueError(f"Line {line_number}: self-loop at job {source}")
            edges.add((source, destination))
    if len(nodes) < 2:
        raise ValueError("A precedence graph must contain at least two jobs")
    successors = {j: set() for j in nodes}
    indegree = dict.fromkeys(nodes, 0)
    for source, destination in edges:
        successors[source].add(destination)
        indegree[destination] += 1
    sources = sorted(j for j in nodes if indegree[j] == 0)
    sinks = sorted(j for j in nodes if not successors[j])
    ready, visited = deque(sources), 0
    degrees = indegree.copy()
    while ready:
        job = ready.popleft()
        visited += 1
        for successor in sorted(successors[job]):
            degrees[successor] -= 1
            if degrees[successor] == 0:
                ready.append(successor)
    if visited != len(nodes):
        raise ValueError("Precedence graph contains a cycle")
    if len(sources) != 1 or len(sinks) != 1:
        raise ValueError("Precedence graph must have exactly one source and one sink")
    source, sink = sources[0], sinks[0]
    order = [source] + sorted(nodes - {source, sink}) + [sink]
    mapping = {original: normalized for normalized, original in enumerate(order)}
    normalized_edges = tuple(sorted((mapping[s], mapping[d]) for s, d in edges))
    payload = json.dumps([len(nodes), normalized_edges], separators=(",", ":")).encode("utf-8")
    fingerprint = hashlib.sha256(payload).hexdigest()
    return PrecedenceSpec(len(nodes), normalized_edges, tuple(sorted(mapping.items())), fingerprint)


def _absolute(path: str | Path, root: Path) -> Path:
    path = Path(path)
    return Path(os.path.abspath(path if path.is_absolute() else root / path))


def _approved_location(path: str | Path, project_root: str | Path):
    root = Path(project_root).resolve()
    requested = _absolute(path, root)
    folder = next((p for p in APPROVED_GRAPH_FOLDERS if requested.is_relative_to(root / p)), None)
    if folder is None:
        raise ValueError("Graph source is outside the three approved folders")
    resolved = requested.resolve(strict=True)
    if not any(resolved.is_relative_to(root / p) for p in APPROVED_GRAPH_FOLDERS):
        raise ValueError("Resolved graph source is outside the approved folders")
    if not resolved.is_file():
        raise ValueError("Graph source must be a file")
    return root, requested, resolved, folder


def _read_approved_file(path: str | Path, project_root: str | Path):
    root, requested, resolved, folder = _approved_location(path, project_root)
    payload = resolved.read_bytes()
    metadata = {
        "path": requested.relative_to(root).as_posix(),
        "source_folder": folder,
        "resolved_path": resolved.relative_to(root).as_posix(),
        "content_sha256": hashlib.sha256(payload).hexdigest(),
    }
    return metadata, payload


def _graph_metadata(spec: PrecedenceSpec) -> dict:
    return {
        "graph_fingerprint": spec.fingerprint,
        "n_jobs": spec.n_jobs,
        "n_edges": len(spec.edges),
        "node_id_map": [list(pair) for pair in spec.node_id_map],
        "normalization_applied": any(original != normalized for original, normalized in spec.node_id_map),
    }


def load_precedence_graph(
    path: str | Path, *, project_root: str | Path = PROJECT_ROOT
) -> PrecedenceSpec:
    """Read only an approved .txt source, returning a normalized immutable graph."""
    _, payload = _read_approved_file(path, project_root)
    if Path(path).suffix.lower() != ".txt":
        raise ValueError("Expected a .txt precedence graph")
    return parse_precedence_graph(payload.decode("utf-8-sig"))


def load_manifest_graph(record: dict, *, project_root: str | Path = PROJECT_ROOT) -> PrecedenceSpec:
    """Load an accepted/duplicate record and reject changed source files."""
    if record.get("status") not in ("accepted", "duplicate"):
        raise ValueError("Cannot load an excluded graph record")
    metadata, payload = _read_approved_file(record["path"], project_root)
    if metadata["content_sha256"] != record.get("content_sha256"):
        raise ValueError("Source file changed since the manifest was created")
    spec = parse_precedence_graph(payload.decode("utf-8-sig"))
    if any(record.get(key) != value for key, value in _graph_metadata(spec).items()):
        raise ValueError("Manifest graph metadata does not match the source")
    if any(record.get(key) != metadata[key] for key in ("source_folder", "resolved_path")):
        raise ValueError("Manifest graph provenance does not match the source")
    return spec


def _split_counts(size: int) -> dict[str, int]:
    """Largest-remainder rounding, with train/validation/test order for ties."""
    denominator = sum(SPLIT_WEIGHTS.values())
    counts = {split: size * weight // denominator for split, weight in SPLIT_WEIGHTS.items()}
    ranking = sorted(SPLIT_WEIGHTS, key=lambda split: -(size * SPLIT_WEIGHTS[split] % denominator))
    for split in ranking[:size - sum(counts.values())]:
        counts[split] += 1
    return counts


def build_graph_manifest(seed: int = 20261019, *, project_root: str | Path = PROJECT_ROOT) -> dict:
    """Inventory approved folders and assign normalized-edge groups to splits.

    No graph generation or repairs occur. Duplicates use the lexicographically
    first relative path as representative; its folder/size defines the stratum.
    Each stratum gets its own local seeded RNG, independent of traversal order.
    project_root supports project relocation and isolated test fixtures; it does
    not change the three allowed relative directories.
    """
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError("seed must be an integer")
    root = Path(project_root).resolve()
    files = []
    for folder in APPROVED_GRAPH_FOLDERS:
        directory = root / folder
        if not directory.is_dir():
            raise FileNotFoundError(f"Approved graph folder is missing: {folder}")
        if not directory.resolve().is_relative_to(directory):
            raise ValueError(f"Approved folder resolves outside its expected location: {folder}")
        files.extend((folder, path) for path in directory.iterdir() if path.is_file() or path.is_symlink())
    records, members = [], defaultdict(list)
    for folder, path in sorted(files, key=lambda item: item[1].relative_to(root).as_posix()):
        record = {"path": path.relative_to(root).as_posix(), "source_folder": folder,
                  "content_sha256": None, "status": "excluded", "split": None, "exclusion_reason": None}
        try:
            metadata, payload = _read_approved_file(path, root)
            record.update(metadata)
            if path.suffix.lower() != ".txt":
                raise ValueError("Expected a .txt precedence graph")
            spec = parse_precedence_graph(payload.decode("utf-8-sig"))
            record.update(_graph_metadata(spec), status="accepted")
            members[spec.fingerprint].append(record)
        except (OSError, UnicodeError, ValueError) as error:
            record["exclusion_reason"] = f"{type(error).__name__}: {error}"
        records.append(record)
    groups, strata = [], defaultdict(list)
    for fingerprint, duplicates in sorted(members.items()):
        representative = duplicates[0]
        for record in duplicates[1:]:
            record.update(status="duplicate", duplicate_of=representative["path"])
        group = {
            "graph_fingerprint": fingerprint, "representative_path": representative["path"],
            "source_folder": representative["source_folder"], "n_jobs": representative["n_jobs"],
            "source_paths": [record["path"] for record in duplicates],
        }
        groups.append(group)
        strata[(group["source_folder"], group["n_jobs"])].append(group)
    stratum_rows = []
    for (folder, n_jobs), subset in sorted(strata.items()):
        random.Random(f"{seed}:{folder}:{n_jobs}").shuffle(subset)
        counts, offset = _split_counts(len(subset)), 0
        for split, count in counts.items():
            for group in subset[offset:offset + count]:
                group["split"] = split
                for record in members[group["graph_fingerprint"]]:
                    record["split"] = split
            offset += count
        stratum_rows.append({"source_folder": folder, "n_jobs": n_jobs, "unique_graphs": len(subset),
                             "split_counts": counts})
    summary = {
        "files_scanned": len(records), "unique_graphs": len(groups),
        "duplicate_files": sum(record["status"] == "duplicate" for record in records),
        "excluded_files": sum(record["status"] == "excluded" for record in records),
        "accepted_files": sum(record["status"] != "excluded" for record in records),
        "split_counts": {split: sum(group["split"] == split for group in groups) for split in SPLIT_WEIGHTS},
        "file_split_counts": {split: sum(record["split"] == split for record in records) for split in SPLIT_WEIGHTS},
        "source_counts": {
            folder: {"files_scanned": sum(record["source_folder"] == folder for record in records),
                     "excluded_files": sum(record["source_folder"] == folder and record["status"] == "excluded" for record in records)}
            for folder in APPROVED_GRAPH_FOLDERS
        },
    }
    return {
        "schema_version": 1, "fingerprint_version": FINGERPRINT_VERSION,
        "split_method": "per-source-size-local-shuffle-largest-remainder-v1",
        "seed": seed, "approved_graph_folders": list(APPROVED_GRAPH_FOLDERS),
        "split_weights": SPLIT_WEIGHTS.copy(), "summary": summary, "strata": stratum_rows,
        "groups": groups, "records": records,
    }


def save_graph_manifest(
    manifest: dict, output_path: str | Path = DEFAULT_MANIFEST, *, project_root: str | Path = PROJECT_ROOT
) -> Path:
    """Write a new JSON manifest; identical existing contents are a no-op.

    Different existing manifests are never overwritten. Outputs must stay in
    the project and outside the entire original graph source directory.
    """
    root = Path(project_root).resolve()
    path = _absolute(output_path, root).resolve()
    if not path.is_relative_to(root) or path.is_relative_to(root / "data/occidata/graphs"):
        raise ValueError("Manifest must be inside the project and outside the original graph directory")
    if path.suffix.lower() != ".json":
        raise ValueError("Manifest output must be a .json file")
    payload = (json.dumps(manifest, ensure_ascii=False, sort_keys=True, indent=2) + "\n").encode("utf-8")
    if path.exists():
        if path.read_bytes() == payload:
            return path
        raise FileExistsError(f"Manifest already exists with different contents: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as handle:
        handle.write(payload)
    return path
