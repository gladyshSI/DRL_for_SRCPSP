"""Persist observable instances separately from hidden sampler/provenance data."""

from collections import Counter
import hashlib
import io
import json
from pathlib import Path

import numpy as np

from rl.duration_samplers import nonnegative_integer
from rl.graph_dataset import APPROVED_GRAPH_FOLDERS, DEFAULT_MANIFEST, FINGERPRINT_VERSION, PROJECT_ROOT
from rl.stochastic_instances import (
    DEFAULT_WORKERS_BY_SIZE,
    OBSERVATION_VERSION,
    PROFILES_BY_SPLIT,
    build_stochastic_instance,
    restore_stochastic_instance,
)


DEFAULT_INSTANCE_DIR = Path("data/structured_rl/stochastic_instances_v2")


def _project_path(path, root):
    path = Path(path)
    path = (path if path.is_absolute() else root / path).resolve()
    if not path.is_relative_to(root):
        raise ValueError("Dataset paths must stay inside the project")
    return path


def _json_bytes(data):
    return (json.dumps(data, sort_keys=True, ensure_ascii=False, separators=(",", ":")) + "\n").encode("utf-8")


def _write_new_or_identical(path: Path, payload: bytes):
    if path.exists():
        if path.read_bytes() != payload:
            raise FileExistsError(f"Existing instance artifact differs: {path}")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as handle:
        handle.write(payload)


def _read_graph_index(path: Path):
    payload = path.read_bytes()
    manifest = json.loads(payload)
    if (manifest.get("schema_version") != 1 or manifest.get("fingerprint_version") != FINGERPRINT_VERSION
            or manifest.get("approved_graph_folders") != list(APPROVED_GRAPH_FOLDERS)):
        raise ValueError("Unsupported graph manifest schema or source allowlist")
    groups = {group["graph_fingerprint"]: group for group in manifest["groups"]}
    if len(groups) != len(manifest["groups"]):
        raise ValueError("Repeated graph groups in the graph manifest")
    grouped, paths = {}, set()
    for record in manifest["records"]:
        if record["status"] == "excluded":
            continue
        path_value = Path(record["path"])
        if (record["source_folder"] not in APPROVED_GRAPH_FOLDERS or path_value.is_absolute()
                or ".." in path_value.parts or not path_value.is_relative_to(Path(record["source_folder"]))):
            raise ValueError("Graph manifest contains a source outside the approved folders")
        if record["path"] in paths:
            raise ValueError("Repeated source path in the graph manifest")
        paths.add(record["path"])
        group = groups.get(record["graph_fingerprint"])
        if (group is None or record["split"] not in PROFILES_BY_SPLIT
                or group["split"] != record["split"] or group["n_jobs"] != record["n_jobs"]):
            raise ValueError("Graph split or group metadata is inconsistent")
        grouped.setdefault(record["graph_fingerprint"], []).append(record)
    if grouped.keys() != groups.keys():
        raise ValueError("Graph manifest groups and file records do not match")
    representatives = []
    for fingerprint, records in grouped.items():
        group = groups[fingerprint]
        accepted = [record for record in records if record["status"] == "accepted"]
        if (len(accepted) != 1 or accepted[0]["path"] != group["representative_path"]
                or set(group["source_paths"]) != {record["path"] for record in records}
                or any(record["status"] not in ("accepted", "duplicate") for record in records)):
            raise ValueError("Graph duplicate/representative metadata is inconsistent")
        representatives.append(accepted[0])
    return sorted(representatives, key=lambda record: record["path"]), hashlib.sha256(payload).hexdigest()


def prepare_stochastic_dataset(
    graph_manifest_path: str | Path = DEFAULT_MANIFEST,
    output_dir: str | Path = DEFAULT_INSTANCE_DIR,
    *,
    seed: int = 20261019,
    workers_by_size: dict[int, int] | None = None,
    calibration_size: int = 64,
    nominal_range: tuple[int, int] = (5, 10),
    dummy_durations: tuple[int, int] = (0, 0),
    splits: tuple[str, ...] = ("train", "validation", "test"),
    limit_per_split: int | None = None,
    project_root: str | Path = PROJECT_ROOT,
) -> dict:
    """Prepare one target-law instance per selected graph representative.

    Save policy observations, calibration arrays, and hidden provenance in
    separate files. Never overwrite differing data or create new graph splits.
    A limit selects a reproducible pilot subset; None prepares every graph.
    """
    root = Path(project_root).resolve()
    graph_path, destination = _project_path(graph_manifest_path, root), _project_path(output_dir, root)
    if destination == root or destination.is_relative_to(root / "data/occidata/graphs"):
        raise ValueError("Instance outputs require a separate folder outside source graphs")
    seed = nonnegative_integer(seed, "seed")
    calibration_size = nonnegative_integer(calibration_size, "calibration_size", minimum=1)
    if not splits or len(set(splits)) != len(splits) or any(split not in PROFILES_BY_SPLIT for split in splits):
        raise ValueError("splits must contain distinct train/validation/test names")
    if limit_per_split is not None:
        limit_per_split = nonnegative_integer(limit_per_split, "limit_per_split", minimum=1)
    workers = dict(DEFAULT_WORKERS_BY_SIZE if workers_by_size is None else workers_by_size)
    workers = {nonnegative_integer(size, "job count", minimum=2):
               nonnegative_integer(count, "worker count", minimum=1) for size, count in workers.items()}
    if len(nominal_range) != 2:
        raise ValueError("nominal_range must contain two bounds")
    low, high = (nonnegative_integer(p, "nominal bound") for p in nominal_range)
    if low > high or high > 2**53 - 1:
        raise ValueError("Invalid nominal duration range")
    if len(dummy_durations) != 2:
        raise ValueError("dummy_durations must contain source and sink durations")
    dummies = tuple(nonnegative_integer(p, "dummy duration") for p in dummy_durations)
    if max(dummies) > 2**53 - 1:
        raise ValueError("Dummy durations exceed exact float64 integer representation")
    graph_records, graph_hash = _read_graph_index(graph_path)
    selected, seen = [], Counter()
    for record in graph_records:
        split = record["split"]
        if split not in splits or (limit_per_split is not None and seen[split] >= limit_per_split):
            continue
        if record["n_jobs"] not in workers:
            raise ValueError(f"No explicit worker count for graph size {record['n_jobs']}")
        selected.append(record)
        seen[split] += 1
    if not selected:
        raise ValueError("No graph representatives match the requested selection")
    settings = {
        "seed": seed, "workers_by_size": {str(size): count for size, count in sorted(workers.items())},
        "calibration_size": calibration_size, "nominal_range": [low, high],
        "dummy_durations": list(dummies),
        "splits": list(splits), "limit_per_split": limit_per_split,
    }
    index_path = destination / "instance_manifest.json"
    if index_path.exists():
        previous = json.loads(index_path.read_bytes())
        if (previous.get("observation_version") != OBSERVATION_VERSION
                or previous.get("settings") != settings or previous.get("graph_manifest_sha256") != graph_hash):
            raise FileExistsError("Instance dataset already exists with a different configuration or graph manifest")
    rows, profiles = [], Counter()
    for graph_record in selected:
        observed, hidden = build_stochastic_instance(
            graph_record, workers[graph_record["n_jobs"]], seed=seed,
            calibration_size=calibration_size, nominal_range=(low, high), dummy_durations=dummies, project_root=root,
        )
        buffer = io.BytesIO()
        np.save(buffer, observed.calibration_samples, allow_pickle=False)
        payloads = {"observable.json": _json_bytes(observed.to_dict()), "calibration.npy": buffer.getvalue(),
                    "hidden.json": _json_bytes(hidden.to_dict())}
        artifacts = {}
        for name, payload in payloads.items():
            path = destination / "instances" / observed.instance_id / name
            if not path.resolve().is_relative_to(destination):
                raise ValueError("Instance artifact resolves outside its dataset folder")
            _write_new_or_identical(path, payload)
            artifacts[name] = {"path": path.relative_to(destination).as_posix(),
                               "sha256": hashlib.sha256(payload).hexdigest()}
        rows.append({"instance_id": observed.instance_id, "graph_fingerprint": observed.graph_fingerprint,
                     "split": observed.split, "graph_path": graph_record["path"],
                     "n_jobs": graph_record["n_jobs"], "n_workers": workers[graph_record["n_jobs"]],
                     "artifacts": artifacts})
        profiles[f"{hidden.sampler.sigma_ratio},{hidden.sampler.beta_ratio}"] += 1
    manifest = {
        "schema_version": 1, "observation_version": OBSERVATION_VERSION, "numpy_version": np.__version__,
        "graph_manifest_path": graph_path.relative_to(root).as_posix(), "graph_manifest_sha256": graph_hash,
        "settings": settings, "summary": {"instances": len(rows),
            "split_counts": {split: seen[split] for split in PROFILES_BY_SPLIT}, "profile_counts": dict(sorted(profiles.items()))},
        "records": rows,
    }
    _write_new_or_identical(index_path, _json_bytes(manifest))
    return manifest


def load_prepared_instance(
    dataset_manifest_path: str | Path, instance_id: str, *, project_root: str | Path = PROJECT_ROOT
):
    """Return (observable, hidden) after artifact/source/provenance verification.

    Pass only observable.problem or its actor graph to learned models. This
    function is for the runner, which also owns the hidden execution source.
    """
    root = Path(project_root).resolve()
    index_path = _project_path(dataset_manifest_path, root)
    data = json.loads(index_path.read_bytes())
    if data.get("schema_version") != 1 or data.get("observation_version") != OBSERVATION_VERSION:
        raise ValueError("Unsupported instance dataset schema")
    graph_path = _project_path(data["graph_manifest_path"], root)
    graph_records, graph_hash = _read_graph_index(graph_path)
    if graph_hash != data["graph_manifest_sha256"]:
        raise ValueError("Graph manifest changed since instance preparation")
    matches = [record for record in data["records"] if record["instance_id"] == instance_id]
    if len(matches) != 1:
        raise ValueError("Instance ID must identify exactly one dataset record")
    row = matches[0]
    if set(row["artifacts"]) != {"observable.json", "calibration.npy", "hidden.json"}:
        raise ValueError("Incomplete instance artifact metadata")
    payloads = {}
    for name, artifact in row["artifacts"].items():
        path = (index_path.parent / artifact["path"]).resolve()
        if not path.is_relative_to(index_path.parent):
            raise ValueError("Artifact path escapes its dataset folder")
        payload = path.read_bytes()
        if hashlib.sha256(payload).hexdigest() != artifact["sha256"]:
            raise ValueError(f"Instance artifact checksum mismatch: {name}")
        payloads[name] = payload
    observed_data, hidden_data = json.loads(payloads["observable.json"]), json.loads(payloads["hidden.json"])
    graph_record = hidden_data["provenance"]["graph_record"]
    authoritative = next((record for record in graph_records if record["path"] == row["graph_path"]), None)
    if graph_record != authoritative or row["split"] != graph_record["split"]:
        raise ValueError("Instance does not inherit its authoritative graph split/provenance")
    calibration = np.load(io.BytesIO(payloads["calibration.npy"]), allow_pickle=False)
    observed, hidden = restore_stochastic_instance(observed_data, calibration, hidden_data, project_root=root)
    if (observed.instance_id != row["instance_id"] or observed.graph_fingerprint != row["graph_fingerprint"]
            or observed.problem.n_workers != row["n_workers"] or observed.problem.n_jobs != row["n_jobs"]):
        raise ValueError("Instance index metadata disagrees with its artifacts")
    return observed, hidden
