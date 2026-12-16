"""Byte-preserving COAML-200 transfer inventory; archive creation is explicit."""

import argparse
import json
from pathlib import Path
import zipfile

from rl.graph_dataset import PROJECT_ROOT
from rl.training_checkpoint import _atomic_new
from srl.prepare_cluster_bundle import _SOURCE_DIRS
from srl.large_scale_coaml.common import load_config, file_hash, DEFAULT_CONFIG
from srl.large_scale_coaml.data import SelectedDataset
from srl.large_scale_coaml.calibration import calibration_path, load_calibration


def main(config_path=DEFAULT_CONFIG, *, output=None, create=False):
    config = load_config(config_path)
    dataset = SelectedDataset(PROJECT_ROOT/config.directory/"dataset/selection.json")
    constants, _ = load_calibration(config, dataset, require_ready=False)
    source = PROJECT_ROOT/dataset.value["source_manifest"]
    source_value = json.loads(source.read_bytes())
    graph = PROJECT_ROOT/dataset.value["graph_manifest_path"]
    files = {source, graph, dataset.path, PROJECT_ROOT/config.checkpoint, calibration_path(config, dataset)[0]}
    for directory in _SOURCE_DIRS:
        files.update(p for p in (PROJECT_ROOT/directory).rglob("*") if p.is_file() and "__pycache__" not in p.parts
                     and p.suffix in (".py", ".json", ".sh", ".md"))
    files.update(PROJECT_ROOT.glob("requirements*.txt"))
    # Keep the authoritative graph inventory intact; prepared observations are needed only for selected projects.
    files.update(PROJECT_ROOT/row["path"] for row in json.loads(graph.read_bytes())["records"] if row["status"] != "excluded")
    selected = set(dataset.rows)
    for row in source_value["records"]:
        if row["instance_id"] in selected:
            files.update(source.parent/artifact["path"] for artifact in row["artifacts"].values())
    files = sorted(files)
    for path in files:
        if not path.resolve().is_relative_to(PROJECT_ROOT) or not path.is_file():
            raise ValueError(f"Transfer input escapes project or is missing: {path}")
    index = {p.relative_to(PROJECT_ROOT).as_posix(): file_hash(p) for p in files}
    result = {"files": len(files), "uncompressed_bytes": sum(p.stat().st_size for p in files),
        "production_calibration_ready": constants["production_ready"], "dataset_sha256": dataset.sha256,
        "file_sha256": index, "archive_created": False}
    if create:
        if output is None:
            raise ValueError("--create requires a new --output archive path")
        destination = (PROJECT_ROOT/output).resolve()
        if not destination.is_relative_to(PROJECT_ROOT/config.directory/"transfers"):
            raise ValueError("Use this experiment's transfers directory")
        def write(path):
            with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=1) as archive:
                for source_path in files:
                    name = source_path.relative_to(PROJECT_ROOT).as_posix()
                    archive.write(source_path, name)
                    if file_hash(source_path) != index[name]:
                        raise ValueError("Transfer input changed")
                archive.writestr("coaml200_transfer_manifest.json", json.dumps(index, sort_keys=True))
        _atomic_new(destination, write)
        result.update(archive_created=True, archive=str(destination))
    return result


def verify(project_root=PROJECT_ROOT):
    root = Path(project_root).resolve()
    index = json.loads((root/"coaml200_transfer_manifest.json").read_bytes())
    for name, expected in index.items():
        path = (root/name).resolve()
        if not path.is_relative_to(root) or file_hash(path) != expected:
            raise ValueError(f"Transferred bytes differ: {name}")
    return {"verified": True, "files": len(index)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=DEFAULT_CONFIG)
    parser.add_argument("--output")
    parser.add_argument("--create", action="store_true")
    parser.add_argument("--verify", action="store_true")
    arguments = parser.parse_args()
    print(json.dumps(verify() if arguments.verify else
        main(arguments.config, output=arguments.output, create=arguments.create), indent=2))
