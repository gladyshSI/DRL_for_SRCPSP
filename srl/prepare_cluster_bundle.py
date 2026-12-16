"""Package untracked SRL code and required data independently of Git; dry run by default."""

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import tempfile
from uuid import uuid4
import zipfile


PROJECT_ROOT = Path(__file__).resolve().parents[1]
_SOURCE_DIRS = ("rl", "srl", "lib", "gnn_models", "engines", "dataset_generators", "experiments", "cp_models", "tests", "md_files")
_APPROVED = ("data/occidata/graphs/parsedPSPLib", "data/occidata/graphs/FasterGeneratedGraphs/200_notDummyVertices-80",
             "data/occidata/graphs/FasterGeneratedGraphs/400_notDummyVertices-80")


def _inside(path, root):
    path = Path(path)
    path = (path if path.is_absolute() else root / path).resolve()
    if not path.is_relative_to(root):
        raise ValueError("Transfer paths must remain inside the project")
    return path


def _sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024*1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def transfer_files(root, dataset_manifest_path, checkpoint_path):
    files = set()
    for directory in _SOURCE_DIRS:
        for path in (root / directory).rglob("*"):
            if path.is_file() and "__pycache__" not in path.parts and path.suffix in (".py", ".json", ".sh", ".md"):
                files.add(_inside(path, root))
    files.update(root.glob("requirements*.txt"))
    files.add(_inside(checkpoint_path, root))
    index_path = _inside(dataset_manifest_path, root)
    manifest = json.loads(index_path.read_bytes())
    graph_path = _inside(manifest["graph_manifest_path"], root)
    if _sha(graph_path) != manifest["graph_manifest_sha256"]:
        raise ValueError("Graph manifest checksum mismatch")
    files.update((index_path, graph_path))
    for row in json.loads(graph_path.read_bytes())["records"]:
        if row["status"] == "excluded":
            continue
        path = _inside(row["path"], root)
        if not any(path.is_relative_to(root / directory) for directory in _APPROVED):
            raise ValueError("Graph is outside the approved source folders")
        files.add(path)
    for row in manifest["records"]:
        if set(row["artifacts"]) != {"observable.json", "calibration.npy", "hidden.json"}:
            raise ValueError("Incomplete instance artifact set")
        for artifact in row["artifacts"].values():
            path = _inside(index_path.parent / artifact["path"], root)
            if not path.is_relative_to(index_path.parent):
                raise ValueError("Instance artifact escapes its dataset directory")
            files.add(path)
    for path in files:
        if not path.is_file():
            raise FileNotFoundError(path)
    return tuple(sorted(files))


def main(output_path=None, *, dry_run=True, project_root=PROJECT_ROOT,
         dataset_manifest_path="data/structured_rl/stochastic_instances_v2/instance_manifest.json",
         checkpoint_path="checkpoints/SimpleLinkValuePredictor_Coaml.pth"):
    root = Path(project_root).resolve()
    files = transfer_files(root, dataset_manifest_path, checkpoint_path)
    summary = {"stage": "transfer_dry_run" if dry_run else "transfer_bundle", "files": len(files),
               "uncompressed_bytes": sum(path.stat().st_size for path in files),
               "paths": [path.relative_to(root).as_posix() for path in files]}
    if dry_run:
        return summary
    if output_path is None:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")+"_"+uuid4().hex[:8]
        output_path = f"data/structured_rl/transfers/srl_{stamp}.zip"
    output = _inside(output_path, root)
    if output.exists() or output in files:
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".srl_transfer_", dir=output.parent) as directory:
        stage = Path(directory) / "bundle.zip"
        metadata = {"schema_version": 1, "files": []}
        with zipfile.ZipFile(stage, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=1) as archive:
            for path in files:
                name = path.relative_to(root).as_posix()
                digest = _sha(path)
                archive.write(path, name)
                if _sha(path) != digest:
                    raise ValueError(f"Input changed during transfer packaging: {name}")
                metadata["files"].append({"path": name, "sha256": digest})
            archive.writestr("cluster_transfer_manifest.json", json.dumps(metadata, sort_keys=True))
        with stage.open("r+b") as handle:
            os.fsync(handle.fileno())
        if os.name == "nt":
            os.rename(stage, output)
        else:
            os.link(stage, output)
    return {**summary, "archive": str(output)}


def verify_transfer(project_root=PROJECT_ROOT):
    root = Path(project_root).resolve()
    manifest = json.loads((root / "cluster_transfer_manifest.json").read_bytes())
    if manifest.get("schema_version") != 1:
        raise ValueError("Unsupported transfer manifest")
    for row in manifest["files"]:
        if _sha(_inside(row["path"], root)) != row["sha256"]:
            raise ValueError(f"Transferred file checksum mismatch: {row['path']}")
    return {"stage": "transfer_verified", "files": len(manifest["files"])}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output")
    parser.add_argument("--create", action="store_true")
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    print(json.dumps(verify_transfer() if args.verify else main(args.output, dry_run=not args.create), indent=2))
