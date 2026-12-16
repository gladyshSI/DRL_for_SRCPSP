"""Standalone stdlib-only installer: add new files, never overwrite cluster files."""

import argparse
import hashlib
import json
from pathlib import Path


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def contained(root, name):
    path = (root/name).resolve()
    if not path.is_relative_to(root) or Path(name).is_absolute() or ".." in Path(name).parts:
        raise ValueError(f"Bundle path escapes its root: {name}")
    return path


def install(root, bundle_root):
    root, bundle_root = Path(root).resolve(), Path(bundle_root).resolve()
    manifest_path = bundle_root/"cp_comparison_transfer_manifest.json"
    manifest = json.loads(manifest_path.read_bytes())
    if manifest["format"] != "cp-comparison-addon-v1":
        raise ValueError("Unsupported CP comparison bundle")
    allowed = ("srl/cplex_scratch_comparison/", "srl/configs/cplex_scratch_comparison/")
    exact = {"srl/cluster/cplex_scratch_comparison.sh", "srl/cluster/submit_cplex_scratch_comparison.sh",
        "srl/prepare_cplex_scratch_comparison_bundle.py", "srl/install_cplex_scratch_comparison_bundle.py",
        "tests/test_cplex_scratch_comparison.py", "md_files/cplex_scratch_comparison.md"}
    for name, expected in manifest["required_shared_sha256"].items():
        target = contained(root, name)
        if not target.is_file() or sha(target) != expected:
            raise ValueError(f"Shared input differs or is missing; no files installed: {name}")
    for name, expected in manifest["files"].items():
        if not name.startswith(allowed) and name not in exact:
            raise ValueError(f"Bundle contains an unapproved destination: {name}")
        source, target = contained(bundle_root, name), contained(root, name)
        if sha(source) != expected:
            raise ValueError(f"Bundle file hash differs: {name}")
        if target.exists() and (not target.is_file() or sha(target) != expected):
            raise FileExistsError(f"Refusing to overwrite an existing cluster file: {name}")
    added = 0
    for name in manifest["files"]:
        source, target = contained(bundle_root, name), contained(root, name)
        if not target.exists():
            target.parent.mkdir(parents=True, exist_ok=True)
            with target.open("xb") as handle:
                handle.write(source.read_bytes())
            added += 1
    destination = root/"data/structured_rl/cplex_scratch_comparison/transfers"/f"install_{sha(manifest_path)[:12]}.json"
    destination.parent.mkdir(parents=True, exist_ok=True)
    if not destination.exists():
        with destination.open("xb") as handle:
            handle.write(manifest_path.read_bytes())
    return {"installed": True, "added_files": added, "verified_files": len(manifest["files"]),
        "shared_files_modified": 0, "manifest": str(destination)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True)
    parser.add_argument("--bundle-root", default=str(Path(__file__).resolve().parent.parent))
    args = parser.parse_args()
    print(json.dumps(install(args.root, args.bundle_root), indent=2))
