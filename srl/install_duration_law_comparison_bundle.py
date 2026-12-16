"""Standalone stdlib installer: validate everything before adding new files."""

import argparse
import hashlib
import json
from pathlib import Path


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def contained(root, name):
    root = Path(root).resolve()
    path = (root / name).resolve()
    if Path(name).is_absolute() or ".." in Path(name).parts or not path.is_relative_to(root):
        raise ValueError(f"Transfer path escapes root: {name}")
    return path


def install(root, bundle_root):
    root, bundle_root = Path(root).resolve(), Path(bundle_root).resolve()
    manifest_path = bundle_root / "duration_law_transfer_manifest.json"
    manifest = json.loads(manifest_path.read_bytes())
    if manifest["format"] != "duration-law-addon-v1":
        raise ValueError("Unsupported duration-law transfer format")
    prefixes = ("srl/duration_law_comparison/", "srl/configs/duration_law_comparison/")
    exact = {"srl/cluster/duration_law_comparison.sh", "srl/cluster/submit_duration_law_comparison.sh",
             "srl/prepare_duration_law_comparison_bundle.py", "srl/install_duration_law_comparison_bundle.py",
             "tests/test_duration_law_comparison.py", "md_files/duration_law_comparison.md"}
    for name, expected in manifest["required_shared_sha256"].items():
        path = contained(root, name)
        if not path.is_file() or sha(path) != expected:
            raise ValueError(f"Required shared file differs/missing; no files installed: {name}")
    for name, expected in manifest["files"].items():
        if not name.startswith(prefixes) and name not in exact:
            raise ValueError(f"Unapproved addition: {name}")
        source, target = contained(bundle_root, name), contained(root, name)
        if sha(source) != expected:
            raise ValueError(f"Bundle checksum differs: {name}")
        if target.exists() and (not target.is_file() or sha(target) != expected):
            raise FileExistsError(f"Refusing to overwrite existing file: {name}")
    added = 0
    for name in manifest["files"]:
        source, target = contained(bundle_root, name), contained(root, name)
        if not target.exists():
            target.parent.mkdir(parents=True, exist_ok=True)
            with target.open("xb") as handle:
                handle.write(source.read_bytes())
            added += 1
    record = root / "data/structured_rl/duration_law_comparison/transfers" / f"install_{sha(manifest_path)[:12]}.json"
    record.parent.mkdir(parents=True, exist_ok=True)
    if not record.exists():
        with record.open("xb") as handle:
            handle.write(manifest_path.read_bytes())
    return {"installed": True, "added_files": added, "verified_files": len(manifest["files"]),
            "shared_files_modified": 0, "manifest": str(record)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True)
    parser.add_argument("--bundle-root", default=str(Path(__file__).resolve().parent.parent))
    args = parser.parse_args()
    print(json.dumps(install(args.root, args.bundle_root), indent=2))
