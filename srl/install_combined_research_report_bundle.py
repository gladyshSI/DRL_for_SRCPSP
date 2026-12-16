"""Standalone additions-only installer; reject all shared/destination mismatches."""

import argparse
import hashlib
import json
from pathlib import Path


EXACT = {"srl/combined_research_report.py", "srl/prepare_combined_research_report_bundle.py",
    "srl/install_combined_research_report_bundle.py", "srl/cluster/combined_research_report.sh",
    "srl/cluster/install_combined_research_report.ps1", "tests/test_combined_research_report.py",
    "md_files/combined_research_report.md"}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def inside(root, name):
    value = Path(name)
    path = (root/value).resolve()
    if value.is_absolute() or ".." in value.parts or not path.is_relative_to(root):
        raise ValueError(f"Bundle path escapes root: {name}")
    return path


def install(root, bundle_root):
    root, bundle_root = Path(root).resolve(), Path(bundle_root).resolve()
    manifest_path = bundle_root/"combined_report_transfer_manifest.json"
    manifest = json.loads(manifest_path.read_bytes())
    if manifest["format"] != "combined-research-report-addon-v1":
        raise ValueError("Unsupported combined-report bundle")
    for name, expected in manifest["required_shared_sha256"].items():
        if sha(inside(root, name)) != expected:
            raise ValueError(f"Shared code differs; no files installed: {name}")
    for name, expected in manifest["files"].items():
        if name not in EXACT and not (name.startswith("srl/combined_research/") and Path(name).suffix == ".py"):
            raise ValueError(f"Unapproved destination: {name}")
        source, target = inside(bundle_root, name), inside(root, name)
        if sha(source) != expected:
            raise ValueError(f"Payload checksum differs: {name}")
        if target.exists() and (not target.is_file() or sha(target) != expected):
            raise FileExistsError(f"Refusing to overwrite existing code: {name}")
    added = 0
    for name in manifest["files"]:
        target = inside(root, name)
        if not target.exists():
            target.parent.mkdir(parents=True, exist_ok=True)
            with target.open("xb") as handle:
                handle.write(inside(bundle_root, name).read_bytes())
            added += 1
    receipt = root/"data/structured_rl/combined_research_report/transfers"/("install_"+sha(manifest_path)[:16]+".json")
    receipt.parent.mkdir(parents=True, exist_ok=True)
    if not receipt.exists():
        with receipt.open("xb") as handle:
            handle.write(manifest_path.read_bytes())
    return {"installed": True, "added_files": added, "shared_files_modified": 0}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True)
    parser.add_argument("--bundle-root", required=True)
    args = parser.parse_args()
    print(json.dumps(install(args.root, args.bundle_root), indent=2))
