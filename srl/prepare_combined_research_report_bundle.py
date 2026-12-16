"""Package the additive combined-report generator; no experiments or datasets copied."""

import argparse
import hashlib
import json
from pathlib import Path
import zipfile

from srl.combined_research.inputs import EVALUATION_CODE, file_hash


ROOT = Path(__file__).resolve().parents[1]
EXACT_FILES = (
    "srl/combined_research_report.py", "srl/prepare_combined_research_report_bundle.py",
    "srl/install_combined_research_report_bundle.py", "srl/cluster/combined_research_report.sh",
    "srl/cluster/install_combined_research_report.ps1", "tests/test_combined_research_report.py",
    "md_files/combined_research_report.md")


def prepare(*, root=ROOT, create=False, output="data/structured_rl/combined_research_report/transfers/combined_research_report_addon.zip"):
    root = Path(root).resolve()
    paths = [*(root/"srl/combined_research").glob("*.py"), *(root/p for p in EXACT_FILES)]
    shared = set(EVALUATION_CODE) | {"rl/training_checkpoint.py", "srl/large_scale_coaml/common.py", "srl/large_scale_coaml/data.py"}
    manifest = {"format": "combined-research-report-addon-v1", "files": {
        p.relative_to(root).as_posix(): file_hash(p) for p in sorted(paths)},
        "required_shared_sha256": {name: file_hash(root/name) for name in sorted(shared)}}
    result = {"files": len(paths), "bytes": sum(p.stat().st_size for p in paths), "archive_created": False}
    if not create:
        return result
    destination = (root/output).resolve()
    if not destination.is_relative_to(root/"data/structured_rl/combined_research_report/transfers"):
        raise ValueError("Use the combined-report transfers namespace")
    if destination.exists() or destination.with_name(destination.name+".sha256").exists():
        raise FileExistsError(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    # Archive is published only after every source has been checked a second time.
    import tempfile
    import os
    descriptor, temporary = tempfile.mkstemp(prefix=".combined_bundle_", dir=destination.parent)
    os.close(descriptor)
    try:
        with zipfile.ZipFile(temporary, "w", zipfile.ZIP_DEFLATED) as archive:
            for name, expected in manifest["files"].items():
                data = (root/name).read_bytes()
                if hashlib.sha256(data).hexdigest() != expected:
                    raise ValueError(f"Source changed while packaging: {name}")
                archive.writestr(name, data)
            archive.writestr("combined_report_transfer_manifest.json", json.dumps(manifest, sort_keys=True, indent=2))
        if os.name == "nt":
            os.rename(temporary, destination)
        else:
            os.link(temporary, destination)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)
    sha = file_hash(destination)
    sidecar = destination.with_name(destination.name+".sha256")
    with sidecar.open("x", encoding="ascii", newline="\n") as handle:
        handle.write(f"{sha}  {destination.name}\n")
    return {**result, "archive_created": True, "archive": str(destination), "sha256": sha, "checksum_file": str(sidecar)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--create", action="store_true")
    parser.add_argument("--output", default="data/structured_rl/combined_research_report/transfers/combined_research_report_addon.zip")
    args = parser.parse_args()
    print(json.dumps(prepare(create=args.create, output=args.output), indent=2))
