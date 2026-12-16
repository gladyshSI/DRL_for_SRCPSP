"""Additions-only transfer: no previous experiment files are overwritten."""

import argparse
import json
from pathlib import Path
import zipfile

from rl.graph_dataset import PROJECT_ROOT
from rl.training_checkpoint import _atomic_new
from srl.large_scale_scratch.common import implementations as shared_implementations
from srl.large_scale_coaml.common import load_config, file_hash
from srl.cplex_scratch_comparison.common import NAMESPACE


def prepare(*, create=False, output=None):
    paths = [p for p in sorted((PROJECT_ROOT/"srl/cplex_scratch_comparison").glob("*"))
        if p.is_file() and p.suffix in (".py", ".txt")]
    paths += [PROJECT_ROOT/p for p in ("srl/configs/cplex_scratch_comparison/main.json",
        "srl/cluster/cplex_scratch_comparison.sh", "srl/cluster/submit_cplex_scratch_comparison.sh",
        "srl/prepare_cplex_scratch_comparison_bundle.py", "srl/install_cplex_scratch_comparison_bundle.py",
        "tests/test_cplex_scratch_comparison.py", "md_files/cplex_scratch_comparison.md")]
    cfg = load_config()
    shared = {**shared_implementations(), **{p: file_hash(PROJECT_ROOT/p) for p in
        ("srl/configs/large_scale_coaml/main.json", "srl/configs/large_scale_scratch/seed0.json",
         cfg.checkpoint, cfg.source_manifest)}}
    manifest = {"format": "cp-comparison-addon-v1", "files": {
        p.relative_to(PROJECT_ROOT).as_posix(): file_hash(p) for p in paths}, "required_shared_sha256": shared}
    result = {"files": len(paths), "bytes": sum(p.stat().st_size for p in paths), "manifest": manifest, "archive_created": False}
    if create:
        if output is None:
            raise ValueError("--create requires --output")
        destination = (PROJECT_ROOT/output).resolve()
        if not destination.is_relative_to(PROJECT_ROOT/NAMESPACE/"transfers"):
            raise ValueError("Use this experiment's transfer namespace")
        def write(path):
            with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as archive:
                for p in paths:
                    name = p.relative_to(PROJECT_ROOT).as_posix()
                    archive.write(p, name)
                    if file_hash(p) != manifest["files"][name]:
                        raise ValueError("Source changed during packaging")
                archive.writestr("cp_comparison_transfer_manifest.json", json.dumps(manifest, sort_keys=True, indent=2))
        _atomic_new(destination, write)
        checksum = file_hash(destination)
        checksum_path = destination.with_name(destination.name+".sha256")
        _atomic_new(checksum_path, lambda p: p.write_text(f"{checksum}  {destination.name}\n", encoding="ascii"))
        result.update(archive_created=True, archive=str(destination), archive_sha256=checksum,
            checksum_file=str(checksum_path))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--create", action="store_true")
    parser.add_argument("--output")
    args = parser.parse_args()
    print(json.dumps(prepare(create=args.create, output=args.output), indent=2))
