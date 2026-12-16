"""Create an additions-only scratch bundle; existing experiments are prerequisites."""

import argparse
import json
from pathlib import Path
import zipfile

from rl.graph_dataset import PROJECT_ROOT
from rl.training_checkpoint import _atomic_new
from srl.large_scale_coaml.common import implementations as shared_implementations, file_hash, load_config
from srl.large_scale_scratch_b.common import NAMESPACE


def prepare(*, output=None, create=False):
    paths = [*sorted((PROJECT_ROOT/"srl/large_scale_scratch_b").glob("*.py")),
        PROJECT_ROOT/"srl/configs/large_scale_scratch_b/seed0.json",
        *[PROJECT_ROOT/name for name in ("srl/cluster/large_scale_scratch_b.sh",
            "srl/cluster/submit_large_scale_scratch_b.sh", "srl/prepare_large_scale_scratch_b_bundle.py",
            "srl/install_large_scale_scratch_b_bundle.py", "srl/cluster/install_large_scale_scratch_b.ps1", "tests/test_large_scale_scratch_b.py",
            "md_files/large_scale_scratch_b.md")]]
    config = load_config()
    required = {**shared_implementations(), **{name: file_hash(PROJECT_ROOT/name) for name in
        ("srl/configs/large_scale_coaml/main.json", config.checkpoint, config.source_manifest)}}
    manifest = {"format": "scratch-b-seed0-addon-v1", "files": {
        path.relative_to(PROJECT_ROOT).as_posix(): file_hash(path) for path in paths},
        "required_shared_sha256": required, "scope": "new scratch files only; no shared artifacts included"}
    result = {"files": len(paths), "bytes": sum(p.stat().st_size for p in paths), "manifest": manifest,
        "archive_created": False}
    if create:
        if output is None:
            raise ValueError("--create requires --output")
        target = (PROJECT_ROOT/output).resolve()
        if not target.is_relative_to(PROJECT_ROOT/NAMESPACE/"transfers"):
            raise ValueError("Write archives only inside the scratch transfers namespace")
        def write(path):
            with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as archive:
                for source in paths:
                    archive.write(source, source.relative_to(PROJECT_ROOT).as_posix())
                    if file_hash(source) != manifest["files"][source.relative_to(PROJECT_ROOT).as_posix()]:
                        raise ValueError("Source changed during packaging")
                archive.writestr("scratch_b_transfer_manifest.json", json.dumps(manifest, sort_keys=True, indent=2))
        _atomic_new(target, write)
        checksum = file_hash(target)
        checksum_path = target.with_name(target.name+".sha256")
        _atomic_new(checksum_path, lambda p: p.write_text(f"{checksum}  {target.name}\n", encoding="ascii"))
        result.update(archive_created=True, archive=str(target), archive_sha256=checksum,
            checksum_file=str(checksum_path))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--create", action="store_true")
    parser.add_argument("--output")
    args = parser.parse_args()
    print(json.dumps(prepare(output=args.output, create=args.create), indent=2))
