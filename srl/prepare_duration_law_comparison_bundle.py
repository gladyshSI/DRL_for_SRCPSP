"""Inventory or create a checksummed additions-only duration-law transfer bundle."""

import argparse
from pathlib import Path
import zipfile
import json

from rl.graph_dataset import PROJECT_ROOT
from srl.duration_law_comparison.common import (
    DEFAULT_CONFIG, NAMESPACE, atomic_bytes, file_hash, implementations, load_config, project_path, read_json,
)


def bundle_files(root=PROJECT_ROOT):
    root = Path(root)
    paths = list((root / "srl/duration_law_comparison").glob("*.py"))
    paths += list((root / "srl/configs/duration_law_comparison").glob("*.json"))
    paths += [root / name for name in (
        "srl/cluster/duration_law_comparison.sh", "srl/cluster/submit_duration_law_comparison.sh",
        "srl/prepare_duration_law_comparison_bundle.py", "srl/install_duration_law_comparison_bundle.py",
        "tests/test_duration_law_comparison.py", "md_files/duration_law_comparison.md")]
    return sorted(paths)


def prepare_bundle(*, create=False, output=None, config_path=DEFAULT_CONFIG, root=PROJECT_ROOT):
    root = Path(root)
    config = load_config(config_path, root)
    paths = bundle_files(root)
    new_names = {p.relative_to(root).as_posix() for p in paths}
    shared = {name: sha for name, sha in implementations(root).items() if name not in new_names}
    previous = read_json(project_path(root, config.source_protocol))
    source = read_json(project_path(root, previous["source_config"]))
    manifest_name = source.get("source_manifest", "data/structured_rl/stochastic_instances_v2/instance_manifest.json")
    manifest = read_json(project_path(root, manifest_name))
    for name in (config.checkpoint, config.source_protocol, previous["source_config"], manifest_name,
                 manifest["graph_manifest_path"]):
        shared[name] = file_hash(project_path(root, name))
    transfer = {"format": "duration-law-addon-v1", "files": {
        p.relative_to(root).as_posix(): file_hash(p) for p in paths}, "required_shared_sha256": shared}
    result = {"files": len(paths), "bytes": sum(p.stat().st_size for p in paths), "archive_created": False,
              "required_shared_files": len(shared)}
    if create:
        if output is None:
            raise ValueError("--create requires --output")
        target = project_path(root, output)
        if not target.is_relative_to((root / NAMESPACE / "transfers").resolve()):
            raise ValueError("Bundle must stay in this experiment's transfers namespace")
        import io
        payload = io.BytesIO()
        with zipfile.ZipFile(payload, "w", zipfile.ZIP_DEFLATED) as archive:
            for path in paths:
                name = path.relative_to(root).as_posix()
                archive.write(path, name)
                if file_hash(path) != transfer["files"][name]:
                    raise ValueError("Source changed during packaging")
            archive.writestr("duration_law_transfer_manifest.json", json.dumps(transfer, sort_keys=True, indent=2))
        atomic_bytes(target, payload.getvalue())
        checksum = file_hash(target)
        atomic_bytes(target.with_name(target.name + ".sha256"), f"{checksum}  {target.name}\n".encode("ascii"))
        result.update(archive_created=True, archive=str(target), archive_sha256=checksum)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--create", action="store_true")
    parser.add_argument("--output")
    parser.add_argument("--config", default=DEFAULT_CONFIG)
    args = parser.parse_args()
    print(json.dumps(prepare_bundle(create=args.create, output=args.output, config_path=args.config), indent=2))
