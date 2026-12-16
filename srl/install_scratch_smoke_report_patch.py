"""Apply the two-file smoke-report fix after verifying old/new hashes; stdlib only."""

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import tempfile
from uuid import uuid4


ORIGINAL_SHA256 = {
    "srl/large_scale_scratch/reporting.py": "34bdede484802665ffb419cbd2cabf9f0ae4f8028081ad01208ce57d89b22977",
    "srl/large_scale_scratch/__main__.py": "8e31d7f4ac5defabf9e1ef2d68b35c3193f35a08631bffaeab327037b8becb4a",
}


def sha(data):
    return hashlib.sha256(data).hexdigest()


def inside(root, name):
    path = root/name
    if path.is_symlink() or not path.resolve().is_relative_to(root):
        raise ValueError(f"Patch path escapes its root or is a symlink: {name}")
    return path


def replace_file(path, data):
    descriptor, temporary = tempfile.mkstemp(prefix=".smoke_report_patch_", dir=path.parent)
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.chmod(temporary, path.stat().st_mode)
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def install(root, bundle_root):
    root, bundle_root = Path(root).resolve(), Path(bundle_root).resolve()
    manifest = json.loads((bundle_root/"scratch_smoke_report_patch.json").read_bytes())
    if manifest.get("format") != "scratch-smoke-report-fix-v1" or set(manifest["files"]) != set(ORIGINAL_SHA256):
        raise ValueError("Expected exactly the two approved scratch runtime files")
    originals, replacements = {}, {}
    for name, original_sha in ORIGINAL_SHA256.items():
        target, source = inside(root, name), inside(bundle_root, name)
        new = source.read_bytes()
        if sha(new) != manifest["files"][name]:
            raise ValueError(f"Patch payload hash differs: {name}")
        old = target.read_bytes()
        if sha(old) not in (original_sha, sha(new)):
            raise ValueError(f"Unexpected cluster version; no files patched: {name}")
        if old != new:
            originals[name], replacements[name] = old, new
    if not replacements:
        return {"patched_files": 0, "already_installed": True}
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")+"_"+uuid4().hex[:8]
    backup = inside(root, "data/structured_rl/large_scale_scratch/transfers/patch_backups/"+stamp)
    backup.mkdir(parents=True, exist_ok=False)
    for name, data in originals.items():
        destination = backup/name
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(data)
        if sha(destination.read_bytes()) != sha(data):
            raise ValueError(f"Backup verification failed; no files patched: {name}")
    for name, data in originals.items():
        if inside(root, name).read_bytes() != data:
            raise ValueError(f"Cluster file changed during preflight; no files patched: {name}")
    replaced = []
    try:
        for name, data in replacements.items():
            replace_file(inside(root, name), data)
            replaced.append(name)
            if inside(root, name).read_bytes() != data:
                raise ValueError(f"Installed bytes differ: {name}")
    except Exception:
        for name in reversed(replaced):
            replace_file(inside(root, name), originals[name])
        raise
    receipt = {"patched_files": len(replaced), "backup": str(backup), "files": manifest["files"]}
    (backup/"patch_receipt.json").write_text(json.dumps(receipt, indent=2)+"\n", encoding="utf-8")
    return receipt


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True)
    parser.add_argument("--bundle-root", required=True)
    args = parser.parse_args()
    print(json.dumps(install(args.root, args.bundle_root), indent=2))
