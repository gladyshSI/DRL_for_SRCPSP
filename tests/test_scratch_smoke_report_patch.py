"""The cluster patch must reject unknown code, preserve backups, and be repeatable."""

import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from srl.install_scratch_smoke_report_patch import ORIGINAL_SHA256, install, replace_file


class SmokeReportPatchTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root, self.bundle = Path(temporary.name)/"root", Path(temporary.name)/"bundle"
        self.names = list(ORIGINAL_SHA256)
        self.originals = {name: ("old "+name).encode() for name in self.names}
        self.new = {name: ("new "+name).encode() for name in self.names}
        old_hashes = {name: hashlib.sha256(data).hexdigest() for name, data in self.originals.items()}
        self.manifest = {"format": "scratch-smoke-report-fix-v1", "files": {
            name: hashlib.sha256(data).hexdigest() for name, data in self.new.items()}}
        patcher = patch.dict(ORIGINAL_SHA256, old_hashes)
        patcher.start()
        self.addCleanup(patcher.stop)
        for name in self.names:
            for base, data in ((self.root, self.originals[name]), (self.bundle, self.new[name])):
                target = base/name
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(data)
        (self.bundle/"scratch_smoke_report_patch.json").write_text(json.dumps(self.manifest))
        (self.root/"shared.txt").write_bytes(b"unchanged")

    def test_patch_backs_up_both_files_and_is_idempotent(self):
        result = install(self.root, self.bundle)
        self.assertEqual(result["patched_files"], 2)
        for name in self.names:
            self.assertEqual((self.root/name).read_bytes(), self.new[name])
            self.assertEqual((Path(result["backup"])/name).read_bytes(), self.originals[name])
        self.assertEqual((self.root/"shared.txt").read_bytes(), b"unchanged")
        self.assertEqual(install(self.root, self.bundle), {"patched_files": 0, "already_installed": True})

    def test_unknown_second_file_prevents_any_replacement(self):
        (self.root/self.names[1]).write_bytes(b"unexpected version")
        with self.assertRaisesRegex(ValueError, "Unexpected cluster version"):
            install(self.root, self.bundle)
        self.assertEqual((self.root/self.names[0]).read_bytes(), self.originals[self.names[0]])
        self.assertFalse((self.root/"data").exists())

    def test_corrupt_payload_prevents_any_replacement(self):
        (self.bundle/self.names[1]).write_bytes(b"corrupt")
        with self.assertRaisesRegex(ValueError, "payload hash differs"):
            install(self.root, self.bundle)
        self.assertEqual((self.root/self.names[0]).read_bytes(), self.originals[self.names[0]])

    def test_write_failure_restores_previously_replaced_file(self):
        def failing_replace(path, data):
            if path == self.root/self.names[1] and data == self.new[self.names[1]]:
                raise OSError("simulated write failure")
            replace_file(path, data)
        with patch("srl.install_scratch_smoke_report_patch.replace_file", side_effect=failing_replace), \
                self.assertRaisesRegex(OSError, "simulated"):
            install(self.root, self.bundle)
        for name in self.names:
            self.assertEqual((self.root/name).read_bytes(), self.originals[name])


if __name__ == "__main__":
    unittest.main()
