"""Small development diagnostics and evidence-backed lock regression tests."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import torch

from srl.cpaior.cohort import _publish_json
from srl.cpaior.fixed_order_fixture import fixture_inputs
from srl.cpaior.manifest import load_manifest
from srl.cpaior.pilot import ROUTES, build_lock, diagnostic_g, fixed_prefix_search, verify_lock
from srl.cpaior.runner import ADAPTIVE, inventory
from srl.cpaior.runner_fixture import inputs
from srl.cpaior.history import EmpiricalHistory


class PilotTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)

    def test_exact_buffer_diagnostic_and_fixed_prefix_methods(self):
        project, history, parent, _ = fixture_inputs()
        report = diagnostic_g(project, history, parent.plan, scenarios=10, exact=True)
        self.assertEqual(report["reference_scenarios"], 2)
        self.assertEqual(len(report["replicates"]), 3)
        self.assertGreater(len(report["plan_hashes"]), 1)
        self.assertTrue(all(row["selection_regret"] >= 0 for row in report["replicates"]))
        fixture, source, manifest = inputs()
        from srl.cpaior.protocol import ObservationPrefix

        prefix = ObservationPrefix.start(fixture.project, source.observation(1))
        history = EmpiricalHistory.from_prefix(fixture.project, prefix)
        search = fixed_prefix_search(fixture.project, history, manifest, "fixture", 0.02)
        self.assertNotEqual(search["selection_bank_id"], search["search_bank_id"])
        self.assertEqual(set(search["methods"]), {"fixed_policy", "direct", "ppo"})
        self.assertTrue(all(row["candidate_count"] >= 1 for row in search["methods"].values()))

    def test_lock_rejects_missing_evidence_and_mismatched_run(self):
        manifest = load_manifest()
        with self.assertRaisesRegex(ValueError, "completed cluster"):
            build_lock(manifest, [], episodes=20)
        with self.assertRaisesRegex(ValueError, "learner cap"):
            build_lock(manifest, [], episodes=501)
        with self.assertRaisesRegex(ValueError, "require a protocol lock"):
            verify_lock(None, manifest, 20, inventory(manifest)[0])
        with TemporaryDirectory() as directory:
            root = Path(directory)
            paths = []
            for stage, partition in ROUTES.items():
                data = {}
                if stage == "timing-cpu":
                    data = {"final_bank_rows": 1_000_000, "scoring_seconds_per_unique_plan": 2,
                            "frozen_inference_seconds": 0.1,
                            "cp": {name: {"native": {"solve_status": "Mock"}, "seconds": 1}
                                   for name in ("det", "lex", "reconstruction", "relocation")}}
                if stage == "timing-cuda":
                    data = {method: {"episodes": 2, "timing": {"collection": 1, "monitoring": 0.1},
                                     "inference_seconds": 0.1, "td_horizon": 5} for method in ADAPTIVE}
                path = root / f"{stage}.json"
                _publish_json(path, {"stage": stage, "split": "development", "productive_jobs": 400,
                                     "case_id": "mock-dev", "prefix_id": "mock-prefix",
                                     "job": {"job_id": "mock-job", "partition": partition},
                                     "data": data})
                paths.append(path)
            lock = build_lock(manifest, paths, episodes=20)
            self.assertEqual(lock["forecast"]["total_episodes"], 2400)
            lock_path = root / "lock.json"
            _publish_json(lock_path, lock)
            verify_lock(lock_path, manifest, 20, inventory(manifest)[0])
            with self.assertRaisesRegex(ValueError, "locked protocol"):
                verify_lock(lock_path, manifest, 21, inventory(manifest)[0])
