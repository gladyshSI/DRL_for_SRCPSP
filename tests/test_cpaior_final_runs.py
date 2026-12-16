"""Deployment audit, Slurm coverage and bounded offline score resume."""

from dataclasses import replace
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from srl.cpaior.final_runs import freeze_deployments, job_tag, read_accounting, reconcile, submit_commands
from srl.cpaior.offline import score_case, scoring_coverage
from srl.cpaior.runner import ADAPTIVE, METHODS, read_json, run_series
from srl.cpaior.runner_fixture import inputs
from srl.cpaior.scoring import ExplicitBank
from tests.test_cpaior_runner import FakeFrozen, FakeLearner


class FinalRunsTests(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.fixture, self.source, manifest = inputs()
        self.manifest = replace(manifest, held_out_scenarios=2)
        self.task = {"case_id": "development-case", "graph_id": self.fixture.project.project_id,
                     "series_id": self.source.series, "replicate": 0, "learner_seed": 0}
        self.projects = {self.fixture.project.project_id: self.fixture.project}
        self.runs = self.root / "runs"
        self.journal = self.runs / self.source.series / "seed-0"
        self.protocol_hash = "fixture-protocol"
        self.lock = self.root / "deployment.json"
        self.offline = self.root / "offline"

    def collect(self):
        native = {"stop_cause": "SearchStoppedByLimit", "is_solution": False}

        def plot(folder, *args, **kwargs):
            (folder / "episodes.png").write_bytes(b"fixture plot")

        with (patch("srl.cpaior.baselines._solve_model", return_value=(None, native, "no_incumbent")),
              patch("srl.cpaior.fixed_order_cp._solve_model", return_value=(None, native, "no_incumbent")),
              patch("srl.cpaior.runner.write_episode_plot", side_effect=plot)):
            run_series(self.fixture.project, self.source, self.manifest, case_id=self.task["case_id"],
                       series_id=self.source.series, learner_seed=0, episodes=1, output=self.journal,
                       learner_factory=FakeLearner, frozen_factory=FakeFrozen)

    def audit(self, **kwargs):
        return reconcile(self.manifest, [self.task], self.projects, self.runs, 1, **kwargs)

    def freeze(self):
        coverage, entries = self.audit()
        return freeze_deployments(self.manifest, [self.task], coverage, entries, self.protocol_hash, self.lock)

    def bank(self, project):
        return ExplicitBank.from_rows(project, self.fixture.held_out_rows, purpose="held_out",
                                      source_id=self.task["case_id"])

    def test_coverage_and_lock_gate(self):
        accounting = self.root / "sacct.txt"
        accounting.write_text(
            f"11|series|RTX6000Node|RUNNING|0:0|22|{job_tag(self.task)}\n"
            f"10|series|RTX6000Node|TIMEOUT|0:0|70|{job_tag(self.task)}\n",
            encoding="utf-8")
        coverage, entries = self.audit(jobs=read_accounting(accounting))
        self.assertEqual(coverage[0]["status"], "missing")
        self.assertTrue(coverage[0]["active"])
        self.assertEqual({attempt["state"] for attempt in coverage[0]["attempts"]}, {"RUNNING", "TIMEOUT"})
        self.assertFalse(list(submit_commands(coverage, device="cuda", manifest_path="manifest",
                                             cohort="cohort", streams="streams", output="runs",
                                             lock="lock", episodes=20)))
        with self.assertRaisesRegex(ValueError, "complete"):
            freeze_deployments(self.manifest, [self.task], coverage, entries, self.protocol_hash, self.lock)
        self.collect()
        complete, = self.audit()[0]
        self.assertEqual(complete["status"], "finished")
        self.assertEqual(sum(cell["kind"] == "deployment" for cell in complete["cells"]), 49)
        self.assertEqual(sum(cell["kind"] == "prospective" for cell in complete["cells"]), len(METHODS))
        self.assertTrue(any(cell.get("timeout") and cell.get("fallback") for cell in complete["cells"]))
        self.assertTrue(any(cell.get("carried_forward") for cell in complete["cells"]))
        self.freeze()
        (self.journal / "complete.json").unlink()
        self.assertEqual(self.audit()[0][0]["status"], "partial")
        with self.assertRaisesRegex(ValueError, "complete"):
            self.freeze()

    def test_score_cache_order_and_tampering_before_bank_open(self):
        self.collect()
        lock = self.freeze()
        jobs = {"39": {"job_id": "39", "partition": "24CPUNodes", "state": "RUNNING",
                       "tag": f"cpaior-offline-{self.task['case_id']}"}}
        waiting, = scoring_coverage(self.lock, self.protocol_hash, self.offline, jobs=jobs)
        self.assertEqual(waiting["status"], "missing")
        self.assertTrue(waiting["active"])
        status = score_case(self.lock, self.protocol_hash, self.task["case_id"], self.bank, self.offline,
                            max_plans=1, chunk_size=1)
        self.assertEqual((status["new_scores"], status["scored_unique_plans"]), (1, 1))
        self.assertEqual(scoring_coverage(self.lock, self.protocol_hash, self.offline)[0]["status"], "partial")
        result = score_case(self.lock, self.protocol_hash, self.task["case_id"], self.bank, self.offline)
        self.assertEqual(result["new_scores"], result["expected_unique_plans"] - 1)
        index = read_json(self.offline / self.task["case_id"] / "index.json")
        self.assertEqual(len(index["scores"]), result["expected_unique_plans"])
        self.assertGreater(len(index["links"]), len(index["scores"]))
        for item in index["scores"].values():
            score = item["score"]
            with np.load(self.offline / self.task["case_id"] / item["cost_path"], allow_pickle=False) as data:
                costs = data["costs"]
            self.assertEqual(costs.shape, (2,))
            self.assertAlmostEqual(costs.mean(), score["cost"])
            self.assertLessEqual(costs[0], costs[1])
        self.assertEqual(scoring_coverage(self.lock, self.protocol_hash, self.offline)[0]["status"], "finished")
        self.assertFalse((self.journal / "releases/8/realized.json").exists())
        with patch("srl.cpaior.offline.score_held_out", side_effect=AssertionError("expected verified cache")):
            self.assertEqual(score_case(self.lock, self.protocol_hash, self.task["case_id"],
                                        self.bank, self.offline)["new_scores"], 0)
        first = lock["journals"][0]["links"][0]
        for changed in (self.journal / "releases/1/commit.json",
                        self.journal / f"plans/{first['plan_hash']}.json"):
            original = changed.read_bytes()
            changed.write_bytes(original + b" ")
            opened = []
            with self.assertRaisesRegex(ValueError, "Locked journal changed"):
                score_case(self.lock, self.protocol_hash, self.task["case_id"],
                           lambda project: opened.append(project), self.offline)
            self.assertFalse(opened)
            changed.write_bytes(original)
        check = self.journal / "releases/2/commit.json"
        record = read_json(check)
        record["methods"][next(iter(ADAPTIVE))]["release"]["learner"]["policy_version"] = "tampered"
        check.write_text(json.dumps(record), encoding="utf-8")
        self.assertEqual(self.audit()[0][0]["status"], "invalid")
