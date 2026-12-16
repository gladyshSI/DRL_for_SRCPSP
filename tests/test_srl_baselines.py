"""Paired banks, validation selection, reproducibility, and report persistence."""

import io
import json
from unittest.mock import patch
import unittest

import torch

from rl.baselines import compare_initializations, save_baseline_report
from rl.rewards import SUPPORT_INDEPENDENT_REWARD_VERSION
from rl.policy_factory import build_policy
from srl.compare_srl_baselines import main
from tests.test_srl_policy_factory import write_checkpoint
from tests.test_srl_stochastic_instances import InstanceFixture


class BaselineTests(InstanceFixture):
    def setUp(self):
        super().setUp()
        self.checkpoint = write_checkpoint(self.root / "source.pth")
        self.prepare()
        self.dataset_path = self.root / "data/instances/instance_manifest.json"

    def compare(self, **kwargs):
        options = {"checkpoint_path": self.checkpoint, "job_counts": (8,), "instances_per_size": 1,
                   "seeds": (3,), "n_scenarios": 32, "project_root": self.root}
        options.update(kwargs)
        return compare_initializations(self.dataset_path, **options)

    def test_validation_only_with_shared_banks_observations_and_frozen_buffers(self):
        report = self.compare(seeds=(3, 4), instances_per_size=2)
        self.assertEqual(report["stage"], "initialization_baseline_no_srl_updates")
        self.assertEqual(report["reward_version"], SUPPORT_INDEPENDENT_REWARD_VERSION)
        self.assertEqual(len(report["records"]), 12)
        self.assertEqual(len(report["paired_comparisons"]), 8)
        for instance_id in {r["instance_id"] for r in report["records"]}:
            rows = [r for r in report["records"] if r["instance_id"] == instance_id]
            self.assertEqual({r["split"] for r in rows}, {"validation"})
            self.assertEqual(len({r["scenario_bank_sha256"] for r in rows}), 1)
            self.assertEqual(len({r["calibration_sha256"] for r in rows}), 1)
            self.assertEqual(len({r["observable_sha256"] for r in rows}), 1)
            self.assertTrue(all(r["feasible"] for r in rows))
            self.assertTrue(all(r["evaluation"]["n_scenarios"] == 32 for r in rows))
        buffers = [p["initial_state_sha256"]["buffers"] for p in report["policies"] if p["metadata"]["buffer_mode"] == "pretrained"]
        self.assertEqual(len(set(buffers)), 1)
        scratch = [p["initial_state_sha256"]["actor"] for p in report["policies"] if p["metadata"]["init_mode"] == "scratch"]
        self.assertEqual(len(set(scratch)), 2)
        for summary in report["summaries"]:
            rows = [r for r in report["records"] if r["policy_id"] == summary["policy_id"]]
            self.assertEqual(summary["total_planned_makespan"], sum(r["evaluation"]["makespan"] for r in rows))
            self.assertGreaterEqual(summary["construction_seconds"], 0)
            self.assertGreaterEqual(summary["evaluation_seconds"], 0)
        self.assertTrue(all(p["initialization_seconds"] >= 0 for p in report["policies"]))

    def test_repeated_runs_preserve_data_rng_and_reproduce_metrics(self):
        files = [p for p in self.root.rglob("*") if p.is_file()]
        before = {p: p.read_bytes() for p in files}
        rng = torch.get_rng_state().clone()
        a, b = self.compare(buffer_modes=("zero",)), self.compare(buffer_modes=("zero",))
        clean = lambda records: [{k: v for k, v in r.items() if k not in ("construction_seconds", "evaluation_seconds")} for r in records]
        self.assertEqual(clean(a["records"]), clean(b["records"]))
        self.assertEqual(a["paired_comparisons"], b["paired_comparisons"])
        self.assertEqual(a["dataset_manifest_sha256"], b["dataset_manifest_sha256"])
        torch.testing.assert_close(torch.get_rng_state(), rng, rtol=0, atol=0)
        self.assertEqual(before, {p: p.read_bytes() for p in files})

    def test_paired_outcomes_use_makespan_then_raw_normalized_delay(self):
        report = self.compare()
        for pair in report["paired_comparisons"]:
            rows = [r for r in report["records"] if r["instance_id"] == pair["instance_id"] and r["buffer_mode"] == pair["buffer_mode"]]
            scratch = next(r for r in rows if r["init_mode"] == "scratch")
            coaml = next(r for r in rows if r["init_mode"] == "coaml")
            keys = [(r["evaluation"]["makespan"], r["normalized_delay"]) for r in (scratch, coaml)]
            expected = "scratch_better" if keys[0] < keys[1] else "coaml_better" if keys[0] > keys[1] else "tie"
            self.assertEqual(pair["outcome"], expected)
            self.assertEqual(pair["scratch_minus_coaml_makespan"], keys[0][0] - keys[1][0])

    def test_invalid_settings_and_missing_validation_strata_are_rejected(self):
        invalid = ({"seeds": ()}, {"seeds": (0, 0)}, {"seeds": (-1,)}, {"buffer_modes": ("bad",)},
                   {"buffer_modes": ()}, {"job_counts": (8, 8)}, {"job_counts": (32,)},
                   {"instances_per_size": 100}, {"instances_per_size": 0}, {"n_scenarios": 0},
                   {"draw_index": -1}, {"chunk_size": 0})
        for options in invalid:
            with self.subTest(options=options), self.assertRaises(ValueError):
                self.compare(**options)

    def test_reports_roundtrip_with_unique_paths_and_no_overwrite(self):
        report = self.compare(buffer_modes=("zero",))
        first = save_baseline_report(report, project_root=self.root)
        second = save_baseline_report(report, project_root=self.root)
        self.assertNotEqual(first, second)
        self.assertEqual(json.loads(first.read_bytes()), report)
        before = first.read_bytes()
        with self.assertRaises(FileExistsError):
            save_baseline_report(report, first, project_root=self.root)
        self.assertEqual(first.read_bytes(), before)
        with self.assertRaises(ValueError):
            save_baseline_report(report, self.dataset_path, project_root=self.root)

    def test_checkpoint_changes_between_policies_cannot_create_an_unpaired_comparison(self):
        calls = 0

        def changing_source(*args, **kwargs):
            nonlocal calls
            calls += 1
            if calls == 2:
                payload = torch.load(self.checkpoint, weights_only=True)
                payload["model_state_dict"]["edge_mlp.2.bias"].add_(1)
                torch.save(payload, self.checkpoint)
            return build_policy(*args, **kwargs)

        with patch("rl.baselines.build_policy", side_effect=changing_source):
            with self.assertRaisesRegex(ValueError, "changed between"):
                self.compare(buffer_modes=("pretrained",))

    def test_entry_point_restores_threads_after_success_and_failure(self):
        previous = torch.get_num_threads()
        selected_threads = 2 if previous == 1 else 1
        report = {"stage": "fixture", "settings": {}, "summaries": [], "paired_comparisons": []}
        with patch("srl.compare_srl_baselines.compare_initializations", return_value=report) as compare:
            with patch("srl.compare_srl_baselines.save_baseline_report", return_value=self.root / "report.json"):
                with patch("sys.stdout", new_callable=io.StringIO):
                    self.assertEqual(main(seeds=(8,), buffer_modes=("zero",), torch_threads=selected_threads), report)
                self.assertEqual(compare.call_args.kwargs["seeds"], (8,))
        self.assertEqual(torch.get_num_threads(), previous)
        with patch("srl.compare_srl_baselines.compare_initializations", side_effect=ValueError("fixture failure")):
            with self.assertRaisesRegex(ValueError, "fixture failure"):
                main(torch_threads=selected_threads)
        self.assertEqual(torch.get_num_threads(), previous)


if __name__ == "__main__":
    unittest.main()
