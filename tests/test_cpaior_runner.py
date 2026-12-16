"""Chronology and resume checks with an instrumented eight-row source."""

from pathlib import Path
from dataclasses import asdict
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from srl.cpaior.baselines import BaselineResult, _serial_plan
from srl.cpaior.cohort import _publish_json
from srl.cpaior.protocol import LearnerRecord
from srl.cpaior.runner import ADAPTIVE, METHODS, Journal, inventory, read_json, run_series
from srl.cpaior.runner_fixture import inputs
from srl.cpaior.manifest import load_manifest


class FakeFrozen:
    def __init__(self, checkpoint, device):
        pass

    def build(self, project, history):
        prefix = history.prefix
        return BaselineResult("frozen_coaml", prefix.series_id, prefix.h, prefix.prefix_id, prefix.prefix_id,
                              _serial_plan(project, history), 0, "fixture")


class FakeLearner(FakeFrozen):
    def __init__(self, manifest, *, mode, **kwargs):
        self.mode = mode
        self.learner_record = LearnerRecord("fresh")

    def train_checkpoint(self, project, history, episodes):
        self.learner_record = LearnerRecord(f"{self.mode}-{history.h}", history.h,
                                            self.learner_record.completed_episodes + episodes)
        return {"history": history.h, "prefix_id": history.prefix.prefix_id, "shared_episodes": episodes,
                "learner": asdict(self.learner_record),
                "episodes": [{"episode": index, "monitored_cost": 1.0} for index in range(1, episodes + 1)]}

    def save_checkpoint(self, path):
        _publish_json(path, self.learner_record.to_dict())

    def restore_checkpoint(self, path):
        self.learner_record = LearnerRecord.from_dict(read_json(path))


class RunnerTests(unittest.TestCase):
    def _run(self, root, fixture, source, manifest, hook):
        with (patch("srl.cpaior.baselines._solve_model", return_value=(None, None, "no_incumbent")),
              patch("srl.cpaior.fixed_order_cp._solve_model", return_value=(None, None, "no_incumbent")),
              patch("srl.cpaior.runner.write_episode_plot")):
            return run_series(fixture.project, source, manifest, case_id="development-diamond",
                              series_id=fixture.prefix.series_id, learner_seed=0, episodes=1, output=root,
                              hook=hook, learner_factory=FakeLearner, frozen_factory=FakeFrozen)

    def test_resume_at_each_durable_boundary(self):
        fixture, source, manifest = inputs()
        with TemporaryDirectory() as directory:
            root = Path(directory)
            control, recovered = root / "control", root / "recovered"
            self._run(control, fixture, source, manifest, lambda *_: None)
            calls = []

            class GuardedSource:
                def observation(self, index):
                    if index > 1:
                        path = recovered / "releases" / str(index - 1) / "commit.json"
                        assert set(read_json(path)["methods"]) == set(METHODS)
                    calls.append(index)
                    return source.observation(index)

            cuts = [("before-training:assignment_srl", 1), ("after-training:assignment_srl", 1),
                    ("after-commit", 3), ("after-reveal", 7)]
            for cut in cuts:
                def interrupt(event, history):
                    if (event, history) == cut:
                        raise InterruptedError(cut)
                with self.assertRaises(InterruptedError):
                    self._run(recovered, fixture, GuardedSource(), manifest, interrupt)
            report = self._run(recovered, fixture, GuardedSource(), manifest, lambda *_: None)
            self.assertEqual(calls, list(range(1, 9)))
            self.assertEqual((report["deployments"], report["prospective_history"]), (7, 8))
            self.assertFalse((recovered / "releases/8/realized.json").exists())
            self.assertFalse(list(recovered.rglob("*held-out*")))
            for method in ADAPTIVE:
                self.assertEqual(sorted(path.name for path in (recovered / "training" / method).iterdir()),
                                 ["history-1", "history-3", "history-7"])
            self.assertEqual(read_json(recovered / "reference.json")["release"]["phase"], "pre_training")
            for h in range(1, 9):
                event = f"releases/{h}"
                a, b = (read_json(path / event / "commit.json")["methods"] for path in (control, recovered))
                self.assertEqual({k: v["release"] for k, v in a.items()},
                                 {k: v["release"] for k, v in b.items()})
                if h < 8:
                    self.assertEqual(read_json(control / event / "realized.json"),
                                     read_json(recovered / event / "realized.json"))
            first_plan = read_json(recovered / "releases/1/commit.json")["methods"]["assignment_srl"]["release"]
            second_plan = read_json(recovered / "releases/2/commit.json")["methods"]["assignment_srl"]["release"]
            self.assertEqual(first_plan["phase"], "post_training")
            self.assertEqual(second_plan["phase"], "inference")
            self.assertEqual(first_plan["learner"], second_plan["learner"])
            self.assertNotEqual(first_plan["plan_hash"], second_plan["plan_hash"])

    def test_inventory_and_reveal_guard(self):
        fixture, source, _ = inputs()
        with TemporaryDirectory() as directory:
            with self.assertRaisesRegex(ValueError, "Persist all"):
                Journal(directory, fixture.project).observation(2, source)
        self.assertEqual(len(inventory(load_manifest())), 4)
        expanded = load_manifest("srl/configs/cpaior/expanded.json")
        self.assertEqual(len(inventory(expanded)), 60)
        self.assertEqual(len(inventory(expanded, (0, 2), (0, 1))), 240)
