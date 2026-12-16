"""Export a tiny assignment-SRL checkpoint fixture and its monitoring plot."""

import argparse
from dataclasses import replace
from pathlib import Path

import torch

from srl.cpaior.assignment_srl import AssignmentSRL
from srl.cpaior.fixtures import diamond_fixture
from srl.cpaior.history import EmpiricalHistory
from srl.cpaior.manifest import AssignmentSettings, load_manifest
from srl.cpaior.protocol import RevealedObservation


def fixture_manifest():
    return replace(load_manifest(), split="development", max_history=3, reward_scenarios=12,
                   assignment_srl=AssignmentSettings(batch_size=2, critic_updates_per_episode=1,
                                                      warmup_episodes=1, warmup_critic_updates=1,
                                                      n_candidates=3, n_fy_samples=3))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    torch.set_num_threads(1)
    fixture = diamond_fixture()
    history = EmpiricalHistory.from_prefix(fixture.project, fixture.prefix)
    learner = AssignmentSRL(fixture_manifest(), case_id="development-diamond", series_id=fixture.prefix.series_id)
    for h in (1, 3):
        if h == 3:
            for index, row in enumerate(fixture.held_out_rows[::-1], 2):
                history.advance(RevealedObservation(fixture.prefix.series_id, index, row))
        report = learner.train_checkpoint(fixture.project, history, 2, output=args.output, diagnose_ranking=True)
        print(f"History {h}: {report['learner']['completed_episodes']} cumulative episodes")


if __name__ == "__main__":
    main()
