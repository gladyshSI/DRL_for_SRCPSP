"""Export and resume a tiny joint checkpoint fixture."""

import argparse
from dataclasses import replace
from pathlib import Path

import torch

from srl.cpaior.assignment_fixture import fixture_manifest as assignment_fixture_manifest
from srl.cpaior.buffer_fixture import fixture_manifest as buffer_fixture_manifest
from srl.cpaior.fixtures import diamond_fixture
from srl.cpaior.history import EmpiricalHistory
from srl.cpaior.joint_srl_ppo import JointSRLPPO
from srl.cpaior.protocol import RevealedObservation


def fixture_manifest():
    return replace(assignment_fixture_manifest(), buffer_ppo=buffer_fixture_manifest().buffer_ppo)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    torch.set_num_threads(1)
    fixture = diamond_fixture()
    history = EmpiricalHistory.from_prefix(fixture.project, fixture.prefix)
    manifest = fixture_manifest()
    options = dict(case_id="development-diamond", series_id=fixture.prefix.series_id)
    learner = JointSRLPPO(manifest, **options)
    for h in (1, 3):
        if h == 3:
            learner = JointSRLPPO(manifest, **options)
            learner.restore_checkpoint(args.output / "history-1.pt")
            for index, row in enumerate(fixture.held_out_rows[::-1], 2):
                history.advance(RevealedObservation(fixture.prefix.series_id, index, row))
        report = learner.train_checkpoint(fixture.project, history, 2, output=args.output, include_actions=True)
        print(f"History {h}: {report['shared_episodes']} shared episodes, {report['assignment_updates']} "
              f"assignment updates, {len(report['ppo_updates'])} PPO updates")


if __name__ == "__main__":
    main()
