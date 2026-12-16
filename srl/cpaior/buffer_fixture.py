"""Export a tiny history-1 buffer PPO trajectory and monitoring plot."""

import argparse
from dataclasses import replace
from pathlib import Path

import torch

from srl.cpaior.buffer_ppo import BufferPPO
from srl.cpaior.fixtures import diamond_fixture
from srl.cpaior.history import EmpiricalHistory
from srl.cpaior.manifest import BufferPPOSettings, load_manifest


def fixture_manifest():
    return replace(load_manifest(), split="development", max_history=3, reward_scenarios=12,
                   buffer_ppo=BufferPPOSettings(epochs=2, minibatch_size=4))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    torch.set_num_threads(1)
    fixture = diamond_fixture()
    history = EmpiricalHistory.from_prefix(fixture.project, fixture.prefix)
    learner = BufferPPO(fixture_manifest(), case_id="development-diamond", series_id=fixture.prefix.series_id)
    report = learner.train_checkpoint(fixture.project, history, 2, output=args.output, include_actions=True)
    print(f"History 1: {len(report['episodes'])} episodes, {report['decisions']} decisions, "
          f"{len(report['updates'])} updates, ratio error {report['initial_ratio_max_error']:.3g}")


if __name__ == "__main__":
    main()
