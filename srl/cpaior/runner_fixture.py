"""Eight-row chronological CPU unit fixture on the development diamond."""

import argparse
from dataclasses import replace
import json
from pathlib import Path

import torch

from srl.cpaior.fixtures import diamond_fixture
from srl.cpaior.joint_fixture import fixture_manifest
from srl.cpaior.manifest import CPSettings
from srl.cpaior.protocol import RevealedObservation
from srl.cpaior.runner import run_series


class FixtureSource:
    def __init__(self, fixture):
        self.series = fixture.prefix.series_id
        self.base = fixture.prefix.rows[0]

    def observation(self, index):
        if not 1 <= index <= 8:
            raise IndexError("Fixture ends with observation 8")
        row = (0, self.base[1] + (index - 1) % 4, *self.base[2:])
        return RevealedObservation(self.series, index, row)


def inputs():
    manifest = replace(fixture_manifest(), max_history=8,
                       cp=CPSettings(refresh_interval=3, optimization_scenarios=3, workers=1,
                                     time_limit_seconds=5))
    fixture = diamond_fixture()
    return fixture, FixtureSource(fixture), manifest


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--execfile", type=Path)
    args = parser.parse_args(argv)
    torch.set_num_threads(1)
    fixture, source, manifest = inputs()
    result = run_series(fixture.project, source, manifest, case_id="development-diamond",
                        series_id=source.series, learner_seed=0, episodes=1, output=args.output,
                        execfile=args.execfile)
    print(json.dumps(result))


if __name__ == "__main__":
    main()
