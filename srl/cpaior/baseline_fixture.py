"""Write replayable traces of the three baselines on a tiny development fixture."""

import argparse
import json
from pathlib import Path

from srl.cpaior.baselines import CP_DET, CP_LEX, FrozenCOAML, build_cp_baseline
from srl.cpaior.cohort import _publish_json
from srl.cpaior.fixtures import diamond_fixture
from srl.cpaior.history import EmpiricalHistory
from srl.cpaior.manifest import CPSettings
from srl.cpaior.protocol import PlanSnapshot
from srl.cpaior.scoring import ExplicitBank, score_held_out


def fixture_traces(output, *, checkpoint=None, execfile=None):
    output = Path(output)
    fixture = diamond_fixture()
    project, prefix = fixture.project, fixture.prefix
    history = EmpiricalHistory.from_prefix(project, prefix)
    bank = ExplicitBank.from_rows(project, fixture.held_out_rows, purpose="held_out",
                                  source_id="development-baseline-diamond")
    settings = CPSettings(optimization_scenarios=3, workers=1, time_limit_seconds=5)
    options = dict(settings=settings, horizon=2, seed=0, execfile=execfile)
    results = (
        FrozenCOAML(checkpoint).build(project, history),
        build_cp_baseline(CP_DET, project, history, **options),
        build_cp_baseline(CP_LEX, project, history, fixture_buffer_budget=1, **options),
    )
    for result in results:
        score = score_held_out(project, result.plan, bank, chunk_size=1)
        artifact = {"project": project.to_dict(), "prefix": prefix.to_dict(), "result": result.to_dict(),
                    "development_bank": {"ref": bank.ref.to_dict(), "rows": fixture.held_out_rows},
                    "score": score.to_dict()}
        path = output / f"{result.method}.json"
        _publish_json(path, artifact)
        loaded = json.loads(path.read_bytes())
        saved = PlanSnapshot.from_dict(loaded["result"]["plan"])
        if score_held_out(project, saved, bank).to_dict() != loaded["score"]:
            raise ValueError(f"Fixture score changed after replay: {path}")
    return results


def main(argv=None):
    import torch

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--execfile", type=Path)
    args = parser.parse_args(argv)
    torch.set_num_threads(1)
    for result in fixture_traces(args.output, checkpoint=args.checkpoint, execfile=args.execfile):
        print(f"{result.method}: {result.status} ({result.plan.plan_hash})")


if __name__ == "__main__":
    main()
