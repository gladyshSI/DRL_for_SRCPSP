"""Export the fixed-order CP-LEX development fixture and paired scores."""

import argparse
import json
from pathlib import Path

from srl.cpaior.baselines import BaselineResult
from srl.cpaior.cohort import _publish_json
from srl.cpaior.fixed_order_cp import build_fixed_order_baseline, score_variants
from srl.cpaior.fixtures import two_worker_fixture
from srl.cpaior.history import EmpiricalHistory
from srl.cpaior.manifest import CPSettings
from srl.cpaior.protocol import ObservationPrefix, PlanSnapshot
from srl.cpaior.scoring import ExplicitBank, score_held_out


def fixture_inputs():
    fixture = two_worker_fixture()
    project, plan = fixture.project, fixture.base
    prefix = ObservationPrefix(project.project_hash, fixture.prefix.series_id,
                               ((0, 2, 1, 2, 1, 0), (0, 2, 3, 2, 1, 0)))
    history = EmpiricalHistory.from_prefix(project, prefix)
    parent = BaselineResult("frozen_coaml", prefix.series_id, prefix.h, prefix.prefix_id, prefix.prefix_id,
                            plan, 0.0, "fixture")
    settings = CPSettings(refresh_interval=1, optimization_scenarios=7, workers=1, time_limit_seconds=5)
    return project, history, parent, settings


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--execfile", type=Path)
    args = parser.parse_args(argv)
    project, history, parent, settings = fixture_inputs()
    result = build_fixed_order_baseline(project, history, settings=settings, horizon=3, seed=0,
                                       parent=parent, execfile=args.execfile)
    rows = (parent.plan.nominal_durations, (0, 2, 4, 2, 1, 0))
    bank = ExplicitBank.from_rows(project, rows, purpose="held_out", source_id="fixed-order-development")
    scores = score_variants(project, result, bank)
    _publish_json(args.output, {"project": project.to_dict(), "prefix": history.prefix.to_dict(),
                               "result": result.to_dict(), "bank": {"ref": bank.ref.to_dict(), "rows": rows},
                               "scores": {label: score.to_dict() for label, score in scores.items()}})
    saved = json.loads(args.output.read_bytes())
    serialized = saved["result"]
    for label, payload in (("original", serialized["original"]),
                           ("reconstructed", serialized["reconstruction"]["plan"]),
                           ("optimized", serialized["relocation"]["plan"])):
        if payload is not None:
            plan = PlanSnapshot.from_dict(payload)
            if score_held_out(project, plan, bank, chunk_size=1).to_dict() != saved["scores"][label]:
                raise ValueError(f"{label} score changed after serialization")
    print(f"{result.selected_variant}: {args.output}")


if __name__ == "__main__":
    main()
