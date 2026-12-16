"""Plan or create the combined COAML/scratch/CP evidence dossier on the cluster."""

import argparse
import json
from pathlib import Path

from srl.combined_research import VERSION
from srl.combined_research.inputs import NAMESPACE, EVALUATION_CODE, digest, file_hash, inspect


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def generator_identity():
    files = [Path(__file__), *sorted((Path(__file__).parent/"combined_research").glob("*.py"))]
    return {p.relative_to(PROJECT_ROOT).as_posix(): file_hash(p) for p in files}


def build(root=PROJECT_ROOT, *, evaluator=None, replicates=10000):
    # All heavy runtime imports are deliberately after readiness; plan works without Torch/docplex.
    inv = inspect(root)
    if inv.errors:
        raise ValueError("Report inputs are not ready:\n"+"\n".join(inv.errors))
    from srl.combined_research.analysis import performance_tables, solver_table, training_tables
    from srl.combined_research.document import render
    from srl.combined_research.evaluate import atomic_text, json_text, run_evaluation
    for name in EVALUATION_CODE:
        inv.snapshot.file(name)
    code = generator_identity()
    evaluated = (evaluator or run_evaluation)(inv, code)
    print(json.dumps({"event": "summarizing_training", "runs": len(inv.runs)}), flush=True)
    training = training_tables(inv, evaluated["project_labels"])
    statistics = performance_tables(evaluated["rows"], replicates=replicates)
    solver = solver_table(inv)
    identity = {"format": VERSION, "generator": code, "inputs_sha256": digest(inv.snapshot.hashes),
        "evaluation_runtime": evaluated["runtime"], "bootstrap_replicates": replicates,
        "test_scenarios_opened": False}
    output = inv.snapshot.path(NAMESPACE/digest(identity)[:16])
    document = render(inv, evaluated, statistics, training, solver, identity)
    inv.snapshot.verify()
    if generator_identity() != code:
        raise ValueError("Report generator code changed during generation")
    # Snapshot manifests/caches remain optional audit aids; all interpretive evidence is in the MD.
    atomic_text(output/"input_manifest.json", json_text({"identity": identity, "files": inv.snapshot.hashes}))
    atomic_text(output/"combined_report.md", document)
    return {"report": str(output/"combined_report.md"), "bytes": len(document.encode("utf-8")),
        "identity": digest(identity), "training_runs": len(inv.runs), "solver_tasks": len(inv.tasks),
        "unified_project_method_rows": len(evaluated["rows"]), "test_scenarios_opened": False,
        "jobs_submitted": False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("plan", "report"), default="plan")
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--root", type=Path, default=PROJECT_ROOT)
    args = parser.parse_args()
    if args.stage == "plan" or not args.execute:
        result = inspect(args.root).readiness()
        print(json.dumps(result, indent=2, allow_nan=False), flush=True)
        return 0 if result["ready"] else 2
    try:
        result = build(args.root)
    except (OSError, ValueError, KeyError, TypeError) as error:
        print(json.dumps({"error": str(error), "report_created": False}, indent=2), flush=True)
        return 2
    print(json.dumps(result, indent=2, allow_nan=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
