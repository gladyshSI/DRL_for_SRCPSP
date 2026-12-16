"""Four short native solves and frozen CPU inference, isolated from production."""

from pathlib import Path

from srl.cplex_scratch_comparison.common import runtime, stamp
from srl.cplex_scratch_comparison.model import constraint_fingerprint
from srl.cplex_scratch_comparison.runner import solve_direct
from srl.cplex_scratch_comparison.smoke import reference_model
from srl.cplex_scratch_comparison.solutions import schedule_from_snapshot
from srl.duration_law_comparison.common import atomic_bytes, digest, read_json, write_json
from srl.duration_law_comparison.data import load_case
from srl.duration_law_comparison.reporting import (
    FIELDS, FOLLOW_UP_FIELDS, compare_laws, csv_bytes, empty_row, measure, task_folder,
)
from srl.duration_law_comparison.runner import build_case_model, run_coaml


def smoke(config, root, base, proof, tasks, *, seconds=60):
    if type(seconds) is not int or not 1 <= seconds <= 60:
        raise ValueError("Smoke search limit must be in 1..60 seconds")
    if not Path(config.execfile).is_file():
        raise FileNotFoundError(f"CP Optimizer unavailable: {config.execfile}")
    folder = Path(base) / "smoke" / stamp()
    chosen, seen = [], set()
    for task in tasks:
        key = task["n_jobs"], task["distribution"]
        if key not in seen:
            chosen.append(task)
            seen.add(key)
    checks, rows = {}, []
    for task in chosen:
        label = f"{task['n_jobs']}_{task['distribution']}"
        meta, banks = load_case(base, proof, task, banks=("optimization", "evaluation"))
        coaml = run_coaml(config, root, folder, proof, task, meta, banks["evaluation"])
        rows.append(coaml)
        checks[f"{label}_frozen_cpu"] = coaml["status"] == "complete"
        cp = build_case_model(meta, banks["optimization"])
        if cp.ticks_per_unit == 1:
            reference = reference_model(cp.problem, banks["optimization"])
            checks[f"{label}_constraints"] = constraint_fingerprint(cp.model) == constraint_fingerprint(reference)
        attempt = task_folder(folder, task) / "native"
        result = solve_direct(cp, attempt, seconds=seconds, workers=2, execfile=config.execfile)
        write_json(task_folder(folder, task) / "cp_smoke_result.json", result)
        checks[f"{label}_solve"] = result["status"] == "complete" and bool(result["best_incumbent"])
        checks[f"{label}_workers"] = (result["native"] or {}).get("solver_infos", {}).get("EffectiveWorkers") == 2
        row = empty_row(config, task, proof, meta, "CP-LEX", result["status"])
        if result["best_incumbent"]:
            incumbent = read_json(attempt / result["best_incumbent"])
            schedule, _ = schedule_from_snapshot(cp.problem, incumbent["snapshot"])
            row.update(measure(schedule, banks["evaluation"], ticks_per_unit=cp.ticks_per_unit), feasible=True)
            if cp.ticks_per_unit != 1:
                audit = incumbent["audit"]["native_scenario_objectives"]
                objectives = incumbent["native"]["objective_values"]
                checks[f"{label}_scaled_objectives"] = (
                    audit["buffered_sink_end"] == cp.ticks_per_unit*objectives[0]
                    and audit["sink_delay_sum"] == objectives[1]
                )
        rows.append(row)
    atomic_bytes(folder / "results.csv", csv_bytes(rows, FOLLOW_UP_FIELDS if config.uniform_reference else FIELDS))
    checks["coverage"] = len(chosen) == 2*len(config.laws) and len(rows) == 4*len(config.laws)
    if config.uniform_reference:
        pairs, _ = compare_laws(rows)
        checks["law_pairing"] = len(pairs) == 4 and all(pair["paired_feasible"] for pair in pairs)
        atomic_bytes(folder / "paired_differences.csv", csv_bytes(pairs, list(pairs[0])))
    record = {"successful": bool(checks) and all(checks.values()), "checks": checks,
              "proof_sha256": digest(proof), "local_fixture_only": proof["local_fixture_only"],
              "runtime": runtime(), "search_seconds_per_case": seconds, "cases": chosen,
              "results_csv": str(folder / "results.csv")}
    write_json(folder / "smoke.json", record)
    return record


def require_smoke(base, proof):
    for path in sorted((Path(base) / "smoke").glob("*/smoke.json"), reverse=True):
        value = read_json(path)
        if (value.get("successful") and not value.get("local_fixture_only")
                and value.get("proof_sha256") == digest(proof)
                and value.get("runtime", {}).get("partition") == "24CPUNodes"
                and value.get("runtime", {}).get("cpus_per_task") == "2"):
            return path
    raise RuntimeError("A successful matching smoke on 24CPUNodes is required before production")
