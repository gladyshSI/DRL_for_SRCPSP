"""Original-constraint equivalence and short actual CP Optimizer solves."""

import json
from pathlib import Path
import shutil

import numpy as np
from docplex.cp.model import CpoModel
from rl.baselines import scenario_fingerprint

from rl.graph_dataset import PROJECT_ROOT
from lib.schedule import Schedule
from srl.large_scale_coaml.common import load_config
from srl.large_scale_coaml.data import SelectedDataset
from srl.cplex_scratch_comparison.common import (
    REFERENCE, stamp, publish_json, file_hash, implementations, optimization_bank, runtime,
)
from srl.cplex_scratch_comparison.model import build_model, constraint_fingerprint, constraint_text
from srl.cplex_scratch_comparison.runner import solve_direct


def reference_model(problem, durations, *, mode_count=2, budget=None):
    """Execute the hashed attachment only until solve(), capturing its model."""
    class Captured(Exception):
        pass
    models = []
    class CaptureModel(CpoModel):
        def solve(self, **kwargs):
            models.append(self)
            raise Captured()
    class Adapter:
        def __init__(self):
            self.draw = 1
        def get_all_ids(self):
            return list(range(problem.n_jobs))
        def get_end_ids(self):
            return problem.graph.get_end_ids()
        def get_machines_num(self):
            return problem.n_workers
        def get_copy_of_all_edges(self):
            return problem.graph.get_copy_of_all_edges()
        def get_duration(self, j):
            return problem.jobs[j].get_duration()
        def get_random_durations_from_distributions(self):
            row = durations[self.draw]
            self.draw += 1
            return {j: int(value) for j, value in enumerate(row)}
    namespace = {"CpoModel": CaptureModel, "Problem": object, "Schedule": Schedule}
    text = (PROJECT_ROOT/REFERENCE).read_text(encoding="utf-8-sig").split("\nEXECFILE =")[0]
    exec(compile(text, str(REFERENCE), "exec"), namespace)
    try:
        namespace["cplex_stochastic_multi_mode_buf"](Adapter(), "avg_rm", mode_count,
            sum_of_buf=5*problem.n_workers if budget is None else budget, scenarios_num=len(durations))
    except Captured:
        return models[0]
    raise AssertionError("Reference model did not reach its solve boundary")


def local_fixture(protocol):
    """Small fixture manifest only inside the new namespace; no prior outputs written."""
    source = load_config(protocol.source_config)
    manifest = json.loads((PROJECT_ROOT/source.source_manifest).read_bytes())
    records = [r for split in ("train", "validation") for size in (32, 62)
        for r in [r for r in manifest["records"] if r["split"] == split and r["n_jobs"] == size][:1]]
    path = PROJECT_ROOT/protocol.directory/"fixtures/selection.json"
    publish_json(path, {"schema_version": 1, "local_fixture_only": True,
        "selection_seed": 0, "source_manifest": source.source_manifest,
        "source_manifest_sha256": file_hash(PROJECT_ROOT/source.source_manifest),
        "graph_manifest_path": manifest["graph_manifest_path"],
        "graph_manifest_sha256": file_hash(PROJECT_ROOT/manifest["graph_manifest_path"]),
        "records": records, "prior_use_exclusions": []})
    return SelectedDataset(path)


def smoke(protocol, dataset, *, seconds=60, local=False):
    if type(seconds) is not int or not 1 <= seconds <= 60:
        raise ValueError("Smoke cases use 1..60 search seconds; production remains 7200")
    directory = PROJECT_ROOT/protocol.directory/"smoke"/stamp()
    directory.mkdir(parents=True, exist_ok=False)
    results, checks, code = [], {}, implementations()
    executable = shutil.which("cpoptimizer") or shutil.which("cpoptimizer.exe") if local else protocol.execfile
    if not executable or not Path(executable).is_file():
        raise FileNotFoundError("CP Optimizer executable is missing")
    for size in (32, 62):
        identifier = next(i for i in sorted(dataset.validation_ids) if dataset.rows[i]["n_jobs"] == size)
        observed, hidden = dataset.load(identifier, role="validation")
        bank = optimization_bank(observed, hidden, protocol)
        durations = np.array(bank["durations"], dtype=np.int64)
        publish_json(directory/f"banks/{identifier}.json", bank)
        original = reference_model(observed.problem, durations)
        original_hash = constraint_fingerprint(original)
        schedules = {}
        validation = hidden.sample_execution(1024, stream="validation", draw_index=0)
        for objective in ("LEX", "J"):
            cp = build_model(observed.problem, durations, objective)
            fingerprint = constraint_fingerprint(cp.model)
            checks[f"constraints_{size}_{objective}"] = fingerprint == original_hash
            if fingerprint != original_hash:
                (directory/f"reference_{size}.cpo").write_text(constraint_text(original), encoding="utf-8")
                (directory/f"adapter_{size}_{objective}.cpo").write_text(constraint_text(cp.model), encoding="utf-8")
                raise ValueError("Adapter changed attached model constraints")
            result = solve_direct(cp, directory/f"{size}_{objective}", seconds=seconds,
                workers=2, execfile=executable)
            checks[f"solve_{size}_{objective}"] = result["status"] == "complete" and bool(result["best_incumbent"])
            results.append({"n_jobs": size, "objective": objective, "bank_sha256": bank["duration_bank_sha256"],
                "constraint_sha256": fingerprint, "result": result})
            if result["best_incumbent"]:
                from srl.cplex_scratch_comparison.solutions import evaluate_snapshot
                incumbent = json.loads((directory/f"{size}_{objective}"/result["best_incumbent"]).read_bytes())
                evaluation, schedule = evaluate_snapshot(observed.problem, incumbent["snapshot"], validation)
                evaluation["scenario_bank_sha256"] = scenario_fingerprint(validation)
                publish_json(directory/f"{size}_{objective}/validation_evaluation.json", evaluation)
                schedules["CP-"+objective] = (schedule, incumbent["snapshot"]["buffers"])
                checks[f"workers_{size}_{objective}"] = result["native"]["solver_infos"]["EffectiveWorkers"] == 2
        if schedules:
            from srl.cplex_scratch_comparison.reporting import gantt
            gantt(directory/f"schedules/{size}.html", schedules, identifier)
    environment = runtime()
    passed = all(checks.values())
    result = {"passed": passed, "checks": checks, "results": results, "code": code,
        "protocol": protocol.to_dict(), "dataset_sha256": dataset.sha256, "environment": environment,
        "search_seconds_per_case": seconds, "execfile_sha256": file_hash(executable),
        "production_eligible": passed and not local and seconds >= 60 and
            environment["partition"] == "24CPUNodes" and environment["cpus_per_task"] == "2",
        "test_scenarios_opened": False, "directory": str(directory)}
    publish_json(directory/"smoke_result.json", result)
    if not passed:
        raise ValueError(f"CP smoke failed: {checks}; see {directory}")
    return result


def require_smoke(protocol, dataset):
    for path in sorted((PROJECT_ROOT/protocol.directory/"smoke").glob("*/smoke_result.json"), reverse=True):
        value = json.loads(path.read_bytes())
        if (value.get("passed") and value.get("production_eligible") and value["code"] == implementations() and
                value["protocol"] == protocol.to_dict() and value["dataset_sha256"] == dataset.sha256 and
                value["execfile_sha256"] == file_hash(protocol.execfile)):
            return path
    raise ValueError("Run a matching 2-CPU cluster smoke before the 128-task submission")
