"""Prepare and run the isolated 128-task CP comparison; no job submission here."""

import argparse
import json
import os
from pathlib import Path
import sys
import traceback

import numpy as np
import torch

from rl.graph_dataset import PROJECT_ROOT
from rl.baselines import scenario_fingerprint
from srl.cplex_scratch_comparison.common import (
    DEFAULT_CONFIG, load_protocol, load_dataset, prepare, verify_prepared, digest_json,
    file_hash, publish_json, REFERENCE, exclusive_lock,
)
from srl.cplex_scratch_comparison.model import build_model
from srl.cplex_scratch_comparison.runner import solve_direct, run_task
from srl.cplex_scratch_comparison.smoke import smoke, local_fixture, require_smoke
from srl.cplex_scratch_comparison.reporting import compare, solver_report


def allocation_guard():
    if os.getenv("SLURM_JOB_PARTITION") != "24CPUNodes" or os.getenv("SLURM_CPUS_PER_TASK") != "2":
        raise RuntimeError("Production solve requires 2 allocated CPUs on 24CPUNodes")
    if hasattr(os, "sched_getaffinity") and len(os.sched_getaffinity(0)) < 2:
        raise RuntimeError("Allocated CPU affinity contains fewer than two CPUs")


def main(args):
    protocol = load_protocol(args.config)
    if args.print_directory:
        return str(PROJECT_ROOT/protocol.directory)
    if args.count_tasks:
        return 128
    if file_hash(PROJECT_ROOT/REFERENCE) != protocol.reference_sha256:
        raise ValueError("Reference attachment hash differs")
    if args.stage == "plan" or not args.execute:
        try:
            source, dataset = load_dataset(protocol)
            ready = {"data_ready": True, "validation_projects": len(dataset.validation_ids)}
        except (FileNotFoundError, ValueError) as error:
            ready = {"data_ready": False, "reason": str(error)}
        return {"stage": "plan", "directory": str(PROJECT_ROOT/protocol.directory),
            "protocol": protocol.to_dict(), "task_count": 128, "solver_hours_upper_bound": 256,
            "CPU_core_hours_upper_bound": 512, "concurrency_cap_added": False,
            "jobs_submitted": False, **ready}
    if args.local_fixture and args.stage != "smoke":
        raise ValueError("Local fixtures can only exercise the smoke; never production or final comparison")
    torch.set_num_threads(2)
    if torch.get_num_interop_threads() != 1:
        torch.set_num_interop_threads(1)
    if args.stage == "smoke" and args.local_fixture:
        dataset = local_fixture(protocol)
    else:
        source, dataset = load_dataset(protocol)
    if args.stage == "preflight":
        if not Path(protocol.execfile).is_file() or not os.access(protocol.execfile, os.X_OK):
            raise FileNotFoundError(f"CP Optimizer unavailable: {protocol.execfile}")
        return {"ready": True, "executable": protocol.execfile, "dataset_sha256": dataset.sha256,
            "reference_sha256": protocol.reference_sha256, "jobs_submitted": False}
    if args.stage == "prepare":
        proof, tasks = prepare(protocol, dataset)
        return {"prepared": True, "directory": str(PROJECT_ROOT/protocol.directory), "tasks": len(tasks),
            "proof_sha256": digest_json(proof)}
    if args.stage == "smoke":
        if not args.local_fixture:
            allocation_guard()
        return smoke(protocol, dataset, seconds=args.smoke_seconds, local=args.local_fixture)
    base, proof, tasks = verify_prepared(protocol, dataset)
    if args.verify_smoke:
        return {"matching_smoke": str(require_smoke(protocol, dataset))}
    if args.stage == "solve":
        allocation_guard()
        require_smoke(protocol, dataset)
        if not 0 <= args.task_index < len(tasks):
            raise ValueError("Task index outside the 128-task matrix")
        return run_task(protocol, dataset, base, proof, tasks[args.task_index], config_path=args.config)
    if args.stage == "worker":
        allocation_guard()
        attempt = Path(args.attempt_dir).resolve()
        if not attempt.is_relative_to((base/"tasks").resolve()):
            raise ValueError("Worker attempt must stay inside this comparison's tasks")
        request = json.loads((attempt/"request.json").read_bytes())
        task = request["task"]
        if request["proof_sha256"] != digest_json(proof) or task != tasks[task["index"]]:
            raise ValueError("Worker request identity differs")
        if not 0 < request["seconds"] <= protocol.search_seconds:
            raise ValueError("Worker exceeds the two-hour budget")
        bank_path = base/f"banks/{task['instance_id']}.json"
        bank = json.loads(bank_path.read_bytes())
        identity = json.loads((attempt.parent.parent/"identity.json").read_bytes())
        if file_hash(bank_path) != identity["bank_sha256"]:
            raise ValueError("Optimization bank changed")
        observed, _ = dataset.load(task["instance_id"], role="validation")
        durations = np.asarray(bank["durations"], dtype=np.int64)
        if durations.shape != (30, observed.problem.n_jobs) or scenario_fingerprint(durations) != bank["duration_bank_sha256"]:
            raise ValueError("Optimization scenarios differ")
        cp = build_model(observed.problem, durations, task["objective"])
        starting = None
        if request["starting_incumbent"]:
            previous = Path(request["starting_incumbent"]).resolve()
            if not previous.is_relative_to(attempt.parent.resolve()):
                raise ValueError("Warm start must come from this task's own prior attempt")
            starting = json.loads(previous.read_bytes())["snapshot"]
        return solve_direct(cp, attempt, seconds=request["seconds"], workers=2,
            execfile=protocol.execfile, starting_point=starting)
    if args.stage == "report":
        return solver_report(base, tasks)
    if args.stage == "compare":
        allocation_guard()
        with exclusive_lock(base/"comparison.lock"):
            return compare(protocol, source, dataset, base, tasks, allow_partial=args.allow_partial)
    raise ValueError("Unknown stage")


def cli():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=DEFAULT_CONFIG)
    parser.add_argument("--stage", choices=("plan", "preflight", "prepare", "smoke", "solve", "worker", "compare", "report"), default="plan")
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--task-index", type=int, default=int(os.getenv("SLURM_ARRAY_TASK_ID", "0")))
    parser.add_argument("--attempt-dir")
    parser.add_argument("--smoke-seconds", type=int, default=60)
    parser.add_argument("--local-fixture", action="store_true")
    parser.add_argument("--allow-partial", action="store_true")
    parser.add_argument("--print-directory", action="store_true")
    parser.add_argument("--count-tasks", action="store_true")
    parser.add_argument("--verify-smoke", action="store_true")
    args = parser.parse_args()
    result = main(args)
    if isinstance(result, dict) and "results" in result:
        result = {k: v for k, v in result.items() if k != "results"}
    print(result if isinstance(result, (str, int)) else json.dumps(result, indent=2, allow_nan=False), flush=True)
    if isinstance(result, dict) and result.get("status") in ("solver_error", "extraction_error", "worker_error", "no_incumbent"):
        raise SystemExit(1)
    if isinstance(result, dict) and result.get("status") == "interrupted":
        raise SystemExit(75)


if __name__ == "__main__":
    cli()
