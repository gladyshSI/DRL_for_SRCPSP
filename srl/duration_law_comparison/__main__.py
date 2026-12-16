"""Prepare, smoke, solve or report the isolated CPU duration-law experiment."""

import argparse
from dataclasses import replace
import json
import os
from pathlib import Path
import shutil

from rl.graph_dataset import PROJECT_ROOT
from srl.duration_law_comparison.common import (
    DEFAULT_CONFIG, allocation_guard, cpu_runtime, load_config,
)
from srl.duration_law_comparison.data import experiment_base, experiment_cohort, prepare, verify_prepared
from srl.duration_law_comparison.reporting import pending_indices


def main(args):
    config = load_config(args.config)
    if args.local_fixture:
        if args.stage not in ("plan", "smoke", "worker", "report"):
            raise ValueError("Local fixtures cannot execute production preparation/solves")
        executable = shutil.which("cpoptimizer") or shutil.which("cpoptimizer.exe") or config.execfile
        config = replace(config, instances_per_size=1, execfile=executable)
    if args.print_directory:
        return str(experiment_base(config, local_fixture=args.local_fixture))
    if args.count_tasks:
        return config.task_count
    if args.pending_indices:
        _, proof, tasks = verify_prepared(config, local_fixture=args.local_fixture)
        return ",".join(map(str, pending_indices(proof, tasks)))
    if args.verify_smoke:
        from srl.duration_law_comparison.smoke import require_smoke
        base, proof, _ = verify_prepared(config)
        return {"matching_smoke": str(require_smoke(base, proof))}
    if args.stage == "plan" or not args.execute:
        try:
            records, _, _, reference = experiment_cohort(config, local_fixture=args.local_fixture)
            readiness = {"data_ready": True, "selected_projects": len(records)}
            if reference:
                readiness["uniform_reference_protocol_sha256"] = reference.protocol_sha256
        except (ValueError, FileNotFoundError, KeyError, TypeError) as error:
            readiness = {"data_ready": False, "reason": str(error)}
        return {"directory": str(experiment_base(config, local_fixture=args.local_fixture)),
            "config": config.to_dict(), "task_count": config.task_count, "method_result_rows": 2*config.task_count,
            "solver_hours_upper_bound": config.task_count*config.search_seconds/3600,
            "allocated_search_cpu_hours_upper_bound": config.task_count*config.search_seconds*2/3600,
            "jobs_submitted": False, **readiness}
    if not args.local_fixture:
        allocation_guard()
    cpu_runtime()
    if args.stage == "prepare":
        base, _, tasks = prepare(config)
        return {"prepared": True, "directory": str(base), "cases": len(tasks)}
    if args.stage == "smoke":
        from srl.duration_law_comparison.smoke import smoke
        base, proof, tasks = prepare(config, local_fixture=args.local_fixture)
        return smoke(config, PROJECT_ROOT, base, proof, tasks, seconds=args.smoke_seconds)
    base, proof, tasks = verify_prepared(config, local_fixture=args.local_fixture)
    if args.stage == "report":
        from srl.duration_law_comparison.reporting import report
        return report(config, base, proof, tasks)
    if args.stage == "worker":
        from srl.duration_law_comparison.runner import run_worker
        if not args.attempt_dir:
            raise ValueError("Worker requires --attempt-dir")
        return run_worker(config, base, proof, tasks, args.attempt_dir)
    if args.stage == "solve":
        from srl.duration_law_comparison.runner import run_case
        from srl.duration_law_comparison.smoke import require_smoke
        require_smoke(base, proof)
        if not 0 <= args.task_index < len(tasks):
            raise ValueError("Task index outside prepared matrix")
        return run_case(config, PROJECT_ROOT, base, proof, tasks[args.task_index], Path(args.config).resolve())
    raise ValueError("Unknown experiment stage")


def cli():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=DEFAULT_CONFIG)
    parser.add_argument("--stage", choices=("plan", "prepare", "smoke", "solve", "worker", "report"), default="plan")
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--task-index", type=int, default=int(os.getenv("SLURM_ARRAY_TASK_ID", "0")))
    parser.add_argument("--attempt-dir")
    parser.add_argument("--smoke-seconds", type=int, default=60)
    parser.add_argument("--local-fixture", action="store_true")
    parser.add_argument("--print-directory", action="store_true")
    parser.add_argument("--count-tasks", action="store_true")
    parser.add_argument("--pending-indices", action="store_true",
                        help="Print prepared Slurm indices that require at least one fresh solve")
    parser.add_argument("--verify-smoke", action="store_true")
    result = main(parser.parse_args())
    print(json.dumps(result, indent=2, allow_nan=False) if isinstance(result, dict) else result, flush=True)
    if isinstance(result, dict):
        if result.get("status") == "interrupted":
            raise SystemExit(75)
        if result.get("successful") is False or result.get("status") in (
                "solver_error", "extraction_error", "worker_error", "no_incumbent", "evaluation_error"):
            raise SystemExit(1)
        if result.get("coaml_status", "complete") != "complete":
            raise SystemExit(1)


if __name__ == "__main__":
    cli()
