"""Frozen CPU inference and isolated, cumulatively bounded CP subprocesses."""

import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import traceback

from lib.problem import Problem
from srl.cplex_scratch_comparison.common import exclusive_lock, runtime, stamp
from srl.cplex_scratch_comparison.model import build_model
from srl.cplex_scratch_comparison.runner import budget_state, solve_direct, terminate_owned, tree_rss
from srl.cplex_scratch_comparison.solutions import schedule_from_snapshot
from srl.duration_law_comparison.common import digest, file_hash, project_path, read_json, write_json
from srl.duration_law_comparison.data import load_case
from srl.duration_law_comparison.reporting import empty_row, load_result, load_reused_result, measure, task_folder


def snapshot(schedule, *, ticks_per_unit=1):
    n = schedule.get_problem().n_jobs
    result = {"starts": [int(schedule.get_scheduled_start_time(j)) for j in range(n)],
            "workers": [int(schedule.get_scheduled_worker(j)) for j in range(n)],
            "worker_orders": schedule.get_execution_orders()}
    if ticks_per_unit != 1:
        result["ticks_per_unit"] = ticks_per_unit
    return result


def build_case_model(meta, bank):
    return build_model(Problem.from_dict(meta["true_problem"]), bank, "LEX",
                       ticks_per_unit=meta.get("ticks_per_unit", 1))


def run_coaml(config, root, base, proof, task, meta, bank):
    import torch
    from rl.policy_factory import build_policy
    from srl.construct_srl_schedule import construct_schedule

    row = empty_row(config, task, proof, meta, "frozen_COAML")
    ticks_per_unit = meta.get("ticks_per_unit", 1)
    output = task_folder(base, task) / "frozen_COAML.json"
    if output.exists():
        return load_result(output, row["identity"])
    begin = time.monotonic()
    try:
        policy = build_policy(checkpoint_path=project_path(root, config.checkpoint), device="cpu")
        policy.actor.requires_grad_(False)
        policy.buffer_policy.requires_grad_(False)
        before = policy.fingerprints()
        # Only the empirical Problem reaches schedule construction. Neither the
        # true PMFs, q/a parameters nor evaluation scenarios are actor inputs.
        with torch.inference_mode():
            time_units = {"ticks_per_unit": ticks_per_unit} if ticks_per_unit != 1 else {}
            schedule = construct_schedule(Problem.from_dict(meta["empirical_problem"]),
                                          policy.actor, policy.buffer_policy, **time_units)
        if before != policy.fingerprints():
            raise RuntimeError("Frozen model weights changed during inference")
        if any(p.device.type != "cpu" or p.requires_grad for model in (policy.actor, policy.buffer_policy)
               for p in model.parameters()):
            raise RuntimeError("Inference must remain frozen and on CPU")
        row.update(measure(schedule, bank, ticks_per_unit=ticks_per_unit),
                   status="complete", feasible=True, policy_fingerprints=before,
                   runtime=runtime())
        write_json(task_folder(base, task) / "coaml_schedule.json", snapshot(schedule, ticks_per_unit=ticks_per_unit))
    except Exception:
        row.update(status="inference_error", error=traceback.format_exc())
    row["runtime_seconds"] = time.monotonic()-begin
    write_json(output, row)
    return row


def run_worker(config, base, proof, tasks, attempt):
    """The worker reads optimization data only, never evaluation/calibration banks."""
    attempt = Path(attempt).resolve()
    if not attempt.is_relative_to((Path(base) / "tasks").resolve()):
        raise ValueError("Worker attempt escapes experiment tasks")
    request = read_json(attempt / "request.json")
    task = request["task"]
    if task != tasks[task["index"]] or request["proof_sha256"] != digest(proof):
        raise ValueError("Worker request identity differs")
    if not 0 < request["seconds"] <= config.search_seconds:
        raise ValueError("Worker search exceeds configured budget")
    meta, banks = load_case(base, proof, task, banks=("optimization",))
    durations = banks["optimization"]
    if durations.shape != (config.optimization_random_scenarios+1, task["n_jobs"]):
        raise ValueError("Incorrect nominal-plus-random scenario count")
    cp = build_case_model(meta, durations)
    starting = None
    if request["starting_incumbent"]:
        previous = Path(request["starting_incumbent"]).resolve()
        if not previous.is_relative_to((task_folder(base, task) / "cp/attempts").resolve()):
            raise ValueError("Starting incumbent must belong to this case")
        starting = read_json(previous)["snapshot"]
    return solve_direct(cp, attempt, seconds=request["seconds"], workers=2,
                        execfile=config.execfile, starting_point=starting)


def supervise(command, attempt, remaining):
    """Watch only our process group; SIGUSR1/TERM preserve graceful resume."""
    creation = ({"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.CREATE_NO_WINDOW}
                if os.name == "nt" else {"start_new_session": True})
    begin, peak, reason, stop_at = time.time(), None, None, None
    with (attempt / "worker_stdout.log").open("wb") as out, (attempt / "worker_stderr.log").open("wb") as err:
        process = subprocess.Popen(command, stdout=out, stderr=err, **creation)
        previous_handlers = {}
        def stop(signum, frame):
            nonlocal reason, stop_at
            reason, stop_at = "signal", stop_at or time.time()
            terminate_owned(process)
        for name in ("SIGTERM", "SIGUSR1"):
            if hasattr(signal, name):
                sig = getattr(signal, name)
                previous_handlers[sig] = signal.signal(sig, stop)
        try:
            while process.poll() is None:
                rss = tree_rss(process.pid)
                peak = max(peak or 0, rss) if rss is not None else peak
                start = attempt / "search_start.json"
                deadline = read_json(start)["epoch"]+remaining+10 if start.exists() else begin+300
                if time.time() >= deadline and stop_at is None:
                    reason, stop_at = "owned_search_watchdog", time.time()
                    terminate_owned(process)
                if stop_at is not None and time.time()-stop_at >= 10:
                    terminate_owned(process, force=True)
                time.sleep(.5)
            process.wait()
        finally:
            if process.poll() is None:
                terminate_owned(process, force=True)
                process.wait()
            for sig, handler in previous_handlers.items():
                signal.signal(sig, handler)
    search = attempt / "search_start.json"
    charged = min(remaining, max(0., time.time()-read_json(search)["epoch"])) if search.exists() else 0.
    record = {"charged_search_seconds": charged, "attempt_wall_seconds": time.time()-begin,
              "peak_process_tree_rss_bytes": peak, "returncode": process.returncode, "termination_reason": reason}
    write_json(attempt / "accounting.json", record)
    return record


def run_cp(config, base, proof, task, config_path):
    folder = task_folder(base, task) / "cp"
    if (folder / "result.json").exists():
        result = read_json(folder / "result.json")
        if result["proof_sha256"] != digest(proof) or result["task"] != task:
            raise ValueError("Cached CP result identity differs")
        return result
    budget = budget_state(folder, config.search_seconds)
    worker, accounting = None, None
    if budget["remaining_seconds"] > 0:
        attempt = folder / "attempts" / stamp()
        attempt.mkdir(parents=True, exist_ok=False)
        write_json(attempt / "launch.json", {"runtime": runtime(), "epoch": time.time()})
        write_json(attempt / "request.json", {"task": task, "proof_sha256": digest(proof),
            "seconds": budget["remaining_seconds"], "starting_incumbent": budget["best_incumbent"]})
        command = [sys.executable, "-m", "srl.duration_law_comparison", "--config", str(config_path),
                   "--stage", "worker", "--attempt-dir", str(attempt), "--execute"]
        # Fixture execution is explicit and never accepted as a production smoke.
        if proof["local_fixture_only"]:
            command.append("--local-fixture")
        accounting = supervise(command, attempt, budget["remaining_seconds"])
        if (attempt / "worker_result.json").exists():
            worker = read_json(attempt / "worker_result.json")
        budget = budget_state(folder, config.search_seconds)
    incumbent = Path(budget["best_incumbent"]) if budget["best_incumbent"] else None
    if budget["uncertain_hard_kill"]:
        status = "budget_uncertain_after_hard_kill"
    elif ((accounting and accounting["termination_reason"] == "signal")
          or (worker and worker["status"] == "interrupted")):
        status = "interrupted"
    elif worker and worker["status"] in ("solver_error", "extraction_error"):
        status = worker["status"]
    elif accounting and not worker:
        status = "worker_error"
    else:
        status = "complete" if incumbent else "no_incumbent"
    result = {"status": status, "task": task, "proof_sha256": digest(proof), "budget": budget,
              "best_incumbent": incumbent.relative_to(base).as_posix() if incumbent else None,
              "best_incumbent_sha256": file_hash(incumbent) if incumbent else None,
              "native_final": worker["native"] if worker else None,
              "failure": worker.get("failure") if worker else None}
    if status != "interrupted":
        write_json(folder / "result.json", result)
    return result


def run_case(config, root, base, proof, task, config_path):
    folder = task_folder(base, task)
    with exclusive_lock(folder / "case.lock"):
        meta, banks = load_case(base, proof, task, banks=("evaluation",))
        coaml_expected = empty_row(config, task, proof, meta, "frozen_COAML")
        coaml = load_reused_result(base, proof, task, "frozen_COAML", coaml_expected)
        if coaml is None:
            coaml = run_coaml(config, root, base, proof, task, meta, banks["evaluation"])
        cp_expected = empty_row(config, task, proof, meta, "CP-LEX")
        reused_cp = load_reused_result(base, proof, task, "CP-LEX", cp_expected)
        if reused_cp is not None:
            return {"status": reused_cp["status"], "coaml_status": coaml["status"],
                    "case_id": task["case_id"], "cp_feasible": reused_cp["feasible"]}
        cp = run_cp(config, base, proof, task, config_path)
        evaluation_begin = time.monotonic()
        row = {**cp_expected, "status": cp["status"]}
        ticks_per_unit = meta.get("ticks_per_unit", 1)
        row["cp_search_seconds"] = cp["budget"]["charged_seconds"]
        row["proven_optimal"] = False
        if cp["failure"]:
            row["error"] = str(cp["failure"])
        if cp["best_incumbent"]:
            path = Path(base) / cp["best_incumbent"]
            if file_hash(path) != cp["best_incumbent_sha256"]:
                raise ValueError("CP incumbent changed")
            try:
                incumbent = read_json(path)
                schedule, importer = schedule_from_snapshot(Problem.from_dict(meta["true_problem"]), incumbent["snapshot"])
                row.update(measure(schedule, banks["evaluation"], ticks_per_unit=ticks_per_unit), feasible=True,
                           native=incumbent["native"], import_audit=importer,
                           native_padded_sink_end=incumbent["native"]["objective_values"][0],
                            native_sink_delay_sum=incumbent["native"]["objective_values"][1]/ticks_per_unit)
                final = cp["native_final"] or {}
                row["proven_optimal"] = bool(final.get("optimal") and
                    final.get("objective_values") == incumbent["native"]["objective_values"])
            except Exception:
                row.update(status="evaluation_error", feasible=False, error=traceback.format_exc())
        row["runtime_seconds"] = sum(read_json(p)["attempt_wall_seconds"]
            for p in (folder / "cp/attempts").glob("*/accounting.json")) + time.monotonic()-evaluation_begin
        write_json(folder / "CP-LEX.json", row, immutable=False)
    return {"status": row["status"], "coaml_status": coaml["status"],
            "case_id": task["case_id"], "cp_feasible": row["feasible"]}
