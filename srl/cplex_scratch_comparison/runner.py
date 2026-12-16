"""Incumbent persistence, two-hour accounting and a watchdog for owned processes."""

import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import threading
import time
import traceback

from docplex.cp.solver.solver_listener import CpoSolverListener

from srl.cplex_scratch_comparison.common import (
    publish_json, file_hash, finite, stamp, runtime, exclusive_lock, digest_json,
)
from srl.cplex_scratch_comparison.model import build_model, apply_starting_point, constraint_fingerprint
from srl.cplex_scratch_comparison.solutions import extract_snapshot, replay_audit


def native_metrics(result):
    return finite({"solve_status": result.get_solve_status(), "search_status": result.get_search_status(),
        "stop_cause": result.get_stop_cause(), "is_solution": result.is_solution(),
        "optimal": result.is_solution_optimal(), "objective_values": result.get_objective_values(),
        "objective_bounds": result.get_objective_bounds(), "objective_gaps": result.get_objective_gaps(),
        "solver_seconds": result.get_solve_time(), "solver_infos": dict(result.get_solver_infos())})


class Incumbents(CpoSolverListener):
    def __init__(self, cp, directory, stop_requested=lambda: False):
        super().__init__()
        self.cp, self.directory, self.stop_requested = cp, Path(directory), stop_requested
        self.started, self.best, self.latest, self.errors = time.monotonic(), None, None, []
        self.counter, self.solver = 0, None

    def solver_created(self, solver):
        self.solver = solver

    def result_found(self, solver, result):
        metrics = native_metrics(result)
        elapsed = time.monotonic()-self.started
        publish_json(self.directory/f"events/{self.counter:06d}.json", {"elapsed_seconds": elapsed, **metrics})
        self.counter += 1
        self.latest = metrics
        if result.is_solution():
            try:
                snapshot = extract_snapshot(self.cp, result)
                audit = replay_audit(self.cp, snapshot)
                path = self.directory/f"incumbents/{self.counter:06d}.json"
                publish_json(path, {"elapsed_seconds": elapsed, "native": metrics,
                    "snapshot": snapshot, "audit": audit})
                # A final CP replay of the best solution may repeat it; preserve
                # the smallest native objective tuple, never choose by validation J.
                key = tuple(metrics["objective_values"])
                if self.best is None or key < self.best[0]:
                    self.best = (key, path)
            except Exception as error:
                self.errors.append({"event": self.counter, "error": repr(error), "traceback": traceback.format_exc()})
                publish_json(self.directory/f"extraction_errors/{self.counter:06d}.json", self.errors[-1])
        if self.stop_requested():
            solver.abort_search()


def solve_direct(cp, directory, *, seconds, workers=2, execfile=None, starting_point=None):
    """Bounded solve for a worker or smoke; no training policy is loaded."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    fingerprint = constraint_fingerprint(cp.model)
    if starting_point is not None:
        apply_starting_point(cp, starting_point)
    (directory/"model.cpo").write_text(cp.model.get_cpo_string(add_source_location=False), encoding="utf-8")
    stopped = [False]
    listener = Incumbents(cp, directory, lambda: stopped[0])
    cp.model.add_solver_listener(listener)
    previous = {}
    def stop(signum, frame):
        stopped[0] = True
        if listener.solver is not None:
            threading.Thread(target=listener.solver.abort_search, daemon=True).start()
    if threading.current_thread() is threading.main_thread():
        for name in ("SIGTERM", "SIGUSR1"):
            if hasattr(signal, name):
                sig = getattr(signal, name)
                previous[sig] = signal.signal(sig, stop)
    begin = time.monotonic()
    publish_json(directory/"search_start.json", {"epoch": time.time(), "limit_seconds": seconds,
        "slurm_job_id": os.getenv("SLURM_JOB_ID"), "workers": workers,
        "constraint_sha256": fingerprint})
    failure, final = None, None
    try:
        with (directory/"native.log").open("w", encoding="utf-8", buffering=1) as log:
            options = {"TimeLimit": seconds, "TimeMode": "ElapsedTime", "Workers": workers,
                "RandomSeed": 0, "log_output": log, "solve_with_search_next": True}
            if execfile:
                options["execfile"] = execfile
            result = cp.model.solve(**options)
            final = native_metrics(result)
    except Exception as error:
        failure = {"error": repr(error), "traceback": traceback.format_exc()}
    finally:
        for sig, handler in previous.items():
            signal.signal(sig, handler)
    elapsed = time.monotonic()-begin
    record = {"status": "interrupted" if stopped[0] else ("solver_error" if failure else
            ("extraction_error" if listener.errors else ("complete" if listener.best else "no_incumbent"))),
        "native": final or listener.latest, "failure": failure, "extraction_errors": listener.errors,
        "best_incumbent": listener.best[1].relative_to(directory).as_posix() if listener.best else None,
        "search_wall_seconds": elapsed, "search_limit_seconds": seconds,
        "constraint_sha256": fingerprint, "runtime": runtime(), "test_scenarios_opened": False}
    publish_json(directory/"worker_result.json", record)
    return record


def budget_state(directory, limit):
    """Unknown hard-kill time exhausts the remaining budget conservatively."""
    directory = Path(directory)
    charged, uncertain, best = 0., False, None
    for attempt in sorted((directory/"attempts").glob("*")):
        accounting = attempt/"accounting.json"
        if accounting.exists():
            charged += json.loads(accounting.read_bytes())["charged_search_seconds"]
        elif (attempt/"search_start.json").exists():
            # No automatic fresh two hours after a hard-killed parent.
            charged, uncertain = float(limit), True
        for incumbent in (attempt/"incumbents").glob("*.json"):
            value = json.loads(incumbent.read_bytes())
            key = tuple(value["native"]["objective_values"])
            if best is None or key < best[0]:
                best = (key, incumbent)
    return {"charged_seconds": min(float(limit), charged), "remaining_seconds": max(0., limit-charged),
        "uncertain_hard_kill": uncertain, "best_incumbent": str(best[1]) if best else None}


def tree_rss(pid):
    try:
        import psutil
        process = psutil.Process(pid)
        return sum(p.memory_info().rss for p in [process, *process.children(recursive=True)] if p.is_running())
    except (ImportError, OSError):
        return None
    except Exception:
        return None


def terminate_owned(process, *, force=False):
    if process.poll() is not None:
        return
    if os.name == "nt":
        # Only the process tree whose PID was returned by our own Popen call.
        subprocess.run(["taskkill", "/PID", str(process.pid), "/T", "/F"], capture_output=True)
    else:
        try:
            os.killpg(process.pid, signal.SIGKILL if force else signal.SIGTERM)
        except ProcessLookupError:
            pass


def run_task(protocol, dataset, base, proof, task, *, config_path):
    base = Path(base)
    directory = base/f"tasks/{task['index']:03d}_{task['objective']}"
    directory.mkdir(parents=True, exist_ok=True)
    identity = {"task": task, "protocol_sha256": digest_json(proof),
        "bank_sha256": file_hash(base/f"banks/{task['instance_id']}.json")}
    with exclusive_lock(directory/"run.lock"):
        publish_json(directory/"identity.json", identity)
        if (directory/"result.json").exists():
            return json.loads((directory/"result.json").read_bytes())
        budget = budget_state(directory, protocol.search_seconds)
        attempt = directory/"attempts"/stamp()
        if budget["remaining_seconds"] > 0:
            attempt.mkdir(parents=True, exist_ok=False)
            publish_json(attempt/"launch.json", {"identity": identity, "epoch": time.time(),
                "remaining_seconds": budget["remaining_seconds"], "runtime": runtime()})
            publish_json(attempt/"request.json", {"config_path": str(config_path), "task": task,
                "seconds": budget["remaining_seconds"], "starting_incumbent": budget["best_incumbent"],
                "proof_sha256": digest_json(proof)})
            command = [sys.executable, "-m", "srl.cplex_scratch_comparison", "--config", str(config_path),
                "--stage", "worker", "--attempt-dir", str(attempt), "--execute"]
            creation = {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.CREATE_NO_WINDOW} if os.name == "nt" else {"start_new_session": True}
            started, peak, stop_at, reason = time.time(), None, None, None
            with (attempt/"worker_stdout.log").open("wb") as stdout, (attempt/"worker_stderr.log").open("wb") as stderr:
                process = subprocess.Popen(command, stdout=stdout, stderr=stderr, **creation)
                old = {}
                def stop(signum, frame):
                    nonlocal stop_at, reason
                    reason, stop_at = "signal", stop_at or time.time()
                    terminate_owned(process)
                for name in ("SIGTERM", "SIGUSR1"):
                    if hasattr(signal, name):
                        sig = getattr(signal, name)
                        old[sig] = signal.signal(sig, stop)
                try:
                    while process.poll() is None:
                        memory = tree_rss(process.pid)
                        peak = max(peak or 0, memory) if memory is not None else peak
                        start_path = attempt/"search_start.json"
                        search = json.loads(start_path.read_bytes()) if start_path.exists() else None
                        deadline = search["epoch"]+budget["remaining_seconds"]+10 if search else started+300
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
                    for sig, handler in old.items():
                        signal.signal(sig, handler)
            start_path = attempt/"search_start.json"
            worker_path = attempt/"worker_result.json"
            worker = json.loads(worker_path.read_bytes()) if worker_path.exists() else None
            search_start = json.loads(start_path.read_bytes())["epoch"] if start_path.exists() else None
            charged = min(budget["remaining_seconds"], max(0., time.time()-search_start)) if search_start is not None else 0.
            publish_json(attempt/"accounting.json", {"charged_search_seconds": charged,
                "attempt_wall_seconds": time.time()-started, "returncode": process.returncode,
                "peak_process_tree_rss_bytes": peak, "termination_reason": reason,
                "worker_status": worker["status"] if worker else "worker_did_not_finish"})
            budget = budget_state(directory, protocol.search_seconds)
            # Graceful interruptions remain resumable within the original budget.
            if reason == "signal" or (worker and worker["status"] == "interrupted"):
                return {"status": "interrupted", "task": task, "budget": budget}
        else:
            worker = None
        incumbent = Path(budget["best_incumbent"]) if budget["best_incumbent"] else None
        best = json.loads(incumbent.read_bytes()) if incumbent else None
        status = "complete" if best else "no_incumbent"
        if budget["uncertain_hard_kill"]:
            status = "budget_uncertain_after_hard_kill"
        elif worker and worker["status"] in ("solver_error", "extraction_error"):
            status = worker["status"]
        elif worker is None and budget["remaining_seconds"] > 0:
            status = "worker_error"
        result = {"status": status, "task": task, "identity": identity, "budget": budget,
            "best_incumbent": incumbent.relative_to(base).as_posix() if incumbent else None,
            "best_incumbent_sha256": file_hash(incumbent) if incumbent else None,
            "native_final": worker["native"] if worker else None,
            "solver_failure": worker["failure"] if worker else None,
            "test_scenarios_opened": False}
        publish_json(directory/"result.json", result)
        return result
