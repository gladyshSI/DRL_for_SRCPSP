"""Submit the checkpoint DAG without introducing a concurrency limit."""

from dataclasses import dataclass
import getpass
import os
from pathlib import Path
import shlex
import shutil
import subprocess
from time import time

from srl.cpaior.scheduler_io import exclusive_lock, fingerprint, output_path, _publish_json, read_json


ACTIVE = {"PENDING", "RUNNING", "CONFIGURING", "COMPLETING", "RESIZING", "SUSPENDED",
          "REQUEUED", "REQUEUE_FED", "REQUEUE_HOLD", "SIGNALING", "STAGE_OUT"}


@dataclass(frozen=True)
class Allocation:
    job_id: str
    state: str
    tag: str
    reason: str = ""


def _scheduler(*args):
    if shutil.which(args[0]) is None:
        raise RuntimeError(
            f"Slurm command {args[0]!r} is unavailable. Run submission and live status on the cluster "
            "login host using bash srl/cluster/compare_cpaior_objectives.sh submit (or status)."
        )
    return subprocess.check_output(args, text=True, encoding="utf-8").splitlines()


def _tag(root, key):
    return "cpaior-chk-" + fingerprint([root.as_posix(), key])[:24]


def _latest(root, tag):
    paths = sorted((root / "submissions" / tag).glob("*.json"))
    return max((read_json(path) for path in paths), key=lambda row: row["submitted"], default=None)


def _allocations(receipts, live):
    if not live:
        return {}, {}
    queue = {}
    for line in _scheduler("squeue", "--noheader", "--user", getpass.getuser(), "--format=%i|%T|%r|%k"):
        job, state, reason, tag = map(str.strip, line.split("|", 3))
        if tag.startswith("cpaior-chk-"):
            queue[tag] = Allocation(job, state, tag, reason)
    historical = {}
    ids = sorted({row["job_id"] for row in receipts.values() if row is not None})
    for offset in range(0, len(ids), 100):
        query_ids = ",".join(ids[offset:offset + 100])
        for line in _scheduler("sacct", "-X", "-n", "-P", "-j", query_ids, "-o", "JobIDRaw,State"):
            if line.strip():
                job, state = map(str.strip, line.split("|", 1))
                historical[job] = state.split()[0].rstrip("+")
    return queue, historical


def task_states(root, tasks, *, live=None):
    tags = {key: _tag(root, key) for key, _, _ in tasks}
    receipts = {key: _latest(root, tag) for key, tag in tags.items()}
    if live is None:
        live = bool(shutil.which("squeue") and shutil.which("sacct"))
    queue, historical = _allocations(receipts, live)
    records = {}
    for key, stage, parents in tasks:
        receipt = receipts[key] or {}
        job_id = receipt.get("job_id")
        queued = queue.get(tags[key])
        state = "missing"
        scheduler_state = queued.state if queued else historical.get(job_id)
        if output_path(root, key).exists():
            state = "complete"
            job_id = read_json(output_path(root, key))["result"]["job_id"]
        elif queued is not None and queued.reason != "DependencyNeverSatisfied":
            job_id, state = queued.job_id, "active"
        elif queued is None and scheduler_state in ACTIVE:
            state = "active"
        elif queued is not None or job_id in historical:
            state = "failed"
        elif job_id is not None:
            state = "submitted" if live else "unverified"
        records[key] = {"status": state, "job_id": job_id, "stage": stage, "parents": parents,
                        "slurm_state": scheduler_state,
                        "reason": queued.reason if queued else None,
                        "dependency_jobs": receipt.get("dependency_jobs", {})}
    return records


def dispatch(manifest_path, manifest, root, tasks, *, pilot, live):
    from srl.cpaior.checkpoint_benchmark import design, read_lock

    if live:
        if read_json(root / "design.json") != design(manifest):
            raise ValueError("Run prepare for the selected laws before submitting")
        if not pilot:
            read_lock(manifest, root)
        case_prefixes = {f"{parts[0]}/{parts[1]}" for key, _, _ in tasks
                         if len(parts := key.split("/")) >= 3}
        missing = [prefix for prefix in sorted(case_prefixes)
                   if not (root / "prefixes" / f"{prefix}.json").is_file()]
        if missing:
            raise ValueError(f"Prepare the selected laws first. Missing prefix {missing[0]}")
        with exclusive_lock(root / ".submit.lock"):
            _dispatch(manifest_path, root, tasks, pilot=pilot, live=True)
    else:
        _dispatch(manifest_path, root, tasks, pilot=pilot, live=False)


def _dispatch(manifest_path, root, tasks, *, pilot, live):
    states = task_states(root, tasks, live=live)
    available = {}
    for index, (key, stage, parents) in enumerate(tasks, 1):
        prior = states[key]
        if prior["status"] == "complete":
            available[key] = None
            continue
        if prior["status"] in ("active", "submitted"):
            parent_jobs = {parent: available[parent] or states[parent]["job_id"] for parent in parents}
            stale = any(previous != parent_jobs[parent] for parent, previous in prior["dependency_jobs"].items()
                        if parent in parent_jobs and parent_jobs[parent] is not None)
            if not stale:
                available[key] = prior["job_id"]
                continue
            subprocess.run(["scancel", prior["job_id"]], check=True)
        dependencies = {parent: available[parent] for parent in parents if available[parent] is not None}
        env = {"CPAIOR_JOB_TAG": _tag(root, key)}
        if dependencies:
            env["CPAIOR_DEPENDENCY"] = "afterok:" + ":".join(dependencies.values())
        command = ["bash", "srl/cluster/submit_cpaior.sh", "--submit" if live else "--dry-run", stage,
                   "--manifest", str(manifest_path), "--root", str(root.parent if pilot else root), "--key", key]
        if pilot:
            command.append("--pilot")
        if live:
            reply = subprocess.check_output(command, env={**os.environ, "CPAIOR_DEPENDENCY": "", **env},
                                            text=True).strip()
            job_id = reply.split(";", 1)[0]
            if not job_id.isdecimal():
                raise ValueError(f"Unexpected sbatch response {reply!r}")
            receipt = {"key": key, "job_id": job_id, "stage": stage, "dependency_jobs": dependencies,
                       "submitted": time()}
            _publish_json(root / "submissions" / env["CPAIOR_JOB_TAG"] / f"{job_id}.json", receipt)
            print(f"{job_id}\t{key}", flush=True)
        else:
            job_id = f"JOB{index}"
            variables = " ".join(f"{name}={shlex.quote(value)}" for name, value in env.items())
            print(f"{job_id}\t{variables} {shlex.join(command)}")
        available[key] = job_id
