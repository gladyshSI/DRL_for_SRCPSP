"""Reconcile the locked CPAIOR series matrix and freeze committed deployments."""

import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import shlex

from srl.cplex_scratch_comparison.common import file_hash
from rl.actor import PROJECT_ROOT
from srl.cpaior.cohort import _publish_json
from srl.cpaior.history import EmpiricalHistory
from srl.cpaior.manifest import DEFAULT_MANIFEST, load_manifest
from srl.cpaior.pilot import verify_lock
from srl.cpaior.protocol import ObservationPrefix, PublicProject, ReleaseRecord, RevealedObservation, ScoreRecord
from srl.cpaior.protocol import fingerprint
from srl.cpaior.runner import ADAPTIVE, CP_DET, CP_LEX, FROZEN, METHODS, Journal, inventory, read_json
from srl.cpaior.fixed_order_cp import METHOD as FIXED
from srl.cpaior.scoring import score_realized

ACTIVE = {"PENDING", "RUNNING", "CONFIGURING", "COMPLETING", "RESIZING", "SUSPENDED",
          "REQUEUED", "REQUEUE_FED", "REQUEUE_HOLD", "SIGNALING", "STAGE_OUT"}


def series_path(root, task):
    return Path(root) / task["series_id"] / f"seed-{task['learner_seed']}"


def job_tag(task):
    return f"cpaior-{task['series_id']}-{task['learner_seed']}"


def read_accounting(path):
    """Read sacct -n -P -X -o JobIDRaw,JobName,Partition,State,ExitCode,ElapsedRaw,Comment."""
    jobs = {}
    if path is not None:
        for line in Path(path).read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            job, name, partition, state, exit_code, elapsed, comment = line.split("|", 6)
            jobs[job.strip()] = {"job_id": job.strip(), "name": name.strip(), "partition": partition.strip(),
                                 "state": state.split()[0].rstrip("+"), "exit_code": exit_code.strip(),
                                 "elapsed_seconds": int(elapsed.strip() or 0), "tag": comment.strip()}
    return jobs


def attempts_for(root, tag, jobs, *, case_id=None):
    records, found = [], set()
    for start in sorted((root / "attempts").glob("*/start.json")):
        entry = read_json(start)
        if case_id is not None and entry.get("case_id") != case_id:
            continue
        finish = start.with_name("finish.json")
        if finish.exists():
            entry.update(read_json(finish))
        entry["attempt"] = start.parent.name
        entry.update(jobs.get(str(entry["job_id"]), {}))
        records.append(entry)
        found.add(str(entry["job_id"]))
    for job, record in jobs.items():
        if record["tag"] == tag and job not in found:
            records.append(record)
    return records


def cohort_projects(index_path):
    index_path = Path(index_path)
    for row in read_json(index_path)["graphs"]:
        path = index_path.parent.parent / row["public_path"]
        project = PublicProject.from_dict(read_json(path))
        if project.project_hash != row["project_hash"] or project.project_id != row["graph_id"]:
            raise ValueError("Cohort public record does not match its index")
        yield row["graph_id"], project


def _flags(result):
    attempts = [result.get("native")]
    if result["method"] == FIXED and not result["carried_forward"]:
        attempts = [result[k]["native"] for k in ("reconstruction", "relocation")]
    timeout = any(native and (("limit" in str(native.get("stop_cause")).lower())
                              or "timeout" in str(native.get("stop_cause")).lower()
                              or "time limit" in str(native.get("stop_cause")).lower())
                  for native in attempts)
    return {"fallback": result.get("fallback_reason") is not None,
            "timeout": bool(timeout), "carried_forward": result.get("carried_forward", False)}


def audit_journal(project, manifest, task, root, episodes):
    """Verify completed chronology and return its scoring links and file hashes."""
    root = Path(root)
    journal = Journal(root, project)
    files, loaded_plans, links = {}, {}, []

    def load(relative):
        path = root / relative
        payload = path.read_bytes()
        files[relative] = hashlib.sha256(payload).hexdigest()
        return json.loads(payload)

    def plan(digest):
        if digest not in loaded_plans:
            _require_digest(digest)
            path = f"plans/{digest}.json"
            snapshot = journal.plan(digest)
            snapshot.validate(project)
            loaded_plans[digest] = snapshot
            files[path] = file_hash(root / path)
        return loaded_plans[digest]

    identity = load("run.json")
    expected = {"case_id": task["case_id"], "series_id": task["series_id"], "seed": task["learner_seed"],
                "project_hash": project.project_hash, "episodes": episodes}
    if any(identity[key] != value for key, value in expected.items()) or (
            fingerprint(identity["manifest"]) != fingerprint(asdict(manifest))):
        raise ValueError("Run identity disagrees with the locked matrix")
    horizon = manifest.max_history
    expected_complete = {"observations": horizon, "deployments": horizon - 1, "prospective_history": horizon,
                         "method_count": len(METHODS), "training_checkpoints": list(manifest.checkpoints)}
    if load("complete.json") != expected_complete:
        raise ValueError("Completion counts disagree with the manifest")
    if {p.name for p in (root / "observations").glob("*.json")} != {f"{h}.json" for h in range(1, horizon + 1)}:
        raise ValueError("Missing or extra physical observations")
    if {p.name for p in (root / "releases").iterdir()} != {str(h) for h in range(1, horizon + 1)}:
        raise ValueError("Missing or extra release directories")
    training = {}
    for method in ADAPTIVE:
        folder = root / "training" / method
        present = {p.name for p in folder.glob("history-*") if p.is_dir()}
        if present != {f"history-{h}" for h in manifest.checkpoints}:
            raise ValueError(f"{method} checkpoint inventory disagrees with the manifest")
        if not (folder / "episodes.png").is_file():
            raise ValueError(f"{method} monitoring plot is missing")
        for index, h in enumerate(manifest.checkpoints, 1):
            folder_name = f"training/{method}/history-{h}"
            trace = load(f"{folder_name}/trace.json")
            if (not (root / folder_name / "state.pt").stat().st_size or trace["history"] != h
                    or len(trace["episodes"]) != episodes or trace["shared_episodes"] != episodes
                    or [row["episode"] for row in trace["episodes"]] != list(range(1, episodes + 1))
                    or trace["learner"]["completed_episodes"] != index * episodes
                    or trace["learner"]["last_trained_history"] != h):
                raise ValueError(f"{method} has an incomplete checkpoint at history {h}")
            training[method, h] = trace
    observations = [RevealedObservation.from_dict(load(f"observations/{h}.json"))
                    for h in range(1, horizon + 1)]
    if any(row.series_id != task["series_id"] or row.observation_index != index
           for index, row in enumerate(observations, 1)):
        raise ValueError("Observation indices or series identities disagree")
    prefix = ObservationPrefix.start(project, observations[0])
    history = EmpiricalHistory.from_prefix(project, prefix)
    known_prefixes, frozen_parents, learner, previous_cp = {}, {}, {}, {}
    reference = load("reference.json")
    ref = ReleaseRecord.from_dict(reference["release"])
    if (ref.kind != "reference" or ref.method_id != FROZEN or ref.prefix_id != prefix.prefix_id
            or ref.series_id != prefix.series_id or ref.plan_hash != reference["result"]["plan_hash"]):
        raise ValueError("Invalid pre-training reference")
    plan(ref.plan_hash)
    links.append({"history": 1, "method": FROZEN, "kind": "reference", "plan_hash": ref.plan_hash})
    for h in range(1, horizon + 1):
        prefix_id = prefix.prefix_id
        known_prefixes[prefix_id] = history.nominal_durations
        event = load(f"releases/{h}/commit.json")
        expected_kind = "prospective" if h == horizon else "deployment"
        if event["prefix_id"] != prefix_id or event["history"] != h or set(event["methods"]) != set(METHODS):
            raise ValueError("Committed methods or prefix disagree with the manifest")
        outcomes = None
        path = f"releases/{h}/realized.json"
        if h == horizon:
            if (root / path).exists():
                raise ValueError("Prospective release cannot have a realized score")
        else:
            realized = load(path)
            outcomes = realized["scores"]
            if realized["observation_index"] != h + 1 or set(outcomes) != set(METHODS):
                raise ValueError("Realized scores do not pair all methods on the next observation")
        frozen = event["methods"][FROZEN]["release"]["plan_hash"]
        if h == 1 and frozen != ref.plan_hash:
            raise ValueError("Frozen deployment differs from its zero-update reference")
        frozen_parents[prefix_id] = frozen
        for method in METHODS:
            entry = event["methods"][method]
            release, result = ReleaseRecord.from_dict(entry["release"]), entry["result"]
            origin = release.plan_built_prefix_id
            if (release.series_id != prefix.series_id or release.method_id != method or release.current_history != h
                    or release.prefix_id != prefix_id or release.kind != expected_kind or origin not in known_prefixes
                    or result["plan_hash"] != release.plan_hash or result["plan_built_prefix_id"] != origin
                    or result["current_prefix_id"] != prefix_id or result["current_history"] != h):
                raise ValueError(f"Invalid {method} release at history {h}")
            snapshot = plan(release.plan_hash)
            if snapshot.nominal_durations != known_prefixes[origin]:
                raise ValueError("Committed nominal durations differ from the construction prefix")
            if method in (CP_DET, CP_LEX, FIXED):
                deployment = (release.plan_hash, origin)
                carried = result["carried_forward"]
                if ((carried and previous_cp.get(method) != deployment)
                        or (not manifest.cp.due(h, horizon) and not carried)
                        or (not carried and origin != prefix_id)):
                    raise ValueError("CP deployment disagrees with its cadence or carried snapshot")
                previous_cp[method] = deployment
            at_checkpoint = method in ADAPTIVE and h in manifest.checkpoints
            if at_checkpoint:
                trace = training[method, h]
                if trace["prefix_id"] != prefix_id:
                    raise ValueError("Training trace cites a different observation prefix")
                learner[method] = trace["learner"]
            if (release.phase != ("post_training" if at_checkpoint else "inference")
                    or (method in ADAPTIVE and asdict(release.learner) != learner[method])):
                raise ValueError("Learner state changed outside its checkpoint or differs from its trace")
            if outcomes is not None:
                score = ScoreRecord.from_dict(outcomes[method])
                if score != score_realized(project, snapshot, observations[h]):
                    raise ValueError(f"Realized score failed replay at history {h} for {method}")
            links.append({"history": h, "method": method, "kind": expected_kind,
                          "plan_hash": release.plan_hash, "prefix_id": prefix_id,
                          "plan_built_prefix_id": origin, **_flags(result)})
            if method == FIXED:
                if result["parent_plan_hash"] != frozen_parents[origin]:
                    raise ValueError("Fixed-order parent differs from Frozen COAML at the solve prefix")
                for key, digest in (("original", result["parent_plan_hash"]),
                                    ("reconstructed", result["reconstruction"]["plan_hash"]),
                                    ("optimized", result["relocation"]["plan_hash"])):
                    if digest is not None:
                        variant, parent = plan(digest), plan(result["parent_plan_hash"])
                        if (variant.nominal_durations != parent.nominal_durations
                                or variant.assignments != parent.assignments
                                or variant.worker_orders != parent.worker_orders
                                or sum(variant.buffers) != sum(parent.buffers)
                                or (key == "reconstructed" and variant.buffers != parent.buffers)):
                            raise ValueError("Fixed-order control violates its parent restrictions")
                        links.append({"history": h, "method": method, "kind": key, "plan_hash": digest,
                                      "parent_plan_hash": result["parent_plan_hash"], "plan_built_prefix_id": origin})
        if h < horizon:
            prefix = history.advance(observations[h])
    return {"task": task, "journal": str(root.resolve()), "project": project.to_dict(), "files": files, "links": links}


def _require_digest(value):
    if not isinstance(value, str) or len(value) != 64 or any(c not in "0123456789abcdef" for c in value):
        raise ValueError("Invalid immutable plan hash")


def _unfinished_cells(path, manifest, status):
    cells = []
    for h in range(1, manifest.max_history + 1):
        release = path / "releases" / str(h)
        committed = (release / "commit.json").exists()
        for method in METHODS:
            cells.append({"history": h, "method": method,
                          "kind": "prospective" if h == manifest.max_history else "deployment",
                          "status": status if committed else "missing"})
    return cells


def reconcile(manifest, matrix, projects, root, episodes, *, jobs=None):
    coverage, journals = [], []
    jobs = {} if jobs is None else jobs
    for task in matrix:
        path = series_path(root, task)
        attempts = attempts_for(path, job_tag(task), jobs)
        row = {"task": task, "attempts": attempts,
               "active": any(entry.get("state") in ACTIVE for entry in attempts)}
        if not (path / "run.json").exists():
            row["status"] = "missing"
        elif not (path / "complete.json").exists():
            row["status"] = "partial"
        else:
            try:
                entry = audit_journal(projects[task["graph_id"]], manifest, task, path, episodes)
            except (OSError, ValueError, KeyError, TypeError) as error:
                row.update(status="invalid", error=str(error))
            else:
                row.update(status="finished", cells=[{**link, "status": "finished"} for link in entry["links"]])
                journals.append(entry)
        if "cells" not in row:
            row["cells"] = _unfinished_cells(path, manifest, row["status"])
        coverage.append(row)
    return coverage, journals


def freeze_deployments(manifest, matrix, coverage, journals, protocol_hash, output):
    if (len(journals) != len(matrix) or len(coverage) != len(matrix)
            or any(row["status"] != "finished" for row in coverage)
            or [fingerprint(entry["task"]) for entry in journals] != [fingerprint(task) for task in matrix]):
        raise ValueError("Deployment lock requires complete, valid coverage of the locked matrix")
    payload = {"schema_version": 1, "protocol_hash": protocol_hash, "scenario_count": manifest.held_out_scenarios,
               "matrix": matrix, "journals": journals}
    _publish_json(Path(output), {"deployment": payload, "sha256": fingerprint(payload)})
    return payload


def submit_commands(coverage, *, device, manifest_path, cohort, streams, output, lock, episodes, mode="--dry-run"):
    def shell_path(value):
        path = Path(value)
        return (path.relative_to(PROJECT_ROOT) if path.is_relative_to(PROJECT_ROOT) else path).as_posix()

    for row in coverage:
        task = row["task"]
        if row["status"] in ("finished", "invalid") or row.get("active"):
            continue
        command = ["bash", "srl/cluster/submit_cpaior.sh", mode, f"series-{device}",
                   "--manifest", shell_path(manifest_path), "--cohort", shell_path(cohort),
                   "--streams", shell_path(streams), "--output", shell_path(output),
                   "--lock", shell_path(lock), "--episodes", str(episodes),
                   "--case", task["case_id"], "--replicate", str(task["replicate"]), "--seed", str(task["learner_seed"])]
        yield f"CPAIOR_JOB_TAG={shlex.quote(job_tag(task))} {shlex.join(command)}"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("commands", "reconcile", "freeze"))
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--protocol-lock", type=Path)
    parser.add_argument("--cohort", type=Path)
    parser.add_argument("--streams", type=Path)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--accounting", type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--emit-submit", action="store_true")
    args = parser.parse_args(argv)
    manifest = load_manifest(args.manifest)
    jobs = read_accounting(args.accounting)
    if args.protocol_lock:
        locked = read_json(args.protocol_lock)
        matrix, episodes = locked["matrix"], locked["episodes"]
        verify_lock(args.protocol_lock, manifest, episodes, matrix[0])
    elif args.stage == "commands" and not args.emit_submit:
        matrix, episodes = inventory(manifest), manifest.assignment_srl.episode_cap
    else:
        parser.error("A verified pilot protocol lock is required")
    if args.emit_submit and args.accounting is None:
        parser.error("Supply current Slurm accounting before emitting live or retry commands")
    if args.cohort:
        coverage, entries = reconcile(manifest, matrix, dict(cohort_projects(args.cohort)), args.runs, episodes, jobs=jobs)
    elif args.stage == "commands" and not args.emit_submit:
        coverage = [{"task": task, "status": "missing", "active": False} for task in matrix]
    else:
        parser.error("Supply the cohort index")
    if args.stage == "commands":
        if args.emit_submit and args.streams is None:
            parser.error("Supply the prepared physical streams")
        for command in submit_commands(
                coverage, device=args.device, manifest_path=args.manifest, cohort=args.cohort or "<cohort>",
                streams=args.streams or "<streams>", output=args.runs, lock=args.protocol_lock or "<protocol-lock>",
                episodes=episodes, mode="--submit" if args.emit_submit else "--dry-run"):
            print(command)
        return
    if args.output is None:
        parser.error("Supply an output path")
    if args.stage == "freeze":
        freeze_deployments(manifest, matrix, coverage, entries, file_hash(args.protocol_lock), args.output)
    else:
        _publish_json(args.output, {"series": coverage})


if __name__ == "__main__":
    main()
