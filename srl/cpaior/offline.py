"""Score the locked CPAIOR plans once on each case's ordered held-out bank."""

import argparse
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter, time
from uuid import uuid4

import numpy as np

from srl.cplex_scratch_comparison.common import exclusive_lock, file_hash
from srl.cpaior.cohort import _publish_json
from srl.cpaior.final_runs import ACTIVE, _require_digest, attempts_for, read_accounting
from srl.cpaior.protocol import PublicProject, ScenarioBankRef, ScoreRecord, fingerprint, integer
from srl.cpaior.runner import Journal, read_json
from srl.cpaior.scoring import SCORER_VERSION, score_held_out


def verify_deployment(path, protocol_hash, *, check_journals=True):
    envelope = read_json(path)
    deployment = envelope["deployment"]
    if (deployment["schema_version"] != 1 or envelope["sha256"] != fingerprint(deployment)
            or deployment["protocol_hash"] != protocol_hash
            or [fingerprint(entry["task"]) for entry in deployment["journals"]]
            != [fingerprint(task) for task in deployment["matrix"]]):
        raise ValueError("Deployment lock disagrees with the protocol or its checksum")
    if check_journals:
        for entry in deployment["journals"]:
            verify_locked_journal(entry)
    return deployment, envelope["sha256"]


def verify_locked_journal(entry):
    root = Path(entry["journal"]).resolve()
    for relative, expected in entry["files"].items():
        path = (root / relative).resolve()
        if not path.is_relative_to(root) or file_hash(path) != expected:
            raise ValueError(f"Locked journal changed: {path}")


def _case(deployment, case_id):
    entries = [entry for entry in deployment["journals"] if entry["task"]["case_id"] == case_id]
    if not entries:
        raise ValueError("Case is absent from the deployment lock")
    project = PublicProject.from_dict(entries[0]["project"])
    plans, links = {}, []
    for entry in entries:
        if fingerprint(entry["project"]) != fingerprint(project.to_dict()):
            raise ValueError("Case journals disagree on the public project")
        task = entry["task"]
        for link in entry["links"]:
            digest = link["plan_hash"]
            _require_digest(digest)
            if f"plans/{digest}.json" not in entry["files"]:
                raise ValueError("Plan is absent from the deployment lock")
            plans.setdefault(digest, entry["journal"])
            links.append({**link, "case_id": case_id, "series_id": task["series_id"],
                          "replicate": task["replicate"], "learner_seed": task["learner_seed"]})
    return project, plans, links


def _key(case_id, bank_ref, digest):
    return fingerprint([case_id, bank_ref.bank_id, SCORER_VERSION, digest])


def _cached(path, *, digest, bank_ref):
    envelope = read_json(path / "score.json")
    metadata = envelope["archive"]
    score = ScoreRecord.from_dict(metadata["score"])
    if (envelope["sha256"] != fingerprint(metadata)
            or score.plan_hash != digest or score.bank_id != bank_ref.bank_id or score.evaluator_version != SCORER_VERSION
            or score.scenario_count != bank_ref.scenario_count or score.purpose != "held_out"
            or file_hash(path / "costs.npz") != metadata["scenario_payload_sha256"]):
        raise ValueError(f"Invalid archived score: {path}")
    return metadata


def _publish_score(folder, project, plan, bank, chunk_size):
    start = perf_counter()
    costs = np.empty(bank.ref.scenario_count, dtype=np.float64)
    offset = 0

    def append(chunk):
        nonlocal offset
        costs[offset:offset + len(chunk)] = chunk
        offset += len(chunk)

    score = score_held_out(project, plan, bank, chunk_size=chunk_size, scenario_sink=append)
    if offset != len(costs):
        raise ValueError("Scenario cost count disagrees with the reference bank")
    with TemporaryDirectory(prefix=".score-", dir=folder.parent) as temporary:
        stage = Path(temporary) / "artifact"
        stage.mkdir()
        np.savez_compressed(stage / "costs.npz", costs=costs)
        record = {"score": score.to_dict(), "scenario_payload_sha256": file_hash(stage / "costs.npz"),
                  "seconds": perf_counter() - start}
        _publish_json(stage / "score.json", {"archive": record, "sha256": fingerprint(record)})
        os.rename(stage, folder)


def score_case(deployment_path, protocol_hash, case_id, bank_factory, output, *, chunk_size=4096,
               max_plans=None):
    deployment, lock_hash = verify_deployment(deployment_path, protocol_hash)
    project, plan_sources, links = _case(deployment, case_id)
    root = Path(output) / case_id
    chunk_size = integer(chunk_size, "Chunk size", 1)
    if max_plans is not None:
        max_plans = integer(max_plans, "Plans per scoring attempt", 1)
    with exclusive_lock(root / ".writer.lock"):
        bank = bank_factory(project)
        ref = bank.ref
        if (ref.project_hash != project.project_hash or ref.scenario_count != deployment["scenario_count"]
                or ref.source_id != case_id or ref.purpose != "held_out"):
            raise ValueError("Held-out bank does not match the locked case")
        _publish_json(root / "bank.json", {"deployment_sha256": lock_hash, "bank": ref.to_dict()})
        artifact_root = root / "plans"
        artifact_root.mkdir(exist_ok=True)
        scores, missing, new_count = {}, [], 0
        for digest, source in sorted(plan_sources.items()):
            key = _key(case_id, ref, digest)
            folder = artifact_root / key
            if not folder.exists():
                if max_plans is not None and new_count >= max_plans:
                    missing.append(digest)
                    continue
                plan = Journal(source, project).plan(digest)
                _publish_score(folder, project, plan, bank, chunk_size)
                new_count += 1
            metadata = _cached(folder, digest=digest, bank_ref=ref)
            scores[digest] = {"score_path": f"plans/{key}/score.json", "cost_path": f"plans/{key}/costs.npz",
                              "score": metadata["score"]}
        if not missing:
            _publish_json(root / "index.json", {"schema_version": 1, "deployment_sha256": lock_hash,
                                               "case_id": case_id, "bank": ref.to_dict(), "scores": scores,
                                               "links": [{**link, "score_key": _key(case_id, ref, link["plan_hash"])}
                                                         for link in links]})
        return {"case_id": case_id, "expected_unique_plans": len(plan_sources), "scored_unique_plans": len(scores),
                "new_scores": new_count, "missing_plan_hashes": missing}


def scoring_coverage(deployment_path, protocol_hash, output, *, jobs=None):
    """Reconcile partial and finished offline work without opening a bank."""
    deployment, lock_hash = verify_deployment(deployment_path, protocol_hash)
    jobs = {} if jobs is None else jobs
    report = []
    for case_id in sorted({task["case_id"] for task in deployment["matrix"]}):
        project, sources, _ = _case(deployment, case_id)
        root = Path(output) / case_id
        metadata = root / "bank.json"
        missing = set(sources)
        if metadata.exists():
            bank = read_json(metadata)
            if bank["deployment_sha256"] != lock_hash:
                raise ValueError("Offline bank reference belongs to a different deployment lock")
            ref = ScenarioBankRef.from_dict(bank["bank"])
            if (ref.source_id != case_id or ref.project_hash != project.project_hash
                    or ref.scenario_count != deployment["scenario_count"] or ref.purpose != "held_out"):
                raise ValueError("Offline bank reference disagrees with the locked case")
            for digest in sources:
                folder = root / "plans" / _key(case_id, ref, digest)
                if folder.exists():
                    _cached(folder, digest=digest, bank_ref=ref)
                    missing.remove(digest)
        status = "finished" if not missing and (root / "index.json").is_file() else (
            "partial" if metadata.exists() else "missing")
        attempts = attempts_for(Path(output), f"cpaior-offline-{case_id}", jobs, case_id=case_id)
        report.append({"case_id": case_id, "status": status, "expected_unique_plans": len(sources),
                       "scored_unique_plans": len(sources) - len(missing), "missing_plan_hashes": sorted(missing),
                       "attempts": attempts, "active": any(attempt.get("state") in ACTIVE for attempt in attempts)})
    return report


def main(argv=None):
    from srl.cpaior.streams import HeldOutBank

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--deployment-lock", type=Path, required=True)
    parser.add_argument("--protocol-lock", type=Path, required=True)
    parser.add_argument("--streams", type=Path)
    parser.add_argument("--case")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--chunk-size", type=int, default=4096)
    parser.add_argument("--max-plans", type=int)
    parser.add_argument("--accounting", type=Path)
    parser.add_argument("--status", action="store_true")
    args = parser.parse_args(argv)
    protocol_hash = file_hash(args.protocol_lock)
    if args.status:
        print(json.dumps(scoring_coverage(args.deployment_lock, protocol_hash, args.output,
                                         jobs=read_accounting(args.accounting)), indent=2))
        return
    if args.streams is None or args.case is None:
        parser.error("Scoring requires prepared streams and a locked case ID")
    job_id = os.environ.get("SLURM_JOB_ID")
    partition = os.environ.get("SLURM_JOB_PARTITION")
    if not job_id or partition != "24CPUNodes":
        parser.error("Final scoring requires a Slurm allocation on 24CPUNodes")
    attempt = args.output / "attempts" / f"{job_id}-{uuid4().hex}"
    start = {"job_id": job_id, "partition": partition, "case_id": args.case,
             "run_id": f"cpaior-offline-{args.case}-{job_id}", "started": time()}
    _publish_json(attempt / "start.json", start)
    began = perf_counter()
    result = score_case(
        args.deployment_lock, protocol_hash, args.case,
        lambda project: HeldOutBank(args.streams / "cases" / args.case / "held-out.json", args.streams / "pmfs"),
        args.output, chunk_size=args.chunk_size, max_plans=args.max_plans)
    _publish_json(attempt / "finish.json", {**start, "seconds": perf_counter() - began, **result})
    print(json.dumps(result))


if __name__ == "__main__":
    main()
