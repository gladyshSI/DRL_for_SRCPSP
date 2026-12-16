"""One scratch B/seed0 job. Never submit Slurm jobs or access reserved tests here."""

import argparse
from dataclasses import replace
from datetime import datetime, timezone
import json
import os
from pathlib import Path
from time import perf_counter

import torch

from rl.graph_dataset import PROJECT_ROOT
from rl.policy_factory import build_policy, load_policy
from rl.training_checkpoint import _digest, _environment
from srl.diagnose_critic_ranking import run_lock
from srl.large_scale_coaml.__main__ import stop_signals
from srl.large_scale_coaml.common import load_config
from srl.large_scale_coaml.data import SelectedDataset
from srl.large_scale_scratch_b.common import (
    DEFAULT_CONFIG, bind_protocol, load_spec, publish_json, file_hash, read_tensors,
    require_smoke, smoke_identity, implementations, peak_rss_bytes,
)
from srl.large_scale_scratch_b.trainer import Session
from srl.large_scale_scratch_b.reporting import training_report
from srl.large_scale_scratch_b.diagnostics import fixed_action_test, cuda_probe


def stamp():
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")


def local_fixture(spec):
    """Read existing observations for local plumbing only, never production readiness."""
    config = load_config(spec.source_config)
    source_path = PROJECT_ROOT/config.source_manifest
    source = json.loads(source_path.read_bytes())
    records = [r for split, count in (("train", 2), ("validation", 1)) for size in (32, 62)
        for r in [r for r in source["records"] if r["split"] == split and r["n_jobs"] == size][:count]]
    destination = PROJECT_ROOT/spec.directory/"fixtures/local_selection.json"
    publish_json(destination, {"schema_version": 1, "selection_seed": config.dataset_seed,
        "source_manifest": config.source_manifest, "source_manifest_sha256": file_hash(source_path),
        "graph_manifest_path": source["graph_manifest_path"],
        "graph_manifest_sha256": file_hash(PROJECT_ROOT/source["graph_manifest_path"]),
        "records": records, "prior_use_exclusions": [], "local_fixture_only": True})
    dataset = SelectedDataset(destination)
    constants = {"scale": .01, "gap_weight": .020113658235405587}
    proof = {"scope": "local_fixture_not_production", "dataset": dataset.metadata(),
        "spec": spec.to_dict(), "code": implementations(), "scale": constants["scale"],
        "gap_weight": constants["gap_weight"], "calibration_identity": "LOCAL_FIXTURE_ONLY"}
    return config, dataset, constants, proof


def smoke(spec, config, dataset, constants, proof, *, use_cuda=False):
    if use_cuda and os.getenv("SLURM_JOB_PARTITION") != spec.partition:
        raise RuntimeError("CUDA production smoke requires an allocation on RTX8000Nodes")
    directory = PROJECT_ROOT/spec.directory/"smoke"/stamp()
    small = config.profile("smoke")
    selected = dataset.subset(2, 1)
    outcomes = []
    for name in ("uninterrupted", "resumed"):
        session = Session(small, selected, "B", 0, directory/name, scale=constants["scale"],
            gap_weight=constants["gap_weight"], calibration_identity=proof["calibration_identity"], run_identity=proof)
        if name == "resumed":
            session.run(until=6)
            path = session.directory/session.last_checkpoint
            del session
            session = Session.resume(path, selected, expected_config=small, expected_identity=proof)
        session.run()
        # Smoke uses a validation subset and smaller scenario banks than production.
        training_report(session.directory, include_context=False)
        outcomes.append(session)
    left, right = outcomes
    checks = {"actor": left.policy.fingerprints() == right.policy.fingerprints(),
        "critic": _digest(dict(left.critic.state_dict())) == _digest(dict(right.critic.state_dict())),
        "target": _digest(dict(left.learner.target.state_dict())) == _digest(dict(right.learner.target.state_dict())),
        "actor_optimizer": _digest(left.actor.optimizer.state_dict()) == _digest(right.actor.optimizer.state_dict()),
        "critic_optimizer": _digest(left.learner.optimizer.state_dict()) == _digest(right.learner.optimizer.state_dict()),
        "replay_rng": _digest(left.replay.rng.getstate()) == _digest(right.replay.rng.getstate()),
        "replay_queues": left.replay.queues == right.replay.queues,
        "replay_visits": left.replay.sample_visits == right.replay.sample_visits,
        "replay_bytes": left.replay.size_bytes == right.replay.size_bytes,
        "bank_rng": _digest(left.banks.rng.getstate()) == _digest(right.banks.rng.getstate()),
        "bank_visits": left.banks.visits == right.banks.visits,
        "project_visits": left.project_visits == right.project_visits,
        "td_only": not left.banks.banks and not right.banks.banks and not left.balanced,
        "buffer_frozen": left.policy.fingerprints()["buffers"] == left.initial_fingerprints["buffers"],
        "portable_reload": load_policy(left.directory/"policies/final.pt").fingerprints() == left.policy.fingerprints(),
        "scratch_initial_metadata": load_policy(left.directory/"policies/initial.pt").metadata["init_mode"] == "scratch",
        "warmup": left.first_actor_update["episode"] == 5 and left.first_actor_update["preceding_critic_updates"] == 10,
        "completed": left.completed == 8 and left.learner.update_count == 24 and left.actor.update_count > 0}
    observed, source = selected.load(selected.train_ids[0], role="train")
    fresh = build_policy("scratch", "pretrained", 0, checkpoint_path=PROJECT_ROOT/config.checkpoint)
    sign_test = fixed_action_test(observed, source, fresh, small, constants["scale"], constants["gap_weight"])
    checks["reward_and_direction"] = sign_test["passed"]
    publish_json(directory/"fixed_action_test.json", sign_test)
    del left, right, outcomes, session, fresh
    gpu = cuda_probe(config, dataset, constants, directory/"cuda", proof) if use_cuda else {"passed": False, "reason": "CPU smoke only"}
    result = {"passed": all(checks.values()) and (not use_cuda or gpu["passed"]), "checks": checks,
        "identity": smoke_identity(spec, proof), "binding": proof, "cuda_probe": gpu,
        "environment": _environment(), "test_scenarios_opened": False,
        "production_eligible": use_cuda and proof.get("scope") != "local_fixture_not_production",
        "directory": str(directory)}
    publish_json(directory/"smoke_result.json", result)
    if not result["passed"]:
        raise ValueError(f"Scratch smoke failed: {checks}")
    return result


def main(args):
    spec = load_spec(args.config)
    if args.print_directory:
        return str(PROJECT_ROOT/spec.directory)
    if args.count_tasks:
        return 1
    if args.local_fixture and args.stage != "smoke":
        raise ValueError("Local fixtures cannot authorize production or reporting")
    if args.stage == "plan" or not args.execute:
        try:
            config, dataset, constants, proof = bind_protocol(spec)
            readiness = {"source_ready": True, "binding": proof}
        except (ValueError, FileNotFoundError) as error:
            config = load_config(spec.source_config)
            readiness = {"source_ready": False, "reason": str(error)}
        return {"stage": "plan", "spec": spec.to_dict(), "directory": str(PROJECT_ROOT/spec.directory),
            "task_count": 1, "partition": spec.partition, "gpus": 1, "cpus": 4,
            "critic_updates": config.critic_warmup_updates+(config.episodes-config.replay_warmup_projects)*config.critic_updates_per_episode,
            "maximum_actor_updates": (config.episodes-config.replay_warmup_projects)*config.critic_updates_per_episode//config.actor_update_every,
            "jobs_submitted": False, **readiness}
    config, dataset, constants, proof = local_fixture(spec) if args.local_fixture else bind_protocol(spec)
    torch.set_num_threads(config.torch_threads)
    if torch.get_num_interop_threads() != config.interop_threads:
        torch.set_num_interop_threads(config.interop_threads)
    if args.verify_smoke:
        return {"matching_smoke": str(require_smoke(spec, proof)),
            "runtime_and_device_check": "performed by the allocated GPU training job"}
    if args.stage == "preflight":
        return {"source_ready": True, "binding": proof, "test_scenarios_opened": False}
    if args.stage == "smoke":
        return smoke(spec, config, dataset, constants, proof, use_cuda=args.cuda_probe)
    directory = PROJECT_ROOT/spec.directory/"trials/B_seed0"
    if args.stage == "report":
        return training_report(directory)
    if args.stage != "train":
        raise ValueError("Unknown scratch stage")
    if os.getenv("SLURM_ARRAY_TASK_ID") is not None:
        raise ValueError("Scratch training must be a single job, not an array")
    if os.getenv("SLURM_JOB_PARTITION") != spec.partition or not torch.cuda.is_available():
        raise RuntimeError("Production requires an allocated GPU on RTX8000Nodes")
    smoke_path = require_smoke(spec, proof, check_device=True)
    if args.resume_from and Path(args.resume_from).resolve().parent.parent != directory.resolve():
        raise ValueError("Resume must stay inside this scratch trial")
    if (directory/"result.json").exists():
        raise FileExistsError("Scratch run already complete; use --stage report")
    if not args.resume_from and list((directory/"checkpoints").glob("*.pt")):
        raise ValueError("Partial scratch run exists; specify --resume-from")
    directory.mkdir(parents=True, exist_ok=True)
    with run_lock(directory), stop_signals() as stopped:
        tick = perf_counter()
        manifest = {"binding": proof, "environment": _environment(), "gpu": torch.cuda.get_device_name(0)}
        publish_json(directory/"run_manifest.json", manifest)
        session = Session.resume(args.resume_from, dataset, expected_config=config, expected_identity=proof) if args.resume_from else Session(
            config, dataset, "B", 0, directory, scale=constants["scale"], gap_weight=constants["gap_weight"],
            calibration_identity=proof["calibration_identity"], run_identity=proof)
        result = session.run(stop_requested=stopped)
        publish_json(directory/f"attempts/{session.attempt_id}.json", {"status": result["status"],
            "wall_seconds": perf_counter()-tick, "completed_episodes": session.completed,
            "critic_updates": session.learner.update_count, "actor_updates": session.actor.update_count,
            "slurm_job_id": os.getenv("SLURM_JOB_ID"), "partition": os.getenv("SLURM_JOB_PARTITION"),
            "node": os.getenv("SLURMD_NODENAME"), "resumed_from": args.resume_from,
            "smoke_artifact": str(smoke_path), "peak_rss_bytes": peak_rss_bytes(),
            "gpu": torch.cuda.get_device_name(0), "cuda_runtime": torch.version.cuda})
        report = training_report(directory)
        return {"status": result["status"], "episodes": session.completed, "report": report}


def cli():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=DEFAULT_CONFIG)
    parser.add_argument("--stage", choices=("plan", "preflight", "smoke", "train", "report"), default="plan")
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--resume-from")
    parser.add_argument("--local-fixture", action="store_true")
    parser.add_argument("--cuda-probe", action="store_true")
    parser.add_argument("--verify-smoke", action="store_true")
    parser.add_argument("--print-directory", action="store_true")
    parser.add_argument("--count-tasks", action="store_true")
    args = parser.parse_args()
    result = main(args)
    print(result if isinstance(result, (str, int)) else json.dumps(result, indent=2, allow_nan=False), flush=True)
    if isinstance(result, dict) and result.get("status") == "interrupted":
        raise SystemExit(75)


if __name__ == "__main__":
    cli()
