"""Explicit, isolated data/smoke/calibration/pilot/training/evaluation workflow."""

import argparse
from contextlib import contextmanager
from dataclasses import replace
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import signal
from time import perf_counter

import torch

from rl.graph_dataset import PROJECT_ROOT
from rl.training_checkpoint import _digest
from srl.diagnose_critic_ranking import run_lock
from srl.large_scale_coaml.common import load_config, publish_json, file_hash, implementations, DEFAULT_CONFIG
from srl.large_scale_coaml.data import select_data, SelectedDataset
from srl.large_scale_coaml.trainer import Session
from srl.large_scale_coaml.calibration import calibrate, calibration_path, load_calibration
from srl.large_scale_coaml.evaluation import training_report, seal_protocol, evaluate_policies


@contextmanager
def stop_signals():
    stopped, previous = [False], {}
    def stop(signum, frame):
        stopped[0] = True
    try:
        for name in ("SIGTERM", "SIGUSR1"):
            if hasattr(signal, name):
                sig = getattr(signal, name)
                previous[sig] = signal.signal(sig, stop)
        yield lambda: stopped[0]
    finally:
        for sig, handler in previous.items():
            signal.signal(sig, handler)


def plan(config, dataset=None):
    updates = config.critic_warmup_updates+max(0, config.episodes-config.replay_warmup_projects)*config.critic_updates_per_episode
    calibration = calibration_path(config, dataset)[0] if dataset is not None else None
    return {"stage": "plan", "config": config.to_dict(), "directory": config.directory.as_posix(),
        "dataset_exists": dataset is not None, "dataset": dataset.metadata() if dataset else None,
        "tasks": config.tasks, "task_count": len(config.tasks), "critic_updates_per_trial": updates,
        "maximum_actor_updates_per_trial": (updates-config.critic_warmup_updates)//config.actor_update_every,
        "first_actor_update_episode": config.replay_warmup_projects+1,
        "main_scenario_evaluations_per_trial": config.episodes*config.train_scenarios,
        "balanced_arm_branch_constructions_upper_bound": config.episodes//config.bank_every*config.bank_max_actions,
        "balanced_arm_branch_scenario_evaluations_upper_bound": 2*(config.episodes//config.bank_every)*config.bank_max_actions*config.bank_scenarios,
        "calibration_artifact": str(calibration) if calibration else None,
        "calibration_exists": calibration.exists() if calibration else False,
        "cluster": {"partition": "RTX8000Nodes", "gpus": 1, "cpus": 4,
            "container": "/apps/containerCollections/CUDA12/pytorch-NGC-25-01.sif"},
        "submission_command": f"sbatch --array=0-{len(config.tasks)-1} srl/cluster/large_scale_coaml.sh --stage train --execute",
        "jobs_submitted": False}


def smoke(config, dataset, base):
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    directory = base/"smoke"/stamp
    small = config.profile("smoke")
    selected = dataset.subset(2, 1)
    # Provisional constants verify plumbing only; production cannot consume them.
    sessions = []
    for name in ("uninterrupted", "resumed"):
        session = Session(small, selected, "D", 0, directory/name,
            scale=.01, gap_weight=.001, calibration_identity="SMOKE_ONLY_NOT_PRODUCTION")
        if name == "resumed":
            session.run(until=6)
            path = session.directory/"checkpoints/episode_000006.pt"
            del session
            session = Session.resume(path, selected, expected_config=small)
        session.run()
        training_report(session.directory)
        sessions.append(session)
    left, right = sessions
    equality = {
        "actor": left.policy.fingerprints() == right.policy.fingerprints(),
        "critic": _digest(dict(left.critic.state_dict())) == _digest(dict(right.critic.state_dict())),
        "target": _digest(dict(left.learner.target.state_dict())) == _digest(dict(right.learner.target.state_dict())),
        "actor_optimizer": _digest(left.actor.optimizer.state_dict()) == _digest(right.actor.optimizer.state_dict()),
        "critic_optimizer": _digest(left.learner.optimizer.state_dict()) == _digest(right.learner.optimizer.state_dict()),
        "project_visits": left.project_visits == right.project_visits,
        "replay_sampling": _digest(left.replay.rng.getstate()) == _digest(right.replay.rng.getstate()),
        "replay_bytes": left.replay.size_bytes == right.replay.size_bytes,
        "bank_sampling": _digest(left.banks.rng.getstate()) == _digest(right.banks.rng.getstate()),
        "bank_visits": left.banks.visits == right.banks.visits,
    }
    from rl.policy_factory import load_policy
    portable = load_policy(left.directory/"policies/final.pt")
    equality["portable_policy_reload"] = portable.fingerprints() == left.policy.fingerprints()
    result = {"passed": all(equality.values()), "checks": equality, "directory": str(directory),
        "actor_updates": left.actor.update_count, "critic_updates": left.learner.update_count,
        "test_scenarios_opened": False}
    publish_json(directory/"smoke_result.json", result)
    if not result["passed"]:
        raise ValueError(f"Resume reproducibility failed: {equality}")
    return result


def main(args):
    config = load_config(args.config)
    selection_path = PROJECT_ROOT/config.directory/"dataset/selection.json"
    dataset = SelectedDataset(selection_path) if selection_path.exists() else None
    if args.count_tasks:
        return len(config.tasks)
    if args.stage == "plan" or not args.execute:
        return plan(config, dataset)
    torch.set_num_threads(config.torch_threads)
    if torch.get_num_interop_threads() != config.interop_threads:
        torch.set_num_interop_threads(config.interop_threads)
    if args.stage == "data":
        path = select_data(config)
        return {"selection_path": str(path), "sha256": file_hash(path)}
    if dataset is None:
        raise ValueError("Prepare this protocol's dataset first")
    base = PROJECT_ROOT/config.directory
    if args.stage == "smoke":
        return smoke(config, dataset, base)
    if args.stage == "calibrate":
        result = calibrate(config, dataset)
        return {k: v for k, v in result.items() if k not in ("gradient_measurements", "training_spreads", "training_bank_ids")}
    if args.stage in ("train", "pilot"):
        calibration, calibration_identity = load_calibration(config, dataset, require_ready=args.stage == "train")
        selected = dataset
        if args.stage == "pilot":
            active = config.profile("pilot")
            selected = dataset.subset(active.train_per_size, active.validation_per_size, training_monitor=True)
            task = {"arm": "D", "seed": 0}
            directory = base/"pilot"/datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        else:
            active = config
            if not 0 <= args.task_index < len(config.tasks):
                raise ValueError("Task index outside matrix")
            task = config.tasks[args.task_index]
            directory = base/"trials"/task["trial_id"]
        if torch.device(active.device).type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("Production requires CUDA; local smoke/calibration/pilot use CPU")
        if args.resume_from:
            directory = Path(args.resume_from).resolve().parent.parent
        directory.mkdir(parents=True, exist_ok=True)
        if (directory/"result.json").exists():
            raise FileExistsError("Completed trial exists; use report/evaluate")
        if not args.resume_from and list((directory/"checkpoints").glob("*.pt")):
            raise ValueError("Partial trial exists; specify --resume-from")
        with run_lock(directory), stop_signals() as stopped:
            tick = perf_counter()
            session = Session.resume(args.resume_from, selected, expected_config=active) if args.resume_from else Session(
                active, selected, task["arm"], task["seed"], directory, scale=calibration["scale"],
                gap_weight=calibration["gap_weight"], calibration_identity=calibration_identity)
            if session.arm != task["arm"] or session.seed != task["seed"] or session.calibration_identity != calibration_identity:
                raise ValueError("Resume belongs to a different arm/seed/calibration")
            result = session.run(stop_requested=stopped)
            publish_json(directory/f"attempts/{session.attempt_id}.json", {"status": result["status"],
                "wall_seconds": perf_counter()-tick, "completed_episodes": session.completed,
                "critic_updates": session.learner.update_count, "actor_updates": session.actor.update_count,
                "slurm_job_id": os.getenv("SLURM_JOB_ID"), "resumed_from": args.resume_from})
            training_report(directory)
            return {"directory": str(directory), "status": result["status"],
                "completed_episodes": session.completed, "actor_updates": session.actor.update_count,
                "critic_updates": session.learner.update_count}
    if args.stage == "seal":
        return seal_protocol(config, dataset, PROJECT_ROOT, allow_partial=args.allow_partial)
    if args.stage == "evaluate":
        return evaluate_policies(config, dataset, PROJECT_ROOT, split=args.split, allow_partial=args.allow_partial)
    if args.stage == "report":
        if args.run_dir:
            return training_report(args.run_dir)
        return {"reports": [training_report(p.parent) for p in (base/"trials").glob("*/result.json")]}
    raise ValueError("Unknown stage")


def cli():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=DEFAULT_CONFIG)
    parser.add_argument("--stage", choices=("plan", "data", "smoke", "calibrate", "pilot", "train", "seal", "evaluate", "report"), default="plan")
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--task-index", type=int, default=int(os.getenv("SLURM_ARRAY_TASK_ID", "0")))
    parser.add_argument("--resume-from")
    parser.add_argument("--run-dir")
    parser.add_argument("--split", choices=("validation", "test"), default="validation")
    parser.add_argument("--allow-partial", action="store_true")
    parser.add_argument("--count-tasks", action="store_true")
    args = parser.parse_args()
    result = main(args)
    print(json.dumps(result, indent=2, allow_nan=False), flush=True)
    if isinstance(result, dict) and result.get("status") == "interrupted":
        raise SystemExit(75)


if __name__ == "__main__":
    cli()
