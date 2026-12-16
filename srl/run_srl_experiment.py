"""Plan, train one paired trial, or compare trained policies; safe default is plan."""

import argparse
from contextlib import contextmanager
import json
import os
from pathlib import Path
import signal
from time import perf_counter
from uuid import uuid4

import torch

from rl.experiment_config import DEFAULT_CONFIG, EXPERIMENT_VERSION, experiment_plan, load_experiment_config
from rl.graph_dataset import PROJECT_ROOT
from rl.instance_dataset import _project_path
from rl.policy_comparison import compare_trained_policies, file_sha256, save_comparison, save_json_new
from rl.policy_factory import build_policy
from rl.trainer import SRLTrainer, _int
from rl.training_checkpoint import RunCheckpoints, _implementations, load_training_checkpoint


class _StopAtBoundary(Exception):
    pass


@contextmanager
def _stop_signals():
    requested, previous = {"signal": None}, {}

    def stop(signum, frame):
        requested["signal"] = signum

    try:
        for name in ("SIGTERM", "SIGUSR1"):
            if hasattr(signal, name):
                signum = getattr(signal, name)
                previous[signum] = signal.signal(signum, stop)
        yield requested
    finally:
        for signum, handler in previous.items():
            signal.signal(signum, handler)


def _execute_trial(config, task_index, *, root, resume_from=None, progress=True):
    _int(task_index, "task_index")
    if task_index >= len(config.tasks):
        raise ValueError("Task index is outside this experiment's task list")
    task = config.tasks[task_index]
    trial_dir = root / config.directory / task["trial_id"]
    result_path = trial_dir / "result.json"
    if result_path.exists():
        raise FileExistsError(f"Completed trial already exists: {result_path}")
    # Exclusive file creation reserves the trial against duplicate array tasks.
    trial_dir.parent.mkdir(parents=True, exist_ok=True)
    lock = trial_dir.parent / (task["trial_id"]+".running")
    with lock.open("x", encoding="utf-8") as handle:
        handle.write(json.dumps({"pid": os.getpid(), "slurm_job_id": os.getenv("SLURM_JOB_ID")}))
    try:
        begin = perf_counter()
        if config.ranking_gate_path is not None:
            from rl.diagnostics import verify_ranking_gate
            ranking_gate_sha256 = verify_ranking_gate(config, root)
        else:
            ranking_gate_sha256 = None
        expected = config.training_config(task["seed"], task["init_mode"])
        dataset = config.dataset(root)
        if resume_from is None:
            policy = build_policy(task["init_mode"], task["buffer_mode"], task["seed"],
                                  _project_path(config.checkpoint_path, root), device=config.device,
                                  buffer_threshold=config.buffer_threshold)
            trainer = SRLTrainer(policy, dataset, expected)
        else:
            trainer = load_training_checkpoint(resume_from, project_root=root, device=config.device, expected_config=expected)
            metadata = trainer.policy.metadata
            if (trainer.dataset.metadata() != dataset.metadata() or metadata["init_mode"] != task["init_mode"]
                    or metadata["buffer_mode"] != task["buffer_mode"] or metadata["seed"] != task["seed"]
                    or metadata["source_checkpoint_sha256"] != file_sha256(_project_path(config.checkpoint_path, root))):
                raise ValueError("Resume checkpoint belongs to a different trial/data/source")
        remaining = config.episodes-trainer.completed_episodes
        if remaining < 0:
            raise ValueError("Checkpoint already exceeds the configured episode budget")
        writer = RunCheckpoints(trainer, trial_dir / "attempts" / uuid4().hex, config.checkpoint_every)
        callback = (lambda event: print(json.dumps({"trial_id": task["trial_id"], **event}, allow_nan=False), flush=True)) if progress else None
        interrupted = False
        if torch.device(config.device).type == "cuda":
            torch.cuda.reset_peak_memory_stats(config.device)
        with _stop_signals() as requested:
            def boundary(session):
                writer.after_episode(session)
                if requested["signal"] is not None:
                    writer.finish(session)
                    raise _StopAtBoundary()

            try:
                if remaining:
                    trainer.run(remaining, progress=callback, on_episode_end=boundary)
                else:
                    # A manually saved boundary can reach the budget without a
                    # final validation. Export a selected policy without training
                    # any additional episodes in this case.
                    validations = trainer.report()["validations"]
                    if not validations or validations[-1]["episode"] != trainer.completed_episodes:
                        trainer.validate()
            except _StopAtBoundary:
                interrupted = True
        writer.finish(trainer)
        report = trainer.report()
        relative = lambda path: path.relative_to(root).as_posix()
        result = {"version": EXPERIMENT_VERSION, "config_sha256": config.sha256, "task": task,
                  "ranking_gate_sha256": ranking_gate_sha256,
                  "status": "interrupted" if interrupted else "complete",
                  "completed_episodes": trainer.completed_episodes, "actor_updates": trainer.actor_learner.update_count,
                  "critic_updates": trainer.critic_learner.update_count, "transitions": trainer.transitions,
                  "best_policy": relative(writer.best_policy), "best_policy_sha256": file_sha256(writer.best_policy),
                  "last_checkpoint": relative(writer.last_checkpoint), "training_report": relative(writer.report_path),
                  "training_report_sha256": file_sha256(writer.report_path),
                  "core_implementation_sha256": _implementations(),
                  "actor_weights_changed": report["initial_fingerprints"]["actor"] != report["current_fingerprints"]["actor"],
                  "completed_episode_seconds": sum(row["seconds"] for row in report["episodes"]),
                  "completed_validation_seconds": sum(row["seconds"] for row in report["validations"]),
                  "training_seconds_this_attempt": perf_counter()-begin,
                  "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated(config.device)
                  if torch.device(config.device).type == "cuda" else None}
        if not interrupted and trainer.actor_learner.update_count == 0:
            save_json_new({**result, "status": "insufficient_actor_updates"}, writer.directory / "incomplete_trial.json")
            raise ValueError("No actor updates occurred; increase episodes beyond both warmup thresholds. Checkpoint was saved.")
        save_json_new(result, writer.directory / "trial_result.json" if interrupted else result_path)
        return result
    finally:
        lock.unlink()


def main(config_path=DEFAULT_CONFIG, *, stage="plan", task_index=0, execute=False,
         resume_from=None, split="validation", evaluation_device=None, progress=True,
          project_root=PROJECT_ROOT, diagnostic="repeatability", policy_paths=None,
          checkpoint_paths=None, strict_cuda=False):
    """All settings remain function arguments for PyCharm. Training needs execute=True.

    Configuration episodes is a TOTAL trial budget; resume trains the remainder.
    Comparing test results is explicit and never selects or changes a policy.
    """
    if stage not in ("plan", "train", "compare", "diagnose") or type(execute) is not bool:
        raise ValueError("Choose plan/train/compare and a boolean execute flag")
    root = Path(project_root).resolve()
    config = load_experiment_config(config_path, project_root=root)
    plan = experiment_plan(config, project_root=root)
    if stage == "plan" or not execute:
        return plan
    device = torch.device(config.device if stage == "train" else
                          (evaluation_device or config.evaluation_device or config.device))
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable; execution needs a GPU node")
    previous_threads = torch.get_num_threads()
    torch.set_num_threads(config.torch_threads)
    try:
        if config.interop_threads is not None and torch.get_num_interop_threads() != config.interop_threads:
            torch.set_num_interop_threads(config.interop_threads)
        if stage == "train":
            return _execute_trial(config, task_index, root=root, resume_from=resume_from, progress=progress)
        if stage == "diagnose":
            from rl.diagnostics import run_diagnostics
            return run_diagnostics(config, diagnostic, root=root, device=device,
                                   policy_paths=policy_paths, checkpoint_paths=checkpoint_paths,
                                   strict_cuda=strict_cuda)
        report = compare_trained_policies(config, split=split, device=device, project_root=root)
        output = save_comparison(config, report, project_root=root)
        return {"stage": report["stage"], "split": split, "report_path": str(output),
                "statistics": report["statistics"], "policies": len(report["policies"])}
    finally:
        torch.set_num_threads(previous_threads)


def cli():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=DEFAULT_CONFIG)
    parser.add_argument("--stage", choices=("plan", "train", "compare", "diagnose"), default="plan")
    parser.add_argument("--task-index", type=int, default=int(os.getenv("SLURM_ARRAY_TASK_ID", "0")))
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--resume-from")
    parser.add_argument("--split", choices=("validation", "test"), default="validation")
    parser.add_argument("--evaluation-device")
    parser.add_argument("--diagnostic", choices=("repeatability", "baselines", "critic"), default="repeatability")
    parser.add_argument("--policy-path", action="append")
    parser.add_argument("--checkpoint-path", action="append")
    parser.add_argument("--strict-cuda", action="store_true")
    parser.add_argument("--count-tasks", action="store_true")
    args = parser.parse_args()
    if args.count_tasks:
        print(len(load_experiment_config(args.config).tasks))
        return
    result = main(args.config, stage=args.stage, task_index=args.task_index, execute=args.execute,
                  resume_from=args.resume_from, split=args.split, evaluation_device=args.evaluation_device,
                  diagnostic=args.diagnostic, policy_paths=args.policy_path, checkpoint_paths=args.checkpoint_path,
                  strict_cuda=args.strict_cuda)
    print(json.dumps(result, indent=2, allow_nan=False), flush=True)
    if result.get("status") == "interrupted":
        raise SystemExit(75)
    if result.get("stage") == "diagnostics" and not result["passed"]:
        raise SystemExit(2)


if __name__ == "__main__":
    cli()
