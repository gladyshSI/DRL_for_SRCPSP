"""Standalone Stage B: unchanged COAML, matched fresh TD3/MC critics, held-out ranking."""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
from uuid import uuid4

import torch

from rl.critic import build_critic
from rl.graph_dataset import PROJECT_ROOT
from rl.instance_dataset import _project_path, load_prepared_instance
from rl.policy_comparison import file_sha256
from rl.state_batching import batch_graph_states
from srl import stage_b_common as common
from srl import stage_b_data as data
from srl import stage_b_fitting as fitting
from srl import stage_b_reporting as reporting


STAGES = ("plan", "preflight", "smoke", "prepare", "train", "evaluate")


def preflight(identity, config, root):
    if torch.__version__.split("+")[0] != "2.8.0":
        raise ValueError("Use the existing supported torch 2.8.0 cluster environment")
    bundle = data.frozen_policy(config, root)
    critic = build_critic(config.critic_seed, "cpu").eval().requires_grad_(False)
    checked = []
    # Verify every selected artifact, but do no rollout/execution sampling or fitting.
    from rl.scheduling_env import SchedulingEnv
    for project in identity["projects"]:
        observed, _ = load_prepared_instance(_project_path(identity["dataset_manifest_path"], root), project["instance_id"], project_root=root)
        if observed.graph_fingerprint != project["graph_fingerprint"] or observed.split != "train":
            raise ValueError("Project availability/split differs from the recorded source pool")
        env = SchedulingEnv()
        graph = env.reset(observed.problem)
        with torch.no_grad():
            _, buffers, action = common.shared._decision(graph, bundle)
            q = critic(batch_graph_states([env.graph_state(observed)], actions=[action], buffers=[buffers]))
        if not torch.isfinite(q).all():
            raise ValueError("Nonfinite fresh-critic preflight")
        checked.append(project["instance_id"])
    if bundle.fingerprints() != identity["policy_fingerprints"]:
        raise ValueError("Preflight modified the original frozen models")
    return {"stage": "preflight", "valid": True, "read_only": True, "checked_projects": checked,
            "scenario_draws": 0, "optimizer_updates": 0, "identity": identity}


def main(config_path=common.DEFAULT_CONFIG, *, stage="plan", run_dir=None, resume=False, project_root=PROJECT_ROOT):
    if stage not in STAGES:
        raise ValueError(f"Choose one of {STAGES}")
    root = Path(project_root).resolve()
    config = common.load_config(config_path, root)
    previous_threads = torch.get_num_threads()
    torch.set_num_threads(config.torch_threads)
    try:
        if torch.get_num_interop_threads() != config.interop_threads:
            torch.set_num_interop_threads(config.interop_threads)
        identity = data.plan_identity(config, root, smoke=stage == "smoke")
        if stage in ("plan", "preflight"):
            if resume:
                raise ValueError("--resume applies only to output-producing stages")
            return ({"stage": "plan", "read_only": True, "identity": identity,
                     "message": "No fitting, rollout or execution-scenario sampling performed."}
                    if stage == "plan" else preflight(identity, config, root))
        if run_dir is None:
            raise ValueError("Supply --run-dir below data/structured_rl/stage_b")
        directory = common.run_path(run_dir, root)
        manifest_path = directory/"manifest.json"
        if manifest_path.exists():
            manifest = common.shared.read_artifact(manifest_path)
            if manifest["identity_sha256"] != common.shared.digest_json(identity) or manifest["identity"] != identity:
                raise ValueError("Stage B run identity/config/source/environment differs; use a new run directory")
            if stage in ("prepare", "smoke") and not resume:
                raise FileExistsError("Run exists; use a new run directory or explicit --resume")
        else:
            if stage not in ("prepare", "smoke"):
                raise ValueError("Prepare the Stage B dataset before critic fitting/evaluation")
            directory.mkdir(parents=True, exist_ok=False)
            common.shared.save_artifact(manifest_path, {"identity": identity, "identity_sha256": common.shared.digest_json(identity),
                "created_utc": datetime.now(timezone.utc).isoformat()})
        with common.shared.run_lock(directory):
            try:
                if stage == "smoke":
                    check_path = directory/"preflight.json"
                    if not check_path.exists():
                        common.shared.save_artifact(check_path, preflight(identity, config, root))
                if stage in ("prepare", "smoke"):
                    data.prepare(directory, identity, config, root, resume=resume)
                if stage in ("train", "smoke"):
                    fitting.train(directory, identity, config, resume=resume)
                if stage in ("evaluate", "smoke"):
                    reporting.evaluate(directory, identity, config, resume=resume)
                # All inputs/source files are revalidated after the stage as well.
                after = data.plan_identity(config, root, smoke=stage == "smoke")
                if after != identity:
                    raise ValueError("Source actor, datasets or implementation changed during Stage B")
                if stage in ("evaluate", "smoke"):
                    summary = common.shared.read_artifact(directory/"evaluation"/"summary.json")
                    common.shared.save_artifact(directory/"summary.json", summary)
                    common.shared.save_artifact(directory/"artifact_index.json", {"files": common.file_index(directory)})
                return {"stage": stage, "valid": True, "complete": True,
                        "run_dir": directory.relative_to(root).as_posix(), "actor_updates": 0,
                        "report": (directory/"report.md").relative_to(root).as_posix() if stage in ("evaluate", "smoke") else None}
            except Exception as error:
                common.shared.save_artifact(directory/"failures"/f"{stage}_{uuid4().hex}.json",
                    {"valid": False, "complete": False, "stage": stage, "error": str(error)})
                raise
    finally:
        torch.set_num_threads(previous_threads)


def cli():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=common.DEFAULT_CONFIG)
    parser.add_argument("--stage", choices=STAGES, default="plan")
    parser.add_argument("--run-dir")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    try:
        result = main(args.config, stage=args.stage, run_dir=args.run_dir, resume=args.resume)
        print(json.dumps(result, indent=2, allow_nan=False), flush=True)
        return 0
    except (ValueError, OSError, RuntimeError, KeyError, TypeError) as error:
        print(json.dumps({"valid": False, "complete": False, "error": str(error)}, indent=2), flush=True)
        return 2


if __name__ == "__main__":
    sys.exit(cli())
