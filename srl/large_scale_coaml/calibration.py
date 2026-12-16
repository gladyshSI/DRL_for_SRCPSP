"""Training-only fixed-scale and gradient calibration; no held-out selection."""

from dataclasses import replace
from datetime import datetime, timezone
import json
import math
from pathlib import Path

import numpy as np
import torch

from rl.critic import build_critic
from rl.duration_samplers import derive_seed
from rl.policy_factory import build_policy
from srl.large_scale_coaml.common import publish_json, publish_tensors, file_hash, digest_json, implementations
from srl.large_scale_coaml.banks import collect_bank, choose_step
from srl.large_scale_coaml.learning import BalancedCriticLearner, bank_components, gradient_metrics
from srl.large_scale_coaml.replay import EpisodeReplay
from srl.large_scale_coaml.trainer import collect_episode


def calibration_path(config, dataset):
    relevant = {k: v for k, v in implementations().items() if k.startswith("rl/") or
        k.rsplit("/", 1)[-1] in ("calibration.py", "banks.py", "learning.py", "replay.py", "rewards.py", "trainer.py")}
    identity = {"config_sha256": config.sha256, "dataset_sha256": dataset.sha256, "code": relevant}
    return dataset.root/config.directory/"calibration"/digest_json(identity)[:12]/"constants.json", identity


def calibrate(config, dataset):
    path, identity = calibration_path(config, dataset)
    if path.exists():
        result = json.loads(path.read_bytes())
        if result["identity"] != identity:
            raise ValueError("Calibration inputs changed")
        return result
    run_dir = path.parent/"runs"/datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    run_dir.mkdir(parents=True, exist_ok=False)
    local = replace(config, device="cpu", evaluation_device="cpu")
    ids = [i for size in (32, 62) for i in dataset.train_ids if dataset.rows[i]["n_jobs"] == size]
    selected = []
    for size in (32, 62):
        group = [i for i in ids if dataset.rows[i]["n_jobs"] == size]
        if len(group) < config.calibration_projects_per_size:
            raise ValueError("Insufficient training projects for calibration")
        selected.extend(group[:config.calibration_projects_per_size])
    policy = build_policy("coaml", "pretrained", config.calibration_seed,
        checkpoint_path=dataset.root/config.checkpoint, device="cpu")
    banks, episodes, calls = [], [], {}
    import random
    from collections import Counter
    import time
    start = time.perf_counter()
    costs = Counter()
    for index, identifier in enumerate(selected):
        observed, source = dataset.load(identifier, role="train")
        draw = derive_seed(config.calibration_seed, "calibration-trajectory", identifier)
        episode, _ = collect_episode(observed, source, policy, index+1, 0, "dense", config.train_scenarios, draw)
        episodes.append(episode)
        costs.update(episode.provenance["calls"])
        for phase in range(3):
            step = choose_step(episode, phase, random.Random(derive_seed(draw, phase)))
            bank = collect_bank(observed, source, policy, episode, step, local,
                seed=derive_seed(draw, "calibration-proposals", phase), bank_id=f"project_{index:03d}_phase_{phase}", role="calibration")
            banks.append(bank)
            costs.update({"branch_"+k: v for k, v in bank.provenance["calls"].items()})
            publish_tensors(run_dir/f"banks/{bank.bank_id}.pt", bank.payload())
        print(json.dumps({"event": "calibration_collection", "projects": index+1, "banks": len(banks)}), flush=True)
    spreads = [float(bank.targets("dense").double().std(unbiased=False)) for bank in banks]
    positive = [s for s in spreads if s > 0]
    scale = max(config.gap_floor, float(np.median(positive)) if positive else 0.)
    gradient_rows, histories = [], []
    for mode in ("dense", "sparse"):
        replay = EpisodeReplay({e.instance_id: e.n_jobs for e in episodes}, config.replay_max_entries,
            config.replay_max_bytes, derive_seed(config.calibration_seed, "calibration-replay"))
        from copy import copy
        for episode in episodes:
            current = copy(episode)
            current.rewards = (list(episode.rewards) if mode == "dense" else
                [0.]*(len(episode.rewards)-1)+[-episode.prefix_costs[-1]/100])
            replay.add(current)
        model = build_critic(config.calibration_seed, "cpu")
        learner = BalancedCriticLearner(model, policy.actor, policy.buffer_policy, local, scale, 1.)
        checkpoints = {max(1, config.calibration_updates//2), max(1, 3*config.calibration_updates//4), config.calibration_updates}
        # Deterministic two-project sample per size, all phases, at each snapshot.
        diagnostic = [b for b in banks if b.state.instance_id in
            {i for size in (32, 62) for i in [p for p in selected if dataset.rows[p]["n_jobs"] == size][:2]}]
        for update in range(1, config.calibration_updates+1):
            metrics = learner.update(replay.sample(config.batch_size), mode=mode)
            histories.append({"mode": mode, **metrics})
            if update in checkpoints:
                for bank in diagnostic:
                    prediction = model(bank.batch())
                    anchor, _, gap = bank_components(prediction, bank.targets(mode), scale, 1.)
                    norms = gradient_metrics({"anchor": anchor, "normalized_gap": gap}, model)
                    gradient_rows.append({"mode": mode, "update": update, "bank_id": bank.bank_id, **norms})
            if update % 25 == 0 or update == config.calibration_updates:
                print(json.dumps({"event": "gradient_calibration", "mode": mode, "update": update,
                    "td3_loss": metrics["td3_loss"]}), flush=True)
    log_ratios = []
    for row in gradient_rows:
        norms = row["objective_gradient_norms"]
        for group in ("encoder", "action_mlp"):
            anchor, gap = norms["anchor"][group], norms["normalized_gap"][group]
            if anchor > 1e-12 and gap > 1e-12:
                log_ratios.append(math.log(anchor/gap))
    gap_weight = math.exp(float(np.median(log_ratios))) if log_ratios else 1.
    group_ratios = {}
    for mode in ("dense", "sparse"):
        for group in ("encoder", "action_mlp", "q_head"):
            values = []
            for row in gradient_rows:
                if row["mode"] != mode:
                    continue
                norms = row["objective_gradient_norms"]
                a, g = norms["anchor"][group], norms["normalized_gap"][group]
                if a > 1e-12 and g > 1e-12:
                    values.append(gap_weight*g/a)
            group_ratios[f"{mode}:{group}"] = float(np.median(values)) if values else None
    shared = [v for k, v in group_ratios.items() if not k.endswith("q_head")]
    ready = bool(positive and log_ratios and all(v is not None and .1 < v < 10 for v in shared))
    result = {"identity": identity, "scale": scale, "gap_weight": gap_weight, "beta": config.beta,
        "scale_floor": config.gap_floor, "scale_definition": "median positive training-bank return std, floored once globally",
        "lambda_definition": "exp(median(log(anchor norm / normalized-gap norm))) over encoder/action MLP, both reward modes",
        "goal_ratio": [1/3, 3], "readiness_bounds": [.1, 10],
        "weighted_gap_to_anchor_gradient_ratios": group_ratios, "production_ready": ready,
        "warning": None if ready else "Gradient calibration remains degenerate or systematically imbalanced; production training is blocked.",
        "training_project_ids": selected, "training_bank_ids": [b.bank_id for b in banks],
        "training_spreads": spreads, "gradient_measurements": gradient_rows,
        "calibration_updates_per_mode": config.calibration_updates,
        "no_validation_or_test_used": True, "run_directory": run_dir.relative_to(dataset.root).as_posix(),
        "compute": {**costs, "critic_updates": 2*config.calibration_updates, "seconds": time.perf_counter()-start}}
    publish_json(run_dir/"critic_history.json", histories)
    publish_json(path, result)
    return result


def load_calibration(config, dataset, *, require_ready=True):
    path, identity = calibration_path(config, dataset)
    if not path.exists():
        raise ValueError("Run training-only calibration before this stage")
    result = json.loads(path.read_bytes())
    if result["identity"] != identity or (require_ready and not result["production_ready"]):
        raise ValueError("Calibration inputs differ or production readiness failed")
    return result, file_hash(path)
