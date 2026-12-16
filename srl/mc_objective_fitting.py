"""Matched fresh critics learning absolute MC returns or centered action gaps."""

import json
from time import perf_counter

import numpy as np
import torch

from rl.critic import build_critic
from rl.critic_learning import _storage_keys
from rl.policy_factory import state_fingerprint
from rl.training_checkpoint import _digest
from srl.action_capacity_fitting import gradient_norm, parameter_groups
from srl import mc_objective_data as data
from srl import mc_objective_reporting as reporting


def objective_components(prediction, targets, scale, anchor_weight=1.):
    if (prediction.ndim != 1 or prediction.shape != targets.shape or prediction.numel() < 1
            or targets.requires_grad or not np.isfinite(scale) or scale <= 0
            or not np.isfinite(anchor_weight) or anchor_weight <= 0
            or not torch.isfinite(prediction).all() or not torch.isfinite(targets).all()):
        raise ValueError("Aligned finite predictions, detached MC targets and positive fixed loss scales required")
    centered = (prediction-prediction.mean())-(targets-targets.mean())
    gap = (centered/scale).square().mean()
    anchor = (prediction.mean()-targets.mean()).square()
    return {"mse": (prediction-targets).square().mean(), "gap_loss": gap,
            "anchor_loss": anchor, "gap_anchored": gap+anchor_weight*anchor}


def initialize(config):
    models = {arm: build_critic(config.critic_seed, "cpu") for arm in data.ARMS}
    fingerprints = {arm: state_fingerprint(model.state_dict()) for arm, model in models.items()}
    storages = [_storage_keys(m) for m in models.values()]
    if len(set(fingerprints.values())) != 1 or storages[0] & storages[1]:
        raise ValueError("Fresh critics must have identical weights and independent parameter storage")
    optimizers = {arm: torch.optim.Adam(model.parameters(), lr=config.learning_rate) for arm, model in models.items()}
    initial = {"critic_seed": config.critic_seed, "fingerprints": fingerprints,
        "critic_config": models[data.ARMS[0]].config, "independent_storage": True,
        "fresh_adam_states": all(not opt.state for opt in optimizers.values()),
        "adam": {"lr": config.learning_rate, "betas": [.9, .999], "eps": 1e-8, "weight_decay": 0.},
        "gradient_clip": config.max_grad_norm, "all_critic_parameters_trainable": True,
        "target_network_created": False, "actor_optimizer_created": False}
    return models, optimizers, initial


def sampling_sequence(banks, updates, seed):
    if not banks or any(b["role"] != "train" for b in banks):
        raise ValueError("Only training banks may enter optimizer sampling")
    ids = sorted(b["bank_id"] for b in banks)
    if len(set(ids)) != len(ids):
        raise ValueError("Training bank IDs must be unique")
    rng = np.random.default_rng(seed)
    sequence = []
    while len(sequence) < updates:
        sequence.extend(ids[int(i)] for i in rng.permutation(len(ids)))
    return sequence[:updates]


def optimizer_update(model, optimizer, batch, targets, scale, config, arm):
    tick = perf_counter()
    model.train()
    prediction = model(batch)
    components = objective_components(prediction, targets, scale, config.anchor_weight)
    if arm not in data.ARMS:
        raise ValueError("Unknown MC objective arm")
    loss = components["mse" if arm == "MC_MSE" else "gap_anchored"]
    if not torch.isfinite(loss):
        raise ValueError("Nonfinite MC comparison loss")
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    groups = {name+"_grad_norm": gradient_norm(parameters) for name, parameters in parameter_groups(model).items()}
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), config.max_grad_norm, error_if_nonfinite=True)
    after = gradient_norm(list(model.parameters()))
    bias_gradient = model.q_mlp[-1].bias.grad
    optimizer.step()
    if not all(torch.isfinite(p).all() for p in model.state_dict().values()):
        raise ValueError("Nonfinite critic weights after optimizer update")
    return {"loss": float(loss.detach()), **{key: float(value.detach()) for key, value in components.items()},
            "mean_bias_before_update": float((prediction.mean()-targets.mean()).detach()),
            "gradient_norm_before_clip": float(norm), "gradient_norm_after_clip": after,
            "clipped": bool(norm > config.max_grad_norm), "normalization_scale": scale,
            "output_bias_gradient_after_clip": float(bias_gradient[0]) if bias_gradient is not None else None,
            "seconds": perf_counter()-tick, **groups}


def fit(directory, banks, config, *, smoke=False, resume=False, identity_sha256):
    tick = perf_counter()
    destination = directory/"fit"
    if destination.exists() and not resume:
        raise FileExistsError("Partial comparison fitting exists; use a new output or --resume")
    settings = config.settings(smoke)
    digest = _digest(banks)
    train = [b for b in banks if b["role"] == "train"]
    by_id = {b["bank_id"]: b for b in train}
    sequence = sampling_sequence(train, settings["updates"], config.sampling_seed)
    sequence_sha = _digest(sequence)
    scales = data.training_scales(train, config.normalization_floor)
    models, optimizers, initial = initialize(config)
    data.common.shared.save_artifact(destination/"initialization.json", initial)
    data.common.shared.save_artifact(destination/"normalization.json", {"training_bank_ids": sorted(by_id),
        "parameters": scales, "anchor_weight": config.anchor_weight, "normalization_only_inside_gap_loss": True,
        "output_units": "-J/100", "definition": "centered-value-errors; not unscaled unordered pair errors"})
    data.common.shared.save_artifact(destination/"sampling_order.json", {"sequence": sequence,
        "sha256": sequence_sha, "sampling_seed": config.sampling_seed, "complete_bank_per_update": True})
    cache = data.BatchCache(config.batch_cache_size)
    initial_parameters = {arm: {name: [p.detach().clone() for p in params]
                               for name, params in parameter_groups(model).items()} for arm, model in models.items()}
    completed = dict.fromkeys(data.ARMS, 0)
    start, history = 0, []
    checkpoints = sorted((destination/"checkpoints").glob("update_*.pt"))
    if checkpoints:
        if not resume:
            raise FileExistsError("Comparison checkpoints exist; use --resume")
        saved = data.read_tensors(checkpoints[-1])
        if (saved["banks_sha256"] != digest or saved["identity_sha256"] != identity_sha256
                or saved["sequence_sha256"] != sequence_sha or saved["scales"] != scales
                or saved["initialization"] != initial or saved["settings"] != settings
                or saved["completed_updates"] != dict.fromkeys(data.ARMS, saved["update"])):
            raise ValueError("Checkpoint data, initialization, normalization or optimizer budgets differ")
        start = saved["update"]
        if start < 0 or start > settings["updates"] or start % settings["evaluate_every"]:
            raise ValueError("Checkpoint lies outside the fixed budget/cadence")
        for arm, model in models.items():
            model.load_state_dict(saved["models"][arm], strict=True)
            optimizers[arm].load_state_dict(saved["optimizers"][arm])
        completed = dict(saved["completed_updates"])
        for update in range(0, start+1, settings["evaluate_every"]):
            old = data.read_tensors(destination/"checkpoints"/f"update_{update:06d}.pt")
            if old["update"] != update or old["identity_sha256"] != identity_sha256 or old["banks_sha256"] != digest:
                raise ValueError("Saved checkpoint series is incomplete or belongs to another experiment")
            data.save_tensors(destination/"progress"/f"update_{update:06d}.pt", old["measurement"])
    if (destination/"summary.json").exists():
        saved = data.common.shared.read_artifact(destination/"summary.json")
        if (not saved["complete"] or saved["banks_sha256"] != digest or saved["identity_sha256"] != identity_sha256
                or saved["settings"] != settings or saved["completed_updates"] != completed
                or start != settings["updates"]):
            raise ValueError("Completed fitting summary differs from saved optimizer state")
        return saved

    def measure(update):
        if _digest(banks) != digest:
            raise ValueError("Frozen observations, controls, labels or pair references changed")
        measurement = {"update": update, "metrics": [], "candidates": [], "pairs": [], "representations": [],
                       "training_history": list(history), "parameter_changes": []}
        for arm, model in models.items():
            for bank in banks:
                batch = cache.get(bank)
                before = batch_signature(batch)
                result = reporting.measure_model(model, bank, batch, arm, update,
                                                  representations=update in (0, settings["updates"]))
                if batch_signature(batch) != before:
                    raise ValueError("Critic evaluation modified frozen input features or controls")
                for name in ("metrics", "candidates", "pairs", "representations"):
                    measurement[name].extend(result[name])
            for name, params in parameter_groups(model).items():
                distance = sum((p.detach().double()-old.double()).square().sum()
                               for p, old in zip(params, initial_parameters[arm][name]))
                measurement["parameter_changes"].append({"update": update, "critic": arm,
                    "component": name, "delta_l2_from_initial": float(distance.sqrt())})
        payload = {"update": update, "banks_sha256": digest, "identity_sha256": identity_sha256,
            "sequence_sha256": sequence_sha, "next_sampling_position": update, "scales": scales,
            "initialization": initial, "settings": settings, "completed_updates": dict(completed),
            "models": {a: dict(m.state_dict()) for a, m in models.items()},
            "optimizers": {a: o.state_dict() for a, o in optimizers.items()}, "measurement": measurement}
        data.save_tensors(destination/"checkpoints"/f"update_{update:06d}.pt", payload)
        data.save_tensors(destination/"progress"/f"update_{update:06d}.pt", measurement)
        history.clear()
        print(json.dumps({"event": "mc_objective_comparison", "update": update,
                          "completed_updates": completed, "evaluated_banks": len(banks)}), flush=True)

    if not checkpoints:
        measure(0)
    for update in range(start+1, settings["updates"]+1):
        bank = by_id[sequence[update-1]]
        batch = cache.get(bank, main=True)
        signature = batch_signature(batch)
        ids = data.bank_ids(bank)
        targets = bank["targets"][ids]
        for arm, model in models.items():
            row = optimizer_update(model, optimizers[arm], batch, targets, scales[bank["bank_id"]]["scale"], config, arm)
            completed[arm] += 1
            if batch_signature(batch) != signature:
                raise ValueError("Critic fitting modified frozen input features or controls")
            history.append({"update": update, "critic": arm, "bank_id": bank["bank_id"],
                "instance_id": bank["project"]["instance_id"], "n_jobs": bank["project"]["n_jobs"],
                "phase": bank["phase"], "n_candidates": len(ids), **row})
        if completed != dict.fromkeys(data.ARMS, update):
            raise ValueError("Critics received different optimizer update budgets")
        if update % settings["evaluate_every"] == 0:
            measure(update)
    summary = {"version": data.VERSION, "valid": True, "complete": True, "smoke": smoke,
        "experiment": "mc-objective-comparison", "banks_sha256": digest, "identity_sha256": identity_sha256,
        "settings": settings, "initialization": initial, "completed_updates": completed,
        "sampling_sequence_sha256": sequence_sha,
        "bank_visits_per_critic": {key: sequence.count(key) for key in sorted(by_id)},
        "seconds_this_invocation": perf_counter()-tick, "peak_rss_bytes": data.common.peak_rss_bytes(),
        "new_execution_scenarios": 0, "schedule_constructions": 0, "actor_updates": 0,
        "frozen_banks_unchanged": _digest(banks) == digest}
    if not summary["frozen_banks_unchanged"]:
        raise ValueError("Frozen data changed during comparison")
    data.common.shared.save_artifact(destination/"summary.json", summary)
    return summary


def batch_signature(batch):
    from dataclasses import fields
    return _digest({"tensors": {f.name: getattr(batch, f.name) for f in fields(batch)
                                if isinstance(getattr(batch, f.name), torch.Tensor)},
                    "actor": {key: value for key, value in batch.actor if isinstance(value, torch.Tensor)},
                    "critic": {key: value for key, value in batch.critic if isinstance(value, torch.Tensor)},
                    "instance_ids": list(batch.instance_ids), "feature_version": batch.feature_version})
