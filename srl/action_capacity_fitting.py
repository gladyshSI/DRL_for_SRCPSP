"""Fresh supervised critics on immutable action banks; no rollout or TD code."""

import json
from pathlib import Path
from time import perf_counter
from uuid import uuid4

import torch
from torch.nn import functional as F

from rl.critic import build_critic
from rl.critic_learning import _storage_keys
from rl.policy_factory import state_fingerprint
from rl.training_checkpoint import _digest, _state
from srl import action_capacity_data as data
from srl import action_capacity_analysis as analysis


def initialize(config, experiment):
    arms = ("MC_MSE",) if experiment == "single" else ("MC_MSE", "GAP_ANCHORED")
    models = {arm: build_critic(config.critic_seed, "cpu") for arm in arms}
    fingerprints = {arm: state_fingerprint(model.state_dict()) for arm, model in models.items()}
    storages = [_storage_keys(model) for model in models.values()]
    if len(set(fingerprints.values())) != 1 or any(a & b for i, a in enumerate(storages) for b in storages[:i]):
        raise ValueError("Fresh matched critics must own independent parameter storage")
    optimizers = {arm: torch.optim.Adam(model.parameters(), lr=config.learning_rate) for arm, model in models.items()}
    initial = {"critic_seed": config.critic_seed, "fingerprints": fingerprints,
               "critic_config": next(iter(models.values())).config, "independent_storage": True,
               "fresh_adam_states": all(not o.state for o in optimizers.values()),
               "adam": {"lr": config.learning_rate, "betas": [.9, .999], "eps": 1e-8, "weight_decay": 0.},
               "gradient_clip": config.max_grad_norm, "all_critic_parameters_trainable": True,
               "target_network_created": False, "actor_optimizer_created": False}
    return models, optimizers, initial


def parameter_groups(model):
    return {"encoder": [p for n, p in model.named_parameters() if n.startswith("convs.")],
            "action_mlp": list(model.worker_mlp.parameters()), "q_head": list(model.q_mlp.parameters())}


def gradient_norm(parameters):
    values = [p.grad.detach().double().square().sum() for p in parameters if p.grad is not None]
    return float(torch.stack(values).sum().sqrt()) if values else 0.


def optimizer_update(model, optimizer, batch, targets, config, arm, scale=None, counter=None):
    tick = perf_counter()
    model.train()
    prediction = model(batch)
    if targets.requires_grad:
        raise ValueError("Frozen MC labels must not have gradients")
    if arm == "MC_MSE":
        loss = F.mse_loss(prediction, targets)
    elif arm == "GAP_ANCHORED":
        loss = analysis.normalized_gap_loss(prediction, targets, scale)
    else:
        raise ValueError("Unknown supervised critic arm")
    if not torch.isfinite(loss):
        raise ValueError("Nonfinite capacity loss")
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    groups = {name+"_grad_norm": gradient_norm(parameters) for name, parameters in parameter_groups(model).items()}
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), config.max_grad_norm, error_if_nonfinite=True)
    bias = model.q_mlp[-1].bias.grad
    optimizer.step()
    if counter is not None:
        counter[arm] += 1
    if not all(torch.isfinite(value).all() for value in model.state_dict().values()):
        raise ValueError("Nonfinite critic weights after Adam")
    return {"loss": float(loss.detach()), "gradient_norm_before_clip": float(norm),
            "clipped": bool(norm > config.max_grad_norm), "output_bias_gradient_after_clip": float(bias[0]) if bias is not None else None,
            "seconds": perf_counter()-tick, **groups}


def limits(config, experiment, smoke):
    return {"updates": config.smoke_updates if smoke else config.max_updates if experiment == "single" else config.multi_updates,
            "min_updates": 0 if smoke else config.min_updates,
            "evaluate_every": config.smoke_evaluate_every if smoke else config.evaluate_every}


def frozen_batch_digest(batch):
    return _digest({"states": [_state(state) for state in batch.unbatch()], "actions": batch.actions, "buffers": batch.buffers})


def fit(directory, cases, config, experiment, smoke=False, *, resume=False):
    tick = perf_counter()
    if experiment not in ("single", "multi-gap") or len(cases) != (1 if experiment == "single" else 4):
        raise ValueError("One case for single-state fitting, four for multi-state fitting")
    if not all(case["criteria"]["eligible"] for case in cases):
        raise ValueError("Ineligible action bank entered critic fitting")
    if len({c["case_id"] for c in cases}) != len(cases):
        raise ValueError("Capacity case IDs must be unique")
    if experiment == "multi-gap" and (len({c["project"]["graph_fingerprint"] for c in cases}) != 4
            or any(sum(c["project"]["n_jobs"] == size for c in cases) != 2 for size in (32, 62))):
        raise ValueError("Multi-state fitting needs four distinct projects, two per size")
    destination = directory/"fit"
    if (destination/"artifact_index.json").exists():
        if not resume:
            raise FileExistsError("Fitting already completed; use a new output or --resume")
        data.shared.verify_index(destination)
        saved_summary = data.shared.shared.read_artifact(destination/"summary.json")
        if (saved_summary["case_sha256"] != _digest(cases) or saved_summary["experiment"] != experiment
                or saved_summary["smoke"] != smoke or saved_summary["settings"] != limits(config, experiment, smoke)):
            raise ValueError("Completed fitting belongs to another frozen experiment")
        return saved_summary
    if resume and (destination/"summary.json").exists():
        saved_summary = data.shared.shared.read_artifact(destination/"summary.json")
        if (not saved_summary["valid"] or not saved_summary["complete"] or saved_summary["version"] != data.VERSION
                or saved_summary["case_sha256"] != _digest(cases) or saved_summary["experiment"] != experiment
                or saved_summary["smoke"] != smoke or saved_summary["settings"] != limits(config, experiment, smoke)):
            raise ValueError("Interrupted completion marker differs from the capacity experiment")
        for update in range(0, saved_summary["last_update"]+1, saved_summary["settings"]["evaluate_every"]):
            checkpoint = data.read_tensors(destination/"checkpoints"/f"update_{update:06d}.pt")
            if checkpoint["case_sha256"] != _digest(cases) or checkpoint["update"] != update:
                raise ValueError("Incomplete checkpoint series at resumed completion")
            data.shared.shared.save_artifact(destination/"progress"/f"update_{update:06d}.json", checkpoint["snapshot"])
        data.shared.shared.save_artifact(destination/"artifact_index.json", {"files": data.shared.file_index(destination)})
        return saved_summary
    if destination.exists() and not resume:
        raise FileExistsError("Partial fitting exists; use --resume")
    settings = limits(config, experiment, smoke)
    case_digest = _digest(cases)
    batches = {c["case_id"]: analysis.batch_case(c) for c in cases}
    batch_digest = {key: frozen_batch_digest(b) for key, b in batches.items()}
    scales = analysis.training_scales(cases, config.normalization_floor) if experiment == "multi-gap" else {}
    data.shared.shared.save_artifact(destination/"normalization.json", {"training_case_ids": [c["case_id"] for c in cases],
        "parameters": scales, "normalization_only_inside_loss": True, "output_units": "-J/100"})
    models, optimizers, initialization = initialize(config, experiment)
    data.shared.shared.save_artifact(destination/"initialization.json", initialization)
    initial_parameters = {arm: {name: [p.detach().clone() for p in parameters] for name, parameters in parameter_groups(model).items()}
                          for arm, model in models.items()}
    completed = dict.fromkeys(models, 0)
    snapshots, history, start = [], [], 0
    checkpoints = sorted((destination/"checkpoints").glob("update_*.pt"))
    if checkpoints:
        if not resume:
            raise FileExistsError("Checkpoints exist; use --resume")
        saved = data.read_tensors(checkpoints[-1])
        if (saved["case_sha256"] != case_digest or saved["initialization"] != initialization or saved["scales"] != scales
                or saved["settings"] != settings or any(n != saved["update"] for n in saved["completed_updates"].values())):
            raise ValueError("Saved critics/optimizers differ from the frozen experiment")
        start = saved["update"]
        if start < 0 or start > settings["updates"] or start % settings["evaluate_every"]:
            raise ValueError("Checkpoint lies outside the fixed budget/cadence")
        for arm, model in models.items():
            model.load_state_dict(saved["models"][arm], strict=True)
            optimizers[arm].load_state_dict(saved["optimizers"][arm])
        completed = dict(saved["completed_updates"])
        for update in range(0, start+1, settings["evaluate_every"]):
            old = data.read_tensors(destination/"checkpoints"/f"update_{update:06d}.pt")
            if old["update"] != update or old["case_sha256"] != case_digest:
                raise ValueError("Checkpoint series is incomplete or belongs to different cases")
            data.shared.shared.save_artifact(destination/"progress"/f"update_{update:06d}.json", old["snapshot"])
            snapshots.append({"update": update, "metrics": old["snapshot"]["metrics"]})

    def measure(update):
        if _digest(cases) != case_digest:
            raise ValueError("Fixed state, actions, buffers or MC targets changed")
        for key, batch in batches.items():
            if frozen_batch_digest(batch) != batch_digest[key]:
                raise ValueError("Frozen input batch changed during training")
        payload = {"update": update, "metrics": [], "candidates": [], "pairs": [], "representations": [],
                   "recent_training_history": list(history), "parameter_changes": [], "peak_rss_bytes": data.shared.peak_rss_bytes()}
        for arm, model in models.items():
            for case in cases:
                measured = analysis.measure_model(model, case, batches[case["case_id"]], arm, update)
                payload["metrics"].append(measured["metrics"])
                for key in ("candidates", "pairs", "representations"):
                    payload[key].extend(measured[key])
            for name, parameters in parameter_groups(model).items():
                delta = sum((p.detach().double()-initial.double()).square().sum()
                            for p, initial in zip(parameters, initial_parameters[arm][name]))
                payload["parameter_changes"].append({"update": update, "critic": arm, "component": name, "delta_l2_from_initial": float(delta.sqrt())})
        checkpoint = {"update": update, "case_sha256": case_digest, "initialization": initialization, "settings": settings,
                      "scales": scales, "completed_updates": dict(completed),
                      "models": {arm: dict(model.state_dict()) for arm, model in models.items()},
                      "optimizers": {arm: optimizer.state_dict() for arm, optimizer in optimizers.items()}, "snapshot": payload}
        data.save_tensors(destination/"checkpoints"/f"update_{update:06d}.pt", checkpoint)
        data.shared.shared.save_artifact(destination/"progress"/f"update_{update:06d}.json", payload)
        snapshots.append({"update": update, "metrics": payload["metrics"]})
        history.clear()
        print(json.dumps({"event": "action_capacity", "update": update, "metrics": payload["metrics"]}), flush=True)

    def should_stop(update):
        return (experiment == "single" and not smoke and update >= settings["min_updates"]
                and analysis.stable_fit(snapshots, "MC_MSE", [c["case_id"] for c in cases], config.stable_evaluations))

    last = start
    try:
        if not checkpoints:
            measure(0)
        if not should_stop(start):
            for update in range(start+1, settings["updates"]+1):
                case = cases[(update-1) % len(cases)]
                batch = batches[case["case_id"]]
                for arm, model in models.items():
                    row = optimizer_update(model, optimizers[arm], batch, case["targets"], config, arm,
                                           scales[case["case_id"]]["scale"] if arm == "GAP_ANCHORED" else None, counter=completed)
                    history.append({"update": update, "critic": arm, "case_id": case["case_id"],
                                    "n_candidates": len(case["candidate_ids"]), **row})
                if any(count != update for count in completed.values()):
                    raise ValueError("Unmatched optimizer update budgets")
                last = update
                if update % settings["evaluate_every"] == 0:
                    measure(update)
                    if should_stop(update):
                        break
    except Exception as error:
        data.shared.shared.save_artifact(destination/"failures"/(uuid4().hex+".json"),
                                        {"valid": False, "error": str(error), "completed_updates": completed})
        raise
    arms = {arm: {"stable_fit": analysis.stable_fit(snapshots, arm, [c["case_id"] for c in cases], config.stable_evaluations),
                  "completed_updates": completed[arm]} for arm in models}
    success = bool(not smoke and experiment == "single" and last >= config.min_updates and arms["MC_MSE"]["stable_fit"])
    summary = {"version": data.VERSION, "valid": True, "complete": True, "smoke": smoke, "experiment": experiment,
               "memorization_success": success, "arms": arms, "completed_updates": completed, "last_update": last,
               "case_sha256": case_digest, "case_ids": [c["case_id"] for c in cases], "settings": settings,
               "scales": scales, "case_visits_per_critic": {c["case_id"]: sum((i-1) % len(cases) == j for i in range(1, last+1))
                                                           for j, c in enumerate(cases)},
               "initialization": initialization, "seconds_this_invocation": perf_counter()-tick,
               "peak_rss_bytes": data.shared.peak_rss_bytes(), "actor_updates": 0,
               "new_execution_scenarios": 0, "schedule_constructions": 0, "frozen_cases_unchanged": _digest(cases) == case_digest,
               "interpretation": ("Stable fit of this fixed action bank; no held-out policy improvement is established." if success else
                    "Validation-only smoke execution." if smoke else
                    "Matched four-state memorization comparison: inspect each arm's stable fit and centered errors; no held-out policy improvement is established." if experiment == "multi-gap" else
                    "Fitting under the tested architecture and optimization settings; finite-budget failure is not proof of fundamental representational impossibility.")}
    data.shared.shared.save_artifact(destination/"summary.json", summary)
    data.shared.shared.save_artifact(destination/"artifact_index.json", {"files": data.shared.file_index(destination)})
    return summary


def successful_primary(path, source_metadata, config):
    directory = Path(path)
    data.shared.verify_index(directory)
    manifest = data.shared.shared.read_artifact(directory/"manifest.json")
    identity = manifest["identity"]
    summary = data.shared.shared.read_artifact(directory/"summary.json")
    if manifest["identity_sha256"] != data.shared.shared.digest_json(identity):
        raise ValueError("Primary run identity checksum differs")
    if (identity["version"] != data.VERSION or identity["experiment"] != "single" or identity["smoke"]
            or identity["source"].get("validation_fixture", False) or identity["source"] != source_metadata
            or identity["config"] != config.to_dict() or identity["implementations"] != data.implementations()):
        raise ValueError("Follow-up requires a successful non-smoke single-state run from the same source/configuration")
    cases = data.read_tensors(directory/"frozen_cases.pt")["cases"]
    if len(cases) != 1 or _digest(cases) != identity["case_sha256"] or summary["case_sha256"] != _digest(cases):
        raise ValueError("Primary frozen case differs")
    last = summary["last_update"]
    if (not summary["valid"] or not summary["complete"] or not summary["memorization_success"]
            or summary["smoke"] or summary["experiment"] != "single" or not config.min_updates <= last <= config.max_updates
            or summary["completed_updates"] != {"MC_MSE": last}):
        raise ValueError("Single-state fitting must pass before multi-state/action-difference fitting")
    snapshots = [data.shared.shared.read_artifact(directory/"fit"/"progress"/f"update_{update:06d}.json")
                 for update in range(last-2*config.evaluate_every, last+1, config.evaluate_every)]
    if not analysis.stable_fit(snapshots, "MC_MSE", [cases[0]["case_id"]], config.stable_evaluations):
        raise ValueError("Primary stable-fit evidence is incomplete")
    for snapshot in snapshots:
        predictions = {r["candidate_id"]: r["q"] for r in snapshot["candidates"]
                       if r["critic"] == "MC_MSE" and r["case_id"] == cases[0]["case_id"]}
        metrics, _, _ = analysis.value_metrics(cases[0], [predictions[i] for i in cases[0]["candidate_ids"]], "MC_MSE", snapshot["update"])
        if not metrics["fitted"]:
            raise ValueError("Stored primary predictions do not satisfy the fit criteria")
    return cases[0]
