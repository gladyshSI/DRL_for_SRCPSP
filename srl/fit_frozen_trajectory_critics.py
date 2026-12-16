"""Stage A: matched disposable critics fit one frozen trajectory by TD or MC.

Production defaults are fixed at 2,000 full-trajectory updates per arm. No actor
updates, replay expansion, new trajectories or scenario resampling during fitting.
"""

import argparse
from copy import deepcopy
from dataclasses import dataclass, replace
from datetime import datetime, timezone
import io
import json
import math
import os
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F

from rl import critic_learning as learning
from rl.critic import build_critic
from rl.duration_samplers import derive_seed
from rl.experiment_config import load_experiment_config
from rl.graph_dataset import PROJECT_ROOT
from rl.instance_dataset import _project_path, load_prepared_instance
from rl.policy_comparison import file_sha256
from rl.policy_factory import state_fingerprint
from rl.training_checkpoint import _digest, _environment, _implementations, _load_weights
from srl import audit_td_trajectory as audit
from srl import diagnose_critic_ranking as ranking
from srl.critic_ranking_analysis import csv_text


VERSION = "frozen-trajectory-td-vs-mc-v1"
UPDATES = 2000
EVALUATE_EVERY = 50
JOB_COUNT = 32
ARMS = ("A_TD", "B_MC")
PROFILE_UPDATES = (0, 100, 500, 1000, 2000)


def implementation_hashes():
    root = Path(__file__).resolve().parents[1]
    names = ("srl/fit_frozen_trajectory_critics.py", "srl/cluster/fit_frozen_critics_srl.sh")
    return {**audit.implementation_hashes(), **{name: file_sha256(root/name) for name in names}}


def discover_checkpoint(config, root, episode, checkpoint_path=None):
    if type(episode) is not int or episode not in (100, 200):
        raise ValueError("Choose episode 100 or 200; the default first case is 100")
    if checkpoint_path is not None:
        path = _project_path(checkpoint_path, root)
    else:
        trial = root/config.directory/"coaml_pretrained_seed0"
        paths = sorted(trial.glob(f"attempts/*/training_episode_{episode:08d}.pt"))
        if not paths:
            raise ValueError(f"Missing full episode-{episode} checkpoint under {trial}/attempts/. "
                             "Supply --checkpoint-path for a relocated snapshot. No other episode is required.")
        if len({file_sha256(p) for p in paths}) != 1:
            raise ValueError("Ambiguous checkpoint attempts; select the trial lineage with --checkpoint-path:\n"+
                             "\n".join(str(p) for p in paths))
        path = paths[0]
    bundle, critic, metadata = ranking.load_checkpoint(path, config, root)
    if metadata["episode"] != episode:
        raise ValueError("--episode differs from the checkpoint's completed episode counter")
    # Inspect settings, but never restore the saved target or optimizer moments.
    payload = torch.load(path, map_location="cpu", weights_only=True)
    checksum = payload.pop("sha256", None)
    if checksum != metadata["payload_sha256"] or checksum != _digest(payload):
        raise ValueError("Checkpoint changed while reading critic/Adam settings")
    metadata = {**metadata, "critic_learning_config": payload["critic_config"],
                "saved_adam_groups": payload["critic_optimizer"]["param_groups"],
                "saved_target_used": False, "saved_adam_moments_used": False}
    return bundle, critic, metadata


def verify_audit_directory(directory, root, config, metadata):
    directory = _project_path(directory, root)
    index = ranking.read_artifact(directory/"artifact_index.json")
    required = {"manifest.json", "scenario_banks.json", "scenario_banks.npz", f"episode_{metadata['episode']}.json"}
    if not required <= index["files"].keys():
        raise ValueError("Priority 1 audit index is incomplete for the selected episode")
    for name, checksum in index["files"].items():
        if Path(name).name != name or file_sha256(directory/name) != checksum:
            raise ValueError(f"Priority 1 artifact checksum/path mismatch: {name}")
    manifest = ranking.read_artifact(directory/"manifest.json")
    identity = manifest["identity"]
    if (manifest["identity_sha256"] != ranking.digest_json(identity)
            or identity["config_sha256"] != config.sha256
            or identity["core_implementation_sha256"] != _implementations()
            or identity["audit_implementation_sha256"] != audit.implementation_hashes()):
        raise ValueError("Priority 1 configuration or implementation identity differs")
    result = ranking.read_artifact(directory/f"episode_{metadata['episode']}.json")
    if not result["mechanics_passed"]:
        raise ValueError("The selected Priority 1 case failed mechanics; inspect it before fitting")
    for key in ("checkpoint_sha256", "fingerprints", "dataset", "episode"):
        if result["checkpoint"][key] != metadata[key]:
            raise ValueError(f"Priority 1 checkpoint/data mismatch: {key}")
    project = identity["project"]
    if result["instance_id"] != project["instance_id"] or result["n_jobs"] != JOB_COUNT:
        raise ValueError("Priority 1 project differs from its saved trajectory")
    return {"directory": directory.relative_to(root).as_posix(), "artifact_index_sha256": file_sha256(directory/"artifact_index.json"),
            "project": project, "result": result}


def choose_project(config, root, metadata, instance_id=None, prior=None):
    manifest = json.loads(_project_path(config.dataset_manifest_path, root).read_bytes())
    pool = set(metadata["dataset"]["train_instance_ids"])
    rows = [r for r in manifest["records"] if r["instance_id"] in pool and r["split"] == "train" and r["n_jobs"] == JOB_COUNT]
    if prior is not None:
        if instance_id is not None and instance_id != prior["project"]["instance_id"]:
            raise ValueError("--instance-id differs from --audit-dir's project")
        instance_id = prior["project"]["instance_id"]
    if instance_id is None:
        rows.sort(key=lambda r: (derive_seed(ranking.SELECTION_SEED, r["graph_fingerprint"]), r["instance_id"]))
        project = rows[0] if rows else None
    else:
        project = next((r for r in rows if r["instance_id"] == instance_id), None)
    if project is None:
        raise ValueError(f"Select one {JOB_COUNT}-job project from the checkpoint's actual training pool")
    selected = {key: project[key] for key in ("instance_id", "graph_fingerprint", "split", "n_jobs")}
    if prior is not None and selected != prior["project"]:
        raise ValueError("Priority 1 project topology/size differs from the manifest")
    return selected


def banks_for_case(source, metadata, root, prior=None):
    if prior is None:
        reward, mc, bank_metadata = audit.make_banks(source, [metadata])
        origin = "regenerated_priority1_recipe"
    else:
        directory = root/prior["directory"]
        bank_metadata = ranking.read_artifact(directory/"scenario_banks.json")
        with np.load(directory/"scenario_banks.npz", allow_pickle=False) as arrays:
            reward, mc = arrays["reward"], arrays["reference"]
        origin = "verified_priority1_audit"
    if (reward.shape != (metadata["training_config"]["train_scenarios"], len(source.sampler.nominal_durations))
            or mc.shape != (4096, len(source.sampler.nominal_durations))
            or ranking.scenario_fingerprint(reward) != bank_metadata["reward"]["scenario_bank_sha256"]
            or ranking.scenario_fingerprint(mc) != bank_metadata["reference_sha256"]):
        raise ValueError("Reward/reference bank identity or dimensions differ")
    reward.flags.writeable = mc.flags.writeable = False
    return reward, mc, {**bank_metadata, "origin": origin}


@dataclass
class MatchedCritics:
    bundle: object
    td: object
    mc: object
    mc_optimizer: object
    initialization: dict
    mc_updates: int = 0


def initialize_pair(bundle, source_critic, metadata):
    models = [build_critic(0, device="cpu") for _ in range(2)]
    for model in models:
        _load_weights(model, dict(source_critic.state_dict()))
        model.train().requires_grad_(True)
    saved = metadata["critic_learning_config"]
    td = learning.CriticLearner(models[0], bundle.actor, bundle.buffer_policy,
                               learning_rate=saved["learning_rate"], polyak_rate=saved["polyak_rate"],
                               max_grad_norm=saved["max_grad_norm"])
    if td.config != saved:
        raise ValueError("Fresh TD learner settings differ from the saved critic settings")
    mc_optimizer = torch.optim.Adam(models[1].parameters(), lr=saved["learning_rate"])
    if (td.optimizer.state_dict()["param_groups"] != metadata["saved_adam_groups"]
            or mc_optimizer.state_dict()["param_groups"] != metadata["saved_adam_groups"]):
        raise ValueError("Fresh Adam settings differ from saved parameter groups; moments must remain reset")
    fingerprints = {"source": state_fingerprint(source_critic.state_dict()),
                    "A_TD": state_fingerprint(td.critic.state_dict()), "B_MC": state_fingerprint(models[1].state_dict()),
                    "A_target": state_fingerprint(td.target.state_dict())}
    storages = [learning._storage_keys(m) for m in (source_critic, td.critic, models[1], td.target)]
    if len(set(fingerprints.values())) != 1 or any(a & b for i, a in enumerate(storages) for b in storages[:i]):
        raise ValueError("Critic weights must match initially and own independent storage")
    if td.optimizer.state or mc_optimizer.state:
        raise ValueError("Both Adam states must be empty at initialization")
    initialization = {"fingerprints": fingerprints, "independent_storage": True, "fresh_adam_states": True,
                      "target_initialized_from_online": True, "saved_moments_restored": False,
                      "adam_groups": td.optimizer.state_dict()["param_groups"], "critic_learning_config": td.config}
    return MatchedCritics(bundle, td, models[1], mc_optimizer, initialization)


def controlled_transitions(transitions, rows, mc_return, dtype):
    label = torch.tensor(mc_return, dtype=dtype, device="cpu")
    if not torch.isfinite(label) or label >= 0:
        raise ValueError("Expected a finite negative MC-return label for the scheduling objective")
    controlled = tuple(replace(item, reward=float(label) if item.done else 0.).snapshot() for item in transitions)
    for row, item in zip(rows, controlled):
        row["collected_reward"] = row["reward_raw"]
        row["reward_raw"] = item.reward
        row["fitting_reward"] = item.reward
    return controlled, label


def compare_prior_trajectory(rows, schedule, reference, prior):
    if prior is None:
        return
    expected = prior["result"]
    if len(rows) != len(expected["rows"]):
        raise ValueError("Priority 1 trajectory length changed")
    for current, saved in zip(rows, expected["rows"]):
        for key in ("state_sha256", "action", "buffers", "progress", "done"):
            if current[key] != saved[key]:
                raise ValueError(f"Priority 1 trajectory changed at step {current['step']}: {key}")
    if (ranking.schedule_payload(schedule) != expected["schedule"]
            or ranking.digest_json(reference) != ranking.digest_json(expected["reference"])):
        raise ValueError("Priority 1 completed schedule or MC-reference estimate changed")


def prepare_case(observed, source, pair, metadata, root, prior=None):
    reward_bank, mc_bank, bank_metadata = banks_for_case(source, metadata, root, prior)
    transitions, rows, states, schedule, checks = audit.collect_trajectory(
        observed, source, pair.bundle, metadata["training_config"]["objective"], reward_bank,
        bank_metadata["reward"]["draw_index"])
    reference = audit.return_reference(schedule, reward_bank, mc_bank)
    audit.check(checks, "collected_terminal_objective", rows[-1]["reward_raw"] == reference["terminal_reward_expected"])
    compare_prior_trajectory(rows, schedule, reference, prior)
    controlled, label = controlled_transitions(transitions, rows, reference["mc_return"]["mean"], next(pair.td.critic.parameters()).dtype)
    td_checks, batch = audit.inspect_td(controlled, pair.bundle, pair.td, rows)
    checks.extend(td_checks)
    audit.check(checks, "shared_terminal_and_mc_label", torch.equal(batch.rewards[batch.done], label.reshape(1)))
    audit.check(checks, "no_updates_in_preflight", pair.td.update_count == pair.mc_updates == 0
                and not pair.td.optimizer.state and not pair.mc_optimizer.state)
    return {"rows": rows, "observable_states": states, "checks": checks, "mechanics_passed": all(c["passed"] for c in checks),
            "schedule": ranking.schedule_payload(schedule), "reference": reference, "bank_metadata": bank_metadata,
            "mc_return_float64": reference["mc_return"]["mean"], "fitting_label_float32": float(label)}, batch, label, (reward_bank, mc_bank)


def mc_update(pair, batch, label):
    q = pair.mc(batch.states)
    targets = label.expand_as(q)
    loss = F.mse_loss(q, targets)
    if not torch.isfinite(loss) or not loss.requires_grad:
        raise ValueError("MC loss must be finite and retain the critic gradient graph")
    pair.mc_optimizer.zero_grad(set_to_none=True)
    loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(pair.mc.parameters(), pair.td.config["max_grad_norm"], error_if_nonfinite=True)
    pair.mc_optimizer.step()
    pair.mc_updates += 1
    return {"loss": float(loss.detach()), "grad_norm": float(norm)}


def bias_gradient(model):
    grad = model.q_mlp[-1].bias.grad
    return float(grad.detach()[0]) if grad is not None else None


@torch.no_grad()
def evaluate_pair(pair, batch, label, rows, update, clipping):
    metrics, profiles = [], []
    with learning._evaluation(pair.td.critic, pair.mc, pair.td.target):
        q_a, q_b = pair.td.critic(batch.states), pair.mc(batch.states)
        target_current = pair.td.target(batch.states)
        td_targets = learning.compute_td_targets(batch, pair.td.target, pair.bundle.actor, pair.bundle.buffer_policy)
    for name, model, q in ((ARMS[0], pair.td.critic, q_a), (ARMS[1], pair.mc, q_b)):
        if not torch.isfinite(q).all() or any(not torch.isfinite(v).all() for v in model.state_dict().values()):
            raise ValueError(f"Nonfinite critic weights/predictions in {name}")
        error = q.double()-label.double()
        record = {"update": update, "critic": name, "mc_rmse": float(error.square().mean().sqrt()),
                  "mc_max_abs_error": float(error.abs().max()), "mc_mean_abs_error": float(error.abs().mean()),
                  "mc_mse": float(error.square().mean()), "mean_q": float(q.mean()),
                  "normalized_max_error": float(error.abs().max()/label.abs().clamp_min(1e-8)),
                  "output_bias": float(model.q_mlp[-1].bias[0]), "clipping_fraction": clipping[name]/update if update else 0.,
                  "online_target_q_gap_rmse": float((q_a-target_current).double().square().mean().sqrt()) if name == ARMS[0] else None,
                  "td_residual_rmse": float((td_targets-q_a).double().square().mean().sqrt()) if name == ARMS[0] else None}
        for phase_index, phase in enumerate(("early", "middle", "late")):
            selected = [i for i, row in enumerate(rows) if min(2, int(3*row["progress"])) == phase_index]
            record[f"{phase}_mean_abs_error"] = float(error[selected].abs().mean()) if selected else None
        metrics.append(record)
        for i, row in enumerate(rows):
            profiles.append({"update": update, "critic": name, "step": i, "progress": row["progress"],
                             "q": float(q[i]), "target": float(label), "mc_error": float(error[i]),
                             "td_target": float(td_targets[i]) if name == ARMS[0] else None,
                             "target_current_q": float(target_current[i]) if name == ARMS[0] else None})
    return {"update": update, "metrics": metrics, "profiles": profiles}


def fit_pair(pair, batch, label, rows, *, updates=UPDATES, evaluate_every=EVALUATE_EVERY, on_evaluation=None):
    if type(updates) is not int or updates < 1 or type(evaluate_every) is not int or evaluate_every < 1:
        raise ValueError("Fitting/evaluation budgets must be positive integers")
    if pair.td.update_count or pair.mc_updates or pair.td.optimizer.state or pair.mc_optimizer.state:
        raise ValueError("Fitting must start from fresh matched optimizers at update zero")
    policy_before = pair.bundle.fingerprints()
    def batch_digest():
        return _digest({"states": audit.state_fields(batch.states), "rewards": batch.rewards,
                        "next_states": audit.state_fields(batch.next_states) if batch.next_states is not None else None,
                        "done": batch.done, "successor_indices": batch.next_indices})

    batch_hash = batch_digest()
    history, evaluations = [], []
    clipping = dict.fromkeys(ARMS, 0)

    def evaluate(update):
        if pair.bundle.fingerprints() != policy_before:
            raise ValueError("Frozen actor or buffer weights changed during fitting")
        snapshot = evaluate_pair(pair, batch, label, rows, update, clipping)
        evaluations.append(snapshot)
        if on_evaluation is not None:
            on_evaluation(snapshot, history[-2*evaluate_every:])

    evaluate(0)
    for update in range(1, updates+1):
        tick = perf_counter()
        td = pair.td.update(batch)
        td_seconds = perf_counter()-tick
        tick = perf_counter()
        mc = mc_update(pair, batch, label)
        mc_seconds = perf_counter()-tick
        if pair.td.update_count != update or pair.mc_updates != update:
            raise ValueError("The two arms must receive exactly one full-trajectory step per iteration")
        for arm, result, seconds, model in ((ARMS[0], {"loss": td.loss, "grad_norm": td.grad_norm}, td_seconds, pair.td.critic),
                                            (ARMS[1], mc, mc_seconds, pair.mc)):
            clipped = result["grad_norm"] > pair.td.config["max_grad_norm"]
            clipping[arm] += int(clipped)
            gradient = bias_gradient(model)
            if not all(math.isfinite(v) for v in (result["loss"], result["grad_norm"], seconds)) or (gradient is not None and not math.isfinite(gradient)):
                raise ValueError(f"Nonfinite optimization diagnostics in {arm}")
            history.append({"update": update, "critic": arm, "loss_before_update": result["loss"],
                            "gradient_norm_before_clip": result["grad_norm"], "was_clipped": bool(clipped),
                            "output_bias_gradient_after_clip": gradient, "step_seconds": seconds})
        if update % evaluate_every == 0 or update == updates:
            evaluate(update)
    after_hash = batch_digest()
    if batch_hash != after_hash:
        raise ValueError("Fixed training batch changed during fitting")
    return {"history": history, "evaluations": evaluations, "updates_per_critic": updates,
            "clipping_counts": clipping, "actor_buffers_unchanged": pair.bundle.fingerprints() == policy_before,
            "training_batch_unchanged": True}


def convergence(evaluations, label, updates):
    tolerance = max(1e-3, .01*abs(float(label)))
    outcomes = {}
    for arm in ARMS:
        series = [m for snapshot in evaluations for m in snapshot["metrics"] if m["critic"] == arm]
        if not series or series[0]["update"] != 0 or series[-1]["update"] != updates:
            raise ValueError("Convergence requires initial and final measurements of each arm")
        flags = [m["mc_max_abs_error"] <= tolerance for m in series]
        first = next((series[i]["update"] for i in range(2, len(flags)) if all(flags[i-2:i+1])), None)
        outcomes[arm] = {"initially_fitted": flags[0], "fitted_at_end": len(flags) >= 3 and all(flags[-3:]),
                         "first_sustained_fit_update": first, "final_mc_rmse": series[-1]["mc_rmse"],
                         "final_mc_max_abs_error": series[-1]["mc_max_abs_error"]}
    a, b = (outcomes[name]["fitted_at_end"] for name in ARMS)
    classification = "both_fit" if a and b else "mc_only" if b else "td_only" if a else "neither_fit"
    return {"tolerance": tolerance, "criterion": "all-state max error within tolerance at final three evaluations",
            "classification": classification, "arms": outcomes,
            "initially_fitted_case": all(outcomes[name]["initially_fitted"] for name in ARMS)}


def interpretation(outcome):
    messages = {
        "mc_only": "MC fits while TD does not within the fixed budget: bootstrapping/TD optimization under these settings is the immediate bottleneck hypothesis.",
        "both_fit": "Both critics fit this trajectory: investigate production update budget, replay coverage and actor/distribution movement.",
        "neither_fit": "Neither critic fits within this budget: inspect gradients, clipping, optimizer, features and implementation before expansion.",
        "td_only": "TD fits while MC does not: investigate the supervised-target path and optimizer parity.",
    }
    result = [messages[outcome["classification"]]]
    if outcome["initially_fitted_case"]:
        result.append("Both critics were already within tolerance initially; this case provides little evidence about propagation from inaccurate values.")
    result += ["This is deliberate overfitting on one trajectory, not generalization or action-ranking evidence. A constant target can be fitted through the output bias.",
               "Failure within the fixed update budget does not prove fitting is impossible. MC uncertainty does not relax the fixed-label optimization criterion.",
               "Review episode 100 before explicitly requesting episode 200. Stage B and the full 80/10/10 study remain deferred."]
    return result


def plots_html(fitted, case):
    from plotly import graph_objects as go
    from plotly.subplots import make_subplots
    profile = make_subplots(rows=1, cols=2, subplot_titles=("A — Original TD", "B — Direct MC"))
    selected = set(PROFILE_UPDATES) | {fitted["updates_per_critic"]}
    for column, arm in enumerate(ARMS, 1):
        for snapshot in fitted["evaluations"]:
            if snapshot["update"] not in selected:
                continue
            rows = [r for r in snapshot["profiles"] if r["critic"] == arm]
            profile.add_trace(go.Scatter(x=[r["progress"] for r in rows], y=[r["q"] for r in rows], mode="lines+markers",
                                        name=f"{arm} update {snapshot['update']}"), row=1, col=column)
        reference = case["reference"]["mc_return"]
        profile.add_hrect(y0=reference["lower"], y1=reference["upper"], fillcolor="gray", opacity=.15, line_width=0, row=1, col=column)
        profile.add_hline(y=case["fitting_label_float32"], line_dash="dash", line_color="black", row=1, col=column)
    profile.update_xaxes(title_text="Construction progress")
    profile.update_yaxes(title_text="Predicted terminal return")
    profile.update_layout(title="Stage A: fixed trajectory, matched initial weights; dashed line = shared fitting label")
    curves = make_subplots(rows=2, cols=2, subplot_titles=("Error to shared MC target", "Maximum error to MC target", "Own training losses before updates", "TD online–target prediction gap"))
    for arm in ARMS:
        metrics = [m for e in fitted["evaluations"] for m in e["metrics"] if m["critic"] == arm]
        history = [h for h in fitted["history"] if h["critic"] == arm]
        for column, metric in ((1, "mc_rmse"), (2, "mc_max_abs_error")):
            curves.add_trace(go.Scatter(x=[m["update"] for m in metrics], y=[m[metric] for m in metrics], name=f"{arm} {metric}"), row=1, col=column)
        curves.add_trace(go.Scatter(x=[h["update"] for h in history], y=[h["loss_before_update"] for h in history], name=f"{arm} own loss"), row=2, col=1)
        if arm == ARMS[0]:
            curves.add_trace(go.Scatter(x=[m["update"] for m in metrics], y=[m["online_target_q_gap_rmse"] for m in metrics], name="TD target lag"), row=2, col=2)
    curves.update_xaxes(title_text="Optimizer updates per critic")
    curves.update_layout(title="Stage A learning curves: own TD/MC losses are different objectives", height=800)
    return profile.to_html(include_plotlyjs=True, full_html=True, div_id="stage-a-profiles"), curves.to_html(include_plotlyjs=True, full_html=True, div_id="stage-a-learning")


def markdown_report(metadata, case, fitted, outcome):
    lines = ["# Stage A — frozen-trajectory TD versus Monte Carlo", "",
             f"Episode {metadata['episode']}; one fixed {len(case['rows'])}-step trajectory; "
             f"{fitted['updates_per_critic']} full-trajectory optimizer updates per arm.", "",
             "Initial online weights match. Adam moments are reset; the TD target starts as an exact online copy. "
             "Actor and buffers remain frozen. Both arms use the same float32 MC label.", "",
             f"MC estimate (float64): {case['mc_return_float64']:.10g}; fitting label: {case['fitting_label_float32']:.10g}; "
             f"all-state fitting tolerance: {outcome['tolerance']:.6g}.", "",
             "Success requires maximum error within tolerance at the final three evaluations. "
             "The original collected terminal reward is preserved separately; TD's controlled terminal label equals MC's label.", "",
             "| Critic | Initially fit | Final sustained fit | First sustained update | Final RMSE | Final max error |",
             "|---|---|---|---:|---:|---:|"]
    for arm, result in outcome["arms"].items():
        lines.append(f"| {arm} | {result['initially_fitted']} | {result['fitted_at_end']} | {result['first_sustained_fit_update']} | "
                     f"{result['final_mc_rmse']:.6g} | {result['final_mc_max_abs_error']:.6g} |")
    lines += ["", f"Classification: **{outcome['classification']}**.", ""]
    lines.extend(f"- {message}" for message in interpretation(outcome))
    lines += ["", "Timing and clipping", ""]
    for arm in ARMS:
        seconds = sum(h["step_seconds"] for h in fitted["history"] if h["critic"] == arm)
        lines.append(f"- {arm}: {seconds:.3f} optimizer-loop seconds; clipped gradients in {fitted['clipping_counts'][arm]} updates.")
    return "\n".join(lines)+"\n"


def _weights_bytes(pair):
    buffer = io.BytesIO()
    torch.save({"format_version": VERSION, "A_TD": dict(pair.td.critic.state_dict()), "A_target": dict(pair.td.target.state_dict()),
                "B_MC": dict(pair.mc.state_dict())}, buffer)
    return buffer.getvalue()


def main(config_path=ranking.DEFAULT_CONFIG, *, stage="plan", episode=100, checkpoint_path=None,
         instance_id=None, audit_dir=None, output_dir=None, project_root=PROJECT_ROOT):
    if stage not in ("plan", "run"):
        raise ValueError("Choose plan or run")
    root = Path(project_root).resolve()
    config = load_experiment_config(config_path, project_root=root)
    previous_threads = torch.get_num_threads()
    torch.set_num_threads(config.torch_threads)
    try:
        if config.interop_threads is not None and torch.get_num_interop_threads() != config.interop_threads:
            torch.set_num_interop_threads(config.interop_threads)
        bundle, source_critic, metadata = discover_checkpoint(config, root, episode, checkpoint_path)
        prior = verify_audit_directory(audit_dir, root, config, metadata) if audit_dir is not None else None
        project = choose_project(config, root, metadata, instance_id, prior)
        pair = initialize_pair(bundle, source_critic, metadata)
        identity = {"version": VERSION, "config": config.to_dict(), "config_sha256": config.sha256, "checkpoint": metadata,
                    "project": project, "initialization": pair.initialization, "updates_per_critic": UPDATES,
                    "evaluate_every": EVALUATE_EVERY, "mc_scenarios": 4096, "evaluation_device": "cpu",
                    "evaluation_environment": _environment(), "core_implementation_sha256": _implementations(),
                    "stage_a_implementation_sha256": implementation_hashes(),
                    "prior_audit": {k: prior[k] for k in ("directory", "artifact_index_sha256")} if prior else None}
        if stage == "plan":
            return {"stage": "plan", "read_only": True, "identity": identity,
                    "message": "Selected checkpoint and fresh matched initialization validated; no second checkpoint required; no fitting performed."}
        if output_dir is None:
            raise ValueError("--stage run requires a new --output-dir")
        directory = _project_path(output_dir, root)
        directory.mkdir(parents=True, exist_ok=False)
        with ranking.run_lock(directory):
            ranking.save_artifact(directory/"manifest.json", {"identity": identity, "identity_sha256": ranking.digest_json(identity),
                                  "created_utc": datetime.now(timezone.utc).isoformat(), "slurm_job_id": os.getenv("SLURM_JOB_ID")})
            try:
                observed, source = load_prepared_instance(_project_path(config.dataset_manifest_path, root), project["instance_id"], project_root=root)
                case, batch, label, banks = prepare_case(observed, source, pair, metadata, root, prior)
                ranking.save_artifact(directory/"preflight.json", case)
                ranking.publish(directory/"scenario_banks.npz", ranking._npz_bytes(reward=banks[0], reference=banks[1]))
                if not case["mechanics_passed"]:
                    ranking.save_artifact(directory/"failure.json", {"experiment_complete": False, "valid": False,
                                          "reason": "mechanical_preflight_failed", "failed_checks": [c for c in case["checks"] if not c["passed"]]})
                    return {"stage": "run", "experiment_complete": False, "valid": False, "report_path": str(directory/"preflight.json")}

                def on_evaluation(snapshot, recent_history):
                    ranking.save_artifact(directory/"progress"/f"update_{snapshot['update']:06d}.json",
                                          {**snapshot, "recent_training_history": recent_history})
                    print(json.dumps({"event": "fit_evaluation", "update": snapshot["update"], "metrics": snapshot["metrics"]}), flush=True)

                fitted = fit_pair(pair, batch, label, case["rows"], updates=UPDATES, evaluate_every=EVALUATE_EVERY, on_evaluation=on_evaluation)
                if file_sha256(_project_path(metadata["path"], root)) != metadata["checkpoint_sha256"]:
                    raise ValueError("Input checkpoint bytes changed during fitting")
                if state_fingerprint(source_critic.state_dict()) != pair.initialization["fingerprints"]["source"]:
                    raise ValueError("Source critic weights changed during fitting")
                if identity["core_implementation_sha256"] != _implementations() or identity["stage_a_implementation_sha256"] != implementation_hashes():
                    raise ValueError("Implementation changed during fitting")
                outcome = convergence(fitted["evaluations"], label, UPDATES)
                metrics = [m for e in fitted["evaluations"] for m in e["metrics"]]
                profiles = [p for e in fitted["evaluations"] for p in e["profiles"]]
                transitions = [{k: json.dumps(v, separators=(",", ":")) if isinstance(v, list) else v for k, v in row.items()} for row in case["rows"]]
                for name, rows in (("training_steps.csv", fitted["history"]), ("evaluation_metrics.csv", metrics),
                                   ("predictions.csv", profiles), ("transitions.csv", transitions)):
                    ranking.publish(directory/name, csv_text(rows).encode("utf-8"))
                profile_html, curve_html = plots_html(fitted, case)
                ranking.publish(directory/"predictions_vs_progress.html", profile_html.encode("utf-8"))
                ranking.publish(directory/"learning_curves.html", curve_html.encode("utf-8"))
                ranking.publish(directory/"report.md", markdown_report(metadata, case, fitted, outcome).encode("utf-8"))
                ranking.publish(directory/"final_disposable_critics.pt", _weights_bytes(pair))
                summary = {"version": VERSION, "experiment_complete": True, "valid": True, "episode": episode,
                           "outcome": outcome, "interpretation": interpretation(outcome), "updates_per_critic": UPDATES,
                           "fitting_label_float32": case["fitting_label_float32"], "mc_return_float64": case["mc_return_float64"],
                           "actor_buffers_unchanged": fitted["actor_buffers_unchanged"], "input_checkpoint_unchanged": True,
                           "training_batch_unchanged": fitted["training_batch_unchanged"],
                           "final_fingerprints": {"A_TD": state_fingerprint(pair.td.critic.state_dict()),
                                                  "B_MC": state_fingerprint(pair.mc.state_dict()), "A_target": state_fingerprint(pair.td.target.state_dict())},
                           "stage_b_authorized": False, "full_study_authorized": False}
                ranking.save_artifact(directory/"summary.json", summary)
                ranking.save_artifact(directory/"artifact_index.json", {"files": {p.name: file_sha256(p) for p in directory.iterdir() if p.is_file() and p.name != ".running"},
                                      "progress_files": {p.name: file_sha256(p) for p in sorted((directory/"progress").glob("*.json"))}})
                return {"stage": "run", "experiment_complete": True, "valid": True,
                        "classification": outcome["classification"], "report_path": str(directory/"report.md")}
            except Exception as error:
                ranking.save_artifact(directory/"failure.json", {"experiment_complete": False, "valid": False,
                                      "reason": "runtime_or_numerical_failure", "error_type": type(error).__name__, "error": str(error),
                                      "completed_updates": {"A_TD": pair.td.update_count, "B_MC": pair.mc_updates}})
                raise
    finally:
        torch.set_num_threads(previous_threads)


def cli():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=ranking.DEFAULT_CONFIG)
    parser.add_argument("--stage", choices=("plan", "run"), default="plan")
    parser.add_argument("--episode", type=int, choices=(100, 200), default=100)
    parser.add_argument("--checkpoint-path")
    parser.add_argument("--instance-id")
    parser.add_argument("--audit-dir")
    parser.add_argument("--output-dir")
    args = parser.parse_args()
    try:
        result = main(args.config, stage=args.stage, episode=args.episode, checkpoint_path=args.checkpoint_path,
                      instance_id=args.instance_id, audit_dir=args.audit_dir, output_dir=args.output_dir)
        print(json.dumps(result, indent=2, allow_nan=False), flush=True)
        return 0 if result.get("valid", True) else 2
    except (ValueError, OSError, RuntimeError, KeyError, TypeError) as error:
        print(json.dumps({"experiment_complete": False, "valid": False, "error": str(error)}, indent=2), flush=True)
        return 2


if __name__ == "__main__":
    sys.exit(cli())
