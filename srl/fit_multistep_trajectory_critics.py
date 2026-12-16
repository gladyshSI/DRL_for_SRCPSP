"""One-step TD, three-step TD and MC on a verified completed Stage A case."""

import argparse
from copy import deepcopy
from dataclasses import dataclass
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
from rl.experiment_config import ExperimentConfig
from rl.graph_dataset import PROJECT_ROOT
from rl.instance_dataset import _project_path, load_prepared_instance
from rl.policy_comparison import file_sha256
from rl.policy_factory import state_fingerprint
from rl.replay_buffer import Transition
from rl.scheduling_env import SchedulingEnv
from rl.training_checkpoint import _digest, _environment, _implementations, _load_weights
from srl import audit_td_trajectory as audit
from srl import diagnose_critic_ranking as ranking
from srl import fit_frozen_trajectory_critics as stage_a
from srl.critic_ranking_analysis import csv_text


VERSION = "frozen-trajectory-multistep-v1"
UPDATES = 2000
EVALUATE_EVERY = 50
ARMS = ("TD1", "TD3", "MC")
CONTROL_NAMES = {"TD1": "A_TD", "MC": "B_MC"}
JOB_COUNT = 32


def implementation_hashes():
    root = Path(__file__).resolve().parents[1]
    return {**stage_a.implementation_hashes(), **{name: file_sha256(root/name) for name in
            ("srl/fit_multistep_trajectory_critics.py", "srl/cluster/fit_multistep_critics_srl.sh")}}


def read_source(directory, root):
    directory = _project_path(directory, root)
    index = ranking.read_artifact(directory/"artifact_index.json")
    required = {"manifest.json", "summary.json", "preflight.json", "scenario_banks.npz", "final_disposable_critics.pt"}
    if not required <= index["files"].keys():
        raise ValueError("A complete Stage A output directory is required")
    for subdir, records in ((directory, index["files"]), (directory/"progress", index["progress_files"])):
        for name, checksum in records.items():
            if Path(name).name != name or file_sha256(subdir/name) != checksum:
                raise ValueError(f"Stage A artifact checksum/path mismatch: {name}")
    manifest = ranking.read_artifact(directory/"manifest.json")
    identity = manifest["identity"]
    summary = ranking.read_artifact(directory/"summary.json")
    case = ranking.read_artifact(directory/"preflight.json")
    if (manifest["identity_sha256"] != ranking.digest_json(identity)
            or identity["version"] != stage_a.VERSION or summary["version"] != stage_a.VERSION
            or identity["core_implementation_sha256"] != _implementations()
            or identity["stage_a_implementation_sha256"] != stage_a.implementation_hashes()):
        raise ValueError("Stage A version or implementation identity differs from this checkout")
    if not summary["experiment_complete"] or not summary["valid"] or not case["mechanics_passed"]:
        raise ValueError("Stage A must be complete, valid and mechanically qualified")
    if identity["checkpoint"]["episode"] != 100 or summary["episode"] != 100:
        raise ValueError("This diagnostic is restricted to the episode-100 Stage A case")
    if (identity["updates_per_critic"] != UPDATES or summary["updates_per_critic"] != UPDATES
            or identity["evaluate_every"] != EVALUATE_EVERY or identity["project"]["n_jobs"] != JOB_COUNT):
        raise ValueError("Stage A budget, cadence or project size differs from the controlled protocol")
    expected = sorted(set([0, UPDATES, *range(EVALUATE_EVERY, UPDATES+1, EVALUATE_EVERY)]))
    if set(index["progress_files"]) != {f"update_{i:06d}.json" for i in expected}:
        raise ValueError("Stage A progress measurements are incomplete")
    snapshots = []
    for update in expected:
        snapshot = ranking.read_artifact(directory/"progress"/f"update_{update:06d}.json")
        if snapshot["update"] != update:
            raise ValueError("Stage A progress index disagrees with its payload")
        snapshots.append(snapshot)
    with np.load(directory/"scenario_banks.npz", allow_pickle=False) as arrays:
        reward, reference = arrays["reward"], arrays["reference"]
    bank_meta = case["bank_metadata"]
    if (reference.shape != (4096, JOB_COUNT)
            or ranking.scenario_fingerprint(reference) != bank_meta["reference_sha256"]
            or ranking.scenario_fingerprint(reward) != bank_meta["reward"]["scenario_bank_sha256"]):
        raise ValueError("Stage A scenario bank identity or dimensions differ")
    config = ExperimentConfig(**identity["config"])
    if config.sha256 != identity["config_sha256"]:
        raise ValueError("Stage A configuration checksum differs")
    label = torch.tensor(case["fitting_label_float32"], dtype=torch.float32)
    if not torch.isfinite(label) or label >= 0 or float(label) != float(torch.tensor(case["mc_return_float64"], dtype=torch.float32)):
        raise ValueError("Stage A return label is invalid or differs from its recorded MC estimate")
    return {"directory": directory.relative_to(root).as_posix(), "artifact_index_sha256": file_sha256(directory/"artifact_index.json"),
            "manifest": manifest, "summary": summary, "case": case, "snapshots": snapshots,
            "config": config, "label": label}


def dependency_map(length, horizon):
    if type(length) is not int or length < 1 or type(horizon) is not int or horizon < 1:
        raise ValueError("Trajectory length and horizon must be positive integers")
    return [{"step": i, "remaining_transitions": length-i, "bootstrap_index": i+horizon if i+horizon < length else None,
             "direct_return": i+horizon >= length, "effective_horizon": min(horizon, length-i),
             "uniform_loss_weight": 1./length} for i in range(length)]


@torch.no_grad()
def targets_from_values(values, rewards, done, horizon, gamma=1.):
    """No new Transition/ReplayBatch semantics: gather along a fixed trajectory."""
    if gamma != 1. or isinstance(gamma, bool):
        raise ValueError("This diagnostic requires gamma exactly 1")
    mapping = dependency_map(len(rewards), horizon)
    if (values.ndim != 1 or rewards.shape != values.shape or done.shape != values.shape
            or not values.is_floating_point() or not rewards.is_floating_point() or done.dtype != torch.bool
            or not torch.isfinite(values).all() or not torch.isfinite(rewards).all()
            or values.device != rewards.device or values.device != done.device
            or done[:-1].any() or not bool(done[-1]) or (rewards[:-1] != 0).any()):
        raise ValueError("Expected one ordered finite trajectory, zero intermediate rewards and only a final terminal flag")
    targets = torch.full_like(values, float(rewards[-1]))
    count = max(0, len(mapping)-horizon)
    if count:
        targets[:count] = values[horizon:].detach()
    return targets


@torch.no_grad()
def compute_nstep_targets(batch, target, horizon=3):
    learning._frozen_target(target)
    values = target(batch.states)
    return targets_from_values(values, batch.rewards, batch.done, horizon)


class ThreeStepLearner(learning.CriticLearner):
    def update(self, batch):
        learning._compatible(self.critic, self.target)
        learning._policy(self.actor, self.buffer_policy)
        device, _ = learning._spec(self.critic)
        owned = learning._checked_batch(batch, device)
        targets = compute_nstep_targets(owned, self.target, 3)
        predictions = self.critic(owned.states)
        loss = F.mse_loss(predictions, targets)
        if not torch.isfinite(loss):
            raise ValueError("Three-step loss must be finite")
        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(self.critic.parameters(), self.config["max_grad_norm"], error_if_nonfinite=True)
        self.optimizer.step()
        learning.polyak_update(self.critic, self.target, self.config["polyak_rate"])
        self._update_count += 1
        return learning.CriticUpdate(float(loss.detach()), float(predictions.detach().mean()), float(targets.mean()),
                                     float((predictions.detach()-targets).abs().mean()), float(norm), self.update_count,
                                     owned.num_transitions, max(0, owned.num_transitions-3))


@dataclass
class Triple:
    controls: object
    three: object
    initialization: dict

    @property
    def bundle(self):
        return self.controls.bundle

    def models(self):
        return {"TD1": self.controls.td.critic, "TD3": self.three.critic, "MC": self.controls.mc}

    def counters(self):
        return {"TD1": self.controls.td.update_count, "TD3": self.three.update_count, "MC": self.controls.mc_updates}


def initialize_triple(bundle, source_critic, metadata):
    controls = stage_a.initialize_pair(bundle, source_critic, metadata)
    online = build_critic(0, device="cpu")
    _load_weights(online, dict(source_critic.state_dict()))
    saved = metadata["critic_learning_config"]
    three = ThreeStepLearner(online, bundle.actor, bundle.buffer_policy, learning_rate=saved["learning_rate"],
                            polyak_rate=saved["polyak_rate"], max_grad_norm=saved["max_grad_norm"])
    if three.config != controls.td.config or three.optimizer.state_dict()["param_groups"] != metadata["saved_adam_groups"]:
        raise ValueError("All three critics must use identical saved optimizer/clipping/Polyak settings")
    models = {"source": source_critic, "TD1": controls.td.critic, "TD3": three.critic, "MC": controls.mc,
              "TD1_target": controls.td.target, "TD3_target": three.target}
    fingerprints = {name: state_fingerprint(model.state_dict()) for name, model in models.items()}
    storages = [learning._storage_keys(model) for model in models.values()]
    if len(set(fingerprints.values())) != 1 or any(a & b for i, a in enumerate(storages) for b in storages[:i]):
        raise ValueError("Matched critics/targets must own independent storage")
    if controls.td.optimizer.state or three.optimizer.state or controls.mc_optimizer.state:
        raise ValueError("All Adam optimizers must start empty")
    return Triple(controls, three, {"fingerprints": fingerprints, "independent_storage": True,
                                  "fresh_adam_states": True, "targets_copied_from_online": True,
                                  "critic_learning_config": saved, "adam_groups": metadata["saved_adam_groups"]})


def replay_source(source, root, triple, metadata):
    identity, case = source["manifest"]["identity"], source["case"]
    project = identity["project"]
    observed, _ = load_prepared_instance(_project_path(source["config"].dataset_manifest_path, root), project["instance_id"], project_root=root)
    env = SchedulingEnv()
    graph = env.reset(observed.problem)
    checks, transitions = [], []
    rows = deepcopy(case["rows"])
    if not rows:
        raise ValueError("Stage A trajectory is empty")
    for index, row in enumerate(rows):
        if graph is None:
            raise ValueError("Saved trajectory continues beyond completion")
        state = env.graph_state(observed)
        scores, buffers, greedy = ranking._decision(graph, triple.bundle)
        audit.check(checks, f"step_{index}_state_identity", _digest(audit.state_fields(state)) == row["state_sha256"])
        audit.check(checks, f"step_{index}_actor_matching", greedy.tolist() == row["action"], actual=greedy, expected=row["action"])
        audit.check(checks, f"step_{index}_frozen_buffers", buffers.tolist() == row["buffers"])
        action = torch.tensor(row["action"], dtype=torch.long)
        selected_buffers = torch.tensor(row["buffers"], dtype=torch.long)
        graph, done, _ = env.step(action, selected_buffers)
        audit.check(checks, f"step_{index}_terminal_identity", done == row["done"] == (index == len(rows)-1))
        scheduled = int(state.critic.x[:state.n_jobs, 2].sum())
        audit.check(checks, f"step_{index}_progress", row["scheduled_jobs"] == scheduled
                    and row["progress"] == (scheduled-1)/(observed.problem.n_jobs-1))
        reward = float(source["label"]) if done else 0.
        audit.check(checks, f"step_{index}_fitting_reward", row["fitting_reward"] == row["reward_raw"] == reward)
        transitions.append(Transition(state, action, selected_buffers, reward,
                                      None if done else env.graph_state(observed), done).snapshot())
    audit.check(checks, "complete_schedule_identity", graph is None and ranking.schedule_payload(env.schedule) == case["schedule"])
    td_checks, batch = audit.inspect_td(transitions, triple.bundle, triple.controls.td, rows)
    checks.extend(td_checks)
    n1 = compute_nstep_targets(batch, triple.controls.td.target, 1)
    native = learning.compute_td_targets(batch, triple.controls.td.target, triple.bundle.actor, triple.bundle.buffer_policy)
    audit.check(checks, "horizon1_matches_native_td", torch.allclose(n1, native, atol=audit.Q_ATOL, rtol=audit.Q_RTOL),
                max_abs_difference=float((n1-native).abs().max()))
    n3 = compute_nstep_targets(batch, triple.three.target, 3)
    mapping = dependency_map(len(rows), 3)
    direct = torch.tensor([m["direct_return"] for m in mapping], dtype=torch.bool)
    audit.check(checks, "three_step_terminal_mask", torch.equal(n3[direct], source["label"].expand(int(direct.sum()))))
    audit.check(checks, "full_horizon_equals_mc", torch.equal(compute_nstep_targets(batch, triple.three.target, len(rows)), source["label"].expand(len(rows))))
    audit.check(checks, "detached_three_step_targets", not n3.requires_grad)
    return {"rows": rows, "checks": checks, "mechanics_passed": all(c["passed"] for c in checks),
            "three_step_dependencies": mapping, "source_reference": case["reference"],
            "fitting_label_float32": float(source["label"]), "schedule": ranking.schedule_payload(env.schedule)}, batch


def suffix_length(errors, tolerance):
    count = 0
    for value in reversed(errors):
        if abs(value) > tolerance:
            break
        count += 1
    return count


@torch.no_grad()
def evaluate(triple, batch, label, rows, update, clipping):
    tolerance = max(1e-3, .01*abs(float(label)))
    prefix = max(1, math.ceil(len(rows)/3))
    metrics, profiles = [], []
    models = triple.models()
    with learning._evaluation(*models.values(), triple.controls.td.target, triple.three.target):
        q_values = {name: model(batch.states) for name, model in models.items()}
        targets = {"TD1": learning.compute_td_targets(batch, triple.controls.td.target, triple.bundle.actor, triple.bundle.buffer_policy),
                   "TD3": compute_nstep_targets(batch, triple.three.target, 3), "MC": label.expand(len(rows))}
        target_q = {"TD1": triple.controls.td.target(batch.states), "TD3": triple.three.target(batch.states)}
    for arm in ARMS:
        q, target = q_values[arm], targets[arm]
        if (not torch.isfinite(q).all() or not torch.isfinite(target).all()
                or any(not torch.isfinite(v).all() for v in models[arm].state_dict().values())):
            raise ValueError(f"Nonfinite values/weights in {arm}")
        error = q.double()-label.double()
        residual = q.double()-target.double()
        squares = residual.square()
        total = float(squares.sum())
        horizon = 1 if arm == "TD1" else 3 if arm == "TD3" else len(rows)
        mapping = dependency_map(len(rows), horizon)
        direct = torch.tensor([m["direct_return"] for m in mapping], dtype=torch.bool)
        suffix = suffix_length(error.tolist(), tolerance)
        metrics.append({"update": update, "critic": arm, "mc_rmse": float(error.square().mean().sqrt()),
                        "mc_max_abs_error": float(error.abs().max()), "terminal_abs_error": float(error[-1].abs()),
                        "tail3_max_abs_error": float(error[-3:].abs().max()), "early_prefix_rmse": float(error[:prefix].square().mean().sqrt()),
                        "early_prefix_max_abs_error": float(error[:prefix].abs().max()), "early_prefix_steps": prefix,
                        "fitted_suffix_length": suffix, "fitted_suffix_front_index": len(rows)-suffix if suffix else None,
                        "own_target_mse": float(squares.mean()), "terminal_mean_loss_contribution": float(squares[-1]/len(rows)),
                        "terminal_loss_fraction": float(squares[-1])/total if total else 0.,
                        "direct_return_rows": int(direct.sum()), "direct_return_loss_weight": float(direct.double().mean()),
                        "direct_return_loss_fraction": float(squares[direct].sum())/total if total else 0.,
                        "online_target_q_gap_rmse": float((q-target_q[arm]).double().square().mean().sqrt()) if arm in target_q else None,
                        "clipping_fraction": clipping[arm]/update if update else 0.})
        for index, row in enumerate(rows):
            profiles.append({"update": update, "critic": arm, "step": index, "progress": row["progress"],
                             "remaining_transitions": len(rows)-index, "q": float(q[index]), "target_return": float(label),
                             "mc_error": float(error[index]), "mc_abs_error": float(error[index].abs()),
                             "learning_target": float(target[index]), "target_residual": float(residual[index]),
                             "squared_target_error": float(squares[index]), "mean_loss_contribution": float(squares[index]/len(rows)),
                             "bootstrap_index": mapping[index]["bootstrap_index"], "direct_return": mapping[index]["direct_return"],
                             "terminal": bool(batch.done[index]), "target_critic_q": float(target_q[arm][index]) if arm in target_q else None})
    return {"update": update, "metrics": metrics, "profiles": profiles}


def batch_digest(batch):
    return _digest({"states": audit.state_fields(batch.states), "rewards": batch.rewards, "done": batch.done,
                    "next_states": audit.state_fields(batch.next_states) if batch.next_states is not None else None,
                    "successor_indices": batch.next_indices})


def fit(triple, batch, label, rows, *, updates=UPDATES, evaluate_every=EVALUATE_EVERY, callback=None):
    if type(updates) is not int or updates < 1 or type(evaluate_every) is not int or evaluate_every < 1:
        raise ValueError("Positive integer update/evaluation budgets required")
    if any(triple.counters().values()) or any(opt.state for opt in (triple.controls.td.optimizer, triple.three.optimizer, triple.controls.mc_optimizer)):
        raise ValueError("All arms must begin at update zero with fresh Adam states")
    initial_policy, initial_batch = triple.bundle.fingerprints(), batch_digest(batch)
    history, snapshots, clipping = [], [], dict.fromkeys(ARMS, 0)

    def measure(update):
        if triple.bundle.fingerprints() != initial_policy:
            raise ValueError("Frozen actor/buffer weights changed")
        snapshot = evaluate(triple, batch, label, rows, update, clipping)
        snapshots.append(snapshot)
        if callback is not None:
            callback(snapshot, history[-3*evaluate_every:])

    measure(0)
    for update in range(1, updates+1):
        for arm in ARMS:
            tick = perf_counter()
            if arm == "TD1":
                result = triple.controls.td.update(batch)
                loss, norm = result.loss, result.grad_norm
            elif arm == "TD3":
                result = triple.three.update(batch)
                loss, norm = result.loss, result.grad_norm
            else:
                result = stage_a.mc_update(triple.controls, batch, label)
                loss, norm = result["loss"], result["grad_norm"]
            seconds = perf_counter()-tick
            gradient = stage_a.bias_gradient(triple.models()[arm])
            if not all(math.isfinite(v) for v in (loss, norm, seconds)) or (gradient is not None and not math.isfinite(gradient)):
                raise ValueError(f"Nonfinite optimizer diagnostics in {arm}")
            clipped = norm > triple.controls.td.config["max_grad_norm"]
            clipping[arm] += int(clipped)
            history.append({"update": update, "critic": arm, "loss_before_update": loss, "gradient_norm_before_clip": norm,
                            "was_clipped": bool(clipped), "output_bias_gradient_after_clip": gradient, "step_seconds": seconds})
        if any(count != update for count in triple.counters().values()):
            raise ValueError("Each critic must receive exactly one full-trajectory update per iteration")
        if update % evaluate_every == 0 or update == updates:
            measure(update)
    if batch_digest(batch) != initial_batch:
        raise ValueError("Fixed trajectory batch changed")
    return {"history": history, "snapshots": snapshots, "updates_per_critic": updates,
            "clipping_counts": clipping, "actor_buffers_unchanged": triple.bundle.fingerprints() == initial_policy,
            "training_batch_unchanged": True}


def outcomes(snapshots, label, updates):
    tolerance = max(1e-3, .01*abs(float(label)))
    arms = {}
    for arm in ARMS:
        series = [m for s in snapshots for m in s["metrics"] if m["critic"] == arm]
        if not series or series[0]["update"] != 0 or series[-1]["update"] != updates:
            raise ValueError("Initial and final measurements required for every arm")
        stable = lambda key: len(series) >= 3 and all(m[key] <= tolerance for m in series[-3:])
        first = next((series[i]["update"] for i in range(2, len(series)) if all(m["mc_max_abs_error"] <= tolerance for m in series[i-2:i+1])), None)
        arms[arm] = {"fitted_at_end": stable("mc_max_abs_error"), "terminal_fitted_at_end": stable("terminal_abs_error"),
                     "tail3_fitted_at_end": stable("tail3_max_abs_error"), "early_prefix_fitted_at_end": stable("early_prefix_max_abs_error"),
                     "early_prefix_persistently_inaccurate": len(series) >= 3 and all(m["early_prefix_max_abs_error"] > tolerance for m in series[-3:]),
                     "initially_fitted": series[0]["mc_max_abs_error"] <= tolerance, "first_sustained_fit_update": first,
                     "final_mc_rmse": series[-1]["mc_rmse"], "final_mc_max_abs_error": series[-1]["mc_max_abs_error"],
                     "final_early_prefix_rmse": series[-1]["early_prefix_rmse"], "final_terminal_error": series[-1]["terminal_abs_error"],
                     "final_fitted_suffix_length": series[-1]["fitted_suffix_length"]}
    for arm in ("TD1", "TD3"):
        arms[arm]["delayed_propagation_signature"] = (arms["MC"]["fitted_at_end"] and arms[arm]["terminal_fitted_at_end"]
                                                       and arms[arm]["early_prefix_persistently_inaccurate"])
    return {"tolerance": tolerance, "criterion": "final three evaluations, unchanged Stage A tolerance", "arms": arms,
            "three_step_early_prefix_rmse_reduction": arms["TD1"]["final_early_prefix_rmse"]-arms["TD3"]["final_early_prefix_rmse"]}


def control_reproduction(fitted, source, result):
    expected = {(s["update"], p["critic"], p["step"]): p["q"] for s in source["snapshots"] for p in s["profiles"]}
    report = {}
    for arm, old_arm in CONTROL_NAMES.items():
        pairs = [(p["q"], expected[(s["update"], old_arm, p["step"])]) for s in fitted["snapshots"] for p in s["profiles"] if p["critic"] == arm]
        report[arm] = {"max_abs_prediction_difference": max(abs(a-b) for a, b in pairs),
                       "q_values_match_within_tolerance": all(math.isclose(a, b, abs_tol=audit.Q_ATOL, rel_tol=audit.Q_RTOL) for a, b in pairs),
                       "source_fitted_at_end": source["summary"]["outcome"]["arms"][old_arm]["fitted_at_end"],
                       "rerun_fitted_at_end": result["arms"][arm]["fitted_at_end"]}
        report[arm]["fit_outcome_matches"] = report[arm]["source_fitted_at_end"] == report[arm]["rerun_fitted_at_end"]
    return report


def interpretation(result, reproduction):
    arms = result["arms"]
    messages = []
    if any(not r["fit_outcome_matches"] or not r["q_values_match_within_tolerance"] for r in reproduction.values()):
        messages.append("Rerun control curves/outcomes differ from Stage A. Resolve this discrepancy before relying on the earlier failed/successful control labels.")
    if not arms["MC"]["fitted_at_end"]:
        messages.append("The MC control did not fit within this run's budget; propagation conclusions are inconclusive until this control is understood.")
    for arm in ("TD1", "TD3"):
        if arms[arm]["delayed_propagation_signature"]:
            messages.append(f"{arm}: the terminal transition fits while the early prefix does not, with a fitted MC control. This is strong conditional evidence for delayed terminal-value propagation.")
        if not arms[arm]["terminal_fitted_at_end"]:
            messages.append(f"{arm}: even the terminal transition remains inaccurate. Inspect its direct target, uniform loss contribution, clipping and Adam behavior before attributing failure solely to propagation.")
    if result["three_step_early_prefix_rmse_reduction"] > 0:
        messages.append("Three-step TD has lower final early-prefix RMSE; inspect the full error heatmap and fitted-suffix curves for the time course of the improvement.")
    if arms["MC"]["fitted_at_end"] and not arms["TD1"]["fitted_at_end"] and not arms["TD3"]["fitted_at_end"]:
        messages.append("Both TD arms remain poor with a fitted MC control. A separate target-synchronization test may follow after checking terminal fitting and loss/optimizer evidence.")
    if all(a["initially_fitted"] for a in arms.values()):
        messages.append("All arms were already fitted initially; this case provides little evidence about propagation from inaccurate values.")
    messages += ["One trajectory is an overfitting diagnostic, not generalization or action-ranking evidence. Finite-budget failure is not impossibility.",
                 "Direct return supervision covers one row for TD1, the final three (or fewer) for TD3, and every row for MC; weights remain uniform.",
                 "No faster Polyak, hard-sync, episode-200 or full-training study is submitted automatically."]
    return messages


def plot_files(fitted, case):
    from plotly import graph_objects as go
    from plotly.subplots import make_subplots
    snapshots = fitted["snapshots"]
    selected = [s for s in snapshots if s["update"] % 100 == 0 or s["update"] == fitted["updates_per_critic"]]
    heat = make_subplots(rows=1, cols=3, subplot_titles=ARMS)
    maximum = max(p["mc_abs_error"] for s in selected for p in s["profiles"])
    progress = make_subplots(rows=1, cols=3, subplot_titles=ARMS)
    curves = make_subplots(rows=2, cols=3, subplot_titles=("MC-target RMSE", "Terminal error", "Early-prefix RMSE", "Fitted suffix length", "TD target lag", "Own pre-update losses"))
    for column, arm in enumerate(ARMS, 1):
        by_update = [[p for p in s["profiles"] if p["critic"] == arm] for s in selected]
        heat.add_trace(go.Heatmap(x=[s["update"] for s in selected], y=[p["remaining_transitions"] for p in by_update[0]],
                                 z=np.array([[p["mc_abs_error"] for p in rows] for rows in by_update]).T,
                                 zmin=0, zmax=maximum or 1., coloraxis="coloraxis"), row=1, col=column)
        for s in snapshots:
            if s["update"] not in {0, 100, 500, 1000, fitted["updates_per_critic"]}:
                continue
            rows = [p for p in s["profiles"] if p["critic"] == arm]
            progress.add_trace(go.Scatter(x=[p["progress"] for p in rows], y=[p["q"] for p in rows], mode="lines+markers", name=f"{arm} update {s['update']}"), row=1, col=column)
        ref = case["source_reference"]["mc_return"]
        progress.add_hrect(y0=ref["lower"], y1=ref["upper"], line_width=0, fillcolor="gray", opacity=.15, row=1, col=column)
        progress.add_hline(y=case["fitting_label_float32"], line_dash="dash", line_color="black", row=1, col=column)
        metrics = [m for s in snapshots for m in s["metrics"] if m["critic"] == arm]
        for row, col, metric in ((1, 1, "mc_rmse"), (1, 2, "terminal_abs_error"), (1, 3, "early_prefix_rmse"), (2, 1, "fitted_suffix_length")):
            curves.add_trace(go.Scatter(x=[m["update"] for m in metrics], y=[m[metric] for m in metrics], name=f"{arm} {metric}"), row=row, col=col)
        if arm != "MC":
            curves.add_trace(go.Scatter(x=[m["update"] for m in metrics], y=[m["online_target_q_gap_rmse"] for m in metrics], name=f"{arm} lag"), row=2, col=2)
        history = [h for h in fitted["history"] if h["critic"] == arm]
        curves.add_trace(go.Scatter(x=[h["update"] for h in history], y=[h["loss_before_update"] for h in history], name=f"{arm} own loss"), row=2, col=3)
    heat.update_xaxes(title_text="Optimizer updates")
    heat.update_yaxes(title_text="Remaining construction transitions (terminal = 1)")
    heat.update_layout(title="Per-step absolute Q error to the same MC label", coloraxis={"colorscale": "Viridis", "colorbar": {"title": "|Q − R|"}}, height=750)
    progress.update_xaxes(title_text="Construction progress")
    progress.update_layout(title="Matched initial weights, fixed label and 2,000 updates per arm")
    curves.update_xaxes(title_text="Optimizer updates per critic")
    curves.update_layout(title="Propagation diagnostics; own training losses are different objectives", height=850)
    return {name: fig.to_html(include_plotlyjs=True, full_html=True, div_id=div) for name, fig, div in (
        ("per_step_error_heatmaps.html", heat, "multistep-heatmaps"), ("q_progress.html", progress, "multistep-progress"),
        ("learning_curves.html", curves, "multistep-learning"))}


def report_markdown(case, fitted, result, reproduction):
    lines = ["# One-step TD versus three-step TD versus full-return MC", "",
             f"Episode 100; {len(case['rows'])} recorded construction transitions; {fitted['updates_per_critic']} updates per arm. "
             "All weights start matched, Adam states are fresh, and both TD targets start as exact online copies.", "",
             f"Shared float32 return: {case['fitting_label_float32']:.10g}; fitting tolerance: {result['tolerance']:.6g}. "
             "All-state convergence uses the final three evaluations, preserving Stage A's criterion.", "",
             "| Arm | All states fit | Terminal fits | Tail three fit | Early prefix fits | Final prefix RMSE | Fitted suffix |",
             "|---|---|---|---|---|---:|---:|"]
    for arm, r in result["arms"].items():
        lines.append(f"| {arm} | {r['fitted_at_end']} | {r['terminal_fitted_at_end']} | {r['tail3_fitted_at_end']} | "
                     f"{r['early_prefix_fitted_at_end']} | {r['final_early_prefix_rmse']:.6g} | {r['final_fitted_suffix_length']} |")
    lines += ["", "## Interpretation", ""]
    lines += [f"- {m}" for m in interpretation(result, reproduction)]
    lines += ["", "## Control reproduction", "", "```json", json.dumps(reproduction, indent=2), "```", "",
              "## Targets and indexing", "", "Three steps mean three construction transitions, not three scheduled jobs. "
              "Rows with t+3 >= T use the terminal return; all others gather the recorded matching/buffers at t+3. "
              "Original one-step replay records are unchanged. Targets are detached and target networks remain frozen.", "",
              "## Timing and weighting", ""]
    for arm in ARMS:
        seconds = sum(h["step_seconds"] for h in fitted["history"] if h["critic"] == arm)
        lines.append(f"- {arm}: {seconds:.3f} optimizer-loop seconds; {fitted['clipping_counts'][arm]} clipped updates; uniform 1/T loss weight per row.")
    return "\n".join(lines)+"\n"


def weights_bytes(triple):
    stream = io.BytesIO()
    payload = {arm: dict(model.state_dict()) for arm, model in triple.models().items()}
    payload.update(format_version=VERSION, TD1_target=dict(triple.controls.td.target.state_dict()), TD3_target=dict(triple.three.target.state_dict()))
    torch.save(payload, stream)
    return stream.getvalue()


def main(stage_a_dir, *, stage="plan", output_dir=None, checkpoint_path=None, project_root=PROJECT_ROOT):
    if stage not in ("plan", "run"):
        raise ValueError("Choose plan or run")
    root = Path(project_root).resolve()
    source = read_source(stage_a_dir, root)
    config = source["config"]
    previous_threads = torch.get_num_threads()
    torch.set_num_threads(config.torch_threads)
    try:
        if config.interop_threads is not None and torch.get_num_interop_threads() != config.interop_threads:
            torch.set_num_interop_threads(config.interop_threads)
        expected = source["manifest"]["identity"]["checkpoint"]
        bundle, original, metadata = stage_a.discover_checkpoint(config, root, 100, checkpoint_path or expected["path"])
        for key in ("checkpoint_sha256", "fingerprints", "dataset", "critic_learning_config", "saved_adam_groups"):
            if ranking.digest_json(metadata[key]) != ranking.digest_json(expected[key]):
                raise ValueError(f"Original checkpoint differs from Stage A: {key}")
        triple = initialize_triple(bundle, original, metadata)
        if triple.initialization["fingerprints"]["source"] != source["manifest"]["identity"]["initialization"]["fingerprints"]["source"]:
            raise ValueError("Original saved online critic differs from Stage A's initialization")
        identity = {"version": VERSION, "source_stage_a_directory": source["directory"], "source_index_sha256": source["artifact_index_sha256"],
                    "source_identity_sha256": source["manifest"]["identity_sha256"], "checkpoint": metadata,
                    "project": source["manifest"]["identity"]["project"], "initialization": triple.initialization,
                    "updates_per_critic": UPDATES, "evaluate_every": EVALUATE_EVERY,
                    "evaluation_environment": _environment(), "core_implementation_sha256": _implementations(),
                    "multistep_implementation_sha256": implementation_hashes(), "return_label_float32": float(source["label"]),
                    "horizons": {"TD1": 1, "TD3": 3, "MC": "full"}}
        if stage == "plan":
            return {"stage": "plan", "read_only": True, "identity": identity,
                    "message": "Source case and matched initialization validated; no fitting or scenario sampling performed."}
        if output_dir is None:
            raise ValueError("--stage run requires a new --output-dir")
        directory = _project_path(output_dir, root)
        directory.mkdir(parents=True, exist_ok=False)
        with ranking.run_lock(directory):
            ranking.save_artifact(directory/"manifest.json", {"identity": identity, "identity_sha256": ranking.digest_json(identity),
                                  "created_utc": datetime.now(timezone.utc).isoformat(), "slurm_job_id": os.getenv("SLURM_JOB_ID")})
            try:
                case, batch = replay_source(source, root, triple, metadata)
                ranking.save_artifact(directory/"preflight.json", case)
                ranking.publish(directory/"scenario_banks.npz", (root/source["directory"]/"scenario_banks.npz").read_bytes())
                if not case["mechanics_passed"]:
                    ranking.save_artifact(directory/"failure.json", {"valid": False, "experiment_complete": False,
                                          "reason": "mechanical_preflight_failed", "failed_checks": [c for c in case["checks"] if not c["passed"]]})
                    return {"stage": "run", "valid": False, "experiment_complete": False, "report_path": str(directory/"preflight.json")}

                def callback(snapshot, recent):
                    ranking.save_artifact(directory/"progress"/f"update_{snapshot['update']:06d}.json", {**snapshot, "recent_training_history": recent})
                    print(json.dumps({"event": "multistep_evaluation", "update": snapshot["update"], "metrics": snapshot["metrics"]}), flush=True)

                fitted = fit(triple, batch, source["label"], case["rows"], updates=UPDATES, evaluate_every=EVALUATE_EVERY, callback=callback)
                if file_sha256(_project_path(metadata["path"], root)) != metadata["checkpoint_sha256"] or state_fingerprint(original.state_dict()) != triple.initialization["fingerprints"]["source"]:
                    raise ValueError("Input checkpoint or original critic changed")
                if source["artifact_index_sha256"] != read_source(stage_a_dir, root)["artifact_index_sha256"]:
                    raise ValueError("Source Stage A artifacts changed during fitting")
                if identity["core_implementation_sha256"] != _implementations() or identity["multistep_implementation_sha256"] != implementation_hashes():
                    raise ValueError("Implementation changed during fitting")
                result = outcomes(fitted["snapshots"], source["label"], UPDATES)
                reproduction = control_reproduction(fitted, source, result)
                for name, rows in (("training_steps.csv", fitted["history"]), ("evaluation_metrics.csv", [m for s in fitted["snapshots"] for m in s["metrics"]]),
                                   ("per_step_q_errors.csv", [p for s in fitted["snapshots"] for p in s["profiles"]]),
                                   ("three_step_dependencies.csv", case["three_step_dependencies"])):
                    ranking.publish(directory/name, csv_text(rows).encode("utf-8"))
                for name, html in plot_files(fitted, case).items():
                    ranking.publish(directory/name, html.encode("utf-8"))
                ranking.publish(directory/"final_disposable_critics.pt", weights_bytes(triple))
                ranking.publish(directory/"report.md", report_markdown(case, fitted, result, reproduction).encode("utf-8"))
                summary = {"version": VERSION, "valid": True, "experiment_complete": True, "outcomes": result,
                           "control_reproduction": reproduction, "interpretation": interpretation(result, reproduction),
                           "completed_updates": triple.counters(), "actor_buffers_unchanged": fitted["actor_buffers_unchanged"],
                           "training_batch_unchanged": fitted["training_batch_unchanged"], "input_checkpoint_unchanged": True,
                           "target_sync_test_authorized": False, "full_study_authorized": False,
                           "final_target_fingerprints": {"TD1_target": state_fingerprint(triple.controls.td.target.state_dict()),
                                                         "TD3_target": state_fingerprint(triple.three.target.state_dict())},
                           "final_fingerprints": {arm: state_fingerprint(model.state_dict()) for arm, model in triple.models().items()}}
                ranking.save_artifact(directory/"summary.json", summary)
                ranking.save_artifact(directory/"artifact_index.json", {"files": {p.name: file_sha256(p) for p in directory.iterdir() if p.is_file() and p.name != ".running"},
                                      "progress_files": {p.name: file_sha256(p) for p in sorted((directory/"progress").glob("*.json"))}})
                return {"stage": "run", "valid": True, "experiment_complete": True, "report_path": str(directory/"report.md")}
            except Exception as error:
                ranking.save_artifact(directory/"failure.json", {"valid": False, "experiment_complete": False,
                                      "reason": "runtime_or_numerical_failure", "error": str(error), "completed_updates": triple.counters()})
                raise
    finally:
        torch.set_num_threads(previous_threads)


def cli():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage-a-dir", required=True)
    parser.add_argument("--stage", choices=("plan", "run"), default="plan")
    parser.add_argument("--output-dir")
    parser.add_argument("--checkpoint-path")
    args = parser.parse_args()
    try:
        result = main(args.stage_a_dir, stage=args.stage, output_dir=args.output_dir, checkpoint_path=args.checkpoint_path)
        print(json.dumps(result, indent=2, allow_nan=False), flush=True)
        return 0 if result.get("valid", True) else 2
    except (ValueError, OSError, RuntimeError, KeyError, TypeError) as error:
        print(json.dumps({"valid": False, "experiment_complete": False, "error": str(error)}, indent=2), flush=True)
        return 2


if __name__ == "__main__":
    sys.exit(cli())
