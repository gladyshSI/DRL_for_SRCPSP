"""Audit gamma-1 TD mechanics on one frozen-policy trajectory per checkpoint.

Only one update of disposable critic/optimizer copies is allowed. Existing
checkpoint-hashed modules and all input checkpoint files remain untouched.
"""

import argparse
from copy import deepcopy
from dataclasses import asdict, fields
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
from scipy.stats import t as student_t
import torch

from rl import critic_learning as learning
from rl.baselines import scenario_fingerprint
from rl.critic import build_critic
from rl.duration_samplers import derive_seed
from rl.experiment_config import load_experiment_config
from rl.graph_dataset import PROJECT_ROOT
from rl.hidden_reward_env import HiddenRewardSchedulingEnv
from rl.instance_dataset import _project_path, load_prepared_instance
from rl.policy_comparison import file_sha256
from rl.policy_factory import state_fingerprint
from rl.replay_buffer import ReplayBuffer, Transition, batch_transitions
from rl.rewards import evaluate_execution_schedule
from rl.scheduling_env import SchedulingEnv
from rl.state_batching import batch_graph_states
from rl.training_checkpoint import _digest, _environment, _implementations, _load_weights, _optimizer
from srl import diagnose_critic_ranking as ranking
from srl.critic_ranking_analysis import csv_text


VERSION = "frozen-trajectory-td-audit-v1"
JOB_COUNT = 32
Q_ATOL = 1e-6
Q_RTOL = 1e-5


def implementation_hashes():
    root = Path(__file__).resolve().parents[1]
    names = ("srl/audit_td_trajectory.py", "srl/cluster/audit_td_srl.sh")
    return {**ranking.implementations(), **{name: file_sha256(root/name) for name in names}}


def state_fields(state):
    """Explicit observable schema, preserving tensor types for integrity checks."""
    return {field.name: (getattr(state, field.name).to_dict() if field.name in ("actor", "critic")
                        and getattr(state, field.name) is not None else getattr(state, field.name))
            for field in fields(state)}


def first_state_difference(left, right):
    a, b = state_fields(left), state_fields(right)
    for name in a:
        if isinstance(a[name], dict) and isinstance(b[name], dict):
            for key in sorted(a[name].keys() | b[name].keys()):
                if _digest(a[name].get(key)) != _digest(b[name].get(key)):
                    return f"{name}.{key}"
        elif _digest(a[name]) != _digest(b[name]):
            return name
    return None


def check(checks, name, passed, **evidence):
    checks.append({"name": name, "passed": bool(passed), **ranking._primitive(evidence)})


def choose_project(config, root, checkpoints, instance_id=None):
    common = set.intersection(*(set(c["dataset"]["train_instance_ids"]) for c in checkpoints))
    manifest = json.loads(_project_path(config.dataset_manifest_path, root).read_bytes())
    if instance_id is None:
        candidates = ranking.select_projects(config, root, checkpoints, per_size=1)
        project = next((r for r in candidates if r["n_jobs"] == JOB_COUNT), None)
    else:
        project = next((r for r in manifest["records"] if r["instance_id"] == instance_id), None)
    if (project is None or project["instance_id"] not in common or project["split"] != "train"
            or project["n_jobs"] != JOB_COUNT):
        raise ValueError(f"Select a {JOB_COUNT}-job project from both checkpoints' actual training pool")
    return {key: project[key] for key in ("instance_id", "graph_fingerprint", "split", "n_jobs")}


def draw_base(checkpoints):
    used = [int(v) for c in checkpoints for v in c["reward_draws"].values()]
    return max(10_000_000, ranking.scenario_draw_base(checkpoints)+100, max(used, default=0)+2_000_000)


def make_banks(source, checkpoints):
    counts = {c["training_config"]["train_scenarios"] for c in checkpoints}
    if len(counts) != 1 or min(counts) < 2:
        raise ValueError("Reward-bank counts must agree and contain at least two scenarios")
    base = draw_base(checkpoints)
    reward, reward_meta = ranking.sample_block(source, base=base, index=0, block_size=counts.pop())
    blocks, metadata = [], []
    for index in range(1, 9):
        bank, meta = ranking.sample_block(source, base=base, index=index, block_size=512)
        blocks.append(bank)
        metadata.append(meta)
    mc = np.concatenate(blocks)
    mc.flags.writeable = False
    return reward, mc, {"reward": reward_meta, "reference_blocks": metadata,
                        "reference_n_scenarios": len(mc), "reference_sha256": scenario_fingerprint(mc)}


def _load_learner(path, config, root):
    """Validate with the ranking loader, then restore only the saved critic state."""
    bundle, critic, metadata = ranking.load_checkpoint(path, config, root)
    payload = torch.load(_project_path(path, root), map_location="cpu", weights_only=True)
    checksum = payload.pop("sha256", None)
    if checksum != _digest(payload) or checksum != metadata["payload_sha256"]:
        raise ValueError("Checkpoint changed during audit loading")
    saved_config = payload["critic_config"]
    critic.requires_grad_(True)
    learner = learning.CriticLearner(critic, bundle.actor, bundle.buffer_policy,
                                    learning_rate=saved_config["learning_rate"],
                                    polyak_rate=saved_config["polyak_rate"],
                                    max_grad_norm=saved_config["max_grad_norm"])
    if learner.config != saved_config:
        raise ValueError("Saved critic learning settings differ from restored learner")
    _load_weights(learner.target, payload["target"])
    _optimizer(learner.optimizer, deepcopy(payload["critic_optimizer"]))
    counter = payload["counters"]["critic"]
    if type(counter) is not int or counter < 0:
        raise ValueError("Invalid saved critic update count")
    learner._update_count = counter
    metadata = {**metadata, "target_sha256": state_fingerprint(learner.target.state_dict()),
                "optimizer_sha256": _digest(payload["critic_optimizer"]),
                "restored_optimizer_sha256": _digest(learner.optimizer.state_dict()),
                "critic_update_count": counter, "critic_learning_config": saved_config}
    if metadata["optimizer_sha256"] != metadata["restored_optimizer_sha256"]:
        raise ValueError("Saved Adam moments were not restored exactly on CPU")
    return bundle, learner, metadata


def load_learner(path, config, root):
    try:
        return _load_learner(path, config, root)
    except (KeyError, TypeError, AttributeError, IndexError) as error:
        raise ValueError(f"Invalid saved target/Adam state in {path}: {error}") from error


@torch.no_grad()
def collect_trajectory(observed, source, bundle, objective, reward_bank, reward_draw_index):
    """Use the original training reward environment, without rollout perturbation."""
    env = HiddenRewardSchedulingEnv(n_scenarios=len(reward_bank), objective=objective)
    graph = env.reset(observed, source, stream="reward", draw_index=reward_draw_index)
    if scenario_fingerprint(env.scenarios) != scenario_fingerprint(reward_bank):
        raise ValueError("Training reward environment regenerated a different bank")
    diagnostic_env = SchedulingEnv()
    diagnostic_env.reset(observed.problem)
    transitions, rows, states, checks = [], [], [], []
    before = bundle.fingerprints()
    while graph is not None:
        state = env.graph_state(observed)
        difference = first_state_difference(state, diagnostic_env.graph_state(observed))
        step = len(rows)
        check(checks, f"step_{step}_training_diagnostic_state", difference is None, first_difference=difference)
        scores, buffers, action = ranking._decision(graph, bundle)
        progress = (len(env.schedule.get_scheduled())-1)/(state.n_jobs-1)
        graph, reward, done, _ = env.step(action, buffers)
        diagnostic_env.step(action, buffers)
        successor = None if done else env.graph_state(observed)
        transition = Transition(state, action, buffers, reward, successor, done).snapshot()
        transitions.append(transition)
        states.append(ranking._primitive(state_fields(state)))
        selected = action.nonzero().flatten().tolist()
        rows.append({"step": step, "progress": progress, "scheduled_jobs": int(state.critic.x[:state.n_jobs, 2].sum()),
                     "state_sha256": _digest(state_fields(state)), "action": action.tolist(),
                     "buffers": buffers.tolist(), "scores": scores.tolist(),
                     "assignments": [[int(state.pair_worker_ids[i]), int(state.pair_job_ids[i])] for i in selected],
                     "selected_buffers": [int(buffers[i]) for i in selected], "reward_raw": reward,
                     "done": done, "gamma": 1.0})
    check(checks, "exactly_final_transition_terminal", [r["done"] for r in rows] == [False]*(len(rows)-1)+[True])
    check(checks, "nonterminal_rewards_exactly_zero", all(r["reward_raw"] == 0. for r in rows[:-1]))
    check(checks, "actor_buffers_unchanged_during_collection", bundle.fingerprints() == before)
    check(checks, "complete_schedule_parity", ranking.schedule_payload(env.schedule) == ranking.schedule_payload(diagnostic_env.schedule))
    return transitions, rows, states, env.schedule, checks


def mean_interval(values):
    values = np.asarray(values, dtype=np.float64)
    mean, se = float(values.mean()), float(values.std(ddof=1)/math.sqrt(len(values)))
    width = float(student_t.ppf(.975, len(values)-1))*se
    return {"mean": mean, "se": se, "lower": mean-width, "upper": mean+width, "n_scenarios": len(values)}


def return_reference(schedule, reward_bank, mc_bank):
    reward_values = -ranking.scenario_losses(schedule, reward_bank)/100
    mc_values = -ranking.scenario_losses(schedule, mc_bank)/100
    reward_eval = evaluate_execution_schedule(schedule, reward_bank)
    mc_eval = evaluate_execution_schedule(schedule, mc_bank)
    a, b = mean_interval(reward_values), mean_interval(mc_values)
    va, vb = a["se"]**2, b["se"]**2
    se = math.sqrt(va+vb)
    df = (va+vb)**2/(va**2/(len(reward_values)-1)+vb**2/(len(mc_values)-1)) if se else None
    delta = a["mean"]-b["mean"]
    width = float(student_t.ppf(.975, df))*se if se else 0.
    return {"reward_evaluation": asdict(reward_eval), "reference_evaluation": asdict(mc_eval),
            "terminal_reward_expected": -(reward_eval.makespan+reward_eval.mean_start_delay)/100,
            "reward_bank_return": a, "mc_return": b,
            "reward_minus_mc_return": {"mean": delta, "se": se, "lower": delta-width, "upper": delta+width,
                                       "method": "independent-bank-Welch-t", "degrees_of_freedom": df}}


@torch.no_grad()
def inspect_td(transitions, bundle, learner, rows):
    """Compare direct inputs, replay transport and ordered/shuffled native targets."""
    checks = []
    direct = batch_graph_states([x.state for x in transitions], actions=[x.action for x in transitions],
                                buffers=[x.buffers for x in transitions])
    q_direct = learner.critic(direct)
    one_q = torch.cat([learner.critic(batch_graph_states([x.state], actions=[x.action], buffers=[x.buffers]))
                       for x in transitions])
    check(checks, "single_batched_online_q", torch.allclose(q_direct, one_q, atol=Q_ATOL, rtol=Q_RTOL),
          max_abs_difference=float((q_direct-one_q).abs().max()))
    replay = ReplayBuffer(seed=20261102)
    for transition in transitions:
        if replay.add(transition):
            raise ValueError("Audit replay unexpectedly evicted a transition")
    shuffled = list(replay.sample(len(transitions)))
    # Guarantee a terminal row away from the end, independent of sampler order.
    final = next(i for i, x in enumerate(shuffled) if x.done)
    if final == len(shuffled)-1 and len(shuffled) > 1:
        shuffled[0], shuffled[-1] = shuffled[-1], shuffled[0]
    state_index = {_digest(state_fields(x.state)): i for i, x in enumerate(transitions)}
    for label, items in (("ordered", transitions), ("shuffled", shuffled)):
        batch = batch_transitions(items)
        production_targets = learning.compute_td_targets(batch, learner.target, bundle.actor, bundle.buffer_policy)
        online_q = learner.critic(batch.states)
        manual = batch.rewards.clone()
        next_q, decoded_actions, decoded_buffers = {}, {}, {}
        if batch.next_states is not None:
            decoded = learning.decode_next_actions(batch.next_states, bundle.actor, bundle.buffer_policy)
            values = learner.target(decoded)
            actions, buffers = decoded.unbatch_controls()
            batch_scores = decoded.split_pair_values(bundle.actor.edge_scores(batch.next_states.actor))
            successors = batch.next_states.unbatch()
            for k, batch_index in enumerate(batch.next_indices.tolist()):
                trajectory_index = state_index[_digest(state_fields(items[batch_index].state))]
                expected = transitions[trajectory_index+1]
                difference = first_state_difference(successors[k], expected.state)
                check(checks, f"{label}_step_{trajectory_index}_successor_state", difference is None, first_difference=difference)
                action_matches = torch.equal(actions[k], expected.action)
                evidence = {}
                if not action_matches:
                    scores = batch_scores[k].double()
                    gap = float(((actions[k]-expected.action).double()*scores).sum())
                    tolerance = 8*torch.finfo(batch_scores[k].dtype).eps*max(1., float(scores.abs().max()))*len(scores)
                    evidence = {"actual": actions[k], "expected": expected.action, "batch_scores": batch_scores[k],
                                "trajectory_scores": rows[trajectory_index+1]["scores"], "batch_utility_gap": gap,
                                "near_tie": abs(gap) <= tolerance, "near_tie_tolerance": tolerance}
                check(checks, f"{label}_step_{trajectory_index}_next_action", action_matches, **evidence)
                check(checks, f"{label}_step_{trajectory_index}_next_buffers", torch.equal(buffers[k], expected.buffers),
                      actual=buffers[k], expected=expected.buffers)
                manual[batch_index] += values[k]
                next_q[batch_index] = float(values[k])
                decoded_actions[batch_index], decoded_buffers[batch_index] = actions[k].tolist(), buffers[k].tolist()
        check(checks, f"{label}_gamma1_target_arithmetic", torch.equal(manual, production_targets),
              max_abs_difference=float((manual-production_targets).abs().max()))
        check(checks, f"{label}_terminal_mask", torch.equal(production_targets[batch.done], batch.rewards[batch.done]))
        unpacked = batch.states.unbatch()
        actions, buffers = batch.states.unbatch_controls()
        for j, item in enumerate(items):
            i = state_index[_digest(state_fields(item.state))]
            difference = first_state_difference(transitions[i].state, unpacked[j])
            check(checks, f"{label}_step_{i}_current_state", difference is None, first_difference=difference)
            check(checks, f"{label}_step_{i}_current_controls",
                  torch.equal(actions[j], transitions[i].action) and torch.equal(buffers[j], transitions[i].buffers))
            check(checks, f"{label}_step_{i}_float32_reward", float(batch.rewards[j]) == float(torch.tensor(transitions[i].reward, dtype=torch.float32)))
            check(checks, f"{label}_step_{i}_online_q", torch.isclose(online_q[j], q_direct[i], atol=Q_ATOL, rtol=Q_RTOL).item())
            if label == "ordered":
                rows[i].update(q_online=float(online_q[j]), q_target_current=float(learner.target(
                    batch_graph_states([item.state], actions=[item.action], buffers=[item.buffers]))[0]),
                    q_target_next=next_q.get(j), bootstrap_contribution=next_q.get(j, 0.),
                    next_action=decoded_actions.get(j), next_buffers=decoded_buffers.get(j),
                    reward_packed=float(batch.rewards[j]), td_target=float(production_targets[j]),
                    td_error=float(production_targets[j]-online_q[j]))
            else:
                check(checks, f"shuffled_step_{i}_target_parity",
                      math.isclose(float(production_targets[j]), rows[i]["td_target"], abs_tol=Q_ATOL, rel_tol=Q_RTOL))
    return checks, batch_transitions(transitions)


def _weights(model):
    return {name: value.detach().clone() for name, value in model.state_dict().items()}


def verify_polyak(before, online_after, target_after, rate):
    records = []
    for name, destination in target_after.items():
        if destination.is_floating_point():
            expected = (1-rate)*before[name].double()+rate*online_after[name].double()
            error = float((destination.double()-expected).abs().max())
            tolerance = 4*torch.finfo(destination.dtype).eps*max(1., float(expected.abs().max()))
            passed = error <= tolerance
        else:
            error, tolerance = 0., 0.
            passed = torch.equal(destination, online_after[name])
        records.append({"parameter": name, "max_abs_residual": error, "tolerance": tolerance, "passed": bool(passed)})
    return records


def copied_update(bundle, learner, batch):
    checks, events = [], []
    policy_before = bundle.fingerprints()
    source_before, target_before = _weights(learner.critic), _weights(learner.target)
    optimizer_before = deepcopy(learner.optimizer.state_dict())
    index_before = learner.update_count
    original_step, original_polyak = learner.optimizer.step, learning.polyak_update

    def tracked_step(*args, **kwargs):
        result = original_step(*args, **kwargs)
        events.append("optimizer_step")
        return result

    def tracked_polyak(online, target, rate):
        events.append("polyak_update")
        return original_polyak(online, target, rate)

    with patch.object(learner.optimizer, "step", side_effect=tracked_step), patch.object(
            learning, "polyak_update", side_effect=tracked_polyak):
        update = learner.update(batch)
    polyak = verify_polyak(target_before, _weights(learner.critic), _weights(learner.target), learner.config["polyak_rate"])
    check(checks, "one_optimizer_then_one_polyak", events == ["optimizer_step", "polyak_update"], events=events)
    check(checks, "polyak_independent_equation", all(x["passed"] for x in polyak),
          max_abs_residual=max(x["max_abs_residual"] for x in polyak))
    check(checks, "critic_counter_increment", learner.update_count == index_before+1)
    check(checks, "actor_buffers_unchanged_after_update", bundle.fingerprints() == policy_before)
    optimizer_ids = {id(p) for group in learner.optimizer.param_groups for p in group["params"]}
    check(checks, "only_online_critic_in_optimizer", optimizer_ids == {id(p) for p in learner.critic.parameters()})
    check(checks, "target_frozen_gradient_free", all(not p.requires_grad and p.grad is None for p in learner.target.parameters())
          and not any(m.training for m in learner.target.modules()))
    check(checks, "target_independent_storage", not (learning._storage_keys(learner.critic) & learning._storage_keys(learner.target)))
    check(checks, "finite_update", all(math.isfinite(v) for v in (update.loss, update.grad_norm, update.q_mean, update.target_mean))
          and all(torch.isfinite(v).all() for model in (learner.critic, learner.target) for v in model.state_dict().values())
          and all(p.grad is None or torch.isfinite(p.grad).all() for p in learner.critic.parameters()))
    optimizer_after = learner.optimizer.state_dict()
    parameters = [p for group in learner.optimizer.param_groups for p in group["params"]]
    ids = [i for group in optimizer_after["param_groups"] for i in group["params"]]
    steps = []
    for parameter, key in zip(parameters, ids):
        old = float(optimizer_before["state"].get(key, {}).get("step", 0))
        new = float(optimizer_after["state"].get(key, {}).get("step", 0))
        steps.append({"parameter_id": key, "before": old, "after": new, "had_gradient": parameter.grad is not None})
    check(checks, "adam_step_counters", all(s["after"] == s["before"]+int(s["had_gradient"]) for s in steps))
    with torch.no_grad():
        post_q = learner.critic(batch.states).tolist()
    return {"performed": True, "update": asdict(update), "checks": checks, "polyak_parameters": polyak,
            "optimizer_steps": steps, "update_index_before": index_before,
            "online_delta_l2": math.sqrt(sum(float((v-source_before[k]).double().square().sum()) for k, v in learner.critic.state_dict().items())),
            "target_delta_l2": math.sqrt(sum(float((v-target_before[k]).double().square().sum()) for k, v in learner.target.state_dict().items())),
            "optimizer_before_sha256": _digest(optimizer_before), "optimizer_after_sha256": _digest(optimizer_after),
            "online_after_sha256": state_fingerprint(learner.critic.state_dict()),
            "target_after_sha256": state_fingerprint(learner.target.state_dict()), "post_update_q": post_q}


def progress_summary(rows, reference):
    result = []
    for index, phase in enumerate(("early", "middle", "late")):
        subset = [r for r in rows if min(2, int(3*r["progress"])) == index]
        result.append({"phase": phase, "steps": len(subset),
                       "mean_q": float(np.mean([r["q_online"] for r in subset])) if subset else None,
                       "mean_abs_mc_error": float(np.mean([abs(r["q_online"]-reference) for r in subset])) if subset else None,
                       "mean_q_over_mc_return": float(np.mean([r["q_online"]/reference for r in subset])) if subset and reference else None})
    return result


def audit_checkpoint(observed, source, bundle, learner, metadata, banks, bank_metadata):
    reward_bank, mc_bank = banks
    original = bundle.fingerprints(), state_fingerprint(learner.critic.state_dict()), state_fingerprint(learner.target.state_dict())
    transitions, rows, states, schedule, checks = collect_trajectory(
        observed, source, bundle, metadata["training_config"]["objective"], reward_bank, bank_metadata["reward"]["draw_index"])
    reference = return_reference(schedule, reward_bank, mc_bank)
    check(checks, "full_terminal_negative_objective", rows[-1]["reward_raw"] == reference["terminal_reward_expected"],
          actual=rows[-1]["reward_raw"], expected=reference["terminal_reward_expected"])
    check(checks, "saved_gamma_exactly_one", metadata["critic_learning_config"]["gamma"] == 1.)
    td_checks, batch = inspect_td(transitions, bundle, learner, rows)
    checks.extend(td_checks)
    check(checks, "models_unchanged_before_copied_update", original == (
        bundle.fingerprints(), state_fingerprint(learner.critic.state_dict()), state_fingerprint(learner.target.state_dict())))
    if "optimizer_sha256" in metadata:
        check(checks, "adam_moments_unchanged_before_copied_update",
              _digest(learner.optimizer.state_dict()) == metadata["optimizer_sha256"])
    update = copied_update(bundle, learner, batch) if all(c["passed"] for c in checks) else {
        "performed": False, "reason": "Skipped because pre-update mechanical checks failed", "checks": []}
    checks.extend(update["checks"])
    for i, row in enumerate(rows):
        row["mc_return"] = reference["mc_return"]["mean"]
        row["mc_error"] = row["q_online"]-row["mc_return"]
        row["post_update_q"] = update["post_update_q"][i] if update["performed"] else None
    return {"episode": metadata["episode"], "checkpoint": metadata, "instance_id": observed.instance_id,
            "n_jobs": observed.problem.n_jobs, "schedule": ranking.schedule_payload(schedule),
            "checks": checks, "mechanics_passed": all(c["passed"] for c in checks),
            "rows": rows, "observable_states": states, "reference": reference, "copied_update": update,
            "progress_summary": progress_summary(rows, reference["mc_return"]["mean"])}


def plot_html(results):
    from plotly import graph_objects as go
    from plotly.subplots import make_subplots
    fig = make_subplots(rows=len(results), cols=2, subplot_titles=[text for r in results for text in
                        (f"Episode {r['episode']}: saved Q profile", f"Episode {r['episode']}: TD targets/errors")])
    for index, result in enumerate(results, 1):
        rows, ref = result["rows"], result["reference"]["mc_return"]
        x = [r["progress"] for r in rows]
        for field, name, dash in (("q_online", "Online Q (saved)", "solid"), ("q_target_current", "Target Q (saved)", "dot"),
                                  ("q_target_next", "Next target Q (null at terminal)", "dash"),
                                  ("post_update_q", "Online Q after ONE copied update", "dashdot")):
            fig.add_trace(go.Scatter(x=x, y=[r[field] for r in rows], mode="lines+markers", name=f"ep{result['episode']} {name}",
                                     line={"dash": dash}), row=index, col=1)
        fig.add_trace(go.Scatter(x=x+x[::-1], y=[ref["upper"]]*len(x)+[ref["lower"]]*len(x), fill="toself",
                                 line={"width": 0}, name="MC 95% interval", hoverinfo="skip", opacity=.2), row=index, col=1)
        fig.add_trace(go.Scatter(x=x, y=[ref["mean"]]*len(x), name="Constant independent MC return",
                                 line={"color": "black", "dash": "dash"}), row=index, col=1)
        for field in ("td_target", "td_error"):
            fig.add_trace(go.Scatter(x=x, y=[r[field] for r in rows], mode="lines+markers", name=f"ep{result['episode']} {field}"), row=index, col=2)
    fig.update_xaxes(title_text="Construction progress")
    fig.update_layout(title="Frozen-policy TD audit: pre-update evidence and separate copied-update overlay", height=450*len(results))
    return fig.to_html(include_plotlyjs=True, full_html=True, div_id="td-trajectory-audit")


def report_markdown(results):
    lines = ["# Frozen-policy TD trajectory audit", "",
             "Each saved COAML-initialized actor is frozen with its own online/target critics. "
             "Exactly one update is attempted on disposable critic/Adam copies after pre-update checks.", "",
             "The independent 4,096-scenario return is a constant reference for the deterministic trajectory, "
             "with an approximate 95% MC interval. Terminal reward identity is checked on the separate "
             "training-sized bank; differences between banks are not a mechanical failure.", ""]
    for result in results:
        failed = [c for c in result["checks"] if not c["passed"]]
        lines += [f"## Episode {result['episode']}", "",
                  f"Mechanical checks: **{'PASS' if not failed else 'FAIL'}**. "
                  f"Steps: {len(result['rows'])}. Copied update performed: {result['copied_update']['performed']}.", ""]
        for item in failed:
            lines.append(f"- Failed: `{item['name']}` — {json.dumps(item, ensure_ascii=True)}")
        ref = result["reference"]
        lines += [f"Terminal reward: {ref['terminal_reward_expected']:.8g}; independent MC reference: "
                  f"{ref['mc_return']['mean']:.8g} [{ref['mc_return']['lower']:.8g}, {ref['mc_return']['upper']:.8g}].", "",
                  "| Progress phase | Steps | Mean Q | Mean absolute MC error | Q / MC return |",
                  "|---|---:|---:|---:|---:|"]
        for summary in result["progress_summary"]:
            lines.append("| "+" | ".join(str(summary[k]) for k in ("phase", "steps", "mean_q", "mean_abs_mc_error", "mean_q_over_mc_return"))+" |")
        lines += ["", "| Step | Progress | Q online | Q target next | Reward | Done | TD target | TD error |",
                  "|---|---:|---:|---:|---:|---|---:|---:|"]
        for row in result["rows"]:
            lines.append("| "+" | ".join(str(row[k]) for k in ("step", "progress", "q_online", "q_target_next", "reward_raw", "done", "td_target", "td_error"))+" |")
        if failed:
            lines += ["", "Resolve mechanical failures before interpreting this Q profile as a learning problem."]
        else:
            lines += ["", "Compare early/middle/late Q against the MC line. If early Q remains near zero "
                      "while late Q approaches the negative return, inadequate propagation of terminal cost "
                      "is a concrete follow-up hypothesis. These continuous summaries impose no arbitrary pass threshold."]
    lines += ["", "## Limits and next action", "",
              "Passing checks verifies the saved state restoration and current update mechanics, not every "
              "historical Polyak operation or CUDA execution. One copied Adam step is not a convergence test "
              "and need not reduce loss. The two checkpoint actors may generate different trajectories on "
              "the same project; their profiles alone do not establish causal deterioration.", "",
              "If mechanics pass but terminal cost appears poorly propagated, propose a separate frozen-trajectory "
              "critic-fit experiment. No actor changes, repeated fitting or full 80/10/10 study are authorized by this audit."]
    return "\n".join(lines)+"\n"


def main(config_path=ranking.DEFAULT_CONFIG, *, stage="plan", output_dir=None, checkpoint_paths=None,
         instance_id=None, project_root=PROJECT_ROOT):
    if stage not in ("plan", "run"):
        raise ValueError("Choose plan or run")
    root = Path(project_root).resolve()
    config = load_experiment_config(config_path, project_root=root)
    previous_threads = torch.get_num_threads()
    torch.set_num_threads(config.torch_threads)
    try:
        if config.interop_threads is not None and torch.get_num_interop_threads() != config.interop_threads:
            torch.set_num_interop_threads(config.interop_threads)
        checkpoints = ranking.discover_checkpoints(config, root, checkpoint_paths)
        project = choose_project(config, root, checkpoints, instance_id)
        # Validate saved target/Adam restoration even in read-only plan mode.
        restored = []
        for checkpoint in checkpoints:
            bundle, learner, meta = load_learner(checkpoint["path"], config, root)
            restored.append(meta)
            del bundle, learner
        identity = {"version": VERSION, "config_sha256": config.sha256, "config": config.to_dict(),
                    "checkpoints": restored, "project": project, "device": "cpu", "evaluation_environment": _environment(),
                    "core_implementation_sha256": _implementations(), "audit_implementation_sha256": implementation_hashes(),
                    "scenario_draw_base": draw_base(checkpoints), "mc_scenarios": 4096, "copied_updates_per_checkpoint": 1,
                    "q_atol": Q_ATOL, "q_rtol": Q_RTOL}
        if stage == "plan":
            return {"stage": "plan", "read_only": True, "identity": identity,
                    "message": "Two checkpoints and saved target/Adam state validated; no trajectories, banks or updates created."}
        if output_dir is None:
            raise ValueError("--stage run requires a new --output-dir")
        directory = _project_path(output_dir, root)
        directory.mkdir(parents=True, exist_ok=False)
        with ranking.run_lock(directory):
            ranking.save_artifact(directory/"manifest.json", {"identity": identity,
                                  "identity_sha256": ranking.digest_json(identity), "created_utc": datetime.now(timezone.utc).isoformat(),
                                  "slurm": {key: os.getenv(key) for key in ("SLURM_JOB_ID", "SLURM_JOB_NODELIST")}})
            try:
                observed, source = load_prepared_instance(_project_path(config.dataset_manifest_path, root), project["instance_id"], project_root=root)
                reward_bank, mc_bank, banks_meta = make_banks(source, checkpoints)
                ranking.publish(directory/"scenario_banks.npz", ranking._npz_bytes(reward=reward_bank, reference=mc_bank))
                ranking.save_artifact(directory/"scenario_banks.json", banks_meta)
                results = []
                for checkpoint in restored:
                    print(json.dumps({"event": "audit_checkpoint", "episode": checkpoint["episode"], "instance_id": project["instance_id"]}), flush=True)
                    bundle, learner, loaded = load_learner(checkpoint["path"], config, root)
                    if loaded != checkpoint:
                        raise ValueError("Checkpoint changed after planning")
                    result = audit_checkpoint(observed, source, bundle, learner, loaded, (reward_bank, mc_bank), banks_meta)
                    if file_sha256(_project_path(checkpoint["path"], root)) != checkpoint["checkpoint_sha256"]:
                        raise ValueError("Input checkpoint bytes changed during audit")
                    check(result["checks"], "input_checkpoint_unchanged", True)
                    result["mechanics_passed"] = all(c["passed"] for c in result["checks"])
                    ranking.save_artifact(directory/f"episode_{checkpoint['episode']}.json", result)
                    results.append(result)
                    del bundle, learner
                flat_rows = []
                for result in results:
                    for row in result["rows"]:
                        flat_rows.append({"episode": result["episode"], "instance_id": project["instance_id"], **{
                            key: json.dumps(value, separators=(",", ":")) if isinstance(value, list) else value for key, value in row.items()}})
                ranking.publish(directory/"transitions.csv", csv_text(flat_rows).encode("utf-8"))
                ranking.publish(directory/"q_progress.html", plot_html(results).encode("utf-8"))
                ranking.publish(directory/"report.md", report_markdown(results).encode("utf-8"))
                summary = {"version": VERSION, "mechanics_passed": all(r["mechanics_passed"] for r in results),
                           "checkpoints": [{"episode": r["episode"], "mechanics_passed": r["mechanics_passed"],
                                            "progress_summary": r["progress_summary"], "reference": r["reference"]} for r in results],
                           "full_study_authorized": False, "historical_polyak_verified": False}
                ranking.save_artifact(directory/"summary.json", summary)
                if identity["core_implementation_sha256"] != _implementations() or identity["audit_implementation_sha256"] != implementation_hashes():
                    raise ValueError("Implementation changed during audit")
                output_files = [p for p in directory.iterdir() if p.is_file() and p.name != ".running"]
                ranking.save_artifact(directory/"artifact_index.json", {"files": {p.name: file_sha256(p) for p in output_files}})
                return {"stage": "run", "audit_complete": True, "mechanics_passed": summary["mechanics_passed"],
                        "report_path": str(directory/"report.md")}
            except Exception as error:
                ranking.save_artifact(directory/"failure.json", {"audit_complete": False, "error_type": type(error).__name__, "error": str(error)})
                raise
    finally:
        torch.set_num_threads(previous_threads)


def cli():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=ranking.DEFAULT_CONFIG)
    parser.add_argument("--stage", choices=("plan", "run"), default="plan")
    parser.add_argument("--output-dir")
    parser.add_argument("--checkpoint-path", action="append")
    parser.add_argument("--instance-id")
    args = parser.parse_args()
    try:
        result = main(args.config, stage=args.stage, output_dir=args.output_dir,
                      checkpoint_paths=args.checkpoint_path, instance_id=args.instance_id)
        print(json.dumps(result, indent=2, allow_nan=False), flush=True)
        return 0 if result.get("mechanics_passed", True) else 2
    except (ValueError, OSError, RuntimeError, KeyError, TypeError) as error:
        print(json.dumps({"audit_complete": False, "error": str(error)}, indent=2), flush=True)
        return 2


if __name__ == "__main__":
    sys.exit(cli())
