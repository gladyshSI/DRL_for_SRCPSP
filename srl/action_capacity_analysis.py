"""Gap-sensitive fitting criteria and read-only action representation probes."""

import numpy as np
import torch

from rl.state_batching import batch_graph_states
from rl.training_checkpoint import _restore_state
from srl import stage_b_reporting as reference


def batch_case(case):
    state = _restore_state(case["state"])
    return batch_graph_states([state]*len(case["actions"]), actions=case["actions"], buffers=case["buffers"])


def training_scales(cases, floor):
    """Call only with the selected capacity-training banks, never evaluation cases."""
    result = {}
    for case in cases:
        widths = [(p["delta_j_upper"]-p["delta_j_lower"])/200. for p in case["pairs"] if not p["exact_tie"]]
        uncertainty = float(np.median(widths)) if widths else 0.
        std = float(case["targets"].double().std(unbiased=False))
        result[case["case_id"]] = {"target_std": std, "absolute_floor": floor,
            "paired_mc_half_width": uncertainty, "scale": max(std, floor, uncertainty),
            "from_capacity_training_labels_only": True}
    return result


def normalized_gap_loss(predictions, targets, scale):
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("Positive fixed training normalization scale required")
    if predictions.ndim != 1 or targets.shape != predictions.shape or len(predictions) < 2 or targets.requires_grad:
        raise ValueError("One aligned prediction/constant target per action required")
    indices = torch.triu_indices(len(targets), len(targets), 1, device=predictions.device)
    prediction_delta = predictions[indices[0]]-predictions[indices[1]]
    target_delta = targets[indices[0]]-targets[indices[1]]
    anchor = (predictions.mean()-targets.mean()).square()
    gaps = ((prediction_delta-target_delta)/scale).square().mean()
    return anchor+gaps


def value_metrics(case, predictions, arm, update):
    q = np.asarray(predictions, dtype=np.float64)
    y = case["targets"].double().numpy()
    mc = case["targets_float64"].numpy()
    if q.shape != y.shape or not np.isfinite(q).all():
        raise ValueError("Finite predictions for every frozen candidate required")
    base = {"update": update, "critic": arm, "case_id": case["case_id"], "instance_id": case["project"]["instance_id"],
            "n_jobs": case["project"]["n_jobs"], "phase": case["phase"]}
    errors = q-y
    centered = (q-q.mean())-(y-y.mean())
    pairs = []
    for source in case["pairs"]:
        i, j = source["left"], source["right"]
        delta, target_delta = float(q[i]-q[j]), float(y[i]-y[j])
        actual_delta = -source["delta_j"]/100.
        credit = (.5 if delta == 0 else float(delta*actual_delta > 0)) if source["resolved"] else None
        pairs.append({**base, **source, "predicted_delta_q": delta, "target_delta_q": target_delta,
            "mc_delta_q": actual_delta, "mc_delta_q_lower": -source["delta_j_upper"]/100.,
            "mc_delta_q_upper": -source["delta_j_lower"]/100., "delta_q_error": delta-target_delta,
            "predicted_delta_j": -100*delta, "correct_credit": credit, "critic_tie": delta == 0})
    resolved = [p for p in pairs if p["resolved"]]
    accuracy = float(np.mean([p["correct_credit"] for p in resolved])) if resolved else None
    dy = np.array([p["target_delta_q"] for p in resolved])
    dq = np.array([p["predicted_delta_q"] for p in resolved])
    slope = float(np.dot(dy, dq)/np.dot(dy, dy)) if np.dot(dy, dy) > 0 else None
    choice = max(range(len(y)), key=lambda i: (q[i], i == 0, -case["candidate_ids"][i]))
    regret_bounds = [reference.difference(case["pairs"], choice, i) for i in range(len(y))]
    tolerance = case["criteria"]["fit_tolerance"]
    fits = bool(np.abs(errors).max() <= tolerance and accuracy == 1. and slope is not None and .95 <= slope <= 1.05)
    metrics = {**base, "n_candidates": len(y), "rmse": float(np.sqrt(np.mean(errors**2))),
        "mean_bias": float(errors.mean()), "max_abs_error": float(np.abs(errors).max()),
        "mc_reference64_rmse": float(np.sqrt(np.mean((q-mc)**2))),
        "centered_rmse": float(np.sqrt(np.mean(centered**2))),
        "centered_normalized_rmse": float(np.sqrt(np.mean(centered**2))/case["criteria"]["target_std"]),
        "target_std": case["criteria"]["target_std"], "mean_only_baseline_mse": case["criteria"]["target_std"]**2,
        "fit_tolerance": tolerance, "resolved_accuracy": accuracy, "resolved_pairs": len(resolved),
        "unresolved_pairs": case["criteria"]["unresolved_pairs"], "exact_tie_pairs": case["criteria"]["exact_tie_pairs"],
        "resolved_critic_ties": sum(p["critic_tie"] for p in resolved), "gap_calibration_slope": slope,
        "gap_rmse": float(np.sqrt(np.mean([p["delta_q_error"]**2 for p in pairs]))),
        "predicted_spread": float(np.ptp(q)), "target_spread": float(np.ptp(y)),
        "spread_ratio": float(np.ptp(q)/np.ptp(y)), "critic_choice": case["candidate_ids"][choice],
        "regret_mc_q": float(mc.max()-mc[choice]),
        "regret_mc_q_lower": max(0., max(ci["lower"] for ci in regret_bounds)/100.),
        "regret_mc_q_upper": max(0., max(ci["upper"] for ci in regret_bounds)/100.),
        "selected_improvement_j": float(100*(mc[choice]-mc[0])), "fitted": fits}
    rows = [{**base, "candidate_id": case["candidate_ids"][i], "is_default": i == 0,
             "q": float(q[i]), "target_float32": float(y[i]), "mc_q_float64": float(mc[i]),
             "error": float(errors[i]), "abs_error": float(abs(errors[i])), "J_equivalent_abs_error": float(100*abs(errors[i])),
             "centered_q": float(q[i]-q.mean()), "centered_target": float(y[i]-y.mean()),
             "C": case["labels"][i]["C"], "D": case["labels"][i]["D"], "J": case["labels"][i]["J"],
             "cardinality": case["candidates"][i]["cardinality"], "action": case["actions"][i].tolist(),
             "assignments": case["candidates"][i]["assignments"], "selected_buffers": case["candidates"][i]["selected_buffers"]}
            for i in range(len(y))]
    return metrics, rows, pairs


def distance(a, b):
    a, b = np.asarray(a, dtype=np.float64).ravel(), np.asarray(b, dtype=np.float64).ravel()
    delta = a-b
    denominator = np.linalg.norm(a)*np.linalg.norm(b)
    return {"l2": float(np.linalg.norm(delta)), "max_abs": float(np.abs(delta).max()),
            "cosine": float(np.clip(np.dot(a, b)/denominator, -1., 1.)) if denominator else None,
            "exact_equal": bool(np.array_equal(a, b))}


@torch.no_grad()
def measure_model(model, case, batch, arm, update):
    captured = {}
    handles = [model.worker_mlp.register_forward_pre_hook(lambda m, args: captured.update(tokens=args[0].detach().cpu().clone())),
               model.worker_mlp.register_forward_hook(lambda m, args, output: captured.update(actions=output.detach().cpu().clone())),
               model.q_mlp.register_forward_pre_hook(lambda m, args: captured.update(pooled=args[0].detach().cpu().clone()))]
    was_training = model.training
    try:
        model.eval()
        q = model(batch).detach().cpu().numpy()
    finally:
        for handle in handles:
            handle.remove()
        model.train(was_training)
    metrics, candidates, pairs = value_metrics(case, q, arm, update)
    count = len(case["candidate_ids"])
    tokens = captured["tokens"].reshape(count, -1).numpy()
    actions = captured["actions"].reshape(count, -1).numpy()
    pooled = captured["pooled"].numpy()
    representations = []
    for pair in pairs:
        i, j = pair["left"], pair["right"]
        row = {"update": update, "critic": arm, "case_id": case["case_id"],
               "left": case["candidate_ids"][i], "right": case["candidate_ids"][j],
               "input_action_hamming": int((case["actions"][i] != case["actions"][j]).sum()),
               "resolved_mc_difference": pair["resolved"], "mc_delta_q": pair["mc_delta_q"],
               "predicted_delta_q": pair["predicted_delta_q"],
               "nearly_identical_q": bool(abs(q[i]-q[j]) <= 1e-6+1e-5*max(abs(q[i]), abs(q[j])))}
        for name, values in (("worker_tokens", tokens), ("action_mlp", actions), ("pooled", pooled)):
            row.update({name+"_"+key: value for key, value in distance(values[i], values[j]).items()})
        representations.append(row)
    return {"metrics": metrics, "candidates": candidates, "pairs": pairs, "representations": representations}


def stable_fit(snapshots, arm, case_ids, evaluations=3):
    if len(snapshots) < evaluations:
        return False
    for snapshot in snapshots[-evaluations:]:
        rows = [row for row in snapshot["metrics"] if row["critic"] == arm]
        if len(rows) != len(case_ids) or {row["case_id"] for row in rows} != set(case_ids) or not all(row["fitted"] for row in rows):
            return False
    return True


def normalized_rows(rows):
    rows = list(rows)
    keys = list(dict.fromkeys(key for row in rows for key in row))
    return [{key: row.get(key) for key in keys} for row in rows]


def report_outputs(directory, cases, summary, identity):
    """Stream detailed tables; keep only small metrics/final snapshots for figures."""
    from plotly import graph_objects as go
    from plotly.subplots import make_subplots
    from srl import action_capacity_data as data
    paths = sorted((directory/"fit"/"progress").glob("update_*.json"))
    first = data.shared.shared.read_artifact(paths[0])
    final = data.shared.shared.read_artifact(paths[-1])
    metrics = []
    for path in paths:
        metrics.extend(data.shared.shared.read_artifact(path)["metrics"])
    data.shared.save_csv(directory/"value_metrics.csv", metrics)

    def rows(key):
        for path in paths:
            yield from data.shared.shared.read_artifact(path)[key]

    for filename, key in (("candidate_predictions.csv", "candidates"), ("pair_differences.csv", "pairs"),
                          ("representation_pairs.csv", "representations"), ("optimizer_steps.csv", "recent_training_history"),
                          ("component_parameter_changes.csv", "parameter_changes")):
        data.shared.save_csv(directory/filename, rows(key))
    curve = make_subplots(rows=2, cols=3, subplot_titles=("Raw Q RMSE", "Maximum candidate error", "Centered error / target std",
                                                       "Resolved-pair accuracy", "Gap-calibration slope", "Q spread / target spread"))
    columns = ("rmse", "max_abs_error", "centered_normalized_rmse", "resolved_accuracy", "gap_calibration_slope", "spread_ratio")
    arms = tuple(summary["arms"])
    for arm in arms:
        for case in cases:
            values = [m for m in metrics if m["critic"] == arm and m["case_id"] == case["case_id"]]
            for i, name in enumerate(columns):
                curve.add_trace(go.Scatter(x=[m["update"] for m in values], y=[m[name] for m in values],
                    name=f"{arm}: {case['case_id']}", legendgroup=arm+case["case_id"], showlegend=i == 0), row=i//3+1, col=i%3+1)
    curve.update_layout(title="In-sample capacity: fitting the level and the action differences", height=850)
    curve.update_xaxes(title_text="Optimizer updates per critic")
    scatter = make_subplots(rows=1, cols=2, subplot_titles=("Final candidate Q", "Final pairwise Q differences"))
    for arm in arms:
        candidates = [r for r in final["candidates"] if r["critic"] == arm]
        pairs = [r for r in final["pairs"] if r["critic"] == arm]
        scatter.add_trace(go.Scatter(x=[r["target_float32"] for r in candidates], y=[r["q"] for r in candidates], mode="markers",
            text=[f"{r['case_id']} / {r['candidate_id']}" for r in candidates], name=arm, legendgroup=arm), row=1, col=1)
        scatter.add_trace(go.Scatter(x=[r["mc_delta_q"] for r in pairs], y=[r["predicted_delta_q"] for r in pairs], mode="markers",
            error_x={"type": "data", "symmetric": False,
                     "array": [max(0., r["mc_delta_q_upper"]-r["mc_delta_q"]) for r in pairs],
                     "arrayminus": [max(0., r["mc_delta_q"]-r["mc_delta_q_lower"]) for r in pairs]},
            text=[f"{r['case_id']} / {r['source_left_id']} vs {r['source_right_id']} / resolved={r['resolved']}" for r in pairs],
            name=arm, legendgroup=arm, showlegend=False), row=1, col=2)
    for col, values in ((1, [r["target_float32"] for r in final["candidates"]]), (2, [r["mc_delta_q"] for r in final["pairs"]])):
        low, high = min(values), max(values)
        scatter.add_trace(go.Scatter(x=[low, high], y=[low, high], mode="lines", name="identity", showlegend=False,
                                    line={"dash": "dash", "color": "gray"}), row=1, col=col)
    scatter.update_xaxes(title_text="Fixed MC reference Q / Q difference")
    scatter.update_yaxes(title_text="Critic prediction in original reward units")
    scatter.update_layout(title="Candidate values and gap magnitudes; paired MC intervals retained")
    for name, figure, div in (("fitting_curves.html", curve, "capacity-curves"), ("q_and_gap_scatter.html", scatter, "capacity-scatter")):
        data.shared.shared.publish(directory/name, figure.to_html(full_html=True, include_plotlyjs=True, div_id=div).encode("utf-8"))
    collision_rows = []
    for arm in arms:
        for case in cases:
            cid = case["case_id"]
            initial = [r for r in first["representations"] if r["critic"] == arm and r["case_id"] == cid]
            last = [r for r in final["representations"] if r["critic"] == arm and r["case_id"] == cid]
            for stage, items in (("initial", initial), ("final", last)):
                resolved = [r for r in items if r["resolved_mc_difference"]]
                collision_rows.append({"critic": arm, "case_id": cid, "stage": stage, "resolved_pairs": len(resolved),
                    "near_q_ties": sum(r["nearly_identical_q"] for r in resolved),
                    "exact_worker_token_collisions": sum(r["worker_tokens_exact_equal"] for r in resolved),
                    "exact_action_mlp_collisions": sum(r["action_mlp_exact_equal"] for r in resolved),
                    "exact_pooled_collisions": sum(r["pooled_exact_equal"] for r in resolved)})
            positions = {candidate: i for i, candidate in enumerate(case["candidate_ids"])}
            heat = make_subplots(rows=2, cols=3, subplot_titles=("Initial pooled feature distance", "Final pooled feature distance",
                 "Final worker-token distance", "Final action-MLP distance", "MC Q gap", "Final predicted Q gap"))
            for i, (items, name, signed) in enumerate(((initial, "pooled_max_abs", False), (last, "pooled_max_abs", False),
                (last, "worker_tokens_max_abs", False), (last, "action_mlp_max_abs", False),
                (last, "mc_delta_q", True), (last, "predicted_delta_q", True))):
                matrix = np.zeros((len(positions), len(positions)))
                for item in items:
                    left, right = positions[item["left"]], positions[item["right"]]
                    matrix[left, right] = item[name]
                    matrix[right, left] = -item[name] if signed else item[name]
                heat.add_trace(go.Heatmap(z=matrix, x=case["candidate_ids"], y=case["candidate_ids"],
                                         colorscale="RdBu" if signed else "Viridis", showscale=False), row=i//3+1, col=i%3+1)
            heat.update_layout(title=f"{arm} / {cid}: representations and action-value gaps", height=750)
            data.shared.shared.publish(directory/f"representations_{arm}_{cid}.html",
                heat.to_html(full_html=True, include_plotlyjs=True, div_id="capacity-repr-"+arm+"-"+cid).encode("utf-8"))
    data.shared.save_csv(directory/"representation_summary.csv", collision_rows)
    lines = ["# Fixed-state action-ranking capacity diagnostic", "",
        "VALIDATION-ONLY SMOKE; NOT SCIENTIFIC EVIDENCE." if summary["smoke"] else
        "Intentional in-sample memorization of previously held-out Stage B action banks.", "",
        f"Experiment: `{summary['experiment']}`; optimizer updates per critic: `{summary['completed_updates']}`.",
        "Fresh whole-matching critics, seed 0, fresh Adam, LR 0.001, clipping 1.0. All critic components are trainable. "
        "The actor and buffers are unchanged. No target network, rollout, new scenario or actor optimizer is used.", "",
        "## Fixed cases", "",
        "| Case | Jobs | Actions | Resolved pairs | Better/worse than default | Fit tolerance Q |",
        "|---|---:|---:|---:|---|---:|"]
    if identity["source"].get("validation_fixture", False):
        lines.insert(3, "Synthetic validation references are stand-ins, not physical Monte Carlo scheduling estimates.")
    for case in cases:
        lines.append(f"| {case['case_id']} | {case['project']['n_jobs']} | {len(case['candidate_ids'])} | {case['criteria']['resolved_pairs']} | "
                     f"{case['supported_better_than_default']}/{case['supported_worse_than_default']} | {case['criteria']['fit_tolerance']:.6g} |")
        if case["excluded_main_candidate_ids"]:
            lines.append(f"\n{case['case_id']}: original main-bank IDs excluded before eligibility/training: {case['excluded_main_candidate_ids']}.")
    lines += ["", "## Final fit", "", "| Critic | Case | Max Q error | Centered normalized RMSE | Resolved accuracy | Gap slope | Fits |",
              "|---|---|---:|---:|---:|---:|---|"]
    for row in final["metrics"]:
        lines.append(f"| {row['critic']} | {row['case_id']} | {row['max_abs_error']:.6g} | {row['centered_normalized_rmse']:.6g} | "
                     f"{row['resolved_accuracy']:.4f} | {row['gap_calibration_slope']:.6g} | {row['fitted']} |")
    fit_status = (f"Primary stable memorization success: **{summary['memorization_success']}**." if summary["experiment"] == "single" else
                  "Four-state stable fit by arm: " + ", ".join(f"{arm}={value['stable_fit']}" for arm, value in summary["arms"].items()) + ".")
    lines += ["", "## Interpretation", "", summary["interpretation"], "", fit_status + " A stable fit requires every candidate within "
        "min(0.05 × target standard deviation, smallest resolved gap / 4), all resolved pairs ordered correctly and gap slope in [0.95, 1.05] "
        "at three consecutive measurements. Constant mean-return fitting cannot satisfy this criterion.",
        "Raw values are trained against fixed float32 candidate-specific labels. Float64 4,096-scenario reference estimates "
        "and the original simultaneous/planned-look paired intervals are retained. MC references are estimates, not exact Q values. "
        "Unresolved pairs are not forced into a statistical ranking; exact prediction ties receive half credit on resolved pairs.",
        "A successful fit shows this bank can be learned under the tested setup. Failure at 10,000 updates is evidence of a fitting "
        "problem under these architecture and optimization settings, not proof of fundamental representational impossibility. "
        "Representation collisions at particular learned weights or worker symmetries also do not establish such impossibility.",
        "Chosen source held-out states are now training data for this diagnostic. No held-out policy improvement, generalization "
        "to new duration families or actor-learning result is claimed. Earlier Stage B outputs and split metadata are unchanged."]
    if summary["experiment"] == "multi-gap":
        lines += ["", "## Matched multi-state comparison", "",
            "MC_MSE and GAP_ANCHORED start identically and see the same complete state bank each update, round-robin across four "
            "projects, two per size. Both receive exactly 10,000 updates (2,500 visits per state); neither stops independently. "
            "GAP_ANCHORED fits normalized within-state pair differences plus the unnormalized mean-return anchor. "
            "Only the selected training labels/paired intervals determine normalization, with a 0.001 Q minimum scale. "
            "Normalization occurs only in the loss; predictions remain −J/100. See `fit/normalization.json`."]
    lines += ["", "## Artifacts and cost", "",
        "`frozen_cases.pt`, `manifest.json` and `case_inventory.json` record the source identity, fixed controls, MC labels, "
        "scenario block seeds/hashes, eligibility and implementation version. `candidate_predictions.csv`, `pair_differences.csv`, "
        "`value_metrics.csv`, representation tables and HTML plots expose values, ordering, gap magnitude and internal collisions. "
        "`optimizer_steps.csv`, component changes and `fit/checkpoints/` preserve gradients, clipping, parameters and fresh Adam continuation.",
        f"Fitting elapsed this invocation: {summary['seconds_this_invocation']:.3f} s; peak RSS: {summary['peak_rss_bytes']} bytes. "
        "New execution scenarios: 0; schedule constructions: 0; actor updates: 0."]
    data.shared.shared.publish(directory/"report.md", ("\n".join(lines)+"\n").encode("utf-8"))
