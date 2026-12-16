"""Held-out action ranking and project-clustered comparison of MC objectives."""

import numpy as np
import torch

from rl.duration_samplers import derive_seed
from srl import action_capacity_analysis as probes
from srl import mc_objective_data as data


@torch.no_grad()
def measure_model(model, bank, batch, arm, update, representations=False):
    captured, handles = {}, []
    if representations:
        handles = [model.worker_mlp.register_forward_pre_hook(
            lambda m, args: captured.update(tokens=args[0].detach().cpu().clone())),
            model.worker_mlp.register_forward_hook(
                lambda m, args, value: captured.update(actions=value.detach().cpu().clone())),
            model.q_mlp.register_forward_pre_hook(
                lambda m, args: captured.update(pooled=args[0].detach().cpu().clone()))]
    was_training = model.training
    try:
        model.eval()
        q = model(batch).detach().cpu().double().numpy()
    finally:
        for handle in handles:
            handle.remove()
        model.train(was_training)
    if not np.isfinite(q).all() or len(q) != len(bank["actions"]):
        raise ValueError("Finite predictions for every cached candidate required")
    project = {**bank["project"], "role": bank["role"]}
    state = {"state_id": bank["bank_id"], "phase": bank["phase"], "progress": bank["progress"],
             "candidates": bank["candidates"], "draw_ids": bank["draw_ids"]}
    labels = {c["schedule_sha256"]: label for c, label in zip(bank["candidates"], bank["labels"])}
    metrics, candidates = data.reference.analyze_predictions(
        state, {"project": project}, {"labels": labels}, {"pairs": bank["pairs"]}, q, arm, update)
    for row in metrics:
        ids = data.bank_ids(bank, row["bank"])
        y = bank["targets_float64"][ids].numpy()
        target_std = float(y.std())
        resolved = [p for p in bank["pairs"] if p["left"] in ids and p["right"] in ids and p["resolved"]]
        dy = np.asarray([-p["delta_j"]/100 for p in resolved])
        dq = np.asarray([q[p["left"]]-q[p["right"]] for p in resolved])
        row.update(source_role=bank["project"]["role"], graph_fingerprint=project["graph_fingerprint"],
                   actionable=len(ids) >= 2, regret_j=100*row["regret_q"], target_std=target_std,
                   centered_normalized_rmse=row["centered_rmse"]/target_std if target_std > 0 else None,
                   gap_calibration_slope=float(np.dot(dy, dq)/np.dot(dy, dy)) if np.dot(dy, dy) > 0 else None,
                   mean_anchor_error=float(q[ids].mean()-y.mean()),
                   mc_best_selected=bool(y[ids.index(row["critic_choice"])] == y.max()))
    # Controls are published once in candidate_controls.csv and frozen_banks.pt.
    bulky = {"action", "assignments", "selected_buffers"}
    candidates = [{**{k: v for k, v in row.items() if k not in bulky}, "is_default": row["candidate_id"] == 0,
                   "source_role": bank["project"]["role"], "graph_fingerprint": project["graph_fingerprint"]}
                  for row in candidates]
    pair_rows, representation_rows = [], []
    if representations:
        count = len(q)
        vectors = {name: values.reshape(count, -1).numpy() for name, values in captured.items()}
        main = data.bank_ids(bank)
        for p in bank["pairs"]:
            i, j = p["left"], p["right"]
            delta = float(q[i]-q[j])
            base = {"update": update, "critic": arm, "role": bank["role"], "state_id": bank["bank_id"],
                    "instance_id": project["instance_id"], "n_jobs": project["n_jobs"], "phase": bank["phase"],
                    **p, "in_main": i in main and j in main, "predicted_delta_q": delta,
                    "predicted_delta_j": -100*delta, "mc_delta_q": -p["delta_j"]/100,
                    "correct_credit": (.5 if delta == 0 else float(delta*p["delta_j"] < 0)) if p["resolved"] else None,
                    "critic_tie": delta == 0}
            pair_rows.append(base)
            representation_rows.append({**base, "input_action_hamming": int((bank["actions"][i] != bank["actions"][j]).sum()),
                "nearly_identical_q": bool(abs(delta) <= 1e-6+1e-5*max(abs(q[i]), abs(q[j]))),
                **{prefix+"_"+key: value for name, prefix in (("tokens", "worker_tokens"), ("actions", "action_mlp"), ("pooled", "pooled"))
                   for key, value in probes.distance(vectors[name][i], vectors[name][j]).items()}})
    return {"metrics": metrics, "candidates": candidates, "pairs": pair_rows, "representations": representation_rows}


def project_metrics(state_rows):
    groups = {}
    for row in state_rows:
        for size in ("all", str(row["n_jobs"])):
            for phase in ("all", row["phase"]):
                key = (row["update"], row["critic"], row["role"], row["bank"], size, phase, row["instance_id"])
                groups.setdefault(key, []).append(row)
    result = []
    for key, rows in sorted(groups.items()):
        update, arm, role, bank, size, phase, project = key
        actionable = [r for r in rows if r["actionable"]]
        accuracies = [r["pairwise_accuracy"] for r in actionable if r["pairwise_accuracy"] is not None]
        average = lambda name: float(np.mean([r[name] for r in actionable])) if actionable else None
        result.append({"update": update, "critic": arm, "role": role, "bank": bank, "size_group": size,
            "phase_group": phase, "instance_id": project, "n_jobs": rows[0]["n_jobs"], "states": len(rows),
            "actionable_states": len(actionable), "rankable_states": len(accuracies),
            "accuracy": float(np.mean(accuracies)) if accuracies else None,
            "regret_q": average("regret_q"), "regret_j": average("regret_j"),
            "improvement_j": average("improvement_j"), "achieved_improvement_j": average("achieved_improvement_j"),
            "mc_rmse": float(np.sqrt(np.mean([r["mc_rmse"]**2 for r in rows]))),
            "mc_bias": float(np.mean([r["mc_bias"] for r in rows])),
            "centered_rmse": float(np.sqrt(np.mean([r["centered_rmse"]**2 for r in rows]))),
            "resolved_pairs": sum(r["resolved_pairs"] for r in rows),
            "unresolved_pairs": sum(r["unresolved_pairs"] for r in rows),
            "critic_ties": sum(r["critic_tie_pairs"] for r in rows)})
    return result


def project_bootstrap(rows, replicates, seed, final_update):
    """Paired arms and project clusters; bootstrap only the prespecified endpoint."""
    groups = {}
    for row in rows:
        key = (row["update"], row["role"], row["bank"], row["size_group"], row["phase_group"])
        groups.setdefault(key, {}).setdefault(row["instance_id"], {})[row["critic"]] = row
    summaries, contrasts = [], []
    metrics = ("accuracy", "regret_q", "regret_j", "improvement_j", "achieved_improvement_j", "mc_rmse", "mc_bias", "centered_rmse")
    for group, projects in sorted(groups.items()):
        update, role, bank, size, phase = group
        for metric in metrics:
            valid = {p: arms for p, arms in projects.items() if set(arms) == set(data.ARMS)
                     and all(arms[a][metric] is not None for a in data.ARMS)}
            base = {"update": update, "role": role, "bank": bank, "size_group": size, "phase_group": phase,
                    "metric": metric, "projects": len(valid), "total_projects": len(projects)}
            mean, low, high, delta_ci = [None]*2, [None]*2, [None]*2, [None]*2
            if valid:
                ids = sorted(valid)
                values = np.asarray([[valid[p][a][metric] for a in data.ARMS] for p in ids])
                mean = values.mean(axis=0).tolist()
                if update == final_update:
                    rng = np.random.default_rng(derive_seed(seed, "mc-objective-project-bootstrap", role, bank, size, phase, metric))
                    boot = np.zeros((replicates, 2))
                    for n_jobs in sorted({valid[p][data.ARMS[0]]["n_jobs"] for p in ids}):
                        positions = np.asarray([i for i, p in enumerate(ids) if valid[p][data.ARMS[0]]["n_jobs"] == n_jobs])
                        sampled = positions[rng.integers(0, len(positions), size=(replicates, len(positions)))]
                        boot += values[sampled].sum(axis=1)/len(ids)
                    low, high = np.quantile(boot, [.025, .975], axis=0).tolist()
                    delta_ci = np.quantile(boot[:, 1]-boot[:, 0], [.025, .975]).tolist()
            for i, arm in enumerate(data.ARMS):
                summaries.append({**base, "critic": arm, "estimate": mean[i], "lower": low[i], "upper": high[i]})
            contrasts.append({**base, "contrast": "CENTERED_GAP_ANCHORED_minus_MC_MSE",
                "estimate": mean[1]-mean[0] if mean[0] is not None else None,
                "lower": delta_ci[0], "upper": delta_ci[1]})
    return summaries, contrasts


def final_improvement(source, banks, final_metrics, replicates, seed):
    """Resample saved paired losses; never create execution scenarios or schedules."""
    choices = {(r["state_id"], r["critic"]): r["critic_choice"] for r in final_metrics
               if r["role"] == "heldout" and r["bank"] == "sigma_0.1" and r["actionable"]}
    projects = {}
    for bank in banks:
        if bank["role"] == "heldout" and len(data.bank_ids(bank)) >= 2:
            projects.setdefault(bank["project"]["instance_id"], []).append(bank)
    vectors = {}
    for project, selected in sorted(projects.items()):
        directory = source["directory"]/"dataset"/"projects"/project
        collection = data.common.read_tensors(directory/"collection.pt")
        reference = data.common.shared.read_artifact(directory/"reference.json")
        losses = data.reference.load_losses(directory, reference, collection)
        values = []
        for bank in selected:
            default = losses[bank["candidates"][0]["schedule_sha256"]]
            values.append(np.column_stack([default-losses[bank["candidates"][choices[bank["bank_id"], a]]["schedule_sha256"]]
                                            for a in data.ARMS]))
        vectors[project] = {"n_jobs": selected[0]["project"]["n_jobs"], "values": np.mean(values, axis=0)}
    result = {"method": "stratified-project-and-paired-cached-loss-bootstrap", "projects": len(vectors),
              "replicates": replicates, "confidence": .95, "new_execution_scenarios": 0,
              "choices_fixed_before_resampling": True}
    if not vectors:
        return {**result, **{a: {"estimate": None, "lower": None, "upper": None} for a in data.ARMS},
                "CENTERED_GAP_ANCHORED_minus_MC_MSE": {"estimate": None, "lower": None, "upper": None}}
    ids = sorted(vectors)
    strata = [[p for p in ids if vectors[p]["n_jobs"] == size] for size in sorted({vectors[p]["n_jobs"] for p in ids})]
    estimate = np.asarray([vectors[p]["values"].mean(axis=0) for p in ids]).mean(axis=0)
    rng = np.random.default_rng(derive_seed(seed, "mc-objective-final-cached-loss-bootstrap"))
    draws = np.empty((replicates, 2))
    for draw in range(replicates):
        sampled = []
        for stratum in strata:
            for index in rng.integers(0, len(stratum), size=len(stratum)):
                values = vectors[stratum[int(index)]]["values"]
                sampled.append(values[rng.integers(0, len(values), size=len(values))].mean(axis=0))
        draws[draw] = np.asarray(sampled).mean(axis=0)
    for i, arm in enumerate(data.ARMS):
        low, high = np.quantile(draws[:, i], [.025, .975])
        result[arm] = {"estimate": float(estimate[i]), "lower": float(low), "upper": float(high)}
    low, high = np.quantile(draws[:, 1]-draws[:, 0], [.025, .975])
    result["CENTERED_GAP_ANCHORED_minus_MC_MSE"] = {"estimate": float(estimate[1]-estimate[0]), "lower": float(low), "upper": float(high)}
    return result


def conclusions(summaries, contrasts, nested, final_update, smoke):
    def primary(row):
        return (row["update"] == final_update and row["role"] == "heldout" and row["bank"] == "sigma_0.1"
                and row["size_group"] == row["phase_group"] == "all")
    arms = {}
    for arm in data.ARMS:
        accuracy = next(r for r in summaries if primary(r) and r["critic"] == arm and r["metric"] == "accuracy")
        ranking = accuracy["lower"] is not None and accuracy["lower"] > .5
        improvement = nested[arm]["lower"] is not None and nested[arm]["lower"] > 0
        arms[arm] = {"ranking_supported": ranking, "positive_selection_supported": improvement,
                     "useful_signal": bool(ranking and improvement and not smoke)}
    accuracy_delta = next(r for r in contrasts if primary(r) and r["metric"] == "accuracy")
    regret_delta = next(r for r in contrasts if primary(r) and r["metric"] == "regret_q")
    new_better = (accuracy_delta["lower"] is not None and accuracy_delta["lower"] > 0
                  and regret_delta["upper"] is not None and regret_delta["upper"] < 0)
    old_better = (accuracy_delta["upper"] is not None and accuracy_delta["upper"] < 0
                  and regret_delta["lower"] is not None and regret_delta["lower"] > 0)
    message = ("Validation-only smoke; no scientific conclusion." if smoke else
               "Normalized centered gaps have supported higher held-out accuracy and lower regret." if new_better else
               "Ordinary MC MSE has supported higher held-out accuracy and lower regret." if old_better else
               "The paired accuracy/regret comparison is mixed or inconclusive; no preferred objective is established.")
    return {"arms": arms, "preferred_objective": None if smoke or not (new_better or old_better) else data.ARMS[1 if new_better else 0],
            "message": message, "accuracy_contrast": accuracy_delta, "regret_contrast": regret_delta}


def snapshots(directory, settings):
    for update in range(0, settings["updates"]+1, settings["evaluate_every"]):
        yield data.read_tensors(directory/"fit"/"progress"/f"update_{update:06d}.pt")


def plot_files(summaries, final_candidates, training_rows):
    from plotly import graph_objects as go
    from plotly.subplots import make_subplots
    curves = make_subplots(rows=2, cols=2, subplot_titles=("Held-out resolved accuracy", "Held-out top-choice regret (J)",
                                                         "MC RMSE", "Centered RMSE"))
    for arm in data.ARMS:
        for index, metric in enumerate(("accuracy", "regret_j", "mc_rmse", "centered_rmse")):
            for role in (("heldout",) if index < 2 else ("train", "heldout", "inspected")):
                rows = [r for r in summaries if r["critic"] == arm and r["role"] == role and r["metric"] == metric
                        and r["bank"] == "sigma_0.1" and r["size_group"] == r["phase_group"] == "all"]
                curves.add_trace(go.Scatter(x=[r["update"] for r in rows], y=[r["estimate"] for r in rows],
                                 mode="lines+markers", name=f"{arm}: {role}"), row=index//2+1, col=index%2+1)
    scatter = make_subplots(rows=1, cols=2, subplot_titles=("Absolute Q calibration", "Within-state centered Q calibration"))
    errors = make_subplots(rows=1, cols=2, subplot_titles=("Q errors by construction phase", "Q errors by project size"))
    training = make_subplots(rows=1, cols=2, subplot_titles=("Ordinary MC MSE objective", "Centered-gap objective and components"))
    for arm in data.ARMS:
        rows = [r for r in final_candidates if r["critic"] == arm and r["role"] == "heldout" and r["in_main"]]
        for col, x_key, y_key in ((1, "mc_q", "critic_q"), (2, "centered_mc_q_main", "centered_q_main")):
            scatter.add_trace(go.Scatter(x=[r[x_key] for r in rows], y=[r[y_key] for r in rows], mode="markers", name=arm,
                legendgroup=arm, showlegend=col == 1,
                text=[f"{r['state_id']} / candidate {r['candidate_id']}" for r in rows]), row=1, col=col)
        for col, key in ((1, "phase"), (2, "n_jobs")):
            errors.add_trace(go.Box(x=[str(r[key]) for r in rows], y=[r["q_error"] for r in rows], name=arm), row=1, col=col)
        rows = [r for r in training_rows if r["critic"] == arm]
        for metric in (("loss",) if arm == data.ARMS[0] else ("loss", "gap_loss", "anchor_loss")):
            training.add_trace(go.Scatter(x=[r["update"] for r in rows], y=[r[metric] for r in rows],
                name=f"{arm}: {metric}", mode="lines"), row=1, col=1 if arm == data.ARMS[0] else 2)
    if final_candidates:
        for col, key in ((1, "mc_q"), (2, "centered_mc_q_main")):
            values = [r[key] for r in final_candidates if r["role"] == "heldout" and r["in_main"]]
            if values:
                scatter.add_trace(go.Scatter(x=[min(values), max(values)], y=[min(values), max(values)],
                    mode="lines", name="Predicted = MC", showlegend=col == 1), row=1, col=col)
    scatter.update_layout(title="Final fixed checkpoint: primary held-out sigma=0.1 actions")
    scatter.update_xaxes(title_text="MC Q", row=1, col=1)
    scatter.update_yaxes(title_text="Predicted Q", row=1, col=1)
    scatter.update_xaxes(title_text="Centered MC Q", row=1, col=2)
    scatter.update_yaxes(title_text="Centered predicted Q", row=1, col=2)
    training.update_layout(title="Own loss scales differ; compare held-out ranking and regret")
    return {name: figure.to_html(full_html=True, include_plotlyjs=True, div_id="mc-objectives-"+name.replace(".html", "")) for name, figure in
            (("heldout_learning_curves.html", curves), ("q_scatter.html", scatter),
             ("q_error_groups.html", errors), ("training_objectives.html", training))}


def report_outputs(directory, banks, identity, fit_summary, source, config):
    settings = fit_summary["settings"]
    states, training_rows, final = [], [], None
    for snapshot in snapshots(directory, settings):
        states.extend(snapshot["metrics"])
        training_rows.extend(snapshot["training_history"])
        final = snapshot
    projects = project_metrics(states)
    summaries, contrasts = project_bootstrap(projects, settings["bootstrap_replicates"], config.sampling_seed, settings["updates"])
    nested = final_improvement(source, banks, final["metrics"], settings["nested_bootstrap_replicates"], config.sampling_seed)
    conclusion = conclusions(summaries, contrasts, nested, settings["updates"], settings["smoke"])
    files = {"state_metrics.csv": states, "project_metrics.csv": projects, "metric_summary.csv": summaries,
             "paired_objective_comparison.csv": contrasts, "optimizer_steps.csv": training_rows,
             "final_pair_differences.csv": final["pairs"]}
    for name, rows in files.items():
        data.common.save_csv(directory/name, rows)
    for name, key in (("candidate_predictions.csv", "candidates"), ("representation_pairs.csv", "representations"),
                      ("component_parameter_changes.csv", "parameter_changes")):
        data.common.save_csv(directory/name, (row for snapshot in snapshots(directory, settings) for row in snapshot[key]))
    controls, references, diversity = [], [], []
    for bank in banks:
        base = {"state_id": bank["bank_id"], "role": bank["role"], "instance_id": bank["project"]["instance_id"],
                "n_jobs": bank["project"]["n_jobs"], "phase": bank["phase"]}
        for c in bank["candidates"]:
            controls.append({**base, **c})
        references.extend({**base, **p} for p in bank["pairs"])
        for name, draws in bank["draw_ids"].items():
            ids = data.bank_ids(bank, name)
            diversity.append({**base, "bank": name, "sampling_draws": len(draws), "unique_perturbations": len(set(draws)),
                "default_reappearances": draws.count(0), "unique_including_default": len(ids),
                "matching_cardinalities": [bank["candidates"][i]["cardinality"] for i in ids],
                "additional_probe_alternatives": len(set(ids)-set(data.bank_ids(bank))) if name == "sigma_0.2" else 0})
    for name, rows in (("candidate_controls.csv", controls), ("mc_pair_references.csv", references), ("candidate_diversity.csv", diversity)):
        data.common.save_csv(directory/name, rows)
    for name, html in plot_files(summaries, final["candidates"], training_rows).items():
        data.common.shared.publish(directory/name, html.encode("utf-8"))
    data.common.shared.save_artifact(directory/"final_improvement_uncertainty.json", nested)
    lines = ["# Multi-state MC critic objective comparison", "", conclusion["message"], "",
        f"Optimizer updates per critic: {settings['updates']}. Seed: {config.critic_seed}. Fresh matched critics and Adam states.",
        f"Source Stage B identity: `{identity['source']['identity_sha256']}`.",
        f"Excluded from primary evaluation: `{identity['prior']['graph_fingerprint']}` (entire previously inspected project).", "",
        "## Data and controls", "",
        "All cached Stage B training states are used in production. Only forced sigma=0.1 candidate actions enter training; "
        "multiplicities do not weight the loss. Cached sigma=0.2 banks are secondary evaluations.",
        "No single-state fitting-success gate applies. Historical capacity runs, Stage B outputs and source hashes are unchanged.", ""]
    for role in ("train", "heldout", "inspected"):
        selected = [b for b in banks if b["role"] == role]
        counts = sorted({b["reference_scenarios"] for b in selected})
        lines.append(f"- {role}: {len({b['project']['instance_id'] for b in selected})} projects, {len(selected)} states; cached scenario counts {counts}.")
    lines += ["", "## Objectives", "",
        "MC_MSE = mean((Q-y)^2). CENTERED_GAP_ANCHORED = mean((((Q-mean(Q))-(y-mean(y)))/d)^2) + (mean(Q)-mean(y))^2.",
        "d = max(training-bank target standard deviation, 0.001, median corrected paired MC interval half-width in Q units). "
        "Anchor weight is 1.0; scales are fixed from training data only. Q outputs remain -J/100. "
        "A single-action bank has zero gap loss and retains its anchor.", "",
        "## Prespecified final primary held-out comparison", "",
        "| Critic | Resolved accuracy [95% project interval] | Regret J [95% project interval] | Achieved improvement J [95% project/scenario interval] |",
        "|---|---:|---:|---:|"]
    def fmt(row):
        if row["estimate"] is None:
            return "N/A"
        return f"{row['estimate']:.6g} [{row['lower']:.6g}, {row['upper']:.6g}]"
    for arm in data.ARMS:
        def row(metric):
            return next(r for r in summaries if r["update"] == settings["updates"] and r["role"] == "heldout"
                and r["bank"] == "sigma_0.1" and r["size_group"] == r["phase_group"] == "all" and r["critic"] == arm and r["metric"] == metric)
        lines.append(f"| {arm} | {fmt(row('accuracy'))} | {fmt(row('regret_j'))} | {fmt(nested[arm])} |")
    lines += ["", "## Interpretation and uncertainty", "",
        "Ranking excludes statistically unresolved and identical-schedule pairs; exact predicted ties receive half credit on resolved pairs. "
        "States without alternatives are retained in coverage and calibration diagnostics but excluded from primary selection metrics. "
        "Project summaries average states within each project, then weight projects equally; candidate pairs are not independent observations.",
        "The endpoint is update 10,000 in production. Intermediate curves are descriptive point estimates; final project intervals use paired "
        "stratified bootstrap resampling. Original simultaneous/planned-look MC intervals are preserved. "
        "Final achieved-improvement intervals additionally resample saved paired loss arrays with critic choices fixed.",
        "MC references are estimates. The previously inspected project is secondary only. This exploratory comparison uses one training seed "
        "and does not establish generalization to unseen duration families or improvement after actor learning.", "",
        "## Artifacts and cost", "",
        "`manifest.json`, `frozen_banks.pt`, bank inventory and `fit/normalization.json` preserve source identities, scenario seeds/hashes, "
        "fixed observations/controls, MC labels, scales, configuration and implementation version. Checkpoints retain both models, Adam states and sampling position.",
        "CSV files expose candidate values, fixed paired references, final pair errors, project contrasts, diversity, gradients and representation distances. "
        "HTML plots show calibration, ranking/regret curves, Q errors and the two training objectives.",
        f"Fitting elapsed this invocation: {fit_summary['seconds_this_invocation']:.3f} s. Peak RSS at fitting completion: {fit_summary['peak_rss_bytes']} bytes. "
        "New execution scenarios: 0; schedule constructions: 0; actor updates: 0."]
    if settings["smoke"]:
        lines += ["", "This is a validation-only smoke run using a deterministic project subset; it cannot establish scientific ranking success."]
    data.common.shared.publish(directory/"report.md", ("\n".join(lines)+"\n").encode("utf-8"))
    return {"conclusion": conclusion, "heldout_improvement_uncertainty": nested,
            "primary_checkpoint": settings["updates"], "primary_bank": "sigma_0.1"}
