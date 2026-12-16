"""Action-ranking evaluation with project clustering and paired MC references."""

from itertools import combinations
import json
from time import perf_counter

import numpy as np
import torch

from rl.critic import build_critic
from rl.duration_samplers import derive_seed
from rl.state_batching import batch_graph_states
from rl.training_checkpoint import _digest, _restore_state
from srl.critic_ranking_analysis import paired_interval
from srl import stage_b_common as common
from srl import stage_b_data as data


def load_losses(project_dir, reference, collection):
    parts = {key: [] for key in collection["schedules"]}
    for block in reference["blocks"]:
        with np.load(project_dir/"blocks"/block["loss_file"], allow_pickle=False) as arrays:
            for key in parts:
                parts[key].append(arrays[key])
    return {key: np.concatenate(value) for key, value in parts.items()}


def reference_state(state, collection, reference, losses):
    candidates = state["candidates"]
    pairs = []
    for i, j in combinations(range(len(candidates)), 2):
        left, right = candidates[i]["schedule_sha256"], candidates[j]["schedule_sha256"]
        ci = paired_interval(losses[left]-losses[right], comparisons=reference["family_comparisons"],
                             looks=reference["planned_looks"])
        exact = left == right
        pairs.append({"left": i, "right": j, "exact_tie": exact,
                      "resolved": not exact and (ci["lower"] > 0 or ci["upper"] < 0),
                      "delta_j": ci["mean"], "delta_j_se": ci["se"],
                      "delta_j_lower": ci["lower"], "delta_j_upper": ci["upper"]})
    return {"state_id": state["state_id"], "pairs": pairs}


def difference(pairs, i, j):
    if i == j:
        return {"mean": 0., "lower": 0., "upper": 0., "se": 0.}
    left, right = sorted((i, j))
    p = next(p for p in pairs if p["left"] == left and p["right"] == right)
    sign = 1 if i == left else -1
    return {"mean": sign*p["delta_j"], "se": p["delta_j_se"],
            "lower": p["delta_j_lower"] if sign == 1 else -p["delta_j_upper"],
            "upper": p["delta_j_upper"] if sign == 1 else -p["delta_j_lower"]}


@torch.no_grad()
def predict_state(model, collection, state, batch_size):
    observed = _restore_state(collection["states"][state["state_sha256"]])
    q, token_rows, pooled_rows = [], [], []
    captured = {}
    token_hook = model.worker_mlp.register_forward_pre_hook(lambda module, args: captured.update(tokens=args[0].detach().clone()))
    pool_hook = model.q_mlp.register_forward_pre_hook(lambda module, args: captured.update(pooled=args[0].detach().clone()))
    try:
        for start in range(0, len(state["candidates"]), batch_size):
            candidates = state["candidates"][start:start+batch_size]
            first_records = [collection["trajectories"][c["trajectory_id"]]["transitions"][0] for c in candidates]
            for candidate, row in zip(candidates, first_records):
                if row["state"] != state["state_sha256"] or row["action"].tolist() != candidate["action"]:
                    raise ValueError("Candidate encoding differs from its forced rollout transition")
                selected = row["action"].bool()
                assignments = list(zip(observed.pair_worker_ids[selected].tolist(), observed.pair_job_ids[selected].tolist()))
                if [list(pair) for pair in assignments] != candidate["assignments"] or row["buffers"][selected].tolist() != candidate["selected_buffers"]:
                    raise ValueError("Worker/job/buffer mapping differs from the candidate schedule")
            batch = batch_graph_states([observed]*len(candidates), actions=[r["action"] for r in first_records],
                                       buffers=[r["buffers"] for r in first_records])
            values = model(batch)
            if not torch.isfinite(values).all():
                raise ValueError("Nonfinite candidate predictions")
            q.extend(values.tolist())
            token_rows.extend(captured["tokens"].reshape(len(candidates), observed.n_workers, -1).numpy())
            pooled_rows.extend(captured["pooled"].numpy())
    finally:
        token_hook.remove()
        pool_hook.remove()
    return np.asarray(q), np.asarray(token_rows), np.asarray(pooled_rows)


def analyze_predictions(state, collection, reference, truth, q, arm, update):
    project = collection["project"]
    base = {"update": update, "critic": arm, "role": project["role"], "instance_id": project["instance_id"],
            "n_jobs": project["n_jobs"], "state_id": state["state_id"], "phase": state["phase"], "progress": state["progress"]}
    candidates = state["candidates"]
    labels = [reference["labels"][c["schedule_sha256"]] for c in candidates]
    j = np.array([label["J"] for label in labels])
    mc = -j/100.
    output = []
    for bank, draws in state["draw_ids"].items():
        ids = sorted({0, *draws})
        pairs = [p for p in truth["pairs"] if p["left"] in ids and p["right"] in ids]
        resolved = [p for p in pairs if p["resolved"]]
        credits = [(.5 if q[p["left"]] == q[p["right"]] else float((q[p["left"]]-q[p["right"]])*p["delta_j"] < 0)) for p in resolved]
        choice = max(ids, key=lambda i: (q[i], i == 0, -i))
        best = min(ids, key=lambda i: (j[i], i != 0, i))
        improvement = [difference(truth["pairs"], 0, i) for i in ids]
        regret = [difference(truth["pairs"], choice, i) for i in ids]
        achieved = difference(truth["pairs"], 0, choice)
        error = q[ids]-mc[ids]
        centered_error = (q[ids]-q[ids].mean())-(mc[ids]-mc[ids].mean())
        output.append({**base, "bank": bank, "n_candidates": len(ids), "n_scenarios": labels[0]["n_scenarios"],
            "resolved_pairs": len(resolved), "unresolved_pairs": sum(not p["resolved"] and not p["exact_tie"] for p in pairs),
            "exact_tie_pairs": sum(p["exact_tie"] for p in pairs), "correct_pair_credit": float(sum(credits)),
            "critic_tie_pairs": int(sum(q[p["left"]] == q[p["right"]] for p in resolved)),
            "pairwise_accuracy": float(np.mean(credits)) if credits else None,
            "critic_choice": int(choice), "mc_best": int(best), "regret_q": float((j[choice]-j[best])/100),
            "regret_q_lower": max(0., max(x["lower"] for x in regret)/100),
            "regret_q_upper": max(0., max(x["upper"] for x in regret)/100),
            "improvement_j": float(j[0]-j[best]), "improvement_j_lower": max(x["lower"] for x in improvement),
            "improvement_j_upper": max(x["upper"] for x in improvement),
            "achieved_improvement_j": achieved["mean"], "achieved_improvement_j_lower": achieved["lower"],
            "achieved_improvement_j_upper": achieved["upper"], "mc_rmse": float(np.sqrt(np.mean(error**2))),
            "mc_bias": float(error.mean()), "centered_rmse": float(np.sqrt(np.mean(centered_error**2))),
            "predicted_q_spread": float(np.ptp(q[ids])), "mc_q_spread": float(np.ptp(mc[ids])),
            "unique_perturbations": len(set(draws)), "default_reappearances": draws.count(0),
            "new_probe_alternatives": len(set(draws)-set(state["draw_ids"]["sigma_0.1"])-{0}) if bank == "sigma_0.2" else 0,
            "supported_available_improvement": max(x["lower"] for x in improvement) > 0})
    rows = []
    main = sorted({0, *state["draw_ids"]["sigma_0.1"]})
    probe = sorted({0, *state["draw_ids"].get("sigma_0.2", [])}) if "sigma_0.2" in state["draw_ids"] else []
    for i, (candidate, label) in enumerate(zip(candidates, labels)):
        delta = difference(truth["pairs"], i, 0)
        rows.append({**base, **candidate, "critic_q": float(q[i]), "mc_q": float(mc[i]),
                     "C": label["C"], "D": label["D"], "J": label["J"], "mc_q_se": label["mc_q_se"],
                     "n_scenarios": label["n_scenarios"], "q_error": float(q[i]-mc[i]),
                     "delta_default_j": delta["mean"], "delta_default_j_lower": delta["lower"], "delta_default_j_upper": delta["upper"],
                     "in_main": i in main, "in_probe": i in probe,
                     "centered_q_main": float(q[i]-q[main].mean()) if i in main else None,
                     "centered_mc_q_main": float(mc[i]-mc[main].mean()) if i in main else None,
                     "action_encoding_sha256": _digest({"action": candidate["action"], "assignments": candidate["assignments"],
                                                        "selected_buffers": candidate["selected_buffers"]})})
    return output, rows


def representation_pairs(state, truth, q, tokens, pooled, arm, update, project):
    rows = []
    for p in truth["pairs"]:
        i, j = p["left"], p["right"]
        different = state["candidates"][i]["action"] != state["candidates"][j]["action"]
        if not different:
            raise ValueError("Duplicate matching survived candidate deduplication")
        dq = float(q[i]-q[j])
        tolerance = 1e-6+1e-5*max(abs(q[i]), abs(q[j]))
        rows.append({"update": update, "critic": arm, "role": project["role"], "instance_id": project["instance_id"],
                     "n_jobs": project["n_jobs"], "state_id": state["state_id"], "phase": state["phase"],
                     "left": i, "right": j, "different_action_inputs": different,
                     "worker_token_max_abs_delta": float(np.max(np.abs(tokens[i]-tokens[j]))),
                     "pooled_feature_max_abs_delta": float(np.max(np.abs(pooled[i]-pooled[j]))),
                     "critic_delta_q": dq, "nearly_identical_q": bool(abs(dq) <= tolerance),
                     "in_main": i in {0, *state["draw_ids"]["sigma_0.1"]} and j in {0, *state["draw_ids"]["sigma_0.1"]},
                     "resolved_mc_difference": p["resolved"], "delta_j": p["delta_j"],
                     "delta_j_lower": p["delta_j_lower"], "delta_j_upper": p["delta_j_upper"]})
    return rows


def project_metrics(state_rows):
    groups = {}
    for row in state_rows:
        for size in ("all", str(row["n_jobs"])):
            for phase in ("all", row["phase"]):
                key = (row["update"], row["critic"], row["role"], row["bank"], size, phase, row["instance_id"])
                groups.setdefault(key, []).append(row)
    result = []
    for key, rows in sorted(groups.items()):
        update, arm, role, bank, size, phase, project_id = key
        accuracy = [r["pairwise_accuracy"] for r in rows if r["pairwise_accuracy"] is not None]
        result.append({"update": update, "critic": arm, "role": role, "bank": bank, "size_group": size,
                       "phase_group": phase, "instance_id": project_id, "n_jobs": rows[0]["n_jobs"], "states": len(rows),
                       "accuracy": float(np.mean(accuracy)) if accuracy else None,
                       "regret_q": float(np.mean([r["regret_q"] for r in rows])),
                       "improvement_j": float(np.mean([r["improvement_j"] for r in rows])),
                       "achieved_improvement_j": float(np.mean([r["achieved_improvement_j"] for r in rows])),
                       "mc_rmse": float(np.sqrt(np.mean([r["mc_rmse"]**2 for r in rows]))),
                       "mc_bias": float(np.mean([r["mc_bias"] for r in rows])),
                       "centered_rmse": float(np.sqrt(np.mean([r["centered_rmse"]**2 for r in rows]))),
                       "resolved_pairs": sum(r["resolved_pairs"] for r in rows),
                       "unresolved_pairs": sum(r["unresolved_pairs"] for r in rows),
                       "exact_tie_pairs": sum(r["exact_tie_pairs"] for r in rows)})
    return result


def project_bootstrap(rows, replicates, seed):
    """Resample projects within sizes; all states/pairs stay in their cluster."""
    groups = {}
    for row in rows:
        key = (row["update"], row["role"], row["bank"], row["size_group"], row["phase_group"])
        groups.setdefault(key, {}).setdefault(row["instance_id"], {})[row["critic"]] = row
    metrics = ("accuracy", "regret_q", "improvement_j", "achieved_improvement_j", "mc_rmse", "mc_bias", "centered_rmse")
    summaries, contrasts = [], []
    for group, projects in sorted(groups.items()):
        update, role, bank, size, phase = group
        for metric in metrics:
            valid = {p: arms for p, arms in projects.items() if set(arms) == set(common.ARMS)
                     and all(arms[arm][metric] is not None for arm in common.ARMS)}
            base = {"update": update, "role": role, "bank": bank, "size_group": size, "phase_group": phase,
                    "metric": metric, "projects": len(valid), "total_projects": len(projects)}
            if not valid:
                for arm in common.ARMS:
                    summaries.append({**base, "critic": arm, "estimate": None, "lower": None, "upper": None})
                contrasts.append({**base, "contrast": "MC_minus_TD3", "estimate": None, "lower": None, "upper": None})
                continue
            ids = sorted(valid)
            values = np.array([[valid[p][arm][metric] for arm in common.ARMS] for p in ids])
            rng = np.random.default_rng(derive_seed(seed, "stage-b-project-bootstrap", role, bank, size, phase, metric))
            boot = np.zeros((replicates, 2), dtype=np.float64)
            for n_jobs in sorted({valid[p]["TD3"]["n_jobs"] for p in ids}):
                positions = [i for i, p in enumerate(ids) if valid[p]["TD3"]["n_jobs"] == n_jobs]
                sampled = rng.integers(0, len(positions), size=(replicates, len(positions)))
                boot += values[np.asarray(positions)[sampled]].sum(axis=1)/len(ids)
            mean = values.mean(axis=0)
            low, high = np.quantile(boot, [.025, .975], axis=0)
            for i, arm in enumerate(common.ARMS):
                summaries.append({**base, "critic": arm, "estimate": float(mean[i]), "lower": float(low[i]), "upper": float(high[i])})
            delta = boot[:, 1]-boot[:, 0]
            interval = np.quantile(delta, [.025, .975])
            contrasts.append({**base, "contrast": "MC_minus_TD3", "estimate": float(mean[1]-mean[0]),
                              "lower": float(interval[0]), "upper": float(interval[1])})
    return summaries, contrasts


def nested_improvement_bootstrap(project_vectors, replicates, seed):
    """Final fixed choices; one paired scenario resample per project copy and arm pair."""
    ids = sorted(project_vectors)
    if not ids:
        raise ValueError("No held-out project vectors for achieved-improvement uncertainty")
    strata = [[p for p in ids if project_vectors[p]["n_jobs"] == size]
              for size in sorted({project_vectors[p]["n_jobs"] for p in ids})]
    rng = np.random.default_rng(derive_seed(seed, "stage-b-final-nested-improvement"))
    estimates = np.array([project_vectors[p]["values"].mean(axis=0) for p in ids]).mean(axis=0)
    draws = np.empty((replicates, 2), dtype=np.float64)
    for draw in range(replicates):
        values = []
        for stratum in strata:
            for index in rng.integers(0, len(stratum), size=len(stratum)):
                sample = project_vectors[stratum[int(index)]]["values"]
                rows = rng.integers(0, len(sample), size=len(sample))
                values.append(sample[rows].mean(axis=0))
        draws[draw] = np.asarray(values).mean(axis=0)
    result = {"method": "stratified-project-and-paired-scenario-percentile-bootstrap", "replicates": replicates,
              "projects": len(ids), "confidence": .95, "choices_fixed_before_scenario_resampling": True}
    for i, arm in enumerate(common.ARMS):
        low, high = np.quantile(draws[:, i], [.025, .975])
        result[arm] = {"estimate": float(estimates[i]), "lower": float(low), "upper": float(high)}
    low, high = np.quantile(draws[:, 1]-draws[:, 0], [.025, .975])
    result["MC_minus_TD3"] = {"estimate": float(estimates[1]-estimates[0]), "lower": float(low), "upper": float(high)}
    return result


def conclusions(summaries, nested, final_update, smoke):
    primary = [r for r in summaries if r["update"] == final_update and r["role"] == "heldout"
               and r["bank"] == "sigma_0.1" and r["size_group"] == r["phase_group"] == "all"]
    result, messages = {}, []
    for arm in common.ARMS:
        accuracy = next(r for r in primary if r["critic"] == arm and r["metric"] == "accuracy")
        ranking = accuracy["lower"] is not None and accuracy["lower"] > .5
        improvement = nested[arm]["lower"] > 0
        result[arm] = {"ranking_supported": ranking, "positive_selection_supported": improvement,
                       "useful_signal": bool(ranking and improvement and not smoke),
                       "accuracy": accuracy, "achieved_improvement_j": nested[arm]}
        messages.append(f"{arm}: resolved-pair ranking above chance={ranking}; positive achieved improvement={improvement}.")
    if smoke:
        messages.insert(0, "Validation-only smoke run: these estimates are not scientific evidence.")
    elif result["MC"]["useful_signal"] and nested["MC_minus_TD3"]["lower"] > 0:
        messages.append("MC provides useful signal and supported greater achieved improvement than TD3; prioritize MC supervision.")
    elif result["TD3"]["useful_signal"] and nested["MC_minus_TD3"]["upper"] < 0:
        messages.append("TD3 provides useful signal and supported greater achieved improvement than MC; three-step bootstrapping is promising.")
    elif all(result[a]["useful_signal"] for a in common.ARMS):
        messages.append("Both provide useful signal; the paired improvement comparison does not establish a preferred critic.")
    elif any(result[a]["useful_signal"] for a in common.ARMS):
        messages.append("Only one critic meets both exploratory usefulness criteria; inspect paired accuracy/regret comparisons before claiming superiority.")
    else:
        messages.append("Useful ranking-and-improvement signal is not established. Inspect candidate headroom, unresolved coverage, centered errors and action-encoding diagnostics before choosing the next intervention.")
    messages.append("The final update is prespecified. Training-project results are in-sample; historical one-step TD is contextual, not a matched baseline.")
    messages.append("Intervals are approximate and exploratory with few project clusters; conclusions do not establish generalization to unseen duration families or performance after actor updates.")
    return {"arms": result, "messages": messages}


def plot_files(directory, summaries, final_candidates):
    from plotly import graph_objects as go
    from plotly.subplots import make_subplots
    ranking = make_subplots(rows=2, cols=3, subplot_titles=("Resolved-pair accuracy", "Top-choice Q regret", "Available improvement J",
                                                          "Achieved improvement J", "Raw Q RMSE", "Within-state centered RMSE"))
    metrics = ("accuracy", "regret_q", "improvement_j", "achieved_improvement_j", "mc_rmse", "centered_rmse")
    for role in ("train", "heldout"):
        for arm in common.ARMS:
            for position, metric in enumerate(metrics):
                rows = [r for r in summaries if r["role"] == role and r["critic"] == arm and r["bank"] == "sigma_0.1"
                        and r["size_group"] == r["phase_group"] == "all" and r["metric"] == metric and r["estimate"] is not None]
                rows.sort(key=lambda r: r["update"])
                ranking.add_trace(go.Scatter(x=[r["update"] for r in rows], y=[r["estimate"] for r in rows],
                    error_y={"type": "data", "symmetric": False, "array": [max(0., r["upper"]-r["estimate"]) for r in rows],
                             "arrayminus": [max(0., r["estimate"]-r["lower"]) for r in rows]},
                    name=f"{arm} {role}", legendgroup=f"{arm}-{role}", showlegend=position == 0,
                    line={"dash": "dot" if role == "train" else "solid"}), row=position//3+1, col=position%3+1)
    ranking.update_layout(title="Stage B: project-macro metrics; train is in-sample", height=850)
    ranking.update_xaxes(title_text="Optimizer updates per critic")
    scatter = make_subplots(rows=1, cols=2, subplot_titles=("Raw Q", "Within-state mean-centered Q"))
    errors = make_subplots(rows=2, cols=3, subplot_titles=[f"{size} jobs / {phase}" for size in (32, 62) for phase in common.PHASES])
    for arm in common.ARMS:
        rows = [r for r in final_candidates if r["critic"] == arm and r["in_main"]]
        for col, xkey, ykey in ((1, "critic_q", "mc_q"), (2, "centered_q_main", "centered_mc_q_main")):
            scatter.add_trace(go.Scatter(x=[r[xkey] for r in rows], y=[r[ykey] for r in rows], mode="markers", name=arm,
                                        legendgroup=arm, showlegend=col == 1, text=[r["state_id"] for r in rows]), row=1, col=col)
        for i, size in enumerate((32, 62)):
            for j, phase in enumerate(common.PHASES):
                errors.add_trace(go.Box(y=[r["q_error"] for r in rows if r["n_jobs"] == size and r["phase"] == phase],
                                        name=arm, legendgroup=arm, showlegend=i == j == 0), row=i+1, col=j+1)
    scatter.update_xaxes(title_text="Predicted Q")
    scatter.update_yaxes(title_text="MC-estimated Q")
    scatter.update_layout(title="Final prespecified checkpoint: held-out sigma=0.1 candidates")
    errors.update_layout(title="Final held-out Q errors by size and construction phase", height=750)
    progress = [common.shared.read_artifact(p) for p in sorted((directory/"training"/"progress").glob("*.json"))]
    training = make_subplots(rows=1, cols=2, subplot_titles=("Common MC error on fixed training audit examples", "Own learning-target MSE"))
    for arm in common.ARMS:
        for col, metric in ((1, "mc_rmse"), (2, "own_target_mse")):
            training.add_trace(go.Scatter(x=[p["update"] for p in progress],
                y=[next(r[metric] for r in p["metrics"] if r["critic"] == arm) for p in progress],
                name=arm, legendgroup=arm, showlegend=col == 1), row=1, col=col)
    training.update_layout(title="Matched fitting; own losses use different supervision targets")
    return {name: figure.to_html(full_html=True, include_plotlyjs=True, div_id=div) for name, figure, div in (
        ("ranking_curves.html", ranking, "stage-b-ranking"), ("q_scatter.html", scatter, "stage-b-scatter"),
        ("q_errors_by_phase_size.html", errors, "stage-b-errors"), ("training_curves.html", training, "stage-b-training"))}


def report_text(identity, outcome, nested, summaries, cost, representation):
    settings = identity["settings"]
    lines = ["# Stage B — TD3 versus MC for COAML action ranking", "",
             "VALIDATION-ONLY SMOKE; NOT SCIENTIFIC EVIDENCE." if settings["smoke"] else
             "Exploratory critic diagnostic on original training topologies, held out only from Stage B critic fitting.", "",
             f"Original actor: `{identity['checkpoint_path']}` (SHA-256 `{identity['checkpoint_sha256']}`).",
             f"Config SHA-256: `{identity['config_sha256']}`. Full split, model/data/source hashes and environment: `manifest.json`.", "",
             f"{identity['state_counts']['train']} training states; {identity['state_counts']['heldout']} held-out states; "
             f"{settings['updates']} updates per critic; critic seed {identity['config']['critic_seed']}.",
             "Both critics start from identical fresh weights with independent fresh Adam states. Sigma=0.2 is diagnostic-only. "
             "Half each batch is forced decisions, half continuation, with equal project sizes and balanced phase exposure.",
             "TD3 targets are computed without gradients; the target weights receive Polyak averaging with rate 0.005 after every online optimizer step. "
             "MC has no target network. The original actor and buffer checkpoint are unchanged.", "",
             "## Final prespecified checkpoint", "",
             "| Critic | Project-macro resolved-pair accuracy (95% cluster interval) | Achieved improvement J (95% nested interval) | Useful signal |",
             "|---|---|---|---|"]
    for arm in common.ARMS:
        result = outcome["arms"][arm]
        accuracy, improvement = result["accuracy"], nested[arm]
        formatted = "unresolved" if accuracy["estimate"] is None else f"{accuracy['estimate']:.4f} [{accuracy['lower']:.4f}, {accuracy['upper']:.4f}]"
        lines.append(f"| {arm} | {formatted} | {improvement['estimate']:.6g} [{improvement['lower']:.6g}, {improvement['upper']:.6g}] | {result['useful_signal']} |")
    lines += ["", "## Interpretation", "", *[f"- {message}" for message in outcome["messages"]], "",
              "## Uncertainty and boundaries", "",
              "MC references use common joint scenarios within a project and independent Stage B streams. Paired-t intervals "
              "are simultaneous across each project's main/probe candidate pairs and corrected for four planned looks "
              "(one in smoke/training references). Refinement ignores critic predictions. References are reused across checkpoints.",
              "Accuracy excludes unresolved and identical-schedule pairs; exact critic ties receive half credit. "
              "Its cluster intervals condition on resolved reference comparisons. Project-bootstrap resamples retain all states/pairs together "
              "and are stratified by project size. Final achieved-improvement intervals additionally resample shared scenario rows. "
              "Positive I and observed MC-best regret are candidate-bank estimates, with simultaneous paired bounds; MC-best selection is not exact oracle knowledge.",
              "The final checkpoint is primary; earlier curves do not select weights. No actor adaptation, new duration family, "
              "reserved test split or 80/10/10 study is evaluated.", "", "## Action representation", "",
              f"Initial/final pair audits: {representation['pairs']} rows; {representation['resolved_near_q_ties']} resolved MC differences "
              "have nearly identical Q predictions. Individual effects, worker-token and pooled-feature changes appear in `representation_pairs.csv`. "
              "Worker symmetries can legitimately produce equal encodings; no architecture was changed.", "", "## Computational cost", "", "```json",
              json.dumps(cost, indent=2), "```", "", "## Outputs", "",
              "`state_metrics.csv`, `project_metrics.csv`, `summary_metrics.csv`, `paired_critic_comparisons.csv`, "
              "`candidate_q.csv`, `mc_pair_references.csv`, `representation_pairs.csv`, `candidate_diversity.csv`, "
              "and standalone HTML plots contain the underlying comparisons. Training curves, batch exposure and optimizer diagnostics "
              "are under `training/`; immutable scenario banks, per-scenario losses, full suffixes and reconstruction prefixes are under `dataset/`."]
    return "\n".join(lines)+"\n"


def evaluate(directory, identity, config, *, resume=False):
    tick = perf_counter()
    destination = directory/"evaluation"
    common.verify_index(directory/"dataset")
    common.verify_index(directory/"training")
    if (destination/"artifact_index.json").exists():
        if not resume:
            raise FileExistsError("Evaluation is complete; use --resume to verify it")
        return common.verify_index(destination)
    if destination.exists() and not resume:
        raise FileExistsError("Partial evaluation exists; use --resume")
    settings = identity["settings"]
    updates = list(range(0, settings["updates"]+1, settings["evaluate_every"]))
    models = {}
    for update in updates:
        checkpoint = common.read_tensors(directory/"training"/"checkpoints"/f"update_{update:06d}.pt")
        if checkpoint["update"] != update or checkpoint["completed_updates"] != {"TD3": update, "MC": update}:
            raise ValueError("Incomplete or incorrectly indexed matched critic checkpoint")
        models[update] = {}
        for arm in common.ARMS:
            model = build_critic(config.critic_seed, "cpu")
            model.load_state_dict(checkpoint[arm], strict=True)
            models[update][arm] = model.eval().requires_grad_(False)
    all_metrics, reference_rows, diversity, paths, nested_vectors = [], [], [], [], {}
    final_candidates = []
    representation_count = resolved_ties = 0
    for project in identity["projects"]:
        project_dir = directory/"dataset"/"projects"/project["instance_id"]
        collection = common.read_tensors(project_dir/"collection.pt")
        reference = common.shared.read_artifact(project_dir/"reference.json")
        losses = load_losses(project_dir, reference, collection)
        truths = {s["state_id"]: reference_state(s, collection, reference, losses) for s in collection["selected_states"]}
        for state in collection["selected_states"]:
            for row in truths[state["state_id"]]["pairs"]:
                reference_rows.append({"instance_id": project["instance_id"], "role": project["role"], "n_jobs": project["n_jobs"],
                                       "state_id": state["state_id"], "phase": state["phase"],
                                       "n_scenarios": reference["scenario_count"], "family_comparisons": reference["family_comparisons"],
                                       "planned_looks": reference["planned_looks"], **row})
            for bank, draws in state["draw_ids"].items():
                diversity.append({"instance_id": project["instance_id"], "role": project["role"], "n_jobs": project["n_jobs"],
                                  "state_id": state["state_id"], "phase": state["phase"], "bank": bank,
                                  "draws": len(draws), "unique_perturbations": len(set(draws)),
                                  "distinct_alternatives": len(set(draws)-{0}), "default_reappearances": draws.count(0),
                                  "cardinalities": [state["candidates"][i]["cardinality"] for i in draws],
                                  "default_cardinality": state["candidates"][0]["cardinality"],
                                  "new_probe_alternatives": len(set(draws)-set(state["draw_ids"]["sigma_0.1"])-{0}) if bank == "sigma_0.2" else 0})
        for update in updates:
            shard_path = destination/"projects"/project["instance_id"]/f"update_{update:06d}.json"
            if shard_path.exists():
                shard = common.shared.read_artifact(shard_path)
                if not resume or shard["project"] != project or shard["update"] != update:
                    raise ValueError("Evaluation shard already exists or belongs to another case")
            else:
                metrics, candidates, representations = [], [], []
                for state in collection["selected_states"]:
                    truth = truths[state["state_id"]]
                    for arm, model in models[update].items():
                        q, tokens, pooled = predict_state(model, collection, state, settings["batch_size"])
                        state_metrics, candidate_rows = analyze_predictions(state, collection, reference, truth, q, arm, update)
                        metrics.extend(state_metrics)
                        candidates.extend(candidate_rows)
                        if update in (0, settings["updates"]):
                            representations.extend(representation_pairs(state, truth, q, tokens, pooled, arm, update, project))
                shard = {"project": project, "update": update, "metrics": metrics,
                         "candidates": candidates, "representation": representations}
                common.shared.save_artifact(shard_path, shard)
            paths.append(shard_path)
            all_metrics.extend(shard["metrics"])
            representation_count += len(shard["representation"])
            resolved_ties += sum(r["resolved_mc_difference"] and r["nearly_identical_q"] for r in shard["representation"])
            if update == settings["updates"] and project["role"] == "heldout":
                final_candidates.extend(shard["candidates"])
                vectors = []
                for state in collection["selected_states"]:
                    default = losses[state["candidates"][0]["schedule_sha256"]]
                    values = []
                    for arm in common.ARMS:
                        choice = next(r["critic_choice"] for r in shard["metrics"] if r["state_id"] == state["state_id"]
                                      and r["critic"] == arm and r["bank"] == "sigma_0.1")
                        values.append(default-losses[state["candidates"][choice]["schedule_sha256"]])
                    vectors.append(np.stack(values, axis=1))
                nested_vectors[project["instance_id"]] = {"n_jobs": project["n_jobs"], "values": np.mean(vectors, axis=0)}
        print(json.dumps({"event": "stage_b_project_evaluated", "instance_id": project["instance_id"],
                          "role": project["role"], "checkpoints": len(updates)}), flush=True)
    projects = project_metrics(all_metrics)
    summaries, contrasts = project_bootstrap(projects, settings["bootstrap_replicates"], config.master_seed)
    nested = nested_improvement_bootstrap(nested_vectors, settings["nested_bootstrap_replicates"], config.master_seed)
    outcome = conclusions(summaries, nested, settings["updates"], settings["smoke"])
    for name, rows in (("state_metrics.csv", all_metrics), ("project_metrics.csv", projects),
                       ("summary_metrics.csv", summaries), ("paired_critic_comparisons.csv", contrasts),
                       ("mc_pair_references.csv", reference_rows), ("candidate_diversity.csv", diversity)):
        common.save_csv(destination/name, rows)

    def shard_rows(key):
        for path in paths:
            yield from common.shared.read_artifact(path)[key]

    common.save_csv(destination/"candidate_q.csv", shard_rows("candidates"))
    common.save_csv(destination/"representation_pairs.csv", shard_rows("representation"))
    common.shared.save_artifact(destination/"nested_improvement_intervals.json", nested)
    for name, html in plot_files(directory, summaries, final_candidates).items():
        common.shared.publish(destination/name, html.encode("utf-8"))
    prepared = common.shared.read_artifact(directory/"dataset"/"summary.json")
    training = common.shared.read_artifact(directory/"training"/"summary.json")
    cost = {"logical_scenario_schedule_evaluations": sum(p["logical_scenario_schedule_evaluations"] for p in prepared["projects"]),
            "right_shift_scenario_schedule_evaluations_including_parity_validation": sum(p["right_shift_scenario_schedule_evaluations"] for p in prepared["projects"]),
            "schedule_construction_calls": sum(p["calls"]["baseline_constructions"]+p["calls"]["counterfactual_completions"]+
                                               p["schedule_reconstruction_calls"] for p in prepared["projects"]),
            "construction_step_calls": sum(p["calls"]["baseline_step_calls"]+p["calls"]["prefix_step_calls"]+
                                             p["calls"]["suffix_step_calls"]+p["reconstruction_step_calls"] for p in prepared["projects"]),
            "collection_seconds": sum(p["collection_seconds"] for p in prepared["projects"]),
            "reference_seconds": sum(p["reference_seconds"] for p in prepared["projects"]),
            "preparation_seconds_this_invocation": prepared["seconds_this_invocation"],
            "training_seconds_this_invocation": training["seconds_this_invocation"],
            "optimizer_seconds": training["optimizer_seconds"], "optimizer_updates": training["completed_updates"],
            "evaluation_seconds": perf_counter()-tick, "peak_rss_bytes_this_process": common.peak_rss_bytes(),
            "preparation_peak_rss_bytes": prepared["peak_rss_bytes"],
            "training_peak_rss_bytes": training["peak_rss_bytes"], "new_scenarios_during_evaluation": 0}
    representation = {"pairs": representation_count, "resolved_near_q_ties": int(resolved_ties)}
    summary = {"version": common.VERSION, "valid": True, "complete": True, "smoke": settings["smoke"],
               "outcomes": outcome, "nested_improvement": nested, "cost": cost, "representation": representation,
               "primary_update": settings["updates"], "primary_bank": "sigma_0.1", "actor_updates": 0,
               "full_study_authorized": False, "actor_fine_tuning_authorized": False}
    common.shared.publish(directory/"report.md", report_text(identity, outcome, nested, summaries, cost, representation).encode("utf-8"))
    common.shared.save_artifact(destination/"summary.json", summary)
    common.shared.save_artifact(destination/"artifact_index.json", {"files": common.file_index(destination)})
    return summary
