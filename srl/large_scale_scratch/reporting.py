"""Validation-only paired comparisons; all writes stay inside the scratch run."""

import json
from pathlib import Path

import numpy as np

from rl.graph_dataset import PROJECT_ROOT
from rl.duration_samplers import derive_seed
from srl.large_scale_coaml.evaluation import cluster_summary
from srl.large_scale_scratch.common import (
    digest_json, file_hash, publish_json, read_tensors, save_csv,
)


def load_run(directory, *, source=False):
    directory = Path(directory)
    if (directory/"result.json").exists():
        state = json.loads((directory/"result.json").read_bytes())
    else:
        checkpoints = list((directory/"checkpoints").glob("*.pt"))
        if not checkpoints:
            return {}, [], []
        checkpoint = max(checkpoints, key=lambda p: p.stat().st_mtime_ns)
        if source:
            from srl.large_scale_coaml.common import read_tensors as reader
        else:
            reader = read_tensors
        state = reader(checkpoint)
    progress = [json.loads((directory/p).read_bytes()) for _, p in
        sorted(state.get("progress_files", {}).items(), key=lambda x: int(x[0]))]
    validation = [json.loads((directory/p).read_bytes()) for _, p in
        sorted(state.get("validation_files", {}).items(), key=lambda x: int(x[0]))]
    return state, progress, validation


def pair_rows(rows, reference):
    lookup = {r["instance_id"]: r for r in reference}
    if set(lookup) != {r["instance_id"] for r in rows}:
        raise ValueError("Comparison validation projects differ")
    paired = []
    for row in rows:
        ref = lookup[row["instance_id"]]
        if any(row[k] != ref[k] for k in ("n_jobs", "scenario_bank_sha256", "n_scenarios")):
            raise ValueError("Comparison validation scenarios are not paired")
        paired.append({**row, "baseline_J": ref["J"], "delta_J": row["J"]-ref["J"]})
    return paired


def flat_csv(path, rows):
    if rows:
        keys = sorted({k for row in rows for k in row})
        save_csv(path, [{k: row.get(k) for k in keys} for row in rows])


def training_report(directory, *, include_context=True):
    """Report paired local baselines; optionally include production trial context."""
    directory = Path(directory)
    state, progress, validations = load_run(directory)
    if not validations:
        raise ValueError("No durable scratch validation records yet")
    initial = next(v for v in validations if v["episode"] == 0)
    coaml = [{**r, "J": r["baseline_J"], "C": state["baseline"][r["instance_id"]]["C"],
              "D": state["baseline"][r["instance_id"]]["D"]} for r in initial["rows"]] if "baseline" in state else []
    # Completed results retain validation rows; reconstruct C/D from the durable
    # episode-zero checkpoint if necessary, without creating new scenarios.
    if not coaml:
        first_checkpoint = min((directory/"checkpoints").glob("*.pt"), key=lambda p: p.stat().st_mtime_ns)
        baseline = read_tensors(first_checkpoint)["baseline"]
        coaml = [{**r, "J": r["baseline_J"], "C": baseline[r["instance_id"]]["C"],
                  "D": baseline[r["instance_id"]]["D"]} for r in initial["rows"]]
    by_episode = {v["episode"]: v for v in validations}
    selected = by_episode[state["best"]["episode"]]
    latest = validations[-1]
    policies = {"scratch_initial": initial["rows"], "scratch_selected": selected["rows"],
        "scratch_final" if state.get("status") == "complete" else "scratch_latest": latest["rows"]}
    comparisons, comparison_sources = {}, {}
    comparison_dir = state.get("run_identity", {}).get("comparison_directory")
    if include_context and comparison_dir:
        source_root = PROJECT_ROOT/comparison_dir/"trials"
        for trial in sorted(source_root.glob("*")):
            if not trial.is_dir():
                continue
            # Context uses completed runs; D seed0 learning curves can be partial.
            if trial.name != "D_seed0" and not (trial/"result.json").exists():
                continue
            old, _, old_validation = load_run(trial, source=True)
            if not old_validation:
                continue
            if old["dataset"]["selection_sha256"] != state["dataset"]["selection_sha256"]:
                raise ValueError("Contextual run uses another project selection")
            pair_rows(old_validation[0]["rows"], initial["rows"])
            old_by_episode = {v["episode"]: v for v in old_validation}
            if old.get("status") == "complete":
                policies[f"{trial.name}_selected"] = old_by_episode[old["best"]["episode"]]["rows"]
                policies[f"{trial.name}_final"] = old_validation[-1]["rows"]
            if trial.name == "D_seed0":
                comparisons[trial.name] = old_validation
            comparison_sources[trial.name] = {"status": old.get("status", "partial"),
                "last_validation_episode": old_validation[-1]["episode"],
                "validation_sha256": digest_json(old_validation)}
    identity = {"state": digest_json(state), "progress": digest_json(progress),
        "validation": digest_json(validations), "comparison_sources": comparison_sources,
        "report_code_sha256": file_hash(__file__), "include_context": include_context}
    output = directory/"reports"/digest_json(identity)[:12]
    output.mkdir(parents=True, exist_ok=True)
    critic = [{"episode": p["episode"]["episode"], **r} for p in progress for r in p["critic"]]
    actor = [{"episode": p["episode"]["episode"], **r} for p in progress for r in p["actor"]]
    diagnostic = [{"episode": v["episode"], **r} for v in validations for r in v["critic_diagnostics"]]
    flat_csv(output/"training_episodes.csv", [p["episode"] for p in progress])
    flat_csv(output/"critic_updates.csv", critic)
    flat_csv(output/"actor_updates.csv", actor)
    flat_csv(output/"critic_diagnostics.csv", diagnostic)
    flat_csv(output/"validation_projects.csv", [{"episode": v["episode"], **r} for v in validations for r in v["rows"]])
    flat_csv(output/"comparison_projects.csv", [{"policy": name, **r} for name, rows in policies.items() for r in pair_rows(rows, coaml)])
    replicates = state["config"]["bootstrap_replicates"]
    summaries = {}
    summary_rows = []
    for name, rows in policies.items():
        summaries[name] = {}
        references = {"COAML": coaml, "random_initial": initial["rows"]}
        if "D_seed0_selected" in policies and name.startswith("scratch_"):
            references["pretrained_D_seed0_selected"] = policies["D_seed0_selected"]
        for reference_name, reference_rows in references.items():
            metrics = cluster_summary(pair_rows(rows, reference_rows), replicates,
                derive_seed(0, "scratch-report", name, reference_name))
            summaries[name][reference_name] = metrics
            summary_rows.extend({"policy": name, "reference": reference_name, "size": size, **m} for size, m in metrics.items())
    flat_csv(output/"paired_summary.csv", summary_rows)
    recent = [v for v in validations if v["episode"] >= latest["episode"]-500]
    slope = float(np.polyfit([v["episode"] for v in recent], [v["mean_J"] for v in recent], 1)[0]) if len(recent) > 1 else None
    summary = {"status": state.get("status", "partial"), "actor_init": "scratch", "seed": 0,
        "selected_episode": selected["episode"], "last_episode": latest["episode"], "summaries": summaries,
        "recent_J_slope_per_episode": slope,
        "latest_minus_selected_J": latest["mean_J"]-selected["mean_J"],
        "mean_COAML_crossing_observed": any(v["mean_delta_J"] <= 0 for v in validations),
        "comparison_sources": comparison_sources, "include_context": include_context,
        "pretrained_D_seed0_available": "D_seed0" in comparisons,
        "first_actor_update": state.get("first_actor_update"),
        "critic_updates": state.get("critic_updates"), "actor_updates": state.get("actor_updates"),
        "compute": state.get("compute"), "peak_rss_bytes": state.get("peak_rss_bytes"),
        "peak_cuda_allocated_bytes": state.get("peak_cuda_allocated_bytes"),
        "critic_clipping_fraction": float(np.mean([r["clipped"] for r in critic])) if critic else None,
        "actor_clipping_fraction": float(np.mean([r["grad_norm"] > 1 for r in actor])) if actor else None,
        "test_scenarios_opened": False, "identity": identity,
        "interval_limitation": "One-seed validation diagnostic; project-cluster intervals do not remove checkpoint-selection optimism or measure seed variation."}
    publish_json(output/"summary.json", summary)
    from plotly.subplots import make_subplots
    import plotly.graph_objects as go
    fig = make_subplots(rows=4, cols=2, subplot_titles=("Validation J", "Validation C and D",
        "Actor pre-clipping gradient norm", "Matching diversity", "Critic losses", "Resolved-pair ranking",
        "Actor drift from random initialization", "Reward telescoping error"))
    for label, values in [("scratch", validations), *comparisons.items()]:
        x = [v["episode"] for v in values]
        fig.add_trace(go.Scatter(x=x, y=[v["mean_J"] for v in values], name=label+" J"), row=1, col=1)
        for metric in ("mean_C", "mean_D"):
            fig.add_trace(go.Scatter(x=x, y=[v[metric] for v in values], name=label+" "+metric), row=1, col=2)
    for label, rows in (("frozen COAML", coaml), ("random initial", initial["rows"])):
        for metric, row, col in (("J", 1, 1), ("C", 1, 2), ("D", 1, 2)):
            value = float(np.mean([r[metric] for r in rows]))
            fig.add_trace(go.Scatter(x=[0, max(2000, latest["episode"])], y=[value, value],
                name=label+" "+metric, line={"dash": "dash"}), row=row, col=col)
    for metric, row, col in (("grad_norm", 2, 1), ("mean_unique_candidates", 2, 2)):
        fig.add_trace(go.Scatter(x=[r["episode"] for r in actor], y=[r[metric] for r in actor], name=metric), row=row, col=col)
    for metric in ("td3_loss", "anchor_loss", "weighted_gap_loss"):
        fig.add_trace(go.Scatter(x=[r["episode"] for r in critic], y=[r[metric] for r in critic], name=metric), row=3, col=1)
    for role in sorted({r["role"] for r in diagnostic}):
        chosen = [r for r in diagnostic if r["role"] == role and r["ranking_accuracy"] is not None]
        fig.add_trace(go.Scatter(x=[r["episode"] for r in chosen], y=[r["ranking_accuracy"] for r in chosen],
            mode="markers", name=role+" ranking"), row=3, col=2)
    for metric, row, col in (("relative_parameter_l2", 4, 1), ("telescoping_error", 4, 2)):
        fig.add_trace(go.Scatter(x=[p["episode"]["episode"] for p in progress],
            y=[p["episode"][metric] for p in progress], name=metric), row=row, col=col)
    fig.update_layout(height=1400, title="Scratch SRL seed0: paired validation diagnostic")
    fig.write_html(output/"training_curves.html", include_plotlyjs=True, div_id="scratch200")
    lines = ["# Scratch SRL: seed-zero diagnostic", "", f"Status: {summary['status']}; latest episode: {latest['episode']}; selected episode: {selected['episode']}.", "",
        "Lower J is better. All comparisons use paired validation projects/scenarios; reserved tests remain unopened.", "",
        "| Policy | Mean J | C | D | Delta J vs COAML | Paired project 95% interval |", "|---|---:|---:|---:|---:|---|"]
    for name, references in summaries.items():
        m = references["COAML"]["all"]
        lines.append(f"| {name} | {m['mean_J']:.5f} | {m['mean_C']:.5f} | {m['mean_D']:.5f} | {m['mean_delta_J']:.5f} | {m['delta_J_CI95']} |")
    lines += ["", f"Recent J slope per episode: {slope}. Latest minus selected J: {summary['latest_minus_selected_J']:.6f}.", "",
        "Inspect improvement from random initialization, the remaining COAML gap, the recent slope, clipping, flat-Q skips and matching diversity together. A mean crossing is descriptive; overlapping intervals do not establish equivalence.", "",
        "Poor progress after passing integrity tests can reflect optimization difficulty or an insufficient matched budget. This diagnostic does not distinguish those explanations by itself. Ranking errors alone do not establish a bug; no result establishes COAML optimality.", "",
        summary["interval_limitation"], "",
        "GPU hardware differs from the pretrained experiment; compare learning by episodes/updates and report wall time separately."]
    if not include_context:
        lines += ["", "Production trial comparisons are intentionally excluded from this smoke report; "
            "the frozen COAML and random-initial references use this run's own validation projects and scenarios."]
    elif not comparisons:
        lines += ["", "Pretrained D seed0 curves are pending; rerun the report when its durable outputs are available."]
    (output/"report.md").write_text("\n".join(lines)+"\n", encoding="utf-8")
    return {"directory": str(output), "status": summary["status"], "selected_episode": selected["episode"],
        "last_episode": latest["episode"], "test_scenarios_opened": False}
