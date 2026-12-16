"""Standalone scratch B evidence from durable records; no new simulations."""

import json
from pathlib import Path

import numpy as np

from rl.graph_dataset import PROJECT_ROOT
from rl.duration_samplers import derive_seed
from srl.large_scale_coaml.evaluation import cluster_summary
from srl.large_scale_scratch_b.common import digest_json, file_hash, publish_json, read_tensors, save_csv


def load_run(directory):
    directory = Path(directory)
    if (directory/"result.json").exists():
        state = json.loads((directory/"result.json").read_bytes())
    else:
        checkpoints = list((directory/"checkpoints").glob("*.pt"))
        if not checkpoints:
            return {}, [], []
        state = read_tensors(max(checkpoints, key=lambda p: p.stat().st_mtime_ns))
    def records(key):
        return [json.loads((directory/p).read_bytes()) for _, p in
                sorted(state.get(key, {}).items(), key=lambda x: int(x[0]))]
    return state, records("progress_files"), records("validation_files")


def pair_rows(rows, reference):
    lookup = {r["instance_id"]: r for r in reference}
    if len(lookup) != len(reference) or len({r["instance_id"] for r in rows}) != len(rows):
        raise ValueError("Duplicate comparison validation projects")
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


def _context(state, initial):
    """Only completed matched B post-training and scratch D runs are context."""
    binding = state.get("run_identity", {})
    candidates = []
    if binding.get("comparison_directory"):
        candidates.append(("pretrained_B_seed0", PROJECT_ROOT/binding["comparison_directory"]/"trials/B_seed0", "B", False))
    scratch_spec = PROJECT_ROOT/"srl/configs/large_scale_scratch/seed0.json"
    if scratch_spec.exists():
        spec = json.loads(scratch_spec.read_bytes())
        spec.pop("schema_version", None)
        candidates.append(("scratch_D_seed0", PROJECT_ROOT/"data/structured_rl/large_scale_scratch"/
            f"{spec['name']}_{digest_json(spec)[:12]}"/"trials/D_seed0", "D", True))
    policies, curves, sources = {}, {}, {}
    for label, directory, arm, scratch in candidates:
        result = directory/"result.json"
        if not result.exists():
            continue
        old = json.loads(result.read_bytes())
        if old.get("status") != "complete":
            continue
        if (old["arm"] != arm or old["seed"] != 0 or old["dataset"] != state["dataset"] or
                old["config"] != state["config"] or old["calibration_identity"] != state["calibration_identity"]):
            raise ValueError(f"Contextual run uses a different protocol: {label}")
        if scratch and (old.get("actor_init") != "scratch" or
                old["initial_fingerprints"] != state["initial_fingerprints"]):
            raise ValueError("Scratch D initialization differs from scratch B")
        if old["initial_fingerprints"]["buffers"] != state["initial_fingerprints"]["buffers"]:
            raise ValueError("Contextual buffer predictor differs")
        records = [json.loads((directory/p).read_bytes()) for _, p in
                   sorted(old["validation_files"].items(), key=lambda x: int(x[0]))]
        if not records or records[-1]["episode"] != state["config"]["episodes"]:
            raise ValueError(f"Contextual run has incomplete validation records: {label}")
        for record in records:
            pair_rows(record["rows"], initial["rows"])
        by_episode = {v["episode"]: v for v in records}
        policies[label+"_selected"] = by_episode[old["best"]["episode"]]["rows"]
        policies[label+"_final"] = records[-1]["rows"]
        curves[label] = records
        sources[label] = {"status": "complete", "result_sha256": file_hash(result),
            "validation_sha256": digest_json(records), "directory": str(directory)}
    return policies, curves, sources


def training_report(directory, *, include_context=True):
    directory = Path(directory)
    state, progress, validations = load_run(directory)
    if not validations:
        raise ValueError("No durable scratch B validation records yet")
    if state.get("arm") != "B" or state.get("seed") != 0 or state.get("actor_init") != "scratch":
        raise ValueError("Expected scratch B seed0 results")
    initial = next(v for v in validations if v["episode"] == 0)
    selected = next(v for v in validations if v["episode"] == state["best"]["episode"])
    latest = validations[-1]
    coaml = [{**r, **state["baseline"][r["instance_id"]]} for r in initial["rows"]]
    policies = {"scratch_B_initial": initial["rows"], "scratch_B_selected": selected["rows"],
        "scratch_B_final" if state.get("status") == "complete" else "scratch_B_latest": latest["rows"]}
    context, curves, sources = _context(state, initial) if include_context else ({}, {}, {})
    policies.update(context)
    manifest_path = directory/"run_manifest.json"
    manifest = json.loads(manifest_path.read_bytes()) if manifest_path.exists() else {}
    attempts = [json.loads(p.read_bytes()) for p in sorted((directory/"attempts").glob("*.json"))]
    identity = {"state": digest_json(state), "progress": digest_json(progress), "validation": digest_json(validations),
        "comparison_sources": sources, "report_code_sha256": file_hash(__file__), "include_context": include_context,
        "run_manifest": digest_json(manifest), "attempts": digest_json(attempts)}
    output = directory/"reports"/digest_json(identity)[:12]
    output.mkdir(parents=True, exist_ok=True)
    critic = [{"episode": p["episode"]["episode"], **r} for p in progress for r in p["critic"]]
    actor = [{"episode": p["episode"]["episode"], **r} for p in progress for r in p["actor"]]
    diagnostic = [{"episode": v["episode"], **r} for v in validations for r in v["critic_diagnostics"]]
    if any(r["bank_ids"] or any(r[k] != 0 for k in ("anchor_loss", "gap_loss", "weighted_gap_loss")) for r in critic):
        raise ValueError("Scratch B report found balanced critic training")
    episodes = [p["episode"] for p in progress]
    flat_csv(output/"training_episodes.csv", episodes)
    flat_csv(output/"critic_updates.csv", critic)
    flat_csv(output/"actor_updates.csv", actor)
    flat_csv(output/"critic_diagnostics.csv", diagnostic)
    flat_csv(output/"validation_projects.csv", [{"episode": v["episode"], **r} for v in validations for r in v["rows"]])
    flat_csv(output/"comparison_projects.csv", [{"policy": name, **r} for name, rows in policies.items() for r in pair_rows(rows, coaml)])
    summaries, summary_rows = {}, []
    for name, rows in policies.items():
        references = {"COAML": coaml, "random_initial": initial["rows"]}
        if name.startswith("scratch_B_"):
            references.update({label: context[label] for label in
                ("pretrained_B_seed0_selected", "scratch_D_seed0_selected") if label in context})
        summaries[name] = {}
        for reference, ref_rows in references.items():
            metrics = cluster_summary(pair_rows(rows, ref_rows), state["config"]["bootstrap_replicates"],
                derive_seed(0, "scratch-B-report", name, reference))
            summaries[name][reference] = metrics
            summary_rows.extend({"policy": name, "reference": reference, "size": size, **m} for size, m in metrics.items())
    flat_csv(output/"paired_summary.csv", summary_rows)
    recent = [v for v in validations if v["episode"] >= latest["episode"]-500]
    slope = float(np.polyfit([v["episode"] for v in recent], [v["mean_J"] for v in recent], 1)[0]) if len(recent) > 1 else None
    summary = {"status": state.get("status", "partial"), "arm": "B", "seed": 0, "actor_init": "scratch",
        "critic_objective": "dense three-step TD only", "balanced_training": False,
        "selected_episode": selected["episode"], "last_episode": latest["episode"], "summaries": summaries,
        "recent_J_slope_per_episode": slope, "latest_minus_selected_J": latest["mean_J"]-selected["mean_J"],
        "mean_COAML_crossing_observed": any(v["mean_delta_J"] <= 0 for v in validations),
        "comparison_sources": sources, "include_context": include_context,
        "first_actor_update": state.get("first_actor_update"), "critic_updates": state.get("critic_updates"),
        "actor_updates": state.get("actor_updates"), "actor_attempts": state.get("actor_attempts"),
        "skipped_actor_updates": state.get("skipped_actor_updates", state.get("actor_attempts", 0)-state.get("actor_updates", 0)),
        "compute": state.get("compute"),
        "environment": state.get("environment"), "run_identity": state.get("run_identity"),
        "run_manifest": manifest, "attempts": attempts,
        "peak_rss_bytes": state.get("peak_rss_bytes"), "peak_cuda_allocated_bytes": state.get("peak_cuda_allocated_bytes"),
        "critic_clipping_fraction": float(np.mean([r["clipped"] for r in critic])) if critic else None,
        "actor_clipping_fraction": float(np.mean([r["grad_norm"] > state["config"]["max_grad_norm"] for r in actor])) if actor else None,
        "test_scenarios_opened": False, "identity": identity,
        "interval_limitation": "One-seed validation diagnostic: project bootstrap intervals do not measure training-seed variation or remove checkpoint-selection optimism."}
    publish_json(output/"summary.json", summary)
    _plot(output, validations, curves, coaml, initial, critic, actor, episodes, diagnostic)
    _markdown(output, state, summary, policies, validations)
    return {"directory": str(output), "status": summary["status"], "selected_episode": selected["episode"],
        "last_episode": latest["episode"], "test_scenarios_opened": False}


def _plot(output, validations, curves, coaml, initial, critic, actor, episodes, diagnostic):
    from plotly.subplots import make_subplots
    import plotly.graph_objects as go
    fig = make_subplots(rows=4, cols=2, subplot_titles=("Validation J", "Validation C and D",
        "Actor gradient norm", "Matching diversity", "Three-step TD loss", "Diagnostic ranking accuracy",
        "Actor drift", "Reward telescoping error"))
    for label, values in [("scratch B", validations), *curves.items()]:
        for metric, row, col in (("mean_J", 1, 1), ("mean_C", 1, 2), ("mean_D", 1, 2)):
            fig.add_trace(go.Scatter(x=[v["episode"] for v in values], y=[v[metric] for v in values], name=label+" "+metric), row=row, col=col)
    for label, rows in (("frozen COAML", coaml), ("random initial", initial["rows"])):
        fig.add_trace(go.Scatter(x=[0, validations[-1]["episode"]], y=[float(np.mean([r["J"] for r in rows]))]*2,
            name=label, line={"dash": "dash"}), row=1, col=1)
    for rows, metric, row, col in ((actor, "grad_norm", 2, 1), (actor, "mean_unique_candidates", 2, 2),
            (critic, "td3_loss", 3, 1), (episodes, "relative_parameter_l2", 4, 1), (episodes, "telescoping_error", 4, 2)):
        fig.add_trace(go.Scatter(x=[r["episode"] for r in rows], y=[r[metric] for r in rows], name=metric), row=row, col=col)
    for role in sorted({r["role"] for r in diagnostic}):
        chosen = [r for r in diagnostic if r["role"] == role and r["ranking_accuracy"] is not None]
        fig.add_trace(go.Scatter(x=[r["episode"] for r in chosen], y=[r["ranking_accuracy"] for r in chosen],
            name=role, mode="markers"), row=3, col=2)
    fig.update_layout(height=1400, title="Scratch B seed0: dense rewards and three-step TD only")
    fig.write_html(output/"training_curves.html", include_plotlyjs=True, div_id="scratch-b-seed0")


def _markdown(output, state, summary, policies, validations):
    lines = ["# Scratch SRL arm B: seed 0", "",
        f"Status: {summary['status']}; latest episode: {summary['last_episode']}; selected episode: {summary['selected_episode']}.", "",
        "Random actor and fresh critic; pretrained frozen buffer predictor at prediction > 0.5. "
        "Dense intermediate rewards sum to -(C+D)/100; gamma=1. The critic uses current-policy three-step TD only. "
        "No training action banks, anchor loss or balanced action-gap loss. Diagnostic action comparisons never enter optimization.", "",
        "Duration law: T=max(0,floor(p+sigma_ratio*p*Z+beta_ratio*p*(E-1)+0.5)), Z~N(0,1), E~Exp(1), independent job draws. "
        "Source/sink are zero. Each project's fixed 64 calibration observations define its observable empirical duration PMFs; "
        "training reward scenarios are separately resampled at each project visit. Validation uses the fixed independent validation stream, draw 0. "
        "Validation sigma_ratio=0.2 and beta_ratio=0.3. Execution durations have no upper clipping.", "",
        "C is the planned nominal makespan. D is the mean right-shift start delay over all jobs, including dummies, and execution scenarios. "
        "J=C+D; lower is better. J is not expected realized makespan. All policy comparisons are paired by project and scenario fingerprint. "
        "Checkpoint selection minimizes validation mean J, includes episode 0 and keeps the earlier checkpoint on exact ties.", "",
        "## Paired validation results", "",
        "| Policy | Size | Mean J | Mean C | Mean D | Delta J vs COAML | Paired project 95% interval |",
        "|---|---|---:|---:|---:|---:|---|"]
    for name, refs in summary["summaries"].items():
        for size, m in refs["COAML"].items():
            lines.append(f"| {name} | {size} | {m['mean_J']:.6f} | {m['mean_C']:.6f} | {m['mean_D']:.6f} | {m['mean_delta_J']:.6f} | {m['delta_J_CI95']} |")
    lines += ["", "### Paired changes from each reference", "",
        "Delta J is policy minus reference; negative values favor the policy.", "",
        "| Policy | Reference | Size | Delta J | Paired project 95% interval |",
        "|---|---|---|---:|---|"]
    for name, refs in summary["summaries"].items():
        for reference, groups in refs.items():
            for size, m in groups.items():
                lines.append(f"| {name} | {reference} | {size} | {m['mean_delta_J']:.6f} | {m['delta_J_CI95']} |")
    lines += ["", "## Learning and diagnostics", "",
        f"Critic updates: {summary['critic_updates']}; actor updates: {summary['actor_updates']}; "
        f"actor attempts: {summary['actor_attempts']}; flat-Q skips: {summary['skipped_actor_updates']}.", "",
        f"First actor update: `{summary['first_actor_update']}`. Critic clipping fraction: {summary['critic_clipping_fraction']}; "
        f"actor clipping fraction: {summary['actor_clipping_fraction']}.", "",
        f"Recent 500-episode J slope per episode: {summary['recent_J_slope_per_episode']}; "
        f"latest minus selected J: {summary['latest_minus_selected_J']}.", "",
        "| Episode | Mean J | Mean C | Mean D | Delta J vs COAML | Delta J vs random initial | Actor relative drift |",
        "|---:|---:|---:|---:|---:|---:|---:|"]
    for v in validations:
        lines.append(f"| {v['episode']} | {v['mean_J']:.6f} | {v['mean_C']:.6f} | {v['mean_D']:.6f} | "
            f"{v['mean_delta_J']:.6f} | {v['mean_delta_initial_J']:.6f} | {v['relative_parameter_l2']:.8g} |")
    lines += ["", "CSV files retain every episode, critic/actor update, validation project, ranking diagnostic and paired summary. "
        "Open training_curves.html for interactive curves. The summary.json contains all paired comparisons against available references.", "",
        "## Protocol and provenance", "", "```json", json.dumps({"config": state["config"], "binding": state["run_identity"],
            "initial_fingerprints": state["initial_fingerprints"], "initial_critic_sha256": state.get("initial_critic_sha256"),
            "environment": state.get("environment"), "compute": summary["compute"],
            "run_manifest": summary["run_manifest"], "attempts": summary["attempts"],
            "peak_rss_bytes": summary["peak_rss_bytes"], "peak_cuda_allocated_bytes": summary["peak_cuda_allocated_bytes"],
            "context_sources": summary["comparison_sources"]}, sort_keys=True, indent=2), "```", "",
        summary["interval_limitation"], "",
        "Scratch B runs on RTX8000Nodes and scratch D on RTX6000Node. Compare learning by episodes and update counts; "
        "report hardware and elapsed time separately. Diagnostic ranking errors alone do not establish a code defect. "
        "Reserved test scenarios remain unopened. Missing completed contextual runs do not block this standalone report.", "",
        "## Per-project policy values", "",
        "| Policy | Project ID | Jobs | Scenarios | C | D | J | Scenario bank SHA256 |",
        "|---|---|---:|---:|---:|---:|---:|---|"]
    for name, rows in policies.items():
        for r in rows:
            lines.append(f"| {name} | {r['instance_id']} | {r['n_jobs']} | {r['n_scenarios']} | {r['C']:.6f} | "
                f"{r['D']:.6f} | {r['J']:.6f} | {r['scenario_bank_sha256']} |")
    (output/"report.md").write_text("\n".join(lines)+"\n", encoding="utf-8")
