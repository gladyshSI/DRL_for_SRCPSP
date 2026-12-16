"""Rescore archived or weighted reports and export standalone Plotly figures."""

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from uuid import uuid4

import numpy as np
from plotly import graph_objects as go
from plotly.subplots import make_subplots

from rl.graph_dataset import PROJECT_ROOT
from rl.instance_dataset import _project_path
from rl.policy_comparison import _interval, save_json_new


ALPHAS = (0, .5, 1, 2, 4, 8, 16)


def _delay(row):
    evaluation = row["evaluation"]
    return (evaluation["mean_start_delay"] if "mean_start_delay" in evaluation
            else evaluation["mean_total_start_delay"]/row["n_jobs"])


def _identity(report):
    banks = sorted({(r["instance_id"], r.get("scenario_bank_sha256")) for r in report["records"]})
    return hashlib.sha256(json.dumps([report.get("split", "validation"), banks]).encode()).hexdigest()[:12]


def nondominated(points):
    return [p for p in points if not any(q["mean_makespan"] <= p["mean_makespan"]
            and q["mean_start_delay"] <= p["mean_start_delay"]
            and (q["mean_makespan"] < p["mean_makespan"] or q["mean_start_delay"] < p["mean_start_delay"])
            for q in points)]


def summarize_reports(reports):
    """Never pool different instance sets or execution banks into a comparison."""
    cohorts = {}
    for report_index, report in enumerate(reports):
        if not report.get("records"):
            raise ValueError("Analysis inputs must be comparison or baseline reports with records")
        cohort = cohorts.setdefault(_identity(report), {"points": [], "reports": [], "learning_curves": [], "warnings": []})
        cohort["reports"].append(report_index)
        objective = report.get("objective", report.get("config", {}).get("objective", {})) or {}
        alpha = objective.get("alpha", 1.0)
        groups = {}
        for row in report["records"]:
            groups.setdefault(row["policy_id"], []).append(row)
        policy_metadata = {p["policy_id"]: p for p in report.get("policies", [])}
        zero_rows = next((rows for label, rows in groups.items() if label == "coaml_zero_shot:zero:0"), None)
        for label, rows in groups.items():
            method = rows[0]["method"]
            # Seed is a replicate, not a separately selected policy.
            threshold = (rows[0].get("buffer_threshold", report.get("config", {}).get("buffer_threshold", .5))
                         if rows[0]["buffer_mode"] == "pretrained" else None)
            family = (method, rows[0]["buffer_mode"], threshold)
            for size in (None, *sorted({r["n_jobs"] for r in rows})):
                selected = [r for r in rows if size is None or r["n_jobs"] == size]
                c, d = float(np.mean([r["evaluation"]["makespan"] for r in selected])), float(np.mean([_delay(r) for r in selected]))
                point = {"report_index": report_index, "policy_id": label, "method": method,
                         "buffer_mode": family[1], "buffer_threshold": family[2], "seed": rows[0].get("seed", 0),
                         "alpha": alpha, "n_jobs": size, "instances": len(selected),
                         "mean_makespan": c, "mean_start_delay": d, "objective_value": c+alpha*d,
                         "rescored_objectives": {str(a): c+a*d for a in ALPHAS},
                         "legacy_training": objective.get("kind") != "weighted_sum"}
                selected_validation = policy_metadata.get(label, {}).get("provenance", {}).get("validation")
                if selected_validation is not None:
                    point.update(selected_episode=selected_validation["episode"],
                                 selected_actor_updates=selected_validation["actor_updates"])
                reference_label = "coaml_zero_shot:"+rows[0]["buffer_mode"]+":0"
                if label != reference_label and label in policy_metadata and reference_label in policy_metadata:
                    if policy_metadata[label]["fingerprints"] == policy_metadata[reference_label]["fingerprints"]:
                        reference_map = {r["instance_id"]: r["evaluation"] for r in groups[reference_label]}
                        if any(r["evaluation"] != reference_map[r["instance_id"]] for r in rows):
                            message = f"Report {report_index}: {label} and {reference_label} have identical tensors but different evaluations; investigate repeatability."
                            if message not in cohort["warnings"]:
                                cohort["warnings"].append(message)
                if zero_rows:
                    reference = {r["instance_id"]: r for r in zero_rows}
                    paired = [(r, reference[r["instance_id"]]) for r in selected]
                    ref_c = np.mean([b["evaluation"]["makespan"] for _, b in paired])
                    ref_d = np.mean([_delay(b) for _, b in paired])
                    by_topology = {}
                    for a, b in paired:
                        by_topology.setdefault(a["graph_fingerprint"], []).append(
                            a["evaluation"]["makespan"]-b["evaluation"]["makespan"]+alpha*(_delay(a)-_delay(b)))
                    deltas = [float(np.mean(v)) for v in by_topology.values()]
                    point.update(makespan_change_pct=100*(c/ref_c-1),
                                 deviation_change_pct=100*(d/ref_d-1) if ref_d else None,
                                 objective_delta_vs_zero=float(np.mean(deltas)),
                                 topology_bootstrap_95pct=_interval(deltas, 2000, np.random.default_rng(0)),
                                 topology_deltas={k: float(np.mean(v)) for k, v in by_topology.items()})
                cohort["points"].append(point)
        for curve in report.get("learning_curves", []):
            values, actor_updates, seconds = [], [], []
            for validation in curve["validations"]:
                values.append(float(np.mean([r["evaluation"]["makespan"]+alpha*_delay(r) for r in validation["records"]])))
                actor_updates.append(validation["actor_updates"])
                seconds.append(sum(e["seconds"] for e in curve["episodes"] if e["episode"] <= validation["episode"])
                               +sum(v["seconds"] for v in curve["validations"] if v["episode"] <= validation["episode"]))
            cohort["learning_curves"].append({"label": f"report {report_index}: {curve['trial_id']}; alpha={alpha}",
                                             "episodes": [v["episode"] for v in curve["validations"]],
                                             "actor_updates": actor_updates, "seconds": seconds, "objective_values": values})
    for cohort in cohorts.values():
        grouped = {}
        for point in cohort["points"]:
            key = (point["report_index"], point["method"], point["buffer_mode"], point["buffer_threshold"], point["n_jobs"])
            grouped.setdefault(key, []).append(point)
        aggregates = []
        for group in grouped.values():
            point = {k: v for k, v in group[0].items() if k not in ("seed", "rescored_objectives", "topology_bootstrap_95pct",
                                                                 "topology_deltas", "makespan_change_pct", "deviation_change_pct",
                                                                 "objective_delta_vs_zero")}
            point["seeds"] = len(group)
            for metric in ("mean_makespan", "mean_start_delay", "objective_value"):
                point[metric] = float(np.mean([p[metric] for p in group]))
                point[metric+"_seed_std"] = float(np.std([p[metric] for p in group], ddof=1)) if len(group) > 1 else None
            if "topology_deltas" in group[0]:
                deltas = [float(np.mean([p["topology_deltas"][key] for p in group])) for key in group[0]["topology_deltas"]]
                point["objective_delta_vs_zero"] = float(np.mean(deltas))
                point["topology_bootstrap_95pct"] = _interval(deltas, 2000, np.random.default_rng(0))
            aggregates.append(point)
        for point in aggregates:
            reference = next((p for p in aggregates if p["policy_id"] == "coaml_zero_shot:zero:0"
                              and p["n_jobs"] == point["n_jobs"]), None)
            if reference:
                point["makespan_change_pct"] = 100*(point["mean_makespan"]/reference["mean_makespan"]-1)
                point["deviation_change_pct"] = (100*(point["mean_start_delay"]/reference["mean_start_delay"]-1)
                                                  if reference["mean_start_delay"] else None)
        cohort["seed_aggregates"] = aggregates
        cohort["nondominated"] = nondominated([p for p in aggregates if p["n_jobs"] is None])
    return cohorts


def main(report_paths, *, output_dir=None, project_root=PROJECT_ROOT):
    root = Path(project_root).resolve()
    paths = [_project_path(p, root) for p in report_paths]
    reports = [json.loads(p.read_bytes()) for p in paths]
    cohorts = summarize_reports(reports)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")+"_"+uuid4().hex[:8]
    directory = _project_path(output_dir or f"data/structured_rl/analyses/weighted_{stamp}", root)
    directory.mkdir(parents=True, exist_ok=False)
    summary = {"stage": "weighted_analysis", "inputs": [{"path": str(p), "sha256": hashlib.sha256(p.read_bytes()).hexdigest()} for p in paths],
               "cohorts": cohorts, "note": "Legacy scores are retrospective; no new training is implied. Different cohorts are not compared."}
    save_json_new(summary, directory/"analysis.json")
    markdown = ["# Weighted SRL analysis", "", "Objective: planned makespan + alpha × expected mean start delay.", "",
                "Separate cohorts have different instances or scenario banks and must not be compared.", ""]
    for identity, cohort in cohorts.items():
        points = [p for p in cohort["seed_aggregates"] if p["n_jobs"] is None]
        figure = go.Figure()
        for point in points:
            label = f"r{point['report_index']} {point['method']}:{point['buffer_mode']} threshold={point['buffer_threshold']} alpha={point['alpha']}"
            figure.add_trace(go.Scatter(x=[point["mean_makespan"]], y=[point["mean_start_delay"]], mode="markers",
                                        name=label, marker_size=11,
                                        hovertemplate=label+"<br>C=%{x}<br>D=%{y}<extra></extra>"))
        front = sorted(cohort["nondominated"], key=lambda p: p["mean_makespan"])
        figure.add_trace(go.Scatter(x=[p["mean_makespan"] for p in front], y=[p["mean_start_delay"] for p in front],
                                    mode="lines", line_dash="dot", name="Observed nondominated points"))
        reference = next((p for p in points if p["policy_id"] == "coaml_zero_shot:zero:0"), None)
        if reference:
            figure.add_vrect(x0=reference["mean_makespan"], x1=1.05*reference["mean_makespan"],
                             fillcolor="green", opacity=.08, line_width=0, annotation_text="0–5% makespan increase")
        figure.update_layout(title=f"Observed tradeoff — cohort {identity}", xaxis_title="Mean planned makespan",
                             yaxis_title="Expected mean start delay", template="plotly_white")
        figure.write_html(directory/f"tradeoff_{identity}.html", include_plotlyjs=True)
        if cohort["learning_curves"]:
            learning = make_subplots(rows=1, cols=3, subplot_titles=("Episodes", "Actor updates", "Training time (seconds)"))
            for curve in cohort["learning_curves"]:
                for col, axis in enumerate(("episodes", "actor_updates", "seconds"), 1):
                    learning.add_trace(go.Scatter(x=curve[axis], y=curve["objective_values"], mode="lines+markers",
                                                  name=curve["label"], legendgroup=curve["label"], showlegend=col == 1), row=1, col=col)
            learning.update_layout(title=f"Validation weighted score — cohort {identity}", template="plotly_white")
            learning.write_html(directory/f"learning_{identity}.html", include_plotlyjs=True)
        markdown += [f"## Cohort {identity}", "", "| Policy | Alpha | Mean C | Mean D | Mean J | Seeds |", "|---|---:|---:|---:|---:|---:|"]
        for p in points:
            suffix = " (unadapted selection)" if p.get("selected_actor_updates") == 0 else ""
            markdown.append(f"| r{p['report_index']} {p['method']} / {p['buffer_mode']} / threshold {p['buffer_threshold']}{suffix} | {p['alpha']:g} | {p['mean_makespan']:.3f} | {p['mean_start_delay']:.5f} | {p['objective_value']:.3f} | {p['seeds']} |")
        markdown += ["", *cohort["warnings"], "", "Legacy-trained policies are rescored retrospectively; their weights were not trained for this objective.",
                     "Intervals describe topology variation conditional on the trained seeds. A single seed has no estimated seed deviation.", ""]
    guide = root/"md_files"/f"weighted_analysis_{stamp}.md"
    guide.parent.mkdir(parents=True, exist_ok=True)
    guide.write_text("\n".join(markdown)+"\n", encoding="utf-8")
    return {"analysis_path": str(directory/"analysis.json"), "figures_directory": str(directory), "report_path": str(guide)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reports", nargs="+")
    parser.add_argument("--output-dir")
    args = parser.parse_args()
    print(json.dumps(main(args.reports, output_dir=args.output_dir), indent=2))
