"""Read-only policy loading, paired physical evaluation and isolated reports."""

from collections import Counter
import json
from pathlib import Path
import time

import numpy as np

from rl.graph_dataset import PROJECT_ROOT
from rl.policy_factory import load_policy, build_policy
from rl.baselines import scenario_fingerprint
from rl.rewards import evaluate_execution_schedule
from rl.training_checkpoint import _atomic_new
from srl.construct_srl_schedule import construct_schedule
from srl.large_scale_coaml.evaluation import cluster_summary
from srl.large_scale_scratch.common import load_spec
from srl.stage_b_common import save_csv
from srl.cplex_scratch_comparison.common import digest_json, file_hash, publish_json
from srl.cplex_scratch_comparison.solutions import evaluate_snapshot


def copy_policy(source, destination, expected):
    source, destination = Path(source), Path(destination)
    if file_hash(source) != expected:
        raise ValueError("Source policy hash differs")
    if destination.exists():
        if file_hash(destination) != expected:
            raise FileExistsError("Frozen comparison policy changed")
    else:
        _atomic_new(destination, lambda p: p.write_bytes(source.read_bytes()))
    if file_hash(destination) != expected or file_hash(source) != expected:
        raise ValueError("Policy changed during freezing")
    return load_policy(destination, device="cpu")


def freeze_policies(protocol, source_config, dataset, base, *, source_trial=None):
    source_trial = Path(source_trial) if source_trial else PROJECT_ROOT/load_spec(protocol.scratch_spec).directory/"trials/D_seed0"
    result_path = source_trial/"result.json"
    if not result_path.exists():
        raise FileNotFoundError("Scratch production training is not complete; CP solves can proceed independently")
    result = json.loads(result_path.read_bytes())
    if (result.get("status") != "complete" or result.get("episodes") != 2000 or
            result.get("actor_init") != "scratch" or result.get("seed") != 0 or result.get("arm") != "D" or
            result.get("config") != source_config.to_dict() or
            result["dataset"]["selection_sha256"] != dataset.sha256):
        raise ValueError("Expected the completed 2000-episode scratch D seed0 production run")
    policies, proof = {}, {"source_result_sha256": file_hash(result_path), "policies": {}}
    for name in ("final", "selected"):
        relative = result[name+"_policy"]
        path = (source_trial/relative).resolve()
        if not path.is_relative_to(source_trial.resolve()):
            raise ValueError("Policy path escapes its source trial")
        bundle = copy_policy(path, Path(base)/f"policies/scratch_{name}.pt", result[name+"_policy_sha256"])
        if (bundle.metadata["init_mode"] != "scratch" or bundle.metadata["buffer_mode"] != "pretrained" or
                bundle.metadata.get("buffer_threshold", .5) != .5):
            raise ValueError("Policy is not scratch with original frozen buffers")
        policies["scratch_"+name] = bundle
        proof["policies"][name] = {"sha256": result[name+"_policy_sha256"],
            "actor_sha256": bundle.fingerprints()["actor"], "selection": name}
    original = build_policy("coaml", "pretrained", 0, checkpoint_path=PROJECT_ROOT/source_config.checkpoint, device="cpu")
    if any(bundle.fingerprints()["buffers"] != original.fingerprints()["buffers"] for bundle in policies.values()):
        raise ValueError("Scratch buffers differ from frozen COAML reference")
    policies["frozen_COAML"] = original
    proof["COAML_checkpoint_sha256"] = file_hash(PROJECT_ROOT/source_config.checkpoint)
    publish_json(Path(base)/"policies/identity.json", proof)
    return policies, proof


def read_results(base, tasks, *, allow_partial=False):
    results, missing = {}, []
    for task in tasks:
        path = Path(base)/f"tasks/{task['index']:03d}_{task['objective']}/result.json"
        if not path.exists():
            missing.append(task["index"])
            continue
        value = json.loads(path.read_bytes())
        if value["task"] != task:
            raise ValueError("Task result identity differs")
        if value["best_incumbent"]:
            incumbent = (Path(base)/value["best_incumbent"]).resolve()
            if not incumbent.is_relative_to(Path(base).resolve()) or file_hash(incumbent) != value["best_incumbent_sha256"]:
                raise ValueError("CP incumbent hash/path differs")
        results[task["index"]] = value
    if missing and not allow_partial:
        raise ValueError(f"CP array is incomplete; missing tasks: {missing}")
    return results, missing


def compare(protocol, source_config, dataset, base, tasks, *, allow_partial=False, replicates=10000, policy_source_trial=None):
    base = Path(base)
    results, missing = read_results(base, tasks, allow_partial=allow_partial)
    policies, policy_proof = freeze_policies(protocol, source_config, dataset, base, source_trial=policy_source_trial)
    identity = {"policies": policy_proof, "results": {str(k): digest_json(v) for k, v in results.items()},
        "protocol": protocol.to_dict(), "dataset_sha256": dataset.sha256,
        "report_code_sha256": file_hash(__file__), "replicates": replicates}
    output = base/"comparisons"/digest_json(identity)[:12]
    output.mkdir(parents=True, exist_ok=True)
    if (output/"summary.json").exists() and (output/"report.md").exists():
        previous = json.loads((output/"summary.json").read_bytes())
        return {"directory": str(output), "coverage": previous["coverage"], "missing_tasks": previous["missing_tasks"]}
    rows, schedules, calls = [], {}, Counter()
    started = time.perf_counter()
    task_map = {(t["instance_id"], t["objective"]): t for t in tasks}
    for identifier in sorted(dataset.validation_ids):
        observed, hidden = dataset.load(identifier, role="validation")
        bank = hidden.sample_execution(protocol.validation_scenarios, stream="validation", draw_index=0)
        pairing = scenario_fingerprint(bank)
        calls["joint_evaluation_scenarios_generated"] += len(bank)
        common = {"instance_id": identifier, "n_jobs": observed.problem.n_jobs,
            "graph_fingerprint": observed.graph_fingerprint, "scenario_bank_sha256": pairing,
            "scenario_stream": "validation", "scenario_draw_index": 0, "n_scenarios": len(bank)}
        local = {}
        for name, policy in policies.items():
            tick = time.perf_counter()
            schedule = construct_schedule(observed.problem, policy.actor, policy.buffer_policy)
            evaluation = evaluate_execution_schedule(schedule, bank)
            sink = next(iter(observed.problem.graph.get_end_ids()))
            metrics = {"C": evaluation.makespan, "D": evaluation.mean_start_delay,
                "J": evaluation.makespan+evaluation.mean_start_delay, "sink_delay": evaluation.expected_start_delays[sink]}
            rows.append({**common, "method": name, "status": "complete", **metrics,
                "inference_and_evaluation_seconds": time.perf_counter()-tick, "actor_sha256": policy.fingerprints()["actor"]})
            local[name] = (schedule, None)
            calls["policy_schedule_constructions"] += 1
            calls["scenario_schedule_evaluations"] += len(bank)
        for objective in ("LEX", "J"):
            task = task_map[identifier, objective]
            result = results.get(task["index"])
            name = "CP-"+objective
            if result is None or not result["best_incumbent"]:
                rows.append({**common, "method": name, "status": result["status"] if result else "pending",
                    "J": None, "C": None, "D": None, "task_index": task["index"]})
                continue
            incumbent = json.loads((base/result["best_incumbent"]).read_bytes())
            metrics, schedule = evaluate_snapshot(observed.problem, incumbent["snapshot"], bank)
            native = result["native_final"] or incumbent["native"]
            row = {**common, "method": name, "status": result["status"], **metrics,
                "task_index": task["index"], "oracle_information": True,
                "charged_search_seconds": result["budget"]["charged_seconds"],
                "native_objective_values": native["objective_values"],
                "native_objective_bounds": native["objective_bounds"], "native_objective_gaps": native["objective_gaps"],
                "sample_model_proven_optimal": native["optimal"],
                "optimization_scenario_slots": 30, "optimization_random_scenarios": 29,
                "buffer_total": sum(incumbent["snapshot"]["buffers"]),
                "optimization_J_replayed": incumbent["audit"]["replayed_optimization_objectives"]["J"],
                "optimization_J_native": incumbent["audit"]["native_scenario_objectives"]["J"],
                "recourse_dates_match_replay": incumbent["audit"]["recourse_dates_match_earliest_replay"]}
            if objective == "J":
                factor = 29*observed.problem.n_jobs
                row["sample_J_bound"] = native["objective_bounds"][0]/factor if native["objective_bounds"] and native["objective_bounds"][0] is not None else None
                row["sample_J_solver_value"] = native["objective_values"][0]/factor
            rows.append(row)
            local[name] = (schedule, incumbent["snapshot"]["buffers"])
            calls["CP_schedules_evaluated"] += 1
            calls["scenario_schedule_evaluations"] += len(bank)
        if scenario_fingerprint(bank) != pairing:
            raise ValueError("Evaluation modified its paired scenario bank")
        schedules[identifier] = local
        gantt(output/"schedules"/f"{identifier[:12]}.html", local, identifier)
    flat_csv(output/"per_project.csv", rows)
    summaries, paired, paired_rows = {}, {}, []
    methods = sorted({r["method"] for r in rows})
    for method in methods:
        selected = [r for r in rows if r["method"] == method and r["J"] is not None and r["status"] == "complete"]
        summaries[method] = {}
        for size in ("all", 32, 62):
            chosen = selected if size == "all" else [r for r in selected if r["n_jobs"] == size]
            if chosen:
                summaries[method][str(size)] = {"projects": len(chosen), "mean_J": float(np.mean([r["J"] for r in chosen])),
                    "median_J": float(np.median([r["J"] for r in chosen])),
                    "mean_C": float(np.mean([r["C"] for r in chosen])), "mean_D": float(np.mean([r["D"] for r in chosen]))}
    for policy in ("scratch_final", "scratch_selected"):
        left = {r["instance_id"]: r for r in rows if r["method"] == policy}
        for objective in ("CP-LEX", "CP-J"):
            right = {r["instance_id"]: r for r in rows if r["method"] == objective and r["J"] is not None and r["status"] == "complete"}
            chosen = []
            for identifier in sorted(left.keys() & right.keys()):
                a, b = left[identifier], right[identifier]
                if a["scenario_bank_sha256"] != b["scenario_bank_sha256"]:
                    raise ValueError("Unpaired comparison")
                row = {**a, "baseline_J": b["J"], "delta_J": a["J"]-b["J"], "reference": objective}
                chosen.append(row)
                paired_rows.append(row)
            if chosen:
                paired[f"{policy}_minus_{objective}"] = {"summary": cluster_summary(chosen, replicates, 0),
                    "SRL_better": sum(r["delta_J"] < -1e-10 for r in chosen),
                    "ties": sum(abs(r["delta_J"]) <= 1e-10 for r in chosen),
                    "CP_better": sum(r["delta_J"] > 1e-10 for r in chosen)}
    flat_csv(output/"paired_differences.csv", paired_rows)
    report = {"primary_policy": "scratch_final", "summaries": summaries, "paired_SRL_minus_CP": paired,
        "coverage": dict(Counter((v["status"] for v in results.values()))), "missing_tasks": missing,
        "unavailable_or_incomplete_rows": sum(r["J"] is None or r["status"] != "complete" for r in rows),
        "identity": identity, "compute": {**calls, "comparison_wall_seconds": time.perf_counter()-started},
        "test_scenarios_opened": False,
        "interpretation": "Oracle-informed CP, different buffer constraints, 29-draw sample approximation. Certificates apply to that sampled model, not true expected J. One SRL seed and validation-selected secondary checkpoint limit inference."}
    publish_json(output/"summary.json", report)
    comparison_plot(output, rows)
    lines = ["# Scratch SRL versus CP Optimizer", "", "Primary: final scratch D seed0 actor at episode2000. Lower J is better.", "",
        "| Method | Projects | Mean J | Median J | C | D |", "|---|---:|---:|---:|---:|---:|"]
    for method, strata in summaries.items():
        if "all" in strata:
            m = strata["all"]
            lines.append(f"| {method} | {m['projects']} | {m['mean_J']:.5f} | {m['median_J']:.5f} | {m['mean_C']:.5f} | {m['mean_D']:.5f} |")
    lines += ["", "Positive paired SRL-minus-CP differences favor CP; negative differences favor SRL.", ""]
    for name, value in paired.items():
        m = value["summary"]["all"]
        lines.append(f"- {name}: mean difference {m['mean_delta_J']:.5f}; project-cluster95% interval {m['delta_J_CI95']}.")
    lines += ["", f"Coverage: {report['coverage']}; missing tasks: {missing}.", "", report["interpretation"], "",
        "Incomplete/failed solves are listed separately and excluded from primary paired intervals. No incumbent was selected using validation J. No per-project best-of-two CP method is reported."]
    (output/"report.md").write_text("\n".join(lines)+"\n", encoding="utf-8")
    return {"directory": str(output), "coverage": report["coverage"], "missing_tasks": missing}


def flat_csv(path, rows):
    if rows:
        keys = sorted({k for r in rows for k in r})
        save_csv(path, [{k: r.get(k) for k in keys} for r in rows])


def gantt(path, schedules, identifier):
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots
    names = [n for n in ("scratch_final", "CP-LEX", "CP-J") if n in schedules]
    fig = make_subplots(rows=len(names), cols=1, subplot_titles=names)
    for row, name in enumerate(names, 1):
        schedule, buffers = schedules[name]
        problem = schedule.get_problem()
        for j in range(problem.n_jobs):
            start, worker, p = schedule.get_scheduled_start_time(j), schedule.get_scheduled_worker(j), problem.jobs[j].get_duration()
            if p:
                fig.add_trace(go.Bar(x=[p], y=[f"worker{worker}"], base=[start], orientation="h", name=f"job{j}",
                    showlegend=False, text=[str(j)], hovertemplate=f"{name}: job{j}, nominal duration{p}, start{start}<extra></extra>"), row=row, col=1)
            else:
                fig.add_trace(go.Scatter(x=[start], y=[f"worker{worker}"], mode="markers", name=f"dummy{j}", showlegend=False), row=row, col=1)
            if buffers and buffers[j]:
                fig.add_trace(go.Bar(x=[buffers[j]], y=[f"worker{worker}"], base=[start+p], orientation="h",
                    marker={"color": "lightgrey", "pattern": {"shape": "/"}}, showlegend=False,
                    hovertemplate="CP padded reservation<extra></extra>"), row=row, col=1)
    fig.update_layout(height=300*len(names), barmode="overlay", title=f"Fixed planned schedules: {identifier}")
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.write_html(path, include_plotlyjs="directory", div_id="cp-scratch-gantt")


def comparison_plot(output, rows):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), constrained_layout=True)
    source = {r["instance_id"]: r for r in rows if r["method"] == "scratch_final"}
    for axis, name in zip(axes, ("CP-LEX", "CP-J")):
        chosen = [r for r in rows if r["method"] == name and r["J"] is not None]
        for size in (32, 62):
            part = [r for r in chosen if r["n_jobs"] == size]
            axis.scatter([source[r["instance_id"]]["J"] for r in part], [r["J"] for r in part], label=f"{size} jobs")
        values = [r["J"] for r in chosen]+[r["J"] for r in source.values()]
        if values:
            axis.plot([min(values), max(values)], [min(values), max(values)], "k--", linewidth=.8)
        axis.set(xlabel="Final scratch SRL J", ylabel=name+" J", title="Paired validation schedules")
        axis.legend()
    fig.savefig(Path(output)/"comparison.png", dpi=180)
    fig.savefig(Path(output)/"comparison.pdf")
    plt.close(fig)


def solver_report(base, tasks):
    base = Path(base)
    rows, timeline, inputs = [], [], {}
    for task in tasks:
        directory = base/f"tasks/{task['index']:03d}_{task['objective']}"
        result_path = directory/"result.json"
        result = json.loads(result_path.read_bytes()) if result_path.exists() else None
        inputs[str(task["index"])] = file_hash(result_path) if result else None
        charged, peak = 0., None
        for attempt in sorted((directory/"attempts").glob("*")):
            accounting_path = attempt/"accounting.json"
            accounting = json.loads(accounting_path.read_bytes()) if accounting_path.exists() else {}
            if accounting_path.exists():
                inputs[accounting_path.relative_to(base).as_posix()] = file_hash(accounting_path)
            for incumbent in sorted((attempt/"incumbents").glob("*.json")):
                value = json.loads(incumbent.read_bytes())
                timeline.append({**task, "elapsed_seconds": charged+value["elapsed_seconds"],
                    "native_objectives": value["native"]["objective_values"],
                    "native_bounds": value["native"]["objective_bounds"],
                    "optimization_J_replayed": value["audit"]["replayed_optimization_objectives"]["J"],
                    "optimization_J_native": value["audit"]["native_scenario_objectives"]["J"]})
                inputs[incumbent.relative_to(base).as_posix()] = file_hash(incumbent)
            charged += accounting.get("charged_search_seconds", 0)
            memory = accounting.get("peak_process_tree_rss_bytes")
            peak = max(peak or 0, memory) if memory is not None else peak
        rows.append({**task, "status": result["status"] if result else "pending",
            "search_seconds_charged": charged, "peak_process_tree_rss_bytes": peak,
            "native_final": result["native_final"] if result else None})
    output = base/"solver_reports"/digest_json(inputs)[:12]
    output.mkdir(parents=True, exist_ok=True)
    flat_csv(output/"solver_tasks.csv", rows)
    flat_csv(output/"incumbent_timeline.csv", timeline)
    publish_json(output/"summary.json", {"tasks": len(tasks), "coverage": dict(Counter(r["status"] for r in rows)),
        "charged_search_seconds": sum(r["search_seconds_charged"] for r in rows),
        "charged_CPU_core_seconds": 2*sum(r["search_seconds_charged"] for r in rows),
        "test_scenarios_opened": False})
    import plotly.graph_objects as go
    figure = go.Figure()
    for task in tasks:
        selected = [r for r in timeline if r["index"] == task["index"]]
        if selected:
            figure.add_trace(go.Scatter(x=[r["elapsed_seconds"] for r in selected],
                y=[r["optimization_J_replayed"] for r in selected], name=f"{task['index']} {task['objective']}"))
    figure.update_layout(xaxis_title="Charged search elapsed seconds", yaxis_title="Replayed optimization-bank J",
        title="CP incumbents selected by their own objective; no validation selection")
    figure.write_html(output/"solver_curves.html", include_plotlyjs=True, div_id="cp-scratch-solver")
    return {"directory": str(output), "coverage": dict(Counter(r["status"] for r in rows))}
