"""Schedule-first paired evaluation, explanatory critic metrics, and reports."""

from collections import defaultdict
from datetime import datetime, timezone
import json
from pathlib import Path
from statistics import NormalDist

import numpy as np
import torch

from rl.critic_learning import _evaluation
from rl.policy_factory import build_policy, load_policy
from rl.baselines import scenario_fingerprint
from rl.duration_samplers import derive_seed
from srl.construct_srl_schedule import construct_schedule
from srl.large_scale_coaml.common import publish_json, publish_tensors, file_hash, save_csv, digest_json
from srl.large_scale_coaml.rewards import scenario_objectives


@torch.no_grad()
def measure_bank(critic, bank, mode, device):
    with _evaluation(critic):
        q = critic(bank.batch(device)).detach().cpu().double().numpy()
    target = bank.targets(mode).double().numpy()
    j = bank.objectives.numpy()
    pairs = []
    comparisons = max(1, len(q)*(len(q)-1)//2)
    z = NormalDist().inv_cdf(1-.05/(2*comparisons))
    schedules = bank.provenance["schedules"]
    for left in range(len(q)):
        for right in range(left+1, len(q)):
            difference = j[left]-j[right]
            mean = float(difference.mean())
            width = z*float(difference.std(ddof=1))/len(difference)**.5 if len(difference) > 1 else float("inf")
            resolved = abs(mean) > width
            selected = [set(bank.state.pair_job_ids[bank.actions[a].bool()].tolist()) for a in (left, right)]
            same_jobs = selected[0] == selected[1]
            correct = float((q[left]-q[right])*(target[left]-target[right]) > 0) if q[left] != q[right] else .5
            pairs.append({"left": left, "right": right, "delta_J": mean,
                "lower": mean-width if np.isfinite(width) else None, "upper": mean+width if np.isfinite(width) else None,
                "resolved": bool(resolved), "correct": correct,
                "same_C": schedules[left]["C"] == schedules[right]["C"], "worker_reassignment": same_jobs,
                "q_difference": float(q[left]-q[right])})
    def accuracy(rows):
        chosen = [p for p in rows if p["resolved"]]
        return float(np.mean([p["correct"] for p in chosen])) if chosen else None
    centered = (q-q.mean())-(target-target.mean())
    return {"bank_id": bank.bank_id, "instance_id": bank.state.instance_id,
        "n_jobs": bank.state.n_jobs, "role": bank.provenance["role"], "policy_version": bank.policy_version,
        "continuation_actor_sha256": bank.provenance["continuation_actor_sha256"],
        "scenario_stream": bank.provenance["scenario_stream"],
        "scenario_draw_index": bank.provenance["scenario_draw_index"],
        "scenario_seed": bank.provenance["scenario_seed"],
        "scenario_bank_sha256": bank.provenance["scenario_bank_sha256"],
        "mean_q_bias": float(q.mean()-target.mean()), "absolute_q_bias": abs(float(q.mean()-target.mean())),
        "centered_q_rmse": float(np.sqrt(np.mean(centered**2))),
        "resolved_pairs": sum(p["resolved"] for p in pairs), "ranking_accuracy": accuracy(pairs),
        "same_C_accuracy": accuracy([p for p in pairs if p["same_C"]]),
        "different_C_accuracy": accuracy([p for p in pairs if not p["same_C"]]),
        "worker_reassignment_accuracy": accuracy([p for p in pairs if p["worker_reassignment"]]),
        "worker_reassignment_q_sensitivity": float(np.mean([abs(p["q_difference"]) for p in pairs if p["worker_reassignment"]]))
            if any(p["worker_reassignment"] for p in pairs) else None,
        "critic_choice_regret_J": float(j[int(np.argmax(q))].mean()-j.mean(axis=1).min()),
        "optimistic_MC_best_bank_J": float(j.mean(axis=1).min()),
        "MC_best_is_independent_policy_evidence": False,
        "diversity": bank.provenance["diversity"], "pairs": pairs,
        "q": q.tolist(), "targets": target.tolist()}


def cluster_summary(rows, replicates, seed):
    """Average seeds within each project; stratified project-cluster intervals."""
    groups = defaultdict(list)
    for row in rows:
        groups[row["instance_id"]].append(row)
    projects = []
    for identifier, values in sorted(groups.items()):
        projects.append({"id": identifier, "n_jobs": values[0]["n_jobs"],
            **{k: float(np.mean([r[k] for r in values])) for k in ("J", "C", "D", "baseline_J", "delta_J")}})
    rng = np.random.default_rng(seed)
    result = {}
    for size in ("all", 32, 62):
        selected = projects if size == "all" else [p for p in projects if p["n_jobs"] == size]
        if not selected:
            continue
        strata = [[p for p in selected if p["n_jobs"] == n] for n in (32, 62)]
        samples = []
        for _ in range(replicates):
            draws = [p for stratum in strata if stratum for p in
                     [stratum[int(i)] for i in rng.integers(len(stratum), size=len(stratum))]]
            delta, baseline = np.mean([p["delta_J"] for p in draws]), np.mean([p["baseline_J"] for p in draws])
            samples.append((delta, -100*delta/baseline))
        samples = np.array(samples)
        mean_delta, baseline = np.mean([p["delta_J"] for p in selected]), np.mean([p["baseline_J"] for p in selected])
        result[str(size)] = {"projects": len(selected),
            "mean_J": float(np.mean([p["J"] for p in selected])),
            "median_J": float(np.median([r["J"] for r in rows if size == "all" or r["n_jobs"] == size])),
            "mean_C": float(np.mean([p["C"] for p in selected])), "mean_D": float(np.mean([p["D"] for p in selected])),
            "mean_delta_J": float(mean_delta), "absolute_improvement_J": float(-mean_delta),
            "percent_improvement": float(-100*mean_delta/baseline),
            "delta_J_CI95": np.quantile(samples[:, 0], [.025, .975]).tolist(),
            "percent_improvement_CI95": np.quantile(samples[:, 1], [.025, .975]).tolist(),
            "supported_reduction": bool(np.quantile(samples[:, 0], .975) < 0)}
    return result


def discover_trials(config, root, *, allow_partial=False):
    trials = []
    for task in config.tasks:
        directory = Path(root)/config.directory/"trials"/task["trial_id"]
        path = directory/"result.json"
        if not path.exists():
            if allow_partial:
                continue
            raise ValueError(f"Missing completed trial: {task['trial_id']}")
        result = json.loads(path.read_bytes())
        if result["status"] != "complete" or result["config"] != config.to_dict():
            raise ValueError("Trial protocol/status differs")
        for selection in ("selected", "final"):
            if file_hash(directory/result[selection+"_policy"]) != result[selection+"_policy_sha256"]:
                raise ValueError("Evaluation policy changed")
        trials.append((task, directory, result))
    if not trials:
        raise ValueError("No completed policies")
    identities = {(t[2]["dataset"]["selection_sha256"], t[2]["calibration_identity"]) for t in trials}
    if len(identities) != 1:
        raise ValueError("Trial data/calibration identities differ")
    return trials


def seal_protocol(config, dataset, root, *, allow_partial=False):
    trials = discover_trials(config, root, allow_partial=allow_partial)
    value = {"config": config.to_dict(), "dataset_sha256": dataset.sha256,
        "calibration_identity": trials[0][2]["calibration_identity"],
        "selection": "minimum validation mean J, earlier checkpoint on exact ties, including episode zero",
        "primary": "D selected versus frozen COAML; lower paired test J",
        "bootstrap": "10000 stratified project-cluster resamples; seed ensemble conditional intervals",
        "partial_factorial": len(trials) != len(config.tasks),
        "policies": [{"trial_id": t[0]["trial_id"], "result_sha256": file_hash(t[1]/"result.json"),
            "selected_sha256": t[2]["selected_policy_sha256"], "final_sha256": t[2]["final_policy_sha256"]} for t in trials]}
    publish_json(Path(root)/config.directory/"selection_protocol.json", value)
    return value


@torch.no_grad()
def evaluate_policies(config, dataset, root, *, split="validation", allow_partial=False):
    if split not in ("validation", "test") or dataset.monitor_only:
        raise ValueError("Final evaluation requires real validation/test selections")
    trials = discover_trials(config, root, allow_partial=allow_partial)
    if trials[0][2]["dataset"]["selection_sha256"] != dataset.sha256:
        raise ValueError("Evaluation dataset differs from training")
    base = Path(root)/config.directory
    if split == "test":
        seal_path = base/"selection_protocol.json"
        if not seal_path.exists():
            raise ValueError("Seal the model-selection protocol before opening reserved test scenarios")
        sealed = json.loads(seal_path.read_bytes())
        actual = [{"trial_id": t[0]["trial_id"], "result_sha256": file_hash(t[1]/"result.json"),
                   "selected_sha256": t[2]["selected_policy_sha256"], "final_sha256": t[2]["final_policy_sha256"]} for t in trials]
        if sealed["policies"] != actual or sealed["dataset_sha256"] != dataset.sha256 or sealed["config"] != config.to_dict():
            raise ValueError("Policies/data/protocol changed after sealing")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    directory = base/"evaluations"/f"{split}_{stamp}"
    directory.mkdir(parents=True, exist_ok=False)
    original = build_policy("coaml", "pretrained", 0, checkpoint_path=Path(root)/config.checkpoint, device=config.evaluation_device)
    policies = [("COAML", "reference", None, original)]
    for task, trial_dir, result in trials:
        for selection in ("selected", "final"):
            policies.append((task["arm"], selection, task["seed"],
                load_policy(trial_dir/result[selection+"_policy"], device=config.evaluation_device)))
    count = config.test_scenarios if split == "test" else config.validation_scenarios
    identifiers = dataset.test_ids if split == "test" else dataset.validation_ids
    rows, scenario_evaluations, constructions = [], 0, 0
    from time import perf_counter
    begin = perf_counter()
    for identifier in identifiers:
        observed, source = dataset.load(identifier, role=split)
        bank = source.sample_execution(count, stream=split, draw_index=0)
        bank.flags.writeable = False
        bank_hash, baseline = scenario_fingerprint(bank), None
        for arm, selection, seed, policy in policies:
            tick = perf_counter()
            schedule = construct_schedule(observed.problem, policy.actor, policy.buffer_policy)
            values = scenario_objectives(schedule, bank)
            c = max(schedule.get_scheduled_end_time(j) for j in range(observed.problem.n_jobs))
            j = float(values.mean())
            if arm == "COAML":
                baseline = j
            rows.append({"arm": arm, "selection": selection, "seed": seed, "instance_id": identifier,
                "graph_fingerprint": observed.graph_fingerprint, "n_jobs": observed.problem.n_jobs,
                "C": c, "D": j-c, "J": j, "baseline_J": baseline, "delta_J": j-baseline,
                "percent_improvement": 100*(baseline-j)/baseline, "seconds": perf_counter()-tick,
                "scenario_stream": split, "scenario_draw_index": 0, "n_scenarios": count,
                "scenario_bank_sha256": bank_hash, "actor_sha256": policy.fingerprints()["actor"]})
            # Full identities remain in the payload/CSV. Short immutable names
            # leave room for atomic staging on Windows without long-path policy.
            publish_tensors(directory/f"paired/{identifier[:12]}_{arm}_{selection[0]}_{seed}.pt",
                {"instance_id": identifier, "scenario_bank_sha256": bank_hash,
                 "J": torch.tensor(values), "C": c})
            scenario_evaluations += count
            constructions += 1
        if scenario_fingerprint(bank) != bank_hash:
            raise ValueError("Evaluation mutated paired execution bank")
    summaries = {}
    for arm in config.arms:
        for selection in ("selected", "final"):
            chosen = [r for r in rows if r["arm"] == arm and r["selection"] == selection]
            if not chosen:
                continue
            summaries[f"{arm}_{selection}"] = {
                "ensemble": cluster_summary(chosen, config.bootstrap_replicates, derive_seed(config.dataset_seed, "bootstrap", arm, selection)),
                "per_seed": {str(s): cluster_summary([r for r in chosen if r["seed"] == s], config.bootstrap_replicates,
                    derive_seed(config.dataset_seed, "bootstrap", arm, selection, s)) for s in sorted({r["seed"] for r in chosen})},
                "all_seed_mean_differences_negative": all(np.mean([r["delta_J"] for r in chosen if r["seed"] == s]) < 0
                    for s in {r["seed"] for r in chosen})}
    contrasts = factorial_contrasts(rows, config)
    save_csv(directory/"per_project.csv", rows)
    per_seed_rows = [{"arm_selection": arm, "seed": seed, "size": size, **metrics}
        for arm, summary in summaries.items() for seed, results in summary["per_seed"].items() for size, metrics in results.items()]
    save_csv(directory/"per_seed.csv", per_seed_rows)
    report = {"split": split, "config": config.to_dict(), "dataset_sha256": dataset.sha256,
        "summaries": summaries, "factorial_contrasts": contrasts,
        "partial_factorial": len(trials) != len(config.tasks),
        "interval_limitation": "Project variation conditional on trained seeds; validation intervals do not remove selection optimism.",
        "compute": {"schedule_constructions": constructions, "scenario_schedule_evaluations": scenario_evaluations,
                    "joint_scenarios_generated": len(identifiers)*count, "seconds": perf_counter()-begin}}
    publish_json(directory/"summary.json", report)
    lines = ["# COAML large-scale schedule evaluation", "", f"Split: {split}. Lower J is better.", "",
        "| Arm / checkpoint | Mean J | C | D | Delta J | Paired 95% interval |", "|---|---:|---:|---:|---:|---|"]
    for arm, summary in summaries.items():
        m = summary["ensemble"]["all"]
        lines.append(f"| {arm} | {m['mean_J']:.5f} | {m['mean_C']:.5f} | {m['mean_D']:.5f} | {m['mean_delta_J']:.5f} | {m['delta_J_CI95']} |")
    lines += ["", report["interval_limitation"], "",
        "Incomplete factorials cannot identify individual intervention effects. Candidate-bank MC-best values are not independent policy improvement."]
    (directory/"report.md").write_text("\n".join(lines)+"\n", encoding="utf-8")
    return {"directory": str(directory), **report}


def factorial_contrasts(rows, config):
    result = {}
    for selection in ("selected", "final"):
        lookup = {(r["arm"], r["seed"], r["instance_id"]): r for r in rows if r["selection"] == selection}
        for name, weights in (("B-A", {"B": 1, "A": -1}), ("D-C", {"D": 1, "C": -1}),
                ("C-A", {"C": 1, "A": -1}), ("D-B", {"D": 1, "B": -1}),
                ("D-C-B+A", {"D": 1, "C": -1, "B": -1, "A": 1})):
            identifiers = {(r["seed"], r["instance_id"]) for r in rows if r["arm"] in weights and r["selection"] == selection}
            paired = []
            for seed, identifier in sorted(identifiers):
                if not all((arm, seed, identifier) in lookup for arm in weights):
                    continue
                reference = lookup[(next(iter(weights)), seed, identifier)]
                value = sum(w*lookup[(arm, seed, identifier)]["J"] for arm, w in weights.items())
                paired.append({**reference, "delta_J": value, "J": value, "C": 0., "D": 0.})
            if paired:
                result[f"{selection}:{name}"] = cluster_summary(paired, config.bootstrap_replicates,
                    derive_seed(config.dataset_seed, "contrast", name, selection))
    return result


def training_report(directory):
    """Standalone Plotly curves and flat CSVs; no new evaluation scenarios."""
    directory = Path(directory)
    result = json.loads((directory/"result.json").read_bytes()) if (directory/"result.json").exists() else {}
    state = result
    if not state and list((directory/"checkpoints").glob("*.pt")):
        from srl.large_scale_coaml.common import read_tensors
        checkpoint = max((directory/"checkpoints").glob("*.pt"), key=lambda p: p.stat().st_mtime_ns)
        state = read_tensors(checkpoint)
    progress_paths = ([directory/p for _, p in sorted(state["progress_files"].items(), key=lambda item: int(item[0]))]
                      if "progress_files" in state else sorted((directory/"progress").glob("episode_*.json")))
    validation_paths = ([directory/p for _, p in sorted(state["validation_files"].items(), key=lambda item: int(item[0]))]
                        if "validation_files" in state else sorted((directory/"validation").glob("episode_*.json")))
    progress = [json.loads(p.read_bytes()) for p in progress_paths]
    episodes = [p["episode"] for p in progress]
    critics = [{"episode": p["episode"]["episode"], **r} for p in progress for r in p["critic"]]
    actors = [{"episode": p["episode"]["episode"], **r} for p in progress for r in p["actor"]]
    validations = [json.loads(p.read_bytes()) for p in validation_paths]
    output = directory/"reports"/digest_json({"progress": [p.name for p in progress_paths],
        "validation": [p.name for p in validation_paths], "status": result.get("status", "partial")})[:12]
    output.mkdir(parents=True, exist_ok=True)
    # Diagnostic rows are sparse; give CSV a union schema.
    for name, rows in (("training_episodes", episodes), ("critic_updates", critics), ("actor_updates", actors),
            ("validation_projects", [{"episode": v["episode"], **r} for v in validations for r in v["rows"]]),
            ("critic_diagnostics", [{"episode": v["episode"], **r} for v in validations for r in v["critic_diagnostics"]])):
        if rows:
            keys = sorted({k for r in rows for k in r})
            save_csv(output/f"{name}.csv", [{k: r.get(k) for k in keys} for r in rows])
    from srl.large_scale_coaml.common import read_tensors
    bank_paths = {}
    for path in sorted((directory/"shards/banks").glob("*.pt"), key=lambda p: p.stat().st_mtime_ns):
        bank = read_tensors(path)
        bank_paths[bank["bank_id"]] = (path, bank)
    exposure = []
    for identifier, (path, bank) in sorted(bank_paths.items()):
        provenance = bank["provenance"]
        exposure.append({"bank_id": identifier, "instance_id": provenance["instance_id"],
            "policy_version": bank["policy_version"], "continuation_actor_sha256": provenance["continuation_actor_sha256"],
            "optimizer_visits": result.get("bank_visits", {}).get(identifier, state.get("bank_pool", {}).get("visits", {}).get(identifier, 0)),
            "evaluated_actions": len(bank["actions"]), "seconds": provenance["seconds"],
            "n_scenarios": provenance["n_scenarios"], "diversity": provenance["diversity"],
            "calls": provenance["calls"], "artifact": path.relative_to(directory).as_posix()})
    if exposure:
        save_csv(output/"bank_exposure.csv", exposure)
    observed_attempts = [json.loads(p.read_bytes()) for p in (directory/"attempts").glob("*.json")]
    diagnostic_summary = {"critic_clipping_fraction": float(np.mean([r["clipped"] for r in critics])) if critics else None,
        "actor_clipping_fraction": float(np.mean([r["grad_norm"] > result.get("config", state.get("config", {})).get("max_grad_norm", 1.) for r in actors])) if actors else None,
        "banks_collected": len(exposure), "banks_never_sampled": sum(r["optimizer_visits"] == 0 for r in exposure),
        "observed_attempt_wall_seconds": sum(r["wall_seconds"] for r in observed_attempts),
        "unindexed_progress_files": len(list((directory/"progress").glob("*.json")))-len(progress_paths),
        "compute": result.get("compute", state.get("compute", {})),
        "peak_rss_bytes": result.get("peak_rss_bytes"),
        "hard_kill_limitation": "Partial work after the last durable event cannot be timed exactly; orphan artifacts are retained."}
    publish_json(output/"diagnostics_summary.json", diagnostic_summary)
    from plotly.subplots import make_subplots
    import plotly.graph_objects as go
    figure = make_subplots(rows=3, cols=2, subplot_titles=("Validation J", "Validation C and D", "Actor drift",
        "Critic losses", "Pre-clipping norm", "Gradient contributions"))
    figure.add_trace(go.Scatter(x=[r["episode"] for r in validations], y=[r["mean_J"] for r in validations], name="J"), row=1, col=1)
    for metric in ("mean_C", "mean_D"):
        figure.add_trace(go.Scatter(x=[r["episode"] for r in validations], y=[r[metric] for r in validations], name=metric), row=1, col=2)
    figure.add_trace(go.Scatter(x=[r["episode"] for r in episodes], y=[r["relative_parameter_l2"] for r in episodes], name="relative actor drift"), row=2, col=1)
    for metric in ("td3_loss", "anchor_loss", "weighted_gap_loss"):
        figure.add_trace(go.Scatter(x=[r["update"] for r in critics], y=[r[metric] for r in critics], name=metric), row=2, col=2)
    figure.add_trace(go.Scatter(x=[r["update"] for r in critics], y=[r["pre_clip_norm"] for r in critics], name="critic norm"), row=3, col=1)
    for objective in ("td3", "anchor", "gap"):
        for group in ("encoder", "action_mlp", "q_head"):
            chosen = [r for r in critics if objective in r.get("objective_gradient_norms", {})]
            if chosen:
                figure.add_trace(go.Scatter(x=[r["update"] for r in chosen],
                    y=[r["objective_gradient_norms"][objective][group] for r in chosen], name=f"{objective}:{group}"), row=3, col=2)
    figure.update_layout(height=1100, title="Large-scale COAML training; schedule quality is primary")
    figure.write_html(output/"training_curves.html", include_plotlyjs=True, div_id="coaml200-training")
    text = ["# Large-scale COAML run", "", f"Status: {result.get('status', 'partial')}",
        f"Arm: {result.get('arm')}; seed: {result.get('seed')}", "",
        "This training report is not a reserved-test improvement claim.", "",
        "```json", json.dumps({k: result.get(k) for k in ("best", "first_actor_update", "critic_updates", "actor_updates", "scale", "gap_weight", "compute")}, indent=2), "```"]
    (output/"report.md").write_text("\n".join(text)+"\n", encoding="utf-8")
    return {"directory": str(output), "episodes": len(episodes), "critic_rows": len(critics), "validation_rounds": len(validations)}
