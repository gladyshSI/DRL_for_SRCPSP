"""Evidence tables, paired project bootstrap, and streaming training summaries."""

from collections import defaultdict
import math
import re


TOLERANCE = 1e-10
BOOTSTRAP_SEED = 20261110


def numeric_fields(value, prefix=""):
    for key, item in value.items():
        name = f"{prefix}.{key}" if prefix else key
        if isinstance(item, dict):
            yield from numeric_fields(item, name)
        elif isinstance(item, (int, float)):
            if not math.isfinite(item):
                raise ValueError(f"Nonfinite recorded metric: {name}")
            yield name, float(item)


class Moment:
    def __init__(self):
        self.n, self.mean, self.m2, self.maximum = 0, 0., 0., -math.inf

    def add(self, value):
        self.n += 1
        delta = value-self.mean
        self.mean += delta/self.n
        self.m2 += delta*(value-self.mean)
        self.maximum = max(self.maximum, value)


def _project_rows(rows):
    import numpy as np
    groups = defaultdict(list)
    for row in rows:
        if row.get("status") == "complete" and row.get("J") is not None:
            groups[row["project"]].append(row)
    result = {}
    for project, part in sorted(groups.items()):
        signatures = {(r["n_jobs"], r["scenario_bank_sha256"], r["n_scenarios"]) for r in part}
        if len(signatures) != 1:
            raise ValueError("Unpaired project/scenario signatures")
        result[project] = {**part[0], **{k: float(np.mean([r[k] for r in part])) for k in ("C", "D", "J")},
                           "seed_rows": len(part)}
    return result


def bootstrap(delta, reference, sizes, *, replicates=10000):
    import numpy as np
    delta, sizes = np.asarray(delta, dtype=float), np.asarray(sizes)
    if not len(delta):
        return None, None, None, None
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    sampled = np.zeros(replicates)
    bases = np.zeros(replicates) if reference is not None else None
    if reference is not None:
        reference = np.asarray(reference, dtype=float)
    for size in sorted(set(sizes.tolist())):
        ids = np.flatnonzero(sizes == size)
        draws = ids[rng.integers(len(ids), size=(replicates, len(ids)))]
        sampled += delta[draws].sum(axis=1)/len(delta)
        if bases is not None:
            bases += reference[draws].sum(axis=1)/len(delta)
    low, high = np.quantile(sampled, [.025, .975])
    if bases is None or (bases <= 0).any():
        return float(low), float(high), None, None
    pct_low, pct_high = np.quantile(-100*sampled/bases, [.025, .975])
    return float(low), float(high), float(pct_low), float(pct_high)


def paired_statistics(left, right, *, label, reference_name, replicates=10000):
    import numpy as np
    a, b = _project_rows(left), _project_rows(right)
    common = sorted(a.keys() & b.keys())
    for project in common:
        if any(a[project][k] != b[project][k] for k in ("n_jobs", "scenario_bank_sha256", "n_scenarios")):
            raise ValueError(f"Unpaired comparison: {label}/{reference_name}/{project}")
    result = []
    for size in ("all", 32, 62):
        projects = [p for p in common if size == "all" or a[p]["n_jobs"] == size]
        if not projects:
            result.append({"method": label, "reference": reference_name, "size": size, "paired_projects": 0})
            continue
        delta = [a[p]["J"]-b[p]["J"] for p in projects]
        base = [b[p]["J"] for p in projects]
        low, high, plow, phigh = bootstrap(delta, base, [a[p]["n_jobs"] for p in projects], replicates=replicates)
        result.append({"method": label, "reference": reference_name, "size": size, "paired_projects": len(projects),
            "left_available_projects": sum(size == "all" or r["n_jobs"] == size for r in a.values()),
            "right_available_projects": sum(size == "all" or r["n_jobs"] == size for r in b.values()),
            "mean_delta_J": float(np.mean(delta)), "median_delta_J": float(np.median(delta)),
            "mean_delta_C": float(np.mean([a[p]["C"]-b[p]["C"] for p in projects])),
            "mean_delta_D": float(np.mean([a[p]["D"]-b[p]["D"] for p in projects])),
            "percent_improvement": float(-100*np.mean(delta)/np.mean(base)) if np.mean(base) > 0 else None,
            "delta_J_CI95_low": low, "delta_J_CI95_high": high,
            "percent_improvement_CI95_low": plow, "percent_improvement_CI95_high": phigh,
            "left_better": sum(v < -TOLERANCE for v in delta), "ties": sum(abs(v) <= TOLERANCE for v in delta),
            "right_better": sum(v > TOLERANCE for v in delta)})
    return result


def performance_tables(rows, *, replicates=10000):
    import numpy as np
    methods = defaultdict(list)
    for row in rows:
        methods[row["method"]].append(row)
    for arm in "ABCD":
        for selection in ("selected", "final"):
            methods[f"post_{arm}_seed_mean_{selection}"] = [r for seed in range(3)
                for r in methods.get(f"post_{arm}_seed{seed}_{selection}", [])]
    summaries = []
    for name, part in sorted(methods.items()):
        projects = list(_project_rows(part).values())
        for size in ("all", 32, 62):
            chosen = [r for r in projects if size == "all" or r["n_jobs"] == size]
            summaries.append({"method": name, "size": size, "projects": len(chosen),
                **{f"mean_{k}": float(np.mean([r[k] for r in chosen])) if chosen else None for k in ("J", "C", "D")},
                "median_J": float(np.median([r["J"] for r in chosen])) if chosen else None})
    paired = []
    for name, part in sorted(methods.items()):
        if name != "COAML_initial":
            paired += paired_statistics(part, methods["COAML_initial"], label=name, reference_name="COAML_initial", replicates=replicates)
        if not name.startswith("CP-"):
            for reference in ("CP-LEX", "CP-J"):
                paired += paired_statistics(part, methods.get(reference, []), label=name, reference_name=reference, replicates=replicates)
    for selection in ("selected", "final"):
        name = "scratch_D_seed0_"+selection
        for reference in ("scratch_D_seed0_initial", "post_D_seed0_"+selection):
            paired += paired_statistics(methods.get(name, []), methods.get(reference, []), label=name,
                                        reference_name=reference, replicates=replicates)
    # Method means on one common intersection: different coverage cannot masquerade as a method effect.
    cp_sets = [set(_project_rows(methods.get(name, []))) for name in ("CP-LEX", "CP-J")]
    common_cp = set.intersection(*cp_sets)
    common_summary = []
    for row in summaries:
        part = [r for r in _project_rows(methods[row["method"]]).values() if r["project"] in common_cp and
                (row["size"] == "all" or r["n_jobs"] == row["size"])]
        common_summary.append({"method": row["method"], "size": row["size"], "projects": len(part),
            **{f"mean_{k}": float(np.mean([r[k] for r in part])) if part else None for k in ("J", "C", "D")}})
    seeds = []
    for arm in "ABCD":
        for selection in ("selected", "final"):
            for size in ("all", 32, 62):
                means = [r["mean_J"] for r in summaries if re.fullmatch(f"post_{arm}_seed[012]_{selection}", r["method"]) and
                         r["size"] == size and r["mean_J"] is not None]
                seeds.append({"arm": arm, "selection": selection, "size": size, "n_seeds": len(means),
                    "seed_mean_J_std": float(np.std(means, ddof=1)) if len(means) > 1 else None,
                    "seed_mean_J_min": min(means) if means else None, "seed_mean_J_max": max(means) if means else None})
    contrasts = []
    coefficients = {"B-A": {"A": -1, "B": 1}, "D-C": {"C": -1, "D": 1},
        "C-A": {"A": -1, "C": 1}, "D-B": {"B": -1, "D": 1}, "D-C-B+A": {"D": 1, "C": -1, "B": -1, "A": 1}}
    for selection in ("selected", "final"):
        for contrast, weights in coefficients.items():
            arms = {a: _project_rows(methods[f"post_{a}_seed_mean_{selection}"]) for a in weights}
            common = sorted(set.intersection(*(set(a) for a in arms.values())))
            for size in ("all", 32, 62):
                ids = [p for p in common if size == "all" or next(iter(arms.values()))[p]["n_jobs"] == size]
                values = [sum(weight*arms[a][p]["J"] for a, weight in weights.items()) for p in ids]
                sizes = [next(iter(arms.values()))[p]["n_jobs"] for p in ids]
                low, high, _, _ = bootstrap(values, None, sizes, replicates=replicates)
                contrasts.append({"contrast": contrast, "selection": selection, "size": size, "projects": len(ids),
                    "mean_J_contrast": float(np.mean(values)) if values else None, "CI95_low": low, "CI95_high": high})
    return {"performance": summaries, "common_coverage_performance": common_summary, "paired": paired,
            "seed_variability": seeds, "factorial_contrasts": contrasts}


def training_tables(inv, project_labels):
    import numpy as np
    curves, windows, diagnostics, learning, metadata, alignment = [], [], [], [], [], []
    for run in inv.runs:
        state, label = run["state"], run["label"]
        moments, window_episodes = defaultdict(Moment), []
        counts_at_episode = {0: {"critic_updates": 0, "actor_updates": 0, "actor_attempts": 0}}
        for number, path in sorted(state["progress_files"].items(), key=lambda pair: int(pair[0])):
            number = int(number)
            value = inv.snapshot.json(run["directory"]/path)
            episode = value["episode"]
            if episode["episode"] != number:
                raise ValueError("Progress manifest episode differs")
            window_episodes.append(episode)
            for kind, records in (("episode", [episode]), ("critic", value["critic"]), ("actor", value["actor"])):
                for record in records:
                    for key, metric in numeric_fields(record):
                        if key not in ("episode", "update", "update_index", "n_jobs", "instance_id", "num_graphs"):
                            moments[kind+"."+key].add(metric)
            if number % 100 == 0:
                counts_at_episode[number] = {k: episode[k] for k in ("critic_updates", "actor_updates", "actor_attempts")}
                row = {"run": label, "episode_start": number-99, "episode_end": number,
                    "episodes_32_jobs": sum(e["n_jobs"] == 32 for e in window_episodes),
                    "episodes_62_jobs": sum(e["n_jobs"] == 62 for e in window_episodes),
                    **{k+"_at_end": episode.get(k) for k in ("critic_updates", "actor_updates", "actor_attempts",
                        "replay_entries", "replay_bytes", "eligible_banks", "expired_banks", "parameter_l2", "relative_parameter_l2")}}
                for key, moment in sorted(moments.items()):
                    row[key+".mean"] = moment.mean
                    # The sample count distinguishes missing diagnostics from zero-valued metrics.
                    row[key+".n"] = moment.n
                    if key.endswith(("loss", "grad_norm", "pre_clip_norm", "telescoping_error")):
                        row[key+".max"] = moment.maximum
                        row[key+".std"] = (moment.m2/max(1, moment.n-1))**.5
                windows.append(row)
                moments, window_episodes = defaultdict(Moment), []
        initial = run["validations"][0]
        own_baseline = {r["instance_id"]: r for r in initial["rows"]}
        for validation in run["validations"]:
            episode = validation["episode"]
            for size in ("all", 32, 62):
                part = [r for r in validation["rows"] if size == "all" or r["n_jobs"] == size]
                curves.append({"run": label, "episode": episode, "size": size, "projects": len(part),
                    **counts_at_episode[episode], **{f"mean_{k}": float(np.mean([r[k] for r in part])) for k in ("J", "C", "D")},
                    "median_J": float(np.median([r["J"] for r in part])),
                    "delta_J_from_own_initial": float(np.mean([r["J"]-own_baseline[r["instance_id"]]["J"] for r in part])),
                    "delta_J_from_frozen_COAML": float(np.mean([r["J"]-r["baseline_J"] for r in part])),
                    "projects_better_than_own_initial": sum(r["J"] < own_baseline[r["instance_id"]]["J"]-TOLERANCE for r in part),
                    "parameter_l2": validation.get("parameter_l2"), "relative_parameter_l2": validation.get("relative_parameter_l2")})
            groups = defaultdict(list)
            for bank in validation["critic_diagnostics"]:
                role = "fixed_state_probe" if bank.get("fixed_state_probe") else bank["role"]
                groups[role, bank["n_jobs"]].append(bank)
            for (role, size), part in sorted(groups.items()):
                total = sum(b.get("resolved_pairs", 0) for b in part)
                metric_moments = defaultdict(Moment)
                for bank in part:
                    for key, value in numeric_fields(bank):
                        if key not in ("ranking_accuracy", "resolved_pairs", "n_jobs", "policy_version", "scenario_seed", "scenario_draw_index"):
                            metric_moments[key].add(value)
                diagnostics.append({"run": label, "episode": episode, "role": role, "size": size,
                    "banks": len(part), "resolved_pairs": total,
                    "resolved_pair_weighted_ranking_accuracy": sum(b.get("resolved_pairs", 0)*(b.get("ranking_accuracy") or 0) for b in part)/total if total else None,
                    **{key+".mean": v.mean for key, v in sorted(metric_moments.items())},
                    **{key+".n": v.n for key, v in sorted(metric_moments.items())}})
        vals = run["validations"]
        recent = [v for v in vals if v["episode"] >= 1500]
        learning.append({"run": label, "initial_J": initial["mean_J"], "selected_J": state["best"]["mean_J"],
            "selected_episode": state["best"]["episode"], "final_J": vals[-1]["mean_J"],
            "final_minus_initial_J": vals[-1]["mean_J"]-initial["mean_J"],
            "final_minus_selected_J": vals[-1]["mean_J"]-state["best"]["mean_J"],
            "last_500_episode_J_slope": float(np.polyfit([v["episode"] for v in recent], [v["mean_J"] for v in recent], 1)[0]),
            "normalized_area_delta_from_initial": float(np.trapezoid([v["mean_J"]-initial["mean_J"] for v in vals], [v["episode"] for v in vals])/2000),
            "critic_updates": state["critic_updates"], "actor_updates": state["actor_updates"],
            "actor_attempts": state["actor_attempts"], "skipped_actor_updates": state["skipped_actor_updates"],
            "first_actor_update": state["first_actor_update"]})
        metadata.append({"run": label, **{key: state.get(key) for key in ("best", "initial_fingerprints", "final_fingerprints", "compute",
            "environment", "code", "peak_rss_bytes", "peak_cuda_allocated_bytes", "calibration_identity",
            "expired_banks", "scale", "gap_weight")},
            "project_visit_count": len(state["project_visits"]),
            "project_visits_min": min(state["project_visits"].values(), default=None),
            "project_visits_max": max(state["project_visits"].values(), default=None),
            "bank_visit_count": len(state["bank_visits"]),
            "bank_visits_total": sum(state["bank_visits"].values())})
    for episode in range(0, 2001, 100):
        for size in ("all", 32, 62):
            chosen = {r["run"]: r for r in curves if r["episode"] == episode and r["size"] == size and
                      r["run"] in ("scratch_D_seed0", "post_D_seed0")}
            if len(chosen) == 2:
                a, b = chosen["scratch_D_seed0"], chosen["post_D_seed0"]
                alignment.append({"episode": episode, "size": size,
                    "scratch_J": a["mean_J"], "post_D_seed0_J": b["mean_J"],
                    "scratch_minus_post_J": a["mean_J"]-b["mean_J"],
                    "scratch_change_from_initial": a["delta_J_from_own_initial"],
                    "post_change_from_initial": b["delta_J_from_own_initial"],
                    "difference_in_changes": a["delta_J_from_own_initial"]-b["delta_J_from_own_initial"],
                    **{f"scratch_{k}": a[k] for k in ("critic_updates", "actor_updates", "actor_attempts")},
                    **{f"post_{k}": b[k] for k in ("critic_updates", "actor_updates", "actor_attempts")}})
    return {"validation_curves": curves, "training_windows": windows, "critic_diagnostics": diagnostics,
        "learning": learning, "run_metadata": metadata, "scratch_vs_post_alignment": alignment}


def solver_table(inv):
    rows = []
    for item in inv.tasks:
        task, result = item["task"], item["result"]
        native = result.get("native_final") or (item["incumbent"]["native"] if item["incumbent"] else {})
        infos = native.get("solver_infos", {})
        attempts, peak, wall = 0, None, 0.
        for path in sorted(inv.snapshot.path(item["directory"]/"attempts").glob("*/accounting.json")):
            accounting = inv.snapshot.json(path)
            attempts += 1
            wall += accounting.get("attempt_wall_seconds", 0)
            memory = accounting.get("peak_process_tree_rss_bytes")
            if memory is not None:
                peak = max(peak or 0, memory)
        rows.append({**task, "status": result["status"], "has_incumbent": item["incumbent"] is not None,
            "best_incumbent_sha256": result.get("best_incumbent_sha256"),
            "search_seconds_charged": result["budget"]["charged_seconds"],
            "allocated_core_seconds_for_charged_search": 2*result["budget"]["charged_seconds"],
            "budget_uncertain": result["budget"]["uncertain_hard_kill"], "attempts": attempts,
            "recorded_attempt_wall_seconds": wall, "peak_process_tree_RSS_bytes": peak,
            "sample_model_optimal": native.get("optimal"), "search_status": native.get("search_status"),
            "stop_cause": native.get("stop_cause"), "effective_search_workers": infos.get("EffectiveWorkers"),
            "native_search_resource_info": {k: v for k, v in infos.items() if re.search(
                "worker|thread|version|fail|branch|choice|memory|time|numberofvariables|numberofconstraints", k, re.I)},
            "native_objective_values": native.get("objective_values"), "native_objective_bounds": native.get("objective_bounds"),
            "native_objective_gaps": native.get("objective_gaps"), "solver_seconds": native.get("solver_seconds"),
            "solver_failure": result.get("solver_failure", {}).get("error") if result.get("solver_failure") else None})
    return rows
