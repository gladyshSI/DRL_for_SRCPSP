"""Reproduce the CPAIOR comparisons from the archived Step 11 scores."""

import argparse
from collections import Counter, defaultdict
from dataclasses import asdict
from math import isfinite, sqrt
from pathlib import Path
from statistics import mean, stdev
from zipfile import BadZipFile

import numpy as np

from srl.cplex_scratch_comparison.common import file_hash
from srl.cpaior.analysis_archive import CaseArchive, CaseJournals, _require, read_series
from srl.cpaior.analysis_distance import join_objective_distances, read_case_distances
from srl.cpaior.final_runs import series_path
from srl.cpaior.manifest import manifest_settings, DEFAULT_MANIFEST, load_manifest
from srl.cpaior.offline import verify_deployment
from srl.cpaior.pilot import ROUTES
from srl.cpaior.protocol import PublicProject, fingerprint, integer
from srl.cpaior.runner import ADAPTIVE, CP_DET, CP_LEX, FIXED, FROZEN, METHODS, inventory, read_json

ASSIGNMENT, BUFFER, JOINT = tuple(ADAPTIVE)
COMPARATORS = METHODS[1:]
PILOT_STAGES = tuple(ROUTES)
TABLES = ("scores", "contrasts", "case_statistics", "cohort_statistics", "payoff", "endpoints", "downside",
          "compute", "training", "offline_scores", "fixed_order", "empirical_external", "episodes", "coverage",
          "pilot_coverage", "buffer_ranking", "one_plan_search", "distribution_distance", "objective_vs_distance")
ARCHIVE_ERRORS = (OSError, ValueError, TypeError, KeyError, IndexError, EOFError, BadZipFile)


def primary_design(manifest):
    return {"method": BUFFER, "comparator": FROZEN, "metric": "paired-next-plan-gain",
            "history": manifest.checkpoints, "case_weights": "equal", "checkpoint_weights": "equal"}


def protocol_inputs(manifest, path):
    protocol = read_json(path)
    matrix = protocol["matrix"]
    expected_matrix = inventory(manifest, sorted({row["replicate"] for row in matrix}),
                                sorted({row["learner_seed"] for row in matrix}))
    episodes = integer(protocol["episodes"], "Episode budget", 1)
    _require(protocol["schema_version"] == 1 and protocol["manifest_hash"] == fingerprint(manifest_settings(manifest))
             and fingerprint(matrix) == fingerprint(expected_matrix)
             and fingerprint(protocol["primary_contrast"]) == fingerprint(primary_design(manifest))
             and 0 < protocol["practical_margin"] < float("inf")
             and episodes <= min(manifest.assignment_srl.episode_cap, manifest.buffer_ppo.episode_cap)
             and "pilot_provenance" in protocol,
             "Protocol lock disagrees with the manifest, matrix or primary contrast")
    _require(manifest.split == "development" or (manifest.split == "test"
             and set(protocol["pilot_provenance"]) == set(PILOT_STAGES)),
             "The test cohort requires all four locked cluster pilot reports")
    return protocol


def _weight(weights, terms, scale=1.0):
    for row, value in terms:
        weights[row["plan_hash"]] += value * scale


def _estimate(terms, metric="external_cost"):
    return sum(weight * row[metric] for row, weight in terms)


def _se(vector):
    return float(vector.std(ddof=1) / sqrt(len(vector))) if len(vector) > 1 else None


def _sum_vector(archive, weights):
    total = np.zeros(archive.bank.scenario_count)
    for digest, weight in weights.items():
        if weight:
            total += weight * archive.vector(digest)
    return total


def _case_aggregate(archive, banks, samples, h):
    errors = {}
    if h is None:
        # Read each release vector once when combining the full horizon for several methods.
        terms_by_plan = defaultdict(list)
        totals = {key: np.zeros(archive.bank.scenario_count) for key in samples}
        for key, weights in banks.items():
            count = len(samples[key])
            for digest, weight in weights.items():
                if weight:
                    terms_by_plan[digest].append((key, weight / count))
        for digest, terms in terms_by_plan.items():
            vector = archive.vector(digest)
            for key, weight in terms:
                totals[key] += weight * vector
        errors = {key: _se(vector) for key, vector in totals.items()}
    rows = []
    for (experiment, name), observations in samples.items():
        estimates = [estimate for _, estimate in observations]
        stream_means = defaultdict(list)
        for series, estimate in observations:
            stream_means[series["series_id"]].append(estimate)
        stream_avgs = [mean(values) for values in stream_means.values()]
        nested = [stdev(values) ** 2 for values in stream_means.values() if len(values) > 1]
        # Same scenario order and common bank across all streams and learner seeds in a case.
        if h is None:
            paired_se = errors[experiment, name]
        else:
            weights = {digest: value / len(estimates) for digest, value in banks[experiment, name].items()}
            paired_se = _se(_sum_vector(archive, weights))
        rows.append({"experiment": experiment, "contrast": name, "history": h,
                     "case_id": archive.case.case_id, "graph_id": archive.case.graph.graph_id,
                     "productive_jobs": archive.case.graph.productive_size, "law": archive.case.law_id,
                     "estimate": mean(estimates), "paired_mc_se": paired_se,
                     "scenarios": archive.bank.scenario_count, "external_bank_id": archive.bank.bank_id,
                     "series_count": len(estimates), "expected_series": len(archive.entries),
                     "stream_count": len(stream_avgs),
                     "within_case_sd": stdev(estimates) if len(estimates) > 1 else None,
                     "between_stream_sd": stdev(stream_avgs) if len(stream_avgs) > 1 else None,
                     "within_stream_seed_sd": sqrt(mean(nested)) if nested else None,
                     "offline_index_path": str(archive.index_path)})
    return rows


def _contrast(experiment, name, series, h, terms):
    return {**series, "experiment": experiment, "contrast": name, "history": h,
            "estimate": _estimate(terms), "planned_length_effect": _estimate(terms, "planned_length"),
            "start_delay_effect": _estimate(terms, "external_start_delay"),
            "external_bank_id": terms[0][0]["external_bank_id"],
            "terms": [{"method": row["method"], "kind": row["kind"], "history": row["history"],
                       "weight": weight, "plan_hash": row["plan_hash"], "planned_length": row["planned_length"],
                       "commit_path": row["commit_path"]} for row, weight in terms]}


def _comparisons(releases, reference, h, checkpoint):
    frozen = releases[h, FROZEN]
    costs = {method: releases[h, method] for method in METHODS}
    yield "B", "frozen_refresh", [(reference, 1), (frozen, -1)]
    if h == 1:
        yield "A", "frozen_reference_cost", [(reference, 1)]
        for method in (CP_DET, CP_LEX):
            yield "A", f"{method}_vs_reference", [(reference, 1), (costs[method], -1)]
    if checkpoint:
        for method in METHODS:
            yield "quality", method, [(costs[method], 1)]
        for method in COMPARATORS:
            yield "C" if method in (ASSIGNMENT, BUFFER) else "next_plan", method, [(frozen, 1), (costs[method], -1)]
        for method in (ASSIGNMENT, BUFFER):
            yield "D", f"joint_vs_{method}", [(costs[method], 1), (costs[JOINT], -1)]
        yield "D", "interaction", [(costs[JOINT], 1), (costs[ASSIGNMENT], -1), (costs[BUFFER], -1), (frozen, 1)]


def first_positive_suffix(outcomes):
    """First examined index whose value and every later value are strictly positive."""
    first = None
    for h, value in reversed(outcomes):
        if value <= 0:
            break
        first = h
    return first


def _payoff(archive, data, manifest, checkpoint_gains):
    series, releases = data["series"], data["releases"]
    deploy_history = range(1, manifest.max_history)
    payoff, endpoints, weight_sets = [], [], {}
    for method in COMPARATORS:
        expected_total = realized_total = 0.0
        path, weights = [], Counter()
        for h in deploy_history:
            frozen, candidate = releases[h, FROZEN], releases[h, method]
            terms = [(frozen, 1), (candidate, -1)]
            expected, realized = _estimate(terms), _estimate(terms, "realized_cost")
            _weight(weights, terms)
            expected_total += expected
            realized_total += realized
            path.append({**series, "history": h, "method": method, "observation_index": h + 1,
                         "expected_gain": expected, "realized_gain": realized,
                         "expected_cumulative_gain": expected_total, "realized_cumulative_gain": realized_total,
                         "expected_harm": expected < 0, "realized_harm": realized < 0,
                         "frozen_plan_hash": frozen["plan_hash"], "candidate_plan_hash": candidate["plan_hash"],
                         "external_bank_id": archive.bank.bank_id, "realized_bank_id": candidate["realized_bank_id"],
                         "commit_path": candidate["commit_path"], "realized_path": candidate["realized_path"]})
        payoff.extend(path)
        sustained = first_positive_suffix(checkpoint_gains[method])
        endpoint = {**series, "method": method, "deployment_count": len(path),
                    "checkpoint_count": len(checkpoint_gains[method]), "first_sustained_checkpoint": sustained,
                    "sustained_censored": sustained is None, "last_checkpoint": manifest.checkpoints[-1],
                    "changed_frozen_plans": sum(releases[h, FROZEN]["plan_hash"] !=
                                                releases[h - 1, FROZEN]["plan_hash"]
                                                for h in range(2, manifest.max_history + 1))}
        for label in ("expected", "realized"):
            total = expected_total if label == "expected" else realized_total
            curve = [(row["history"], row[f"{label}_cumulative_gain"]) for row in path]
            payback = first_positive_suffix(curve)
            endpoint.update({f"{label}_total": total, f"{label}_payback": payback,
                             f"{label}_payback_censored": payback is None if path else None,
                             f"{label}_end_harmed": total < 0 if path else None,
                             f"{label}_harm_count": sum(row[f"{label}_harm"] for row in path),
                             f"{label}_first_gain": path[0][f"{label}_gain"] if path else None,
                             f"{label}_worst_cumulative": min((value for _, value in curve), default=None)})
        endpoints.append(endpoint)
        weight_sets["F", method] = weights, expected_total
    return payoff, endpoints, weight_sets


def _fixed(data, build_terms):
    controls_by_h = defaultdict(dict)
    for row in data["controls"]:
        controls_by_h[row["history"]][row["variant"]] = row
    # Only new solves have new native effort. Carried variants still have external scores.
    for h, variants in controls_by_h.items():
        parent = variants["original"]
        for label in ("reconstructed", "optimized"):
            row = variants[label]
            if row["plan_hash"] is None:
                continue
            for baseline in ([parent, variants["reconstructed"]] if label == "optimized" else [parent]):
                if baseline["plan_hash"] is None:
                    continue
                name = f'{label}_vs_{baseline["variant"]}'
                terms = [(dict(item, method=FIXED, kind=item["variant"]), weight)
                         for item, weight in ((baseline, 1), (row, -1))]
                row[f'gain_vs_{baseline["variant"]}'] = _estimate(terms)
                if not parent["carried_forward"]:
                    build_terms("E", name, terms)
        reconstructed, optimized = variants["reconstructed"], variants["optimized"]
        native_base, native_move = reconstructed["native_objectives"], optimized["native_objectives"]
        if (not parent["carried_forward"] and "gain_vs_reconstructed" in optimized and
                native_base and native_move and len(native_base) == len(native_move)
                and all(value is not None and isfinite(value) for value in (*native_base, *native_move))):
            optimized["native_lex_improved"] = tuple(native_move) < tuple(native_base)
            optimized["objective_mismatch"] = (optimized["native_lex_improved"]
                                               and optimized["gain_vs_reconstructed"] < 0)


def _case_results(archive, manifest, protocol):
    tables = {table: [] for table in TABLES}
    series, stream_prefixes = [], {}
    for entry in archive.entries:
        if manifest.split == "test":
            identity = read_json(Path(entry["journal"]) / "run.json")
            _require(identity["checkpoint_hash"] == protocol["pretrained_sha256"],
                     "Runner checkpoint disagrees with the locked pretrained weights")
        data = read_series(archive, entry, manifest, protocol["episodes"])
        stream = data["series"]["series_id"]
        prefixes = [data["releases"][h, FROZEN]["prefix_id"] for h in range(1, manifest.max_history + 1)]
        _require(stream_prefixes.setdefault(stream, prefixes) == prefixes,
                 "Learner seeds disagree on the physical observations of their shared stream")
        series.append(data)
    overall = defaultdict(Counter)
    overall_samples = defaultdict(list)
    primary = [Counter() for _ in series]
    primary_means = [0.0] * len(series)
    checkpoint_gains = [defaultdict(list) for _ in series]
    checkpoint_weight = 1 / len(manifest.checkpoints)
    for h in range(1, manifest.max_history + 1):
        is_checkpoint = h in manifest.checkpoints
        bank_weights, samples = defaultdict(Counter), defaultdict(list)
        for i, data in enumerate(series):
            ref = data["costs"][1, "reference", FROZEN]
            per_release = data["releases"]
            identity = data["series"]
            for experiment, name, terms in _comparisons(per_release, ref, h, is_checkpoint):
                row = _contrast(experiment, name, identity, h, terms)
                if experiment == "B":
                    row["different_from_reference"] = per_release[h, FROZEN]["plan_hash"] != ref["plan_hash"]
                    row["changed_since_previous"] = (h > 1 and per_release[h, FROZEN]["plan_hash"]
                                                     != per_release[h - 1, FROZEN]["plan_hash"])
                tables["contrasts"].append(row)
                if is_checkpoint:
                    _weight(bank_weights[experiment, name], terms)
                    samples[experiment, name].append((identity, row["estimate"]))
                    if experiment in ("C", "next_plan"):
                        checkpoint_gains[i][name].append((h, row["estimate"]))
                if experiment == "C" and name == BUFFER:
                    _weight(primary[i], terms, checkpoint_weight)
                    primary_means[i] += row["estimate"] * checkpoint_weight
        tables["case_statistics"].extend(_case_aggregate(archive, bank_weights, samples, h))
    fixed_weights = defaultdict(lambda: defaultdict(Counter))
    fixed_samples = defaultdict(lambda: defaultdict(list))
    for i, data in enumerate(series):
        identity = data["series"]
        primary_key = "C", "primary_buffer_ppo"
        overall[primary_key].update(primary[i])
        overall_samples[primary_key].append((identity, primary_means[i]))
        payoff, endpoints, cumulative = _payoff(archive, data, manifest, checkpoint_gains[i])
        for key, (weights, estimate) in cumulative.items():
            overall[key].update(weights)
            overall_samples[key].append((identity, estimate))

        def fixed_terms(experiment, name, terms):
            h = terms[0][0]["history"]
            estimate = _contrast(experiment, name, identity, h, terms)
            tables["contrasts"].append(estimate)
            _weight(fixed_weights[h][experiment, name], terms)
            fixed_samples[h][experiment, name].append((identity, estimate["estimate"]))

        _fixed(data, fixed_terms)
        tables["scores"].extend(data["costs"].values())
        tables["payoff"].extend(payoff)
        tables["endpoints"].extend(endpoints)
        tables["fixed_order"].extend(data["controls"])
        tables["empirical_external"].extend(data["empirical"])
        tables["training"].extend(data["traces"])
        tables["episodes"].extend(data["episodes"])
        for method in METHODS:
            records = [data["releases"][h, method] for h in range(1, manifest.max_history + 1)]
            training = [row for row in data["traces"] if row["method"] == method]
            fresh = [row for row in records if not row["carried_forward"]]
            tables["compute"].append({**identity, "method": method, "committed": len(records),
                                      "expected": manifest.max_history, "deployed": manifest.max_history - 1,
                                      "fallbacks": sum(row["fallback"] for row in records),
                                      "timeouts": sum(row["timeout"] for row in fresh),
                                      "carried": len(records) - len(fresh),
                                      "planning_seconds": sum(row["planning_seconds"] for row in records),
                                      "training_seconds": sum(row["seconds"] for row in training),
                                      "training_sessions": len(training),
                                      "synthetic_episodes": sum(row["shared_episodes"] for row in training),
                                      "fresh": len(fresh), "native_incumbents": sum(
                                          bool(row["native"].get("is_solution")) if method != FIXED
                                          else row["plan_hash"] is not None
                                          for row in (fresh if method != FIXED else data["controls"])
                                          if method != FIXED or (row["variant"] == "optimized"
                                                                 and not row["carried_forward"]))})
    for h, samples in fixed_samples.items():
        tables["case_statistics"].extend(_case_aggregate(archive, fixed_weights[h], samples, h))
    tables["case_statistics"].extend(_case_aggregate(archive, overall, overall_samples, None))
    for digest, score in archive.scores.items():
        # Validate even plans that cancel in every contrast.
        if digest not in archive._checked_vectors:
            archive.vector(digest)
        tables["offline_scores"].append({"case_id": archive.case.case_id, "plan_hash": digest,
                                         "planned_length": score.planned_length, "time_unit": score.time_unit,
                                         "seconds": archive.seconds[digest],
                                         "cost_path": str(archive.cost_paths[digest]),
                                         "score_path": str(archive.cost_paths[digest].with_name("score.json")),
                                         "offline_index_path": str(archive.index_path),
                                         "external_bank_id": archive.bank.bank_id, "external_cost": score.cost,
                                         "bank_seed": archive.bank.seed, "bank_pmf_hash": archive.bank.pmf_hash,
                                         "bank_payload_hash": archive.bank.payload_hash,
                                         "bank_payload_ref": archive.bank.payload_ref,
                                         "scenarios": score.scenario_count})
    return tables


def _bootstrap(values):
    if len(values) < 2:
        return None, None
    rng = np.random.default_rng(12)
    estimates = np.asarray(values)[rng.integers(len(values), size=(2000, len(values)))].mean(axis=1)
    return tuple(float(bound) for bound in np.quantile(estimates, (0.025, 0.975)))


def _cohort_statistics(rows, cases, practical_margin):
    groups = defaultdict(list)
    for row in rows:
        key = (row["experiment"], row["contrast"], row["history"])
        groups[(*key, "cohort", None, None)].append(row)
        groups[(*key, "size", row["productive_jobs"], None)].append(row)
        groups[(*key, "size_law", row["productive_jobs"], row["law"])].append(row)
        groups[(*key, "graph", row["productive_jobs"], row["graph_id"])].append(row)
    for (experiment, name, h, scope, size, member), records in groups.items():
        expected = [case for case in cases if (size is None or case.graph.productive_size == size)
                    and (scope != "size_law" or case.law_id == member)
                    and (scope != "graph" or case.graph.graph_id == member)]
        graph_records = defaultdict(list)
        for row in records:
            graph_records[row["graph_id"]].append(row["estimate"])
        expected_graphs = {case.graph.graph_id for case in expected}
        complete = len(records) == len(expected) and all(row["series_count"] == row["expected_series"] for row in records)
        graph_means = [mean(graph_records[key]) for key in sorted(expected_graphs) if key in graph_records]
        mean_cost = mean(row["estimate"] for row in records)
        errors = [row["paired_mc_se"] for row in records]
        se = sqrt(sum(error ** 2 for error in errors)) / len(errors) if all(e is not None for e in errors) else None
        lo, hi = (mean_cost - 1.96 * se, mean_cost + 1.96 * se) if se is not None else (None, None)
        graph_lo, graph_hi = _bootstrap(graph_means) if complete and scope in ("size", "size_law") else (None, None)
        conclusion = None
        if experiment == "C" and name == "primary_buffer_ppo":
            conclusion = "pending"
            if complete and lo is not None:
                if lo > practical_margin:
                    conclusion = "practically_beneficial"
                elif hi < -practical_margin:
                    conclusion = "practically_harmful"
                else:
                    conclusion = "inconclusive"
        yield {"experiment": experiment, "contrast": name, "history": h, "scope": scope,
               "productive_jobs": size, "law": member if scope == "size_law" else None,
               "graph_id": member if scope == "graph" else None, "cases": len(records),
               "expected_cases": len(expected), "graphs": len(graph_means), "complete": complete,
               "estimate": mean_cost, "mc_se": se, "mc_low": lo, "mc_high": hi,
               "between_graph_sd": stdev(graph_means) if graph_lo is not None else None,
               "graph_bootstrap_low": graph_lo, "graph_bootstrap_high": graph_hi,
               "practical_margin": practical_margin if name == "primary_buffer_ppo" else None,
               "conclusion": conclusion}


def _downside(endpoints, cases):
    groups = defaultdict(list)
    for row in endpoints:
        for scope in ((row["productive_jobs"], row["law"]), (row["productive_jobs"], None), (None, None)):
            groups[(*scope, row["method"])].append(row)
    for (size, law, method), records in groups.items():
        groups_by_case = defaultdict(list)
        for row in records:
            groups_by_case[row["case_id"]].append(row)
        expected = sum((size is None or case.graph.productive_size == size)
                       and (law is None or case.law_id == law) for case in cases)
        row = {"productive_jobs": size, "law": law, "method": method, "series_count": len(records),
               "cases": len(groups_by_case), "expected_cases": expected,
               "no_sustained_count": sum(row["sustained_censored"] for row in records),
               "mean_planning_horizon": mean(row["deployment_count"] for row in records)}
        for label in ("expected", "realized"):
            active = [item for item in records if item["deployment_count"]]
            paybacks = [item[f"{label}_payback"] for item in active if item[f"{label}_payback"] is not None]
            streams = defaultdict(list)
            for item in active:
                streams[item["case_id"], item["series_id"]].append(item[f"{label}_total"])
            replicated = len(streams) > len(groups_by_case)
            harmed_streams = sum(mean(totals) < 0 for totals in streams.values())
            row.update({f"{label}_mean_total": mean(mean(item[f"{label}_total"] for item in values)
                                                  for values in groups_by_case.values()),
                        f"{label}_mean_first_gain": mean(item[f"{label}_first_gain"] for item in active)
                        if active else None,
                        f"{label}_end_harmed": sum(item[f"{label}_end_harmed"] for item in active),
                        f"{label}_stream_count": len(streams),
                        f"{label}_harmed_stream_count": harmed_streams,
                        f"{label}_fraction_harmed": harmed_streams / len(streams) if replicated else None,
                        f"{label}_mean_harm_rate": mean(item[f"{label}_harm_count"] / item["deployment_count"]
                                                       for item in active) if active else None,
                        f"{label}_payback_censored_count": len(active) - len(paybacks),
                        f"{label}_earliest_payback": min(paybacks, default=None),
                        f"{label}_latest_payback": max(paybacks, default=None)})
        yield row


def _ranking_rows(data, path):
    rows = []
    for size, report in data.items():
        reference = np.asarray(report["reference_differences"], dtype=float)
        hashes = report["plan_hashes"]
        _require(reference.shape == (len(hashes),) and len(hashes) > 0 and np.isfinite(reference).all(),
                 "Buffer-ranking references do not align with the candidate plans")
        for i, trial in enumerate(report["replicates"], 1):
            estimated = np.asarray(trial["estimated_differences"], dtype=float)
            errors = np.asarray(trial["errors"], dtype=float)
            _require(estimated.shape == errors.shape == reference.shape and np.allclose(estimated - reference, errors)
                     and 0 <= trial["sign_matches"] <= trial["resolved_count"] < len(hashes)
                     and isfinite(trial["selection_regret"]) and trial["selection_regret"] >= 0,
                     "Buffer-ranking trial has inconsistent paired differences or regret")
            rows.append({"fixture": size, "replicate": i, "exact": report["exact"],
                         "reference_bank_id": report["reference_bank_id"],
                         "reference_scenarios": report["reference_scenarios"],
                         "reference_differences": report["reference_differences"], "plan_hashes": hashes,
                         "seconds": report["seconds"], "source_path": str(path), **trial})
    _require(bool(rows), "Buffer-ranking archive contains no completed trials")
    return rows


def _search_rows(data, path):
    _require(data["search_bank_id"] != data["selection_bank_id"]
             and set(data["methods"]) == {"fixed_policy", "direct", "ppo"} and data["budget_seconds"] > 0,
             "Single-plan search has inconsistent comparison or selection-bank provenance")
    rows = []
    for method, result in data["methods"].items():
        _require(result["candidate_count"] >= 1 and result["partial_scores"] >= 0
                 and all(isfinite(result[key]) and result[key] >= 0 for key in
                         ("seconds", "selection_seconds", "selected_cost")),
                 "Single-plan search has an invalid recorded cost or effort")
        rows.append({"method": method, "source_path": str(path),
                     **{key: val for key, val in data.items() if key != "methods"}, **result})
    return rows


def _pilot_reports(protocol, root, overrides, tables):
    provenance = {} if protocol is None else protocol["pilot_provenance"]
    pilot = {}
    for stage in PILOT_STAGES:
        locked = provenance.get(stage)
        saved = None if locked is None else locked["path"]
        default = stage + ".json" if saved is None else saved.replace("\\", "/").split("/")[-1]
        candidate = overrides.get(stage) or (Path(root) / default if root else saved)
        coverage = {"stage": stage, "status": "missing", "path": str(candidate) if candidate else None}
        if candidate is not None:
            path = Path(candidate)
            try:
                report = read_json(path)
                digest = file_hash(path)
                _require(report["stage"] == stage and report["split"] == "development"
                         and (locked is None or digest == locked["sha256"]),
                         "Pilot report disagrees with its source lock or development split")
                if protocol and protocol.get("pretrained_sha256") is not None:
                    _require(report["productive_jobs"] == 400 and report["job"]["job_id"] == locked["job_id"]
                             and report["job"]["partition"] == locked["partition"] == ROUTES[stage],
                             "Pilot execution disagrees with the locked cluster job")
                if stage == "diagnostic-g":
                    tables["buffer_ranking"].extend(_ranking_rows(report["data"], path))
                elif stage == "one-plan":
                    tables["one_plan_search"].extend(_search_rows(report["data"], path))
                pilot[stage] = {"path": str(path), "sha256": digest, "report": report,
                                "locked": locked is not None}
                coverage["status"] = "verified" if locked is not None else "development"
            except FileNotFoundError:
                pass
            except ARCHIVE_ERRORS as exc:
                coverage.update(status="invalid", detail=str(exc))
        tables["pilot_coverage"].append(coverage)
    return pilot


def _coverage(case, tasks, manifest, status, detail, case_tables):
    scores = {} if case_tables is None else {
        (row["series_id"], row["learner_seed"], row["history"], row["method"], row["kind"]): row
        for row in case_tables["scores"]}
    for task in tasks:
        cells = [(1, FROZEN, "reference")] + [(h, method, "prospective" if h == manifest.max_history
                 else "deployment") for h in range(1, manifest.max_history + 1) for method in METHODS]
        for h, method, kind in cells:
            row = scores.get((task["series_id"], task["learner_seed"], h, method, kind), {})
            yield {**{key: task[key] for key in ("case_id", "series_id", "learner_seed", "replicate", "graph_id")},
                   "law": case.law_id, "productive_jobs": case.graph.productive_size, "history": h,
                   "kind": kind, "method": method, "status": status, "detail": detail,
                   "fallback": row.get("fallback"), "timeout": row.get("timeout"),
                   "carried_forward": row.get("carried_forward"), "plan_hash": row.get("plan_hash")}


def _distribution_results(journals, archive, scores, streams_root, horizon, archive_status, archive_detail):
    coverage = {"status": "not_requested", "detail": None, "objective_status": "not_requested",
                "objective_detail": None, "histories": 0, "joined_scores": 0}
    if streams_root is None:
        return coverage, [], []
    if journals is None:
        coverage.update(status=archive_status, detail=archive_detail,
                        objective_status="unavailable", objective_detail="Locked observations are unavailable")
        return coverage, [], []
    try:
        distances = list(read_case_distances(journals, streams_root, horizon,
                                             scoring_bank=archive.bank if archive is not None else None))
    except ARCHIVE_ERRORS as exc:
        status = "missing" if isinstance(exc, FileNotFoundError) else "invalid"
        coverage.update(status=status, detail=str(exc), objective_status="unavailable",
                        objective_detail="Verified distribution distances are unavailable")
        return coverage, [], []
    coverage.update(status="verified", histories=len(distances))
    if scores is None:
        coverage.update(objective_status="invalid" if archive_status == "invalid" else "pending",
                        objective_detail=archive_detail)
        return coverage, distances, []
    try:
        joined = list(join_objective_distances(distances, scores))
    except ARCHIVE_ERRORS as exc:
        coverage.update(objective_status="invalid", objective_detail=str(exc))
        return coverage, distances, []
    coverage.update(objective_status="verified", joined_scores=len(joined))
    return coverage, distances, joined


def analyze(manifest, *, protocol_path, deployment_path, offline_root, runs_root=None, pilot_root=None,
            pilot_files=None, streams_root=None):
    cases = manifest.cases()
    tables = {table: [] for table in TABLES}
    protocol = deployment = deployment_hash = None
    matrix, lock_status, detail = inventory(manifest), "missing", "Protocol lock is unavailable"
    try:
        protocol = protocol_inputs(manifest, protocol_path)
        matrix = protocol["matrix"]
        detail = "Deployment lock is unavailable"
        deployment, deployment_hash = verify_deployment(
            deployment_path, file_hash(protocol_path), check_journals=False)
        _require(fingerprint(deployment["matrix"]) == fingerprint(matrix)
                 and deployment["scenario_count"] == manifest.held_out_scenarios,
                 "Deployment lock disagrees with the verified protocol matrix")
        graph_hashes = {}
        for entry in deployment["journals"]:
            project = PublicProject.from_dict(entry["project"])
            graph = entry["task"]["graph_id"]
            _require(graph_hashes.setdefault(graph, project.project_hash) == project.project_hash,
                     "Laws or series on a graph disagree on their public project")
        if runs_root is not None:
            for entry in deployment["journals"]:
                entry["journal"] = str(series_path(runs_root, entry["task"]).resolve())
        lock_status, detail = "verified", None
    except FileNotFoundError:
        deployment = None
    except ARCHIVE_ERRORS as exc:
        deployment, lock_status, detail = None, "invalid", str(exc)
    pilots = _pilot_reports(protocol, pilot_root, pilot_files or {}, tables)
    case_status, distance_status = [], []
    for case in cases:
        tasks = [task for task in matrix if task["case_id"] == case.case_id]
        status, reason, results = lock_status, detail, None
        journals = case_archive = None
        if deployment is not None:
            index_path = Path(offline_root) / case.case_id / "index.json"
            try:
                journals = CaseJournals(deployment, case)
                case_archive = CaseArchive(journals, deployment_hash, offline_root)
                results = _case_results(case_archive, manifest, protocol)
            except FileNotFoundError as exc:
                status = "partial" if (index_path.parent / "bank.json").is_file() else "missing"
                reason = str(exc)
            except ARCHIVE_ERRORS as exc:
                status, reason = "invalid", str(exc)
            else:
                for table, rows in results.items():
                    tables[table].extend(rows)
        measured, distances, joined = _distribution_results(
            journals, case_archive, None if results is None else results["scores"],
            streams_root, manifest.max_history, status, reason)
        tables["distribution_distance"].extend(distances)
        tables["objective_vs_distance"].extend(joined)
        tables["coverage"].extend(_coverage(case, tasks, manifest, status, reason, results))
        identity = {"case_id": case.case_id, "law": case.law_id, "graph_id": case.graph.graph_id,
                    "productive_jobs": case.graph.productive_size}
        case_status.append({**identity, "status": status, "detail": reason})
        distance_status.append({**identity, **measured})
    margin = None if protocol is None else protocol["practical_margin"]
    tables["cohort_statistics"].extend(_cohort_statistics(tables["case_statistics"], cases, margin))
    tables["downside"].extend(_downside(tables["endpoints"], cases))
    case_complete = all(row["status"] == "verified" for row in case_status)
    status = {"schema_version": 1, "split": manifest.split, "manifest_hash": fingerprint(manifest_settings(manifest)),
              "protocol_path": str(protocol_path), "deployment_path": str(deployment_path),
              "offline_root": str(offline_root), "lock_status": lock_status, "deployment_sha256": deployment_hash,
              "protocol_sha256": file_hash(protocol_path) if protocol is not None else None,
              "checkpoints": manifest.checkpoints, "observations": manifest.max_history,
              "deployments_per_series": manifest.max_history - 1, "graphs_by_size": dict(manifest.graphs_by_size),
              "cases": case_status, "series_expected": len(matrix), "primary_design": primary_design(manifest),
              "final_claims_ready": manifest.split == "test" and case_complete,
              "practical_margin": margin, "pilot_reports": pilots,
              "distribution_distance": {"streams_root": str(streams_root) if streams_root is not None else None,
                                        "cases": distance_status}}
    return status, tables


def main(argv=None):
    from srl.cpaior.analysis_report import render

    root = Path("data/structured_rl/cpaior")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--protocol-lock", type=Path, default=root / "protocol-lock.json")
    parser.add_argument("--deployment-lock", type=Path, default=root / "deployment-lock.json")
    parser.add_argument("--offline", type=Path, default=root / "offline")
    parser.add_argument("--runs", type=Path, help="Relocated runner archive root")
    parser.add_argument("--pilot-root", type=Path, help="Directory containing archived pilot reports")
    parser.add_argument("--streams", type=Path, help="Private archive of true PMF recipes and caches")
    parser.add_argument("--output", type=Path, default=root / "analysis")
    args = parser.parse_args(argv)
    pilot_root = args.pilot_root
    if pilot_root is None and not args.protocol_lock.is_file():
        pilot_root = args.protocol_lock.parent / "pilot"
    status, tables = analyze(load_manifest(args.manifest), protocol_path=args.protocol_lock,
                             deployment_path=args.deployment_lock, offline_root=args.offline,
                             runs_root=args.runs, pilot_root=pilot_root, streams_root=args.streams)
    render(args.output, status, tables)
    verified = sum(case["status"] == "verified" for case in status["cases"])
    print(f'{args.output}: {verified}/{len(status["cases"])} verified case archives; '
          f'final claims {"ready" if status["final_claims_ready"] else "pending"}')
    if args.streams is not None:
        print(f'Exported {len(tables["distribution_distance"])} distances and '
              f'{len(tables["objective_vs_distance"])} paired objective rows')


if __name__ == "__main__":
    main()
