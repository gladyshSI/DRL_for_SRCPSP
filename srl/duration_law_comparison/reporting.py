"""Shared right-shift measurements and tidy, coverage-aware CSV reports."""

import csv
import io
import json
from pathlib import Path
import statistics

import numpy as np

from rl.rewards import evaluate_execution_schedule
from srl.large_scale_coaml.rewards import right_shift_starts
from srl.duration_law_comparison.common import METHODS, atomic_bytes, digest, file_hash, read_json, write_json
from srl.duration_law_comparison.data import load_case
from srl.duration_law_comparison.laws import GROUPED_BERNOULLI


METRICS = ("planned_makespan", "mean_start_deviation", "productive_mean_start_deviation",
           "realized_makespan_mean")
FIELDS = ("experiment_id", "base_instance_id", "case_id", "n_jobs", "n_productive_jobs", "n_workers",
          "distribution", "method", "status", "feasible", "planned_makespan", "mean_start_deviation",
          "productive_mean_start_deviation", "realized_makespan_mean", "realized_makespan_sd",
          "start_deviation_mc_se", "evaluation_scenarios", "calibration_samples",
          "optimization_random_scenarios", "runtime_seconds", "cp_search_seconds", "proven_optimal",
          "native_padded_sink_end", "native_sink_delay_sum", "evaluation_bank_sha256", "error")
FOLLOW_UP_FIELDS = FIELDS + ("ticks_per_unit", "result_origin", "source_experiment_id",
                             "source_protocol_sha256", "source_task_index", "source_result_sha256")
PARAMETER_FIELDS = ("base_instance_id", "case_id", "distribution", "job_id", "nominal_duration",
                    "a_i", "q_i", "disrupted_duration", "deterministic", "parameter_seed")
GROUPED_PARAMETER_FIELDS = PARAMETER_FIELDS + ("group", "k", "ideal_low", "ideal_high", "ticks_per_unit",
                                              "rounded_pmf_ticks", "group_seed")


def measure(schedule, bank, *, ticks_per_unit=1):
    evaluation = evaluate_execution_schedule(schedule, bank)
    starts = np.array([schedule.get_scheduled_start_time(j) for j in range(schedule.get_problem().n_jobs)])
    actual = right_shift_starts(schedule, bank)
    delays = actual - starts
    realized = np.max(actual + bank, axis=1)
    metrics = {"planned_makespan": evaluation.makespan,
        "mean_start_deviation": evaluation.mean_start_delay,
        "productive_mean_start_deviation": float(delays[:, 1:-1].mean()),
        "realized_makespan_mean": float(realized.mean()),
        "realized_makespan_sd": float(realized.std(ddof=1)),
        "start_deviation_mc_se": float(delays.mean(axis=1).std(ddof=1)/np.sqrt(len(bank)))}
    if ticks_per_unit != 1:
        return {name: value/ticks_per_unit for name, value in metrics.items()}
    return metrics


def result_identity(config, proof, task, meta, method):
    return {"proof_sha256": digest(proof), "case_id": task["case_id"], "method": method,
            "calibration_bank_sha256": meta["bank_sha256"]["calibration"],
            "evaluation_bank_sha256": meta["bank_sha256"]["evaluation"]}


def empty_row(config, task, proof, meta, method, status="pending"):
    row = {"experiment_id": digest(config.to_dict())[:12],
        **{k: task[k] for k in ("base_instance_id", "case_id", "n_jobs", "n_workers", "distribution")},
        "n_productive_jobs": task["n_jobs"]-2, "method": method, "status": status, "feasible": False,
        "evaluation_scenarios": config.evaluation_scenarios, "calibration_samples": config.calibration_samples,
        "optimization_random_scenarios": config.optimization_random_scenarios if method == "CP-LEX" else None,
        "evaluation_bank_sha256": meta["bank_sha256"]["evaluation"],
        "identity": result_identity(config, proof, task, meta, method)}
    if config.uniform_reference:
        row["ticks_per_unit"] = meta.get("ticks_per_unit", 1)
    return row


def task_folder(base, task):
    return Path(base) / "tasks" / f"{task['index']:03d}"


def load_result(path, expected):
    row = read_json(path)
    if row.get("identity") != expected:
        raise ValueError(f"Cached result input identity changed: {path}")
    return row


def pending_indices(proof, tasks):
    reused = proof.get("reused_results", {})
    return [task["index"] for task in tasks if set(reused.get(task["case_id"], {})) != set(METHODS)]


def load_reused_result(base, proof, task, method, expected):
    checksum = proof.get("reused_results", {}).get(task["case_id"], {}).get(method)
    if checksum is None:
        return None
    path = Path(base) / "reused" / task["case_id"] / f"{method}.json"
    if file_hash(path) != checksum:
        raise ValueError(f"Imported uniform result changed: {path}")
    result = read_json(path)
    source = result["source"]
    return {**result["row"], "experiment_id": expected["experiment_id"], "identity": expected["identity"],
            "ticks_per_unit": 1, "result_origin": "reused", "source_experiment_id": source["experiment_id"],
            "source_protocol_sha256": source["protocol_sha256"], "source_task_index": source["task_index"],
            "source_result_sha256": source["result_sha256"]}


def csv_bytes(rows, fields):
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore", lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue().encode("utf-8")


def summarize(rows):
    groups = {}
    for row in rows:
        groups.setdefault((row["n_jobs"], row["distribution"], row["method"]), []).append(row)
    paired = {case for case in {r["case_id"] for r in rows}
              if {r["method"] for r in rows if r["case_id"] == case and r["feasible"]} == set(METHODS)}
    summary = []
    for (size, law, method), part in sorted(groups.items()):
        valid = [r for r in part if r["feasible"]]
        row = {"n_jobs": size, "distribution": law, "method": method, "n_expected": len(part),
               "n_valid": len(valid), "n_paired": sum(r["case_id"] in paired for r in part),
               "n_complete": sum(r["status"] == "complete" for r in part),
               "coverage_complete": len(valid) == len(part)}
        for metric in METRICS:
            values = [r[metric] for r in valid]
            row[f"{metric}_mean"] = statistics.mean(values) if values else None
            row[f"{metric}_std"] = statistics.stdev(values) if len(values) > 1 else None
        summary.append(row)
    return summary


def compare_laws(rows):
    by_project = {}
    for row in rows:
        key = row["n_jobs"], row["method"], row["base_instance_id"]
        by_project.setdefault(key, {})[row["distribution"]] = row
    pairs, groups = [], {}
    for (size, method, base_id), parts in sorted(by_project.items()):
        uniform, bernoulli = parts["uniform"], parts[GROUPED_BERNOULLI]
        feasible = uniform["feasible"] and bernoulli["feasible"]
        pair = {"n_jobs": size, "n_productive_jobs": size-2, "method": method, "base_instance_id": base_id,
                "uniform_case_id": uniform["case_id"], "bernoulli_case_id": bernoulli["case_id"],
                "uniform_status": uniform["status"], "bernoulli_status": bernoulli["status"],
                "uniform_origin": uniform.get("result_origin"), "paired_feasible": feasible}
        for metric in METRICS:
            pair[f"delta_{metric}"] = bernoulli[metric] - uniform[metric] if feasible else None
        pairs.append(pair)
        groups.setdefault((size, method), []).append(pair)
    summary = []
    missing = {"pending", "missing_result_with_attempts"}
    for (size, method), part in groups.items():
        valid = [pair for pair in part if pair["paired_feasible"]]
        group = {"n_jobs": size, "n_productive_jobs": size-2, "method": method,
                 "n_expected": len(part), "n_feasible_pairs": len(valid),
                 "n_missing_or_infeasible_pairs": len(part)-len(valid),
                 "n_missing_result_pairs": sum(bool({p["uniform_status"], p["bernoulli_status"]} & missing)
                                               for p in part),
                 "n_failed_or_interrupted_pairs": sum(
                     bool({p["uniform_status"], p["bernoulli_status"]} - missing - {"complete"}) for p in part)}
        for metric in METRICS:
            values = [pair[f"delta_{metric}"] for pair in valid]
            group[f"delta_{metric}_mean"] = statistics.mean(values) if values else None
            group[f"delta_{metric}_std"] = statistics.stdev(values) if len(values) > 1 else None
        summary.append(group)
    return pairs, summary


def report(config, base, proof, tasks):
    from srl.cplex_scratch_comparison.common import exclusive_lock
    base = Path(base)
    with exclusive_lock(base / "report.lock"):
        rows, parameters = [], []
        for task in tasks:
            meta, _ = load_case(base, proof, task)
            for p in meta["job_parameters"]:
                parameter = {"case_id": task["case_id"], "base_instance_id": task["base_instance_id"],
                             "distribution": task["distribution"], **p}
                if config.uniform_reference:
                    parameter.update(ticks_per_unit=meta.get("ticks_per_unit", 1), group_seed=meta.get("group_seed"))
                    if "rounded_pmf_ticks" in p:
                        parameter["rounded_pmf_ticks"] = json.dumps(p["rounded_pmf_ticks"], sort_keys=True)
                parameters.append(parameter)
            for method in METHODS:
                expected = empty_row(config, task, proof, meta, method)
                path = task_folder(base, task) / f"{method}.json"
                row = load_reused_result(base, proof, task, method, expected)
                if row is None:
                    if path.exists():
                        row = load_result(path, expected["identity"])
                        if config.uniform_reference:
                            row["result_origin"] = "fresh"
                    else:
                        row = expected
                        if method == "CP-LEX" and any((path.parent / "cp/attempts").glob("*/request.json")):
                            row["status"] = "missing_result_with_attempts"
                rows.append(row)
        summary = summarize(rows)
        fields = FOLLOW_UP_FIELDS if config.uniform_reference else FIELDS
        atomic_bytes(base / "results.csv", csv_bytes(rows, fields), immutable=False)
        atomic_bytes(base / "summary.csv", csv_bytes(summary, list(summary[0]) if summary else []), immutable=False)
        fields = GROUPED_PARAMETER_FIELDS if config.uniform_reference else PARAMETER_FIELDS
        atomic_bytes(base / "job_parameters.csv", csv_bytes(parameters, fields), immutable=False)
        coverage = {"expected_rows": len(tasks)*len(METHODS), "rows": len(rows),
                    "feasible_rows": sum(r["feasible"] for r in rows),
                    "complete_rows": sum(r["status"] == "complete" for r in rows),
                    "all_results_complete": all(r["status"] == "complete" for r in rows),
                    "local_fixture_only": proof["local_fixture_only"],
                    "standard_deviation": "sample std across instances (ddof=1); not Monte Carlo uncertainty",
                    "primary_deviation_denominator": "all jobs, including source and sink",
                    "summary_includes": "all independently evaluated feasible schedules, with status/coverage counts",
                    "results_csv": str(base / "results.csv"), "summary_csv": str(base / "summary.csv")}
        if config.uniform_reference:
            pairs, paired_summary = compare_laws(rows)
            atomic_bytes(base / "paired_differences.csv", csv_bytes(pairs, list(pairs[0])), immutable=False)
            atomic_bytes(base / "paired_summary.csv", csv_bytes(paired_summary, list(paired_summary[0])), immutable=False)
            coverage.update(reused_rows=sum(r.get("result_origin") == "reused" for r in rows),
                            expected_law_pairs=len(pairs), feasible_law_pairs=sum(p["paired_feasible"] for p in pairs),
                            paired_summary_csv=str(base / "paired_summary.csv"),
                            paired_differences_csv=str(base / "paired_differences.csv"))
        write_json(base / "coverage.json", coverage, immutable=False)
    return coverage
