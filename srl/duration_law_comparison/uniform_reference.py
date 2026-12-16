"""Verify and import immutable uniform inputs and eligible production results."""

from collections import Counter
from dataclasses import dataclass
from hashlib import sha256
import json
from math import isclose
from pathlib import Path
import re

import numpy as np

from lib.problem import Problem
from rl.graph_dataset import parse_precedence_graph
from srl.cplex_scratch_comparison.solutions import schedule_from_snapshot
from srl.duration_law_comparison import VERSION
from srl.duration_law_comparison.common import (
    METHODS, atomic_bytes, digest, file_hash, project_path, read_json, write_json,
)
from srl.duration_law_comparison.data import load_case
from srl.duration_law_comparison.reporting import measure, result_identity, task_folder


@dataclass(frozen=True)
class UniformReference:
    base: Path
    proof: dict
    protocol_sha256: str
    cohort: list
    tasks: dict


def verified_bytes(path, checksum):
    payload = path.read_bytes()
    if sha256(payload).hexdigest() != checksum:
        raise ValueError(f"Uniform reference checksum differs: {path}")
    return payload


def open_reference(config, root):
    base = project_path(root, config.uniform_reference)
    protocol_path = base / "protocol.json"
    if not protocol_path.is_file():
        raise FileNotFoundError(f"Original production uniform protocol required: {protocol_path}")
    payload = protocol_path.read_bytes()
    proof = json.loads(payload)
    original = proof["config"]
    law = next(law for law in config.laws if law["name"] == "uniform")
    settings = ("source_protocol", "checkpoint", "seed", "instances_per_size", "nominal_values",
                "calibration_samples", "optimization_random_scenarios", "evaluation_scenarios",
                "search_seconds", "solver_workers", "partition", "memory", "execfile")
    current = config.to_dict()
    if (proof["version"] != VERSION or proof["local_fixture_only"] is not False
            or proof["reserved_test_scenarios_opened"] is not False
            or any(original.get(key) != current[key] for key in settings)
            or law not in original["laws"]
            or proof["checkpoint_sha256"] != file_hash(project_path(root, config.checkpoint))):
        raise ValueError("Uniform reference production settings or checkpoint differ")
    cohort = json.loads(verified_bytes(base / "cohort.json", proof["cohort_sha256"]))
    matrix = json.loads(verified_bytes(base / "matrix.json", proof["matrix_sha256"]))
    if [task["index"] for task in matrix] != list(range(config.task_count)):
        raise ValueError("Unexpected original uniform task matrix")
    uniform = [task for task in matrix if task["distribution"] == "uniform"]
    tasks = {task["base_instance_id"]: task for task in uniform}
    ids = {row["instance_id"] for row in cohort}
    size_counts = {size: config.instances_per_size for size in (32, 62)}
    if (Counter(row["n_jobs"] for row in cohort) != size_counts or len(ids) != len(cohort)
            or len({row["graph_fingerprint"] for row in cohort}) != len(cohort)
            or len(uniform) != len(cohort) or set(tasks) != ids
            or len({task["case_id"] for task in uniform}) != len(uniform)
            or any(not re.fullmatch(r"[0-9a-f]{16}", task["case_id"]) for task in uniform)):
        raise ValueError("Uniform reference does not cover the original project cohort")
    return UniformReference(base, proof, sha256(payload).hexdigest(), cohort, tasks)


def copy_uniform_case(reference, row, destination):
    task = reference.tasks[row["instance_id"]]
    case_id = task["case_id"]
    banks = ("calibration", "optimization", "evaluation")
    meta, samples = load_case(reference.base, reference.proof, task, banks=banks)
    problem = meta["true_problem"]
    edges = problem["graph"]["edges"]
    adjacency = [[] for _ in range(task["n_jobs"])]
    for left, right in edges:
        if not (0 <= left < task["n_jobs"] and 0 <= right < task["n_jobs"]):
            raise ValueError(f"Uniform graph job ID is out of bounds: {case_id}")
        adjacency[left].append(str(right))
    spec = parse_precedence_graph("\n".join(f"{i}:{','.join(right)}" for i, right in enumerate(adjacency)))
    config = reference.proof["config"]
    nominal = [job["duration"] for job in problem["jobs"]]
    expected_bank_sizes = (config["calibration_samples"], config["optimization_random_scenarios"]+1,
                           config["evaluation_scenarios"])
    if (spec.fingerprint != row["graph_fingerprint"] or spec.fingerprint != meta["graph_fingerprint"]
            or spec.edges != tuple(map(tuple, edges)) or meta["graph_path"] != row["graph_path"]
            or row["split"] != "validation" or not problem["n_jobs"] == task["n_jobs"] == spec.n_jobs
            or spec.n_jobs != row["n_jobs"] or row["n_workers"] != {32: 4, 62: 5}[spec.n_jobs]
            or problem["n_workers"] != task["n_workers"] or task["n_workers"] != row["n_workers"]
            or meta["law_config"] not in config["laws"] or meta["law_config"]["name"] != "uniform"
            or meta.get("ticks_per_unit", 1) != 1 or len(nominal) != spec.n_jobs
            or any(type(p) is not int for p in nominal)
            or [job["id"] for job in problem["jobs"]] != list(range(spec.n_jobs))
            or nominal[0] != 0 or nominal[-1] != 0
            or any(p not in config["nominal_values"] for p in nominal[1:-1])
            or any(len(samples[name]) != size or (samples[name][:, [0, -1]] != 0).any()
                   for name, size in zip(banks, expected_bank_sizes))
            or samples["optimization"][0].tolist() != nominal):
        raise ValueError(f"Uniform graph, nominal durations or scenario banks differ: {case_id}")
    source = reference.base / "cases" / case_id
    target = destination / "cases" / case_id
    checksums = {"case.json": reference.proof["case_manifest_sha256"][case_id],
                 **{f"{name}.npy": meta["bank_sha256"][name] for name in banks}}
    for name, checksum in checksums.items():
        atomic_bytes(target / name, verified_bytes(source / name, checksum))
    return meta, spec, samples["evaluation"]


def verified_result(reference, task, meta, evaluation, method):
    folder = task_folder(reference.base, task)
    payload = (folder / f"{method}.json").read_bytes()
    row = json.loads(payload)
    proof = reference.proof
    if (row["status"] != "complete" or row["feasible"] is not True
            or row["identity"] != result_identity(None, proof, task, meta, method)
            or row["experiment_id"] != digest(proof["config"])[:12]
            or row["method"] != method
            or any(row[key] != task[key] for key in
                   ("case_id", "base_instance_id", "distribution", "n_jobs", "n_workers"))):
        raise ValueError("Uniform result identity or completion status differs")
    if method == "CP-LEX":
        cp = read_json(folder / "cp/result.json")
        if (cp["status"] != "complete" or cp["proof_sha256"] != digest(proof) or cp["task"] != task
                or not 0 <= cp["budget"]["charged_seconds"] <= proof["config"]["search_seconds"]
                or cp["native_final"]["solver_infos"]["EffectiveWorkers"] != proof["config"]["solver_workers"]):
            raise ValueError("Uniform CP solver identity or budget differs")
        path = project_path(reference.base, cp["best_incumbent"])
        if not path.is_relative_to((folder / "cp/attempts").resolve()):
            raise ValueError("Uniform incumbent is outside its own case")
        solution = verified_bytes(path, cp["best_incumbent_sha256"])
        incumbent = json.loads(solution)
        if row["native"] != incumbent["native"]:
            raise ValueError("Uniform CP result and incumbent differ")
        snapshot = incumbent["snapshot"]
    else:
        solution = (folder / "coaml_schedule.json").read_bytes()
        snapshot = json.loads(solution)
    schedule, _ = schedule_from_snapshot(Problem.from_dict(meta["true_problem"]), snapshot)
    if any(not isclose(row[name], value, rel_tol=1e-9, abs_tol=1e-9)
           for name, value in measure(schedule, evaluation).items()):
        raise ValueError("Uniform schedule replay does not match the saved measurements")
    return {"row": row, "snapshot": snapshot, "source": {
        "experiment_id": row["experiment_id"], "protocol_sha256": reference.protocol_sha256,
        "task_index": task["index"], "result_sha256": sha256(payload).hexdigest(),
        "solution_sha256": sha256(solution).hexdigest(),
    }}


def import_results(reference, uniform, evaluation, destination):
    task = reference.tasks[uniform["base_instance_id"]]
    hashes = {}
    for method in METHODS:
        try:
            result = verified_result(reference, task, uniform, evaluation, method)
        except (FileNotFoundError, KeyError, IndexError, TypeError, ValueError, RuntimeError):
            # An unusable source result leaves this method eligible for a fresh solve.
            continue
        path = destination / "reused" / task["case_id"] / f"{method}.json"
        write_json(path, result, immutable=False)
        hashes[method] = file_hash(path)
    return hashes
