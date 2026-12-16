"""Fixed paired cohort, exact laws, empirical observations and independent banks."""

import io
from pathlib import Path

import numpy as np

from lib.job import Job
from lib.problem import Problem
from rl.baselines import scenario_fingerprint
from rl.duration_samplers import derive_seed
from rl.graph_dataset import PROJECT_ROOT, load_manifest_graph
from rl.instance_dataset import _read_graph_index
from rl.rewards import make_scenarios
from rl.stochastic_instances import _empirical_observation
from srl.duration_law_comparison import VERSION
from srl.duration_law_comparison.common import (
    atomic_bytes, digest, file_hash, implementations, project_path, read_json, write_json,
)
from srl.duration_law_comparison.laws import (
    GROUPED_BERNOULLI, TICKS_PER_UNIT, assign_groups, grouped_bernoulli, make_law,
)


def select_records(config, records):
    selected = []
    for size in (32, 62):
        candidates = [r for r in records if r["n_jobs"] == size and r["split"] == "validation"]
        candidates.sort(key=lambda r: (derive_seed(config.seed, "instance-selection", size,
                                                   r["instance_id"]), r["instance_id"]))
        if len(candidates) < config.instances_per_size:
            raise ValueError(f"Insufficient validation projects of size {size}")
        selected.extend(candidates[:config.instances_per_size])
    if (len({r["instance_id"] for r in selected}) != len(selected)
            or len({r["graph_fingerprint"] for r in selected}) != len(selected)):
        raise ValueError("Duplicate project or topology in cohort")
    if any(r["n_workers"] != {32: 4, 62: 5}[r["n_jobs"]] for r in selected):
        raise ValueError("Scheduling-worker mapping differs from 4/5")
    return sorted(selected, key=lambda r: (r["n_jobs"], r["instance_id"]))


def source_cohort(config, root=PROJECT_ROOT, *, local_fixture=False):
    """Never regenerate the old cluster selection or open previous execution banks."""
    from srl.cplex_scratch_comparison.common import Protocol
    from srl.large_scale_coaml.common import Config as SourceConfig
    from srl.large_scale_coaml.data import SelectedDataset

    root = Path(root)
    previous_path = project_path(root, config.source_protocol)
    previous = read_json(previous_path)
    if previous.pop("schema_version", None) != 1:
        raise ValueError("Invalid previous comparison protocol")
    protocol = Protocol(**previous)
    reference = "srl/cplex_scratch_comparison/reference_model.txt"
    if file_hash(project_path(root, reference)) != protocol.reference_sha256:
        raise ValueError("Previous CP reference model changed")
    source_path = project_path(root, protocol.source_config)
    source = read_json(source_path)
    if source.pop("schema_version", None) != 1:
        raise ValueError("Invalid previous training protocol")
    source = SourceConfig(**source)
    if source.sha256 != protocol.source_config_sha256:
        raise ValueError("Previous source configuration changed")
    manifest_path = project_path(root, source.source_manifest)
    manifest = read_json(manifest_path)
    files = {config.source_protocol: file_hash(previous_path), protocol.source_config: file_hash(source_path),
             source.source_manifest: file_hash(manifest_path)}
    if local_fixture:
        records = manifest["records"]
    else:
        selection_path = project_path(root, (source.directory / "dataset/selection.json").as_posix())
        if not selection_path.is_file():
            raise FileNotFoundError(f"Existing authoritative cluster selection required: {selection_path}")
        if file_hash(selection_path) != protocol.selection_sha256:
            raise ValueError("Previous validation selection hash differs")
        dataset = SelectedDataset(selection_path, root=root)
        records = [dataset.rows[i] for i in dataset.validation_ids]
        if dataset.monitor_only or {s: sum(r["n_jobs"] == s for r in records) for s in (32, 62)} != {32: 32, 62: 32}:
            raise ValueError("Expected the prior 64-project validation cohort")
        files[selection_path.relative_to(root).as_posix()] = file_hash(selection_path)
    graph_path = project_path(root, manifest["graph_manifest_path"])
    graphs, graph_hash = _read_graph_index(graph_path)
    files[manifest["graph_manifest_path"]] = graph_hash
    graph_rows = {r["graph_fingerprint"]: r for r in graphs}
    selected = select_records(config, records)
    for row in selected:
        record = graph_rows[row["graph_fingerprint"]]
        if record["split"] != "validation" or record["path"] != row["graph_path"]:
            raise ValueError("Selected project does not inherit its authoritative graph/split")
        load_manifest_graph(record, project_root=root)
        files[record["path"]] = file_hash(project_path(root, record["path"]))
    return selected, graph_rows, files


def canonical_problem(problem):
    value = problem.to_dict()
    value["graph"]["edges"] = sorted(value["graph"]["edges"])
    return value


def build_case(config, row, spec, law, *, uniform=None):
    base_id = row["instance_id"]
    nominal_seed = derive_seed(config.seed, base_id, "nominal")
    if uniform is None:
        nominal = np.zeros(spec.n_jobs, dtype=np.int64)
        nominal[1:-1] = np.random.default_rng(nominal_seed).choice(config.nominal_values, spec.n_jobs-2)
    else:
        nominal_seed = uniform["nominal_seed"]
        nominal = np.array([job["duration"] for job in uniform["true_problem"]["jobs"]], dtype=np.int64)
    law_hash = digest(law)
    identity = {"base": base_id, "nominal": nominal.tolist(), "law": law}
    grouped = law["name"] == GROUPED_BERNOULLI
    details = {}
    if grouped:
        if uniform is None:
            raise ValueError("The three-group Bernoulli case requires saved uniform nominal durations")
        identity.update(uniform_case_id=uniform["case_id"], ticks_per_unit=TICKS_PER_UNIT,
                        rounding="stochastic")
        group_seed = derive_seed(config.seed, base_id, law_hash, "groups")
        groups = assign_groups(spec.n_jobs - 2, np.random.default_rng(group_seed))
        details = {"uniform_case_id": uniform["case_id"], "ticks_per_unit": TICKS_PER_UNIT,
                   "group_seed": group_seed, "rounding": "stochastic"}
    case_id = digest(identity)[:16]
    seeds = {stage: derive_seed(config.seed, base_id, law_hash, stage)
             for stage in ("calibration", "optimization", "evaluation")}
    jobs, parameters = [], []
    for j, p in enumerate(nominal.tolist()):
        if grouped:
            pmf, metadata = grouped_bernoulli(p, groups.get(j))
        else:
            parameter_seed = derive_seed(config.seed, base_id, law_hash, "parameters", j)
            pmf, metadata = make_law(p, law, np.random.default_rng(parameter_seed))
            metadata["parameter_seed"] = parameter_seed
        jobs.append(Job(j, p*details.get("ticks_per_unit", 1), pmf))
        parameters.append({"job_id": j, "nominal_duration": p, **metadata})
    nominal *= details.get("ticks_per_unit", 1)
    true_problem = Problem(row["n_workers"], spec.n_jobs, spec.to_graph(), jobs)
    calibration = make_scenarios(true_problem, config.calibration_samples, seed=seeds["calibration"])
    observed = _empirical_observation(case_id, spec, "validation", nominal, row["n_workers"], calibration)
    optimization = np.vstack((nominal, make_scenarios(true_problem, config.optimization_random_scenarios,
                                                     seed=seeds["optimization"])))
    evaluation = make_scenarios(true_problem, config.evaluation_scenarios, seed=seeds["evaluation"])
    metadata = {"case_id": case_id, "base_instance_id": base_id, "graph_fingerprint": spec.fingerprint,
        "graph_path": row["graph_path"], "n_jobs": spec.n_jobs, "n_workers": row["n_workers"],
        "distribution": law["name"], "law_config": law, "nominal_seed": nominal_seed,
        "seeds": seeds, "job_parameters": parameters, "true_problem": canonical_problem(true_problem),
        "empirical_problem": canonical_problem(observed.problem), **details,
        "scenario_fingerprints": {name: scenario_fingerprint(bank) for name, bank in
                                  (("calibration", calibration), ("optimization", optimization), ("evaluation", evaluation))}}
    return metadata, {"calibration": calibration, "optimization": optimization, "evaluation": evaluation}


def publish_bank(path, bank):
    payload = io.BytesIO()
    np.save(payload, bank, allow_pickle=False)
    atomic_bytes(path, payload.getvalue())


def experiment_base(config, root=PROJECT_ROOT, *, local_fixture=False):
    base = Path(root) / config.directory
    return base / "local_fixture" if local_fixture else base


def experiment_cohort(config, root=PROJECT_ROOT, *, local_fixture=False):
    if config.uniform_reference and not local_fixture:
        from srl.duration_law_comparison.uniform_reference import open_reference
        reference = open_reference(config, root)
        return reference.cohort, None, {}, reference
    cohort, graphs, sources = source_cohort(config, root, local_fixture=local_fixture)
    return cohort, graphs, sources, None


def prepare(config, root=PROJECT_ROOT, *, local_fixture=False):
    from srl.cplex_scratch_comparison.common import exclusive_lock
    from srl.duration_law_comparison.uniform_reference import copy_uniform_case, import_results
    root = Path(root)
    base = experiment_base(config, root, local_fixture=local_fixture)
    with exclusive_lock(base / "prepare.lock"):
        if (base / "protocol.json").exists():
            return verify_prepared(config, root, local_fixture=local_fixture)
        cohort, graphs, sources, reference = experiment_cohort(config, root, local_fixture=local_fixture)
        write_json(base / "cohort.json", cohort)
        tasks, inventory, reused = [], {}, {}
        for row in cohort:
            if reference:
                uniform, spec, evaluation = copy_uniform_case(reference, row, base)
                reused[uniform["case_id"]] = import_results(reference, uniform, evaluation, base)
            else:
                spec = load_manifest_graph(graphs[row["graph_fingerprint"]], project_root=root)
                uniform, uniform_banks = None, None
                if config.uniform_reference:
                    uniform_law = next(law for law in config.laws if law["name"] == "uniform")
                    uniform, uniform_banks = build_case(config, row, spec, uniform_law)
            for law in config.laws:
                if reference and law["name"] == "uniform":
                    meta = uniform
                else:
                    if uniform is not None and law["name"] == "uniform":
                        meta, banks = uniform, uniform_banks
                    else:
                        meta, banks = build_case(config, row, spec, law, uniform=uniform)
                    folder = base / "cases" / meta["case_id"]
                    for name, bank in banks.items():
                        publish_bank(folder / f"{name}.npy", bank)
                    meta["bank_sha256"] = {name: file_hash(folder / f"{name}.npy") for name in banks}
                    write_json(folder / "case.json", meta)
                inventory[meta["case_id"]] = file_hash(base / "cases" / meta["case_id"] / "case.json")
                tasks.append({"index": len(tasks), **{k: meta[k] for k in
                    ("case_id", "base_instance_id", "distribution", "n_jobs", "n_workers")}})
        write_json(base / "matrix.json", tasks)
        proof = {"version": VERSION, "config": config.to_dict(), "code": implementations(root),
            "checkpoint_sha256": file_hash(project_path(root, config.checkpoint)),
            "source_files": sources, "case_manifest_sha256": inventory,
            "cohort_sha256": file_hash(base / "cohort.json"), "matrix_sha256": file_hash(base / "matrix.json"),
            "local_fixture_only": local_fixture, "reserved_test_scenarios_opened": False}
        if reference:
            proof["uniform_reference_protocol_sha256"] = reference.protocol_sha256
            proof["reused_results"] = {case: methods for case, methods in reused.items() if methods}
        write_json(base / "protocol.json", proof)
    return base, proof, tasks


def verify_prepared(config, root=PROJECT_ROOT, *, local_fixture=False):
    root = Path(root)
    base = experiment_base(config, root, local_fixture=local_fixture)
    proof = read_json(base / "protocol.json")
    if (proof["version"] != VERSION or proof["config"] != config.to_dict()
            or proof["code"] != implementations(root) or proof["local_fixture_only"] != local_fixture
            or proof["checkpoint_sha256"] != file_hash(project_path(root, config.checkpoint))):
        raise ValueError("Prepared experiment code, configuration or checkpoint changed")
    for name, expected in proof["source_files"].items():
        if file_hash(project_path(root, name)) != expected:
            raise ValueError(f"Source identity changed: {name}")
    if (file_hash(base / "matrix.json") != proof["matrix_sha256"]
            or file_hash(base / "cohort.json") != proof["cohort_sha256"]):
        raise ValueError("Cohort or task matrix changed")
    tasks = read_json(base / "matrix.json")
    if len(tasks) != config.task_count or [t["index"] for t in tasks] != list(range(config.task_count)):
        raise ValueError("Task matrix has incorrect coverage or indexing")
    return base, proof, tasks


def load_case(base, proof, task, *, banks=()):
    """Only load banks needed by this stage; the CP worker never opens evaluation."""
    folder = Path(base) / "cases" / task["case_id"]
    if file_hash(folder / "case.json") != proof["case_manifest_sha256"][task["case_id"]]:
        raise ValueError("Case manifest changed")
    meta = read_json(folder / "case.json")
    if any(meta[key] != task[key] for key in ("case_id", "base_instance_id", "distribution", "n_jobs", "n_workers")):
        raise ValueError("Case/task identity mismatch")
    loaded = {}
    for name in banks:
        path = folder / f"{name}.npy"
        if file_hash(path) != meta["bank_sha256"][name]:
            raise ValueError(f"Duration bank changed: {name}")
        bank = np.load(path, allow_pickle=False)
        if bank.dtype != np.int64 or bank.ndim != 2 or bank.shape[1] != task["n_jobs"] or (bank < 0).any():
            raise ValueError("Duration banks require nonnegative int64 values in job order")
        if scenario_fingerprint(bank) != meta["scenario_fingerprints"][name]:
            raise ValueError("Duration bank numeric fingerprint differs")
        bank.flags.writeable = False
        loaded[name] = bank
    return meta, loaded
