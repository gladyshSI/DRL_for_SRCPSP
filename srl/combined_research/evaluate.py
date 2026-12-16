"""CPU-only inference and one identical evaluator for every fixed schedule."""

from collections import Counter
import json
from pathlib import Path
from types import SimpleNamespace

from .inputs import EVALUATION_CODE, NAMESPACE, digest


def atomic_text(path, text):
    """Immutable, atomic publication; identical reruns are accepted."""
    import os
    import tempfile
    path = Path(path)
    if path.exists():
        if path.read_text(encoding="utf-8") != text:
            raise FileExistsError(f"Existing report/cache differs: {path}")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix=".combined_report_", dir=path.parent)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        if os.name == "nt":
            os.rename(temporary, path)
        else:
            os.link(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def json_text(value):
    return json.dumps(value, sort_keys=True, indent=2, allow_nan=False)+"\n"


def evaluate_common(schedule, bank):
    from rl.baselines import scenario_fingerprint
    from rl.rewards import evaluate_execution_schedule
    before = scenario_fingerprint(bank)
    result = evaluate_execution_schedule(schedule, bank)
    if scenario_fingerprint(bank) != before:
        raise ValueError("Evaluation modified the common scenario bank")
    problem = schedule.get_problem()
    sink = next(iter(problem.graph.get_end_ids()))
    descriptor = {"starts": [schedule.get_scheduled_start_time(j) for j in range(problem.n_jobs)],
        "workers": [schedule.get_scheduled_worker(j) for j in range(problem.n_jobs)],
        "worker_orders": schedule.get_execution_orders()}
    return {"C": result.makespan, "D": result.mean_start_delay, "J": result.makespan+result.mean_start_delay,
        "sink_delay": result.expected_start_delays[sink], "max_expected_job_delay": result.max_expected_job_delay,
        "expected_max_start_delay": result.expected_max_start_delay,
        "schedule_sha256": digest(descriptor)}


def _policies(inv):
    import torch
    from rl.critic import build_critic
    from rl.policy_factory import build_policy, load_policy
    original = build_policy("coaml", "pretrained", 0,
        checkpoint_path=inv.snapshot.path(inv.resolved["checkpoint"]), device="cpu")
    original_fp = original.fingerprints()
    entries = [{"method": "COAML_initial", "bundle": original, "run": None, "selection": "initial", "episode": 0,
                "policy_sha256": inv.snapshot.hashes[inv.resolved["checkpoint"]]}]
    metadata = {"initial_COAML": original.metadata, "initial_COAML_fingerprints": original_fp,
                "critic_architecture": build_critic(0, "cpu").config}
    for run in inv.runs:
        state = run["state"]
        expected_buffers = original_fp["buffers"]
        if state["initial_fingerprints"]["buffers"] != expected_buffers or state["final_fingerprints"]["buffers"] != expected_buffers:
            raise ValueError(f"Frozen buffers differ: {run['label']}")
        if run["label"].startswith("post_") and state["initial_fingerprints"]["actor"] != original_fp["actor"]:
            raise ValueError(f"Post-training initial actor differs from COAML: {run['label']}")
        selections = ("initial", "selected", "final") if run["label"].startswith("scratch") else ("selected", "final")
        for selection in selections:
            bundle = load_policy(inv.snapshot.path(run["directory"]/state[selection+"_policy"]), device="cpu")
            episode = 0 if selection == "initial" else (2000 if selection == "final" else state["best"]["episode"])
            record = next(v for v in run["validations"] if v["episode"] == episode)
            fp = bundle.fingerprints()
            expected_mode = "scratch" if run["label"].startswith("scratch") else "coaml"
            if (fp["actor"] != record["actor_sha256"] or fp["buffers"] != expected_buffers or
                    bundle.metadata["init_mode"] != expected_mode or bundle.metadata["buffer_mode"] != "pretrained" or
                    bundle.metadata.get("buffer_threshold", .5) != .5 or
                    bundle.metadata["source_checkpoint_sha256"] != entries[0]["policy_sha256"]):
                raise ValueError(f"Exported policy identity differs: {run['label']}/{selection}")
            if selection != "initial" and (bundle.provenance["config"] != state["config"] or
                                            bundle.provenance["dataset"] != state["dataset"]):
                raise ValueError("Exported policy provenance differs from its result")
            entries.append({"method": run["label"]+"_"+selection, "bundle": bundle, "run": run,
                "selection": selection, "episode": episode, "policy_sha256": state[selection+"_policy_sha256"]})
    for entry in entries:
        entry["bundle"].actor.eval().requires_grad_(False)
        entry["bundle"].buffer_policy.eval().requires_grad_(False)
    metadata["torch"] = str(torch.__version__)
    return entries, metadata


def cached_metrics(directory, identity, calculate):
    path = directory/(digest(identity)+".json")
    if path.exists():
        value = json.loads(path.read_bytes())
        if value.get("identity") != identity or value.get("metrics_sha256") != digest(value["metrics"]):
            raise ValueError(f"Evaluation cache identity/integrity differs: {path}")
        return value["metrics"]
    metrics = calculate()
    atomic_text(path, json_text({"identity": identity, "metrics": metrics, "metrics_sha256": digest(metrics)}))
    return metrics


def run_evaluation(inv, generator_code):
    import numpy as np
    import torch
    from rl.baselines import scenario_fingerprint
    from rl.training_checkpoint import _environment
    from srl.large_scale_coaml.data import SelectedDataset
    from srl.construct_srl_schedule import construct_schedule
    from srl.cplex_scratch_comparison.solutions import schedule_from_snapshot, audit_snapshot

    torch.set_num_threads(2)
    if torch.get_num_interop_threads() != 1:
        torch.set_num_interop_threads(1)
    runtime = _environment()
    policies, metadata = _policies(inv)
    dataset = SelectedDataset(inv.snapshot.path(inv.selection_path), root=inv.snapshot.root)
    validation_ids = sorted(dataset.validation_ids, key=lambda i: (dataset.rows[i]["n_jobs"], i))
    project_labels = {identifier: f"V{i+1:03d}" for i, identifier in enumerate(validation_ids)}
    cache = inv.snapshot.path(NAMESPACE/"evaluation_cache")
    sources = {name: inv.snapshot.hashes.get(name) for name in EVALUATION_CODE}
    evaluator_identity = {"generator": generator_code, "sources": sources, "runtime": runtime,
        "selection_sha256": inv.configs[1]["source_selection_sha256"]}
    cp_lookup = {(item["task"]["instance_id"], item["task"]["objective"]): item for item in inv.tasks}
    rows, projects, discrepancies = [], [], []
    source_manifest = inv.snapshot.path(inv.selection["source_manifest"])
    with torch.inference_mode():
        for ordinal, identifier in enumerate(validation_ids):
            row = dataset.rows[identifier]
            artifact_hashes = {}
            for name, artifact in row["artifacts"].items():
                path = source_manifest.parent/artifact["path"]
                inv.snapshot.file(path, artifact["sha256"])
                artifact_hashes[name] = artifact["sha256"]
            inv.snapshot.file(row["graph_path"])
            observed, hidden = dataset.load(identifier, role="validation")
            problem = observed.problem
            bank = hidden.sample_execution(1024, stream="validation", draw_index=0)
            bank.flags.writeable = False
            pairing = scenario_fingerprint(bank)
            common = {"project": project_labels[identifier], "n_jobs": problem.n_jobs,
                "scenario_bank_sha256": pairing, "n_scenarios": 1024}
            identity = {**evaluator_identity, "instance_id": identifier, "scenario_bank_sha256": pairing,
                "artifacts": artifact_hashes}
            calibration = observed.calibration_samples[:, 1:-1]
            outside = [~np.isin(bank[:, j], calibration[:, j-1]) for j in range(1, problem.n_jobs-1)]
            projects.append({**common, "instance_id": identifier, "graph_fingerprint": observed.graph_fingerprint,
                "n_workers": problem.n_workers, "precedence_edges": sum(len(v) for v in problem.graph.get_copy_of_all_edges().values()),
                "sigma_ratio": hidden.sampler.sigma_ratio, "beta_ratio": hidden.sampler.beta_ratio,
                "calibration_observations": len(calibration), "productive_validation_duration_mean": float(bank[:, 1:-1].mean()),
                "productive_validation_duration_std": float(bank[:, 1:-1].std()),
                "outside_empirical_support_fraction": float(np.mean(outside))})
            for entry in policies:
                policy = entry["bundle"]
                fp = policy.fingerprints()
                key = {**identity, "policy": fp, "model_config": policy.metadata["model_config"]}
                metrics = cached_metrics(cache, key,
                    lambda: evaluate_common(construct_schedule(problem, policy.actor, policy.buffer_policy), bank))
                rows.append({**common, "method": entry["method"], "status": "complete", "selection": entry["selection"],
                    "episode": entry["episode"], "actor_sha256": fp["actor"], "policy_sha256": entry["policy_sha256"], **metrics})
                if entry["run"] is not None:
                    historical = next(v for v in entry["run"]["validations"] if v["episode"] == entry["episode"])
                    recorded = next(r for r in historical["rows"] if r["instance_id"] == identifier)
                    if recorded["scenario_bank_sha256"] != pairing:
                        raise ValueError(f"Saved/unified validation scenarios differ: {entry['method']}/{identifier}")
                    discrepancies.append({"method": entry["method"], "project": common["project"], "episode": entry["episode"],
                        **{f"unified_minus_saved_{k}": metrics[k]-recorded[k] for k in ("C", "D", "J")}})
            for objective in ("LEX", "J"):
                item = cp_lookup[identifier, objective]
                result, incumbent = item["result"], item["incumbent"]
                if incumbent is None:
                    rows.append({**common, "method": "CP-"+objective, "status": result["status"],
                        "J": None, "C": None, "D": None})
                    continue
                optimization = inv.snapshot.json(inv.cp_base/f"banks/{identifier}.json", result["identity"]["bank_sha256"])
                draws = np.asarray(optimization["durations"], dtype=np.int64)
                if draws.shape != (30, problem.n_jobs) or scenario_fingerprint(draws) != optimization["duration_bank_sha256"]:
                    raise ValueError("CP optimization bank differs")
                if draws[0].tolist() != [j.get_duration() for j in problem.jobs]:
                    raise ValueError("CP nominal durations differ from the common evaluator")
                snapshot = incumbent["snapshot"]
                buffers = snapshot["buffers"]
                if len(buffers) != problem.n_jobs or any(type(b) is not int or b not in (0, 1) for b in buffers) or sum(buffers) != 5*problem.n_workers:
                    raise ValueError("CP incumbent buffer constraints differ")
                audit_snapshot(SimpleNamespace(problem=problem, durations=draws), snapshot)
                schedule, importer = schedule_from_snapshot(problem, snapshot)
                metrics = cached_metrics(cache, {**identity, "incumbent": result["best_incumbent_sha256"]},
                                         lambda: evaluate_common(schedule, bank))
                native = result["native_final"] or incumbent["native"]
                rows.append({**common, "method": "CP-"+objective, "status": result["status"], **metrics,
                    "buffer_total": sum(buffers), "zero_duration_order_canonicalized": importer["zero_duration_order_canonicalized"],
                    "native_objective_values": native["objective_values"], "native_objective_bounds": native["objective_bounds"],
                    "native_objective_gaps": native["objective_gaps"], "sample_model_optimal": native["optimal"],
                    "incumbent_native_values": incumbent["native"]["objective_values"],
                    "optimization_J_native": incumbent["audit"]["native_scenario_objectives"]["J"],
                    "optimization_J_replayed": incumbent["audit"]["replayed_optimization_objectives"]["J"],
                    "recourse_dates_match_earliest_replay": incumbent["audit"]["recourse_dates_match_earliest_replay"],
                    "sample_J_bound": native["objective_bounds"][0]/(29*problem.n_jobs) if objective == "J" and native["objective_bounds"] and native["objective_bounds"][0] is not None else None})
            print(json.dumps({"event": "unified_validation", "projects_done": ordinal+1, "projects_total": 64}), flush=True)
    for run in inv.runs:
        for value in run["validations"]:
            for row in value["rows"]:
                expected = next(p["scenario_bank_sha256"] for p in projects if p["instance_id"] == row["instance_id"])
                if row["scenario_bank_sha256"] != expected:
                    raise ValueError("Historical checkpoint scenario bank differs from unified validation")
    return {"rows": rows, "projects": projects, "discrepancies": discrepancies,
        "runtime": runtime, "policy_metadata": metadata,
        "counts": dict(Counter(r["method"] for r in rows)), "project_labels": project_labels}
