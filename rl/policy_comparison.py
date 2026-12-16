"""Paired evaluation of saved trained policies and unchanged COAML references."""

from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from time import perf_counter
from uuid import uuid4

import numpy as np
import torch

from rl.baselines import scenario_fingerprint
from rl.experiment_config import EXPERIMENT_VERSION, json_copy
from rl.graph_dataset import PROJECT_ROOT
from rl.instance_dataset import _project_path, _read_graph_index, load_prepared_instance
from rl.policy_factory import build_policy, load_policy
from rl.rewards import evaluate_execution_schedule, support_independent_reward
from rl.training_checkpoint import _atomic_new, _implementations
from srl.construct_srl_schedule import construct_schedule


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def save_json_new(payload, path):
    path = Path(path)
    return _atomic_new(path, lambda stage: stage.write_text(json.dumps(payload, indent=2, allow_nan=False)+"\n", encoding="utf-8"))


def _sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _cases(config, root, split):
    if split not in ("validation", "test"):
        raise ValueError("Comparison split must be validation or test")
    path = _project_path(config.dataset_manifest_path, root)
    payload = path.read_bytes()
    manifest = json.loads(payload)
    _, graph_hash = _read_graph_index(_project_path(manifest["graph_manifest_path"], root))
    if graph_hash != manifest["graph_manifest_sha256"]:
        raise ValueError("Graph manifest changed")
    selected = []
    for size in config.job_counts:
        rows = sorted((r for r in manifest["records"] if r["split"] == split and r["n_jobs"] == size),
                      key=lambda r: (r["graph_path"], r["instance_id"]))
        limit = config.evaluation_instances_per_size
        if not rows or (limit is not None and len(rows) < limit):
            raise ValueError(f"Insufficient {split} instances for {size} jobs")
        selected.extend(rows if limit is None else rows[:limit])
    return path, payload, selected


def _interval(values, samples, rng):
    values = np.asarray(values, dtype=np.float64)
    means = np.empty(samples)
    # Chunking bounds bootstrap scratch memory for full topology pools.
    for begin in range(0, samples, 128):
        count = min(128, samples-begin)
        means[begin:begin+count] = values[rng.integers(len(values), size=(count, len(values)))].mean(axis=1)
    return [float(x) for x in np.quantile(means, [0.025, 0.975])]


def paired_statistics(records, samples=1000, *, weighted=False):
    """Average seed deltas within each topology, then bootstrap topology groups."""
    index = {(r["method"], r["buffer_mode"], r["seed"], r["instance_id"]): r for r in records}
    pairs, aggregates = [], []
    for mode in sorted({r["buffer_mode"] for r in records}):
        for left, right in (("scratch_srl", "coaml_zero_shot"), ("coaml_srl", "coaml_zero_shot"),
                            ("coaml_srl", "scratch_srl")):
            rows = []
            for row in records:
                if row["method"] != left or row["buffer_mode"] != mode:
                    continue
                reference_seed = 0 if right == "coaml_zero_shot" else row["seed"]
                other = index[(right, mode, reference_seed, row["instance_id"])]
                a, b = (row["evaluation"]["makespan"], row["normalized_delay"]), (
                    other["evaluation"]["makespan"], other["normalized_delay"])
                outcome_a, outcome_b = (row["objective_value"], other["objective_value"]) if weighted else (a, b)
                pair = {"left": left, "right": right, "buffer_mode": mode, "seed": row["seed"],
                        "instance_id": row["instance_id"], "graph_fingerprint": row["graph_fingerprint"],
                        "makespan_delta": a[0]-b[0], "normalized_delay_delta": a[1]-b[1],
                        "outcome": "win" if outcome_a < outcome_b else "loss" if outcome_a > outcome_b else "tie"}
                if "objective_value" in row:
                    pair.update(objective_delta=row["objective_value"]-other["objective_value"],
                                mean_start_delay_delta=row["evaluation"]["mean_start_delay"]-other["evaluation"]["mean_start_delay"])
                rows.append(pair)
            pairs.extend(rows)
            topology = {}
            for row in rows:
                topology.setdefault(row["graph_fingerprint"], []).append(row)
            if not topology:
                continue
            metrics = ["makespan_delta", "normalized_delay_delta"]
            if "objective_delta" in rows[0]:
                metrics += ["objective_delta", "mean_start_delay_delta"]
            grouped = {metric: [float(np.mean([r[metric] for r in group])) for group in topology.values()]
                       for metric in metrics}
            rng = np.random.default_rng(0)
            aggregates.append({"left": left, "right": right, "buffer_mode": mode,
                               "topology_groups": len(topology), "paired_observations": len(rows),
                               "outcomes": {outcome: sum(r["outcome"] == outcome for r in rows) for outcome in ("win", "tie", "loss")},
                               "topology_mean_deltas": {metric: float(np.mean(values)) for metric, values in grouped.items()},
                               "topology_bootstrap_95pct": {metric: _interval(values, samples, rng) for metric, values in grouped.items()}})
    return pairs, aggregates


def compare_trained_policies(config, *, split="validation", device=None, project_root=PROJECT_ROOT):
    root = Path(project_root).resolve()
    device = torch.device((config.evaluation_device or config.device) if device is None else device)
    objective = config.objective_config
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable; use a GPU node or explicitly select CPU")
    plan_data = config.dataset(root).metadata()
    path, manifest_bytes, cases = _cases(config, root, split)
    source = _project_path(config.checkpoint_path, root)
    source_hash = file_sha256(source)
    trials, curves, specifications = [], [], []
    for task in config.tasks:
        result_path = root / config.directory / task["trial_id"] / "result.json"
        if not result_path.is_file():
            raise ValueError(f"Missing completed trial: {task['trial_id']}")
        result = json.loads(result_path.read_bytes())
        if (result["config_sha256"] != config.sha256 or result["task"] != task or result["status"] != "complete"
                or result["completed_episodes"] != config.episodes or result["actor_updates"] < 1):
            raise ValueError("Trial result/configuration/budget mismatch")
        if result["core_implementation_sha256"] != _implementations():
            raise ValueError("Training/comparison core implementation changed")
        policy_path = _project_path(result["best_policy"], root)
        if file_sha256(policy_path) != result["best_policy_sha256"]:
            raise ValueError("Trained policy file changed after completing the trial")
        report_path = _project_path(result["training_report"], root)
        if file_sha256(report_path) != result["training_report_sha256"]:
            raise ValueError("Training report changed after completing the trial")
        report = json.loads(report_path.read_bytes())
        if report["dataset"] != plan_data:
            raise ValueError("Trial training/validation pools differ")
        curves.append({"trial_id": task["trial_id"], "episodes": report["episodes"], "validations": report["validations"]})
        trials.append(result)
        specifications.append((task["init_mode"]+"_srl", task["buffer_mode"], task["seed"], policy_path))
    specifications = [("coaml_zero_shot", mode, 0, None) for mode in config.buffer_modes] + specifications
    records, policies, summaries, buffer_hashes = [], [], [], {}
    scenarios = config.test_scenarios if split == "test" else config.validation_scenarios
    # Evaluate one instance at a time: banks are paired without retaining all banks or all GPU models.
    for method, mode, seed, policy_path in specifications:
        bundle = (build_policy("coaml", mode, seed=0, checkpoint_path=source, device=device,
                               buffer_threshold=config.buffer_threshold) if policy_path is None
                  else load_policy(policy_path, device=device))
        metadata, before = bundle.metadata, bundle.fingerprints()
        if metadata["source_checkpoint_sha256"] != source_hash or metadata["buffer_mode"] != mode:
            raise ValueError("Policy source or buffer mode differs across comparison arms")
        if mode == "pretrained" and metadata.get("buffer_threshold", 0.5) != config.buffer_threshold:
            raise ValueError("Policy buffer threshold differs from the configured comparison")
        if policy_path is not None:
            if (metadata["init_mode"]+"_srl" != method or metadata["seed"] != seed
                    or metadata["reward_version"] != objective.version
                    or bundle.provenance.get("dataset") != plan_data
                    or bundle.provenance.get("training_config") != asdict(config.training_config(seed, method.removesuffix("_srl")))):
                raise ValueError("Trained-policy provenance/configuration mismatch")
        if mode in buffer_hashes and before["buffers"] != buffer_hashes[mode]:
            raise ValueError("Comparison arms must share identical frozen/zero buffers")
        buffer_hashes[mode] = before["buffers"]
        policy_id = f"{method}:{mode}:{seed}"
        policies.append({"policy_id": policy_id, "metadata": metadata, "provenance": bundle.provenance,
                         "fingerprints": before, "policy_path": None if policy_path is None else policy_path.relative_to(root).as_posix()})
        rows = []
        for case in cases:
            observed, source_bank = load_prepared_instance(path, case["instance_id"], project_root=root)
            bank = source_bank.sample_execution(scenarios, stream=split, draw_index=config.evaluation_draw_index)
            bank.flags.writeable = False
            bank_hash = scenario_fingerprint(bank)
            _sync(device)
            begin = perf_counter()
            schedule = construct_schedule(observed.problem, bundle.actor, bundle.buffer_policy)
            _sync(device)
            construction_seconds = perf_counter()-begin
            begin = perf_counter()
            evaluation = evaluate_execution_schedule(schedule, bank, chunk_size=config.training_config(seed).reward_chunk_size)
            if scenario_fingerprint(bank) != bank_hash:
                raise RuntimeError("Evaluation bank mutated during comparison")
            row = {"policy_id": policy_id, "method": method, "buffer_mode": mode, "seed": seed,
                   "instance_id": observed.instance_id, "graph_fingerprint": observed.graph_fingerprint,
                   "split": split, "n_jobs": case["n_jobs"], "n_workers": case["n_workers"], "feasible": True,
                   "calibration_sha256": case["artifacts"]["calibration.npy"]["sha256"],
                   "scenario_bank_sha256": bank_hash, "scenario_draw_index": config.evaluation_draw_index,
                   "evaluation": asdict(evaluation), "reward": objective.reward(evaluation),
                   "mean_start_delay": evaluation.mean_start_delay, "objective_value": objective.value(evaluation),
                   "normalized_delay": evaluation.mean_total_start_delay/(case["n_jobs"]*evaluation.horizon_scale),
                   "construction_seconds": construction_seconds, "evaluation_seconds": perf_counter()-begin}
            records.append(row)
            rows.append(row)
        if bundle.fingerprints() != before:
            raise RuntimeError("Comparison changed policy weights")
        for size in (None, *config.job_counts):
            group = rows if size is None else [r for r in rows if r["n_jobs"] == size]
            summaries.append({"policy_id": policy_id, "n_jobs": size, "instances": len(group), "feasible_fraction": 1.0,
                              "total_planned_makespan": sum(r["evaluation"]["makespan"] for r in group),
                              "mean_normalized_delay": float(np.mean([r["normalized_delay"] for r in group])),
                              "mean_reward": float(np.mean([r["reward"] for r in group])),
                              "mean_start_delay": float(np.mean([r["mean_start_delay"] for r in group])),
                              "mean_objective_value": float(np.mean([r["objective_value"] for r in group])),
                              "construction_seconds": sum(r["construction_seconds"] for r in group),
                              "evaluation_seconds": sum(r["evaluation_seconds"] for r in group)})
        del bundle
    if path.read_bytes() != manifest_bytes or file_sha256(source) != source_hash:
        raise ValueError("Input manifest/checkpoint changed during comparison")
    # Confirm exact pairing independently of deterministic regeneration.
    for instance_id in {r["instance_id"] for r in records}:
        if len({r["scenario_bank_sha256"] for r in records if r["instance_id"] == instance_id}) != 1:
            raise ValueError("Comparison policies received different execution banks")
    pairs, statistics = paired_statistics(records, config.bootstrap_samples, weighted=objective.weighted)
    seed_aggregates = []
    for mode in config.buffer_modes:
        for method in ("coaml_zero_shot", "scratch_srl", "coaml_srl"):
            for size in (None, *config.job_counts):
                group = [row for row in summaries if row["n_jobs"] == size
                         and row["policy_id"].startswith(method+":"+mode+":")]
                metrics = {key: [row[key] for row in group]
                           for key in ("total_planned_makespan", "mean_normalized_delay", "mean_reward",
                                       "mean_start_delay", "mean_objective_value")}
                seed_aggregates.append({"method": method, "buffer_mode": mode, "n_jobs": size,
                                        "seeds": len(group), "mean_over_seeds": {k: float(np.mean(v)) for k, v in metrics.items()},
                                        "sample_std_over_seeds": {k: float(np.std(v, ddof=1)) if len(v) > 1 else None
                                                                  for k, v in metrics.items()}})
    return json_copy({"version": EXPERIMENT_VERSION, "stage": "trained_policy_comparison", "split": split,
                      "objective": objective.to_dict(), "reward_version": objective.version,
                      "config_sha256": config.sha256, "config": config.to_dict(), "trials": trials,
                      "policies": policies, "records": records, "summaries": summaries,
                      "paired_comparisons": pairs, "statistics": statistics, "learning_curves": curves,
                      "seed_aggregates": seed_aggregates,
                      "software": {"torch": str(torch.__version__), "numpy": np.__version__, "device": str(device)},
                      "implementation_sha256": file_sha256(Path(__file__)),
                      "dataset_manifest_sha256": hashlib.sha256(manifest_bytes).hexdigest()})


def save_comparison(config, report, *, project_root=PROJECT_ROOT):
    root = Path(project_root).resolve()
    name = f"{report['split']}_{datetime.now(timezone.utc):%Y%m%dT%H%M%S%fZ}_{uuid4().hex[:8]}.json"
    return save_json_new(report, root / config.directory / "comparisons" / name)
