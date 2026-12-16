"""Paired validation checks for COAML and untrained scratch initializations."""

from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from time import perf_counter
from uuid import uuid4

import numpy as np
import torch

from rl.actor import DEFAULT_CHECKPOINT
from rl.graph_dataset import PROJECT_ROOT
from rl.instance_dataset import DEFAULT_INSTANCE_DIR, load_prepared_instance
from rl.policy_factory import build_policy
from rl.rewards import SUPPORT_INDEPENDENT_REWARD_VERSION, _integer, evaluate_execution_schedule, support_independent_reward
from rl.stochastic_instances import OBSERVATION_VERSION
from srl.construct_srl_schedule import construct_schedule


def scenario_fingerprint(bank: np.ndarray) -> str:
    canonical = np.asarray(bank, dtype="<i8", order="C")
    return hashlib.sha256(json.dumps(list(canonical.shape)).encode() + canonical.tobytes()).hexdigest()


def _sequence(values, name, validate):
    result = tuple(validate(value) for value in values)
    if not result or len(set(result)) != len(result):
        raise ValueError(f"{name} must be nonempty and contain distinct values")
    return result


def _sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def compare_initializations(
    dataset_manifest_path: str | Path = DEFAULT_INSTANCE_DIR / "instance_manifest.json",
    *,
    checkpoint_path: str | Path = DEFAULT_CHECKPOINT,
    job_counts: tuple[int, ...] = (32, 62),
    instances_per_size: int = 1,
    seeds: tuple[int, ...] = (0,),
    buffer_modes: tuple[str, ...] = ("pretrained", "zero"),
    n_scenarios: int = 512,
    draw_index: int = 0,
    chunk_size: int = 256,
    device: str | torch.device = "cpu",
    project_root: str | Path = PROJECT_ROOT,
) -> dict:
    """Evaluate matched validation data; return a report without writing files.

    One COAML zero-shot reference per buffer setting is paired with each scratch
    seed. Scratch actors are UNTRAINED. The same owned, read-only execution bank
    and observed instance serve every policy. No tuning/test split is consumed.
    Models, data, and initialization metadata remain unchanged during rollouts.
    """
    sizes = _sequence(job_counts, "job_counts", lambda value: _integer(value, "job count", minimum=2))
    seeds = _sequence(seeds, "seeds", lambda value: _integer(value, "seed"))
    modes = _sequence(buffer_modes, "buffer_modes", str)
    if any(mode not in ("pretrained", "zero") for mode in modes):
        raise ValueError("buffer_modes must contain pretrained and/or zero")
    limit = _integer(instances_per_size, "instances_per_size", minimum=1)
    count = _integer(n_scenarios, "n_scenarios", minimum=1)
    index = _integer(draw_index, "draw_index")
    chunk_size = _integer(chunk_size, "chunk_size", minimum=1)
    device = torch.device(device)
    root = Path(project_root).resolve()
    path = Path(dataset_manifest_path)
    path = (path if path.is_absolute() else root / path).resolve()
    if not path.is_relative_to(root):
        raise ValueError("Instance dataset must be inside the project")
    manifest_bytes = path.read_bytes()
    manifest = json.loads(manifest_bytes)
    if manifest.get("schema_version") != 1 or manifest.get("observation_version") != OBSERVATION_VERSION:
        raise ValueError("Unsupported instance manifest version")
    selected = []
    for size in sizes:
        candidates = sorted((r for r in manifest["records"] if r["split"] == "validation" and r["n_jobs"] == size),
                            key=lambda row: row["graph_path"])
        if len(candidates) < limit:
            raise ValueError(f"Need {limit} validation instances with {size} jobs; found {len(candidates)}")
        selected.extend(candidates[:limit])
    cases = []
    for row in selected:
        observed, source = load_prepared_instance(path, row["instance_id"], project_root=root)
        bank = source.sample_execution(count, stream="validation", draw_index=index)
        bank.flags.writeable = False
        cases.append((row, observed, bank, scenario_fingerprint(bank)))
    records, policies, summaries = [], [], []
    for buffer_mode in modes:
        initializations = [("coaml", 0)] + [("scratch", seed) for seed in seeds]
        for init_mode, seed in initializations:
            _sync(device)
            begin = perf_counter()
            bundle = build_policy(init_mode, buffer_mode, seed, checkpoint_path, device)
            _sync(device)
            initialization_seconds = perf_counter() - begin
            before = bundle.fingerprints()
            if policies:
                reference_metadata = policies[0]["metadata"]
                if (bundle.metadata["model_config"] != reference_metadata["model_config"]
                        or bundle.metadata["source_checkpoint_sha256"] != reference_metadata["source_checkpoint_sha256"]):
                    raise ValueError("Checkpoint/configuration changed between baseline policies")
            policy_id = f"{init_mode}:{buffer_mode}:{seed}"
            label = ("coaml_zero_shot" if init_mode == "coaml" else
                     "untrained_scratch_actor_shared_pretrained_buffers" if buffer_mode == "pretrained" else
                     "untrained_scratch_actor_zero_buffers")
            policies.append({"policy_id": policy_id, "label": label, "metadata": bundle.metadata,
                             "initial_state_sha256": before, "initialization_seconds": initialization_seconds})
            policy_rows = []
            for row, observed, bank, bank_hash in cases:
                _sync(device)
                begin = perf_counter()
                schedule = construct_schedule(observed.problem, bundle.actor, bundle.buffer_policy)
                _sync(device)
                construction_seconds = perf_counter() - begin
                begin = perf_counter()
                evaluation = evaluate_execution_schedule(schedule, bank, chunk_size=chunk_size)
                reward = support_independent_reward(evaluation)
                evaluation_seconds = perf_counter() - begin
                if scenario_fingerprint(bank) != bank_hash:
                    raise RuntimeError("Shared scenario bank was modified")
                evaluation_data = asdict(evaluation)
                evaluation_data["expected_start_delays"] = list(evaluation.expected_start_delays)
                result = {"policy_id": policy_id, "init_mode": init_mode, "buffer_mode": buffer_mode, "seed": seed,
                          "instance_id": observed.instance_id, "graph_fingerprint": observed.graph_fingerprint,
                          "split": observed.split, "n_jobs": row["n_jobs"], "n_workers": row["n_workers"],
                          "observable_sha256": row["artifacts"]["observable.json"]["sha256"],
                          "calibration_sha256": row["artifacts"]["calibration.npy"]["sha256"],
                          "scenario_bank_sha256": bank_hash, "scenario_stream": "validation", "scenario_draw_index": index,
                          "evaluation": evaluation_data, "reward": reward, "feasible": True,
                          "normalized_delay": evaluation.mean_total_start_delay / (row["n_jobs"] * evaluation.horizon_scale),
                          "construction_seconds": construction_seconds, "evaluation_seconds": evaluation_seconds}
                records.append(result)
                policy_rows.append(result)
            if bundle.fingerprints() != before:
                raise RuntimeError("Baseline evaluation changed actor or buffer weights")
            summaries.append({"policy_id": policy_id, "instances": len(policy_rows), "feasible_fraction": 1.0,
                              "total_planned_makespan": sum(r["evaluation"]["makespan"] for r in policy_rows),
                              "mean_total_start_delay": float(np.mean([r["evaluation"]["mean_total_start_delay"] for r in policy_rows])),
                              "mean_normalized_delay": float(np.mean([r["normalized_delay"] for r in policy_rows])),
                              "mean_reward": float(np.mean([r["reward"] for r in policy_rows])),
                              "construction_seconds": sum(r["construction_seconds"] for r in policy_rows),
                              "evaluation_seconds": sum(r["evaluation_seconds"] for r in policy_rows)})
    references = {(r["instance_id"], r["buffer_mode"]): r for r in records if r["init_mode"] == "coaml"}
    paired = []
    for row in records:
        if row["init_mode"] != "scratch":
            continue
        reference = references[row["instance_id"], row["buffer_mode"]]
        scratch_key = (row["evaluation"]["makespan"], row["normalized_delay"])
        coaml_key = (reference["evaluation"]["makespan"], reference["normalized_delay"])
        paired.append({"instance_id": row["instance_id"], "buffer_mode": row["buffer_mode"], "scratch_seed": row["seed"],
                       "scratch_minus_coaml_makespan": scratch_key[0] - coaml_key[0],
                       "scratch_minus_coaml_mean_total_delay": row["evaluation"]["mean_total_start_delay"] - reference["evaluation"]["mean_total_start_delay"],
                       "scratch_minus_coaml_reward": row["reward"] - reference["reward"],
                       "outcome": "scratch_better" if scratch_key < coaml_key else "coaml_better" if scratch_key > coaml_key else "tie"})
    if path.read_bytes() != manifest_bytes:
        raise ValueError("Instance manifest changed during baseline evaluation")
    return {"schema_version": 1, "stage": "initialization_baseline_no_srl_updates",
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "observation_version": OBSERVATION_VERSION, "reward_version": SUPPORT_INDEPENDENT_REWARD_VERSION,
            "dataset_manifest": path.relative_to(root).as_posix(),
            "dataset_manifest_sha256": hashlib.sha256(manifest_bytes).hexdigest(),
            "graph_manifest_sha256": manifest["graph_manifest_sha256"],
            "implementation_sha256": {name: hashlib.sha256((PROJECT_ROOT / name).read_bytes()).hexdigest()
                                      for name in ("rl/baselines.py", "rl/rewards.py", "rl/matching_adapter.py", "rl/scheduling_env.py")},
            "software": {"torch": str(torch.__version__), "numpy": np.__version__, "device": str(device),
                         "torch_threads": torch.get_num_threads()},
            "settings": {"job_counts": list(sizes), "instances_per_size": limit, "seeds": list(seeds),
                         "buffer_modes": list(modes), "n_scenarios": count, "draw_index": index,
                         "chunk_size": chunk_size, "split": "validation"},
            "policies": policies, "records": records, "summaries": summaries, "paired_comparisons": paired}


def save_baseline_report(report: dict, output_path: str | Path | None = None, *, project_root=PROJECT_ROOT) -> Path:
    """Create a new JSON result only in data/structured_rl/baselines/."""
    root = Path(project_root).resolve()
    destination = (root / "data/structured_rl/baselines").resolve()
    if not destination.is_relative_to(root):
        raise ValueError("Baseline report directory escapes the project")
    if output_path is None:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        path = destination / f"initialization_{stamp}_{uuid4().hex[:8]}.json"
    else:
        path = Path(output_path)
        path = (path if path.is_absolute() else root / path).resolve()
    if not path.is_relative_to(destination) or path.suffix.lower() != ".json":
        raise ValueError("Baseline reports must be JSON inside data/structured_rl/baselines")
    payload = (json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n").encode("utf-8")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as handle:
        handle.write(payload)
    return path
