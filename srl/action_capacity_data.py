"""Frozen Stage B action banks for in-sample critic-capacity diagnostics."""

from dataclasses import asdict, dataclass
import io
import json
import re
from pathlib import Path

import numpy as np
import torch

from rl.instance_dataset import _project_path
from rl.policy_comparison import file_sha256
from rl.replay_buffer import _state_snapshot
from rl.state_batching import batch_graph_states
from rl.training_checkpoint import _digest, _restore_state, _state, _tree
from srl import stage_b_common as shared
from srl import stage_b_data as stage_b
from srl import stage_b_reporting as ranking


VERSION = "fixed-action-capacity-v1"
DEFAULT_CONFIG = "srl/configs/action_capacity.json"
OUTPUT_ROOT = Path("data/structured_rl/action_capacity")


@dataclass(frozen=True)
class CapacityConfig:
    critic_seed: int = 0
    learning_rate: float = 0.001
    max_grad_norm: float = 1.0
    min_updates: int = 2000
    max_updates: int = 10000
    multi_updates: int = 10000
    evaluate_every: int = 100
    stable_evaluations: int = 3
    smoke_updates: int = 20
    smoke_evaluate_every: int = 10
    min_candidates: int = 8
    max_candidates: int = 16
    min_resolved_pairs: int = 6
    min_resolved_fraction: float = 0.5
    std_tolerance_fraction: float = 0.05
    gap_tolerance_fraction: float = 0.25
    precision_factor: float = 10.0
    normalization_floor: float = 0.001
    torch_threads: int = 4
    interop_threads: int = 1

    def __post_init__(self):
        required = {"critic_seed": 0, "learning_rate": .001, "max_grad_norm": 1., "min_updates": 2000,
                    "max_updates": 10000, "multi_updates": 10000, "evaluate_every": 100, "stable_evaluations": 3,
                    "smoke_updates": 20, "smoke_evaluate_every": 10, "min_candidates": 8, "max_candidates": 16,
                    "min_resolved_pairs": 6, "min_resolved_fraction": .5, "std_tolerance_fraction": .05,
                    "gap_tolerance_fraction": .25, "precision_factor": 10., "normalization_floor": .001}
        for name, expected in required.items():
            value = getattr(self, name)
            if isinstance(value, bool) or value != expected or (type(expected) is int and type(value) is not int):
                raise ValueError(f"Capacity protocol requires {name}={expected}")
        if any(type(getattr(self, key)) is not int or getattr(self, key) < 1 for key in ("torch_threads", "interop_threads")):
            raise ValueError("Positive integer thread settings required")

    def to_dict(self):
        return asdict(self)

    @property
    def sha256(self):
        return shared.shared.digest_json(self.to_dict())


def load_config(path, root):
    value = json.loads(_project_path(path, root).read_bytes())
    if not isinstance(value, dict) or value.pop("schema_version", None) != 1:
        raise ValueError("Expected capacity configuration schema 1")
    try:
        return CapacityConfig(**value)
    except TypeError as error:
        raise ValueError(f"Invalid capacity configuration: {error}") from error


def implementations():
    root = Path(__file__).resolve().parents[1]
    names = ("srl/action_capacity_data.py", "srl/action_capacity_analysis.py", "srl/action_capacity_fitting.py",
             "srl/fit_action_capacity.py", "srl/cluster/fit_action_capacity_srl.sh")
    return {**shared.implementations(), **{name: file_sha256(root/name) for name in names}}


def output_path(path, root):
    result = _project_path(path, root)
    if result == root/OUTPUT_ROOT or not result.is_relative_to(root/OUTPUT_ROOT):
        raise ValueError(f"Use a new output directory below {OUTPUT_ROOT.as_posix()}")
    return result


def save_tensors(path, payload):
    path = Path(path)
    payload = _tree(payload)
    if path.exists():
        if _digest(read_tensors(path)) != _digest(payload):
            raise ValueError(f"Existing capacity artifact differs: {path}")
        return
    stream = io.BytesIO()
    torch.save({"version": VERSION, "sha256": _digest(payload), "payload": payload}, stream)
    shared.shared.publish(path, stream.getvalue())


def read_tensors(path):
    value = torch.load(path, map_location="cpu", weights_only=True)
    if value.get("version") != VERSION or value["sha256"] != _digest(value["payload"]):
        raise ValueError(f"Capacity artifact integrity/version mismatch: {path}")
    return value["payload"]


def read_source(path, root, *, allow_fixture=False):
    directory = _project_path(path, root)
    shared.verify_index(directory)
    manifest = shared.shared.read_artifact(directory/"manifest.json")
    identity = manifest["identity"]
    summary = shared.shared.read_artifact(directory/"summary.json")
    if manifest["identity_sha256"] != shared.shared.digest_json(identity):
        raise ValueError("Stage B manifest identity checksum differs")
    if identity["version"] != shared.VERSION or summary["version"] != shared.VERSION or identity["settings"]["smoke"]:
        raise ValueError("Use a completed non-smoke Stage B run with 4,096-scenario references")
    if not summary["valid"] or not summary["complete"] or summary.get("smoke", False):
        raise ValueError("Stage B must be complete and valid")
    if identity["implementations"] != shared.implementations():
        raise ValueError("Stage B implementation differs; restore its original source bytes")
    fixture = bool(identity.get("validation_fixture", False))
    if fixture and not allow_fixture:
        raise ValueError("Synthetic validation fixtures cannot run production capacity fitting")
    source_config = shared.StageBConfig(**identity["config"])
    if source_config.sha256 != identity["config_sha256"]:
        raise ValueError("Stage B configuration checksum differs")
    if identity["settings"]["objective"] != {"kind": "weighted_sum", "alpha": 1., "reward_scale": 100.}:
        raise ValueError("Expected the original alpha-1 objective and return scale")
    checkpoint = _project_path(identity["checkpoint_path"], root)
    if file_sha256(checkpoint) != identity["checkpoint_sha256"]:
        raise ValueError("Original COAML checkpoint differs from the source case")
    policy = stage_b.frozen_policy(source_config, root)
    if policy.fingerprints() != identity["policy_fingerprints"]:
        raise ValueError("Original actor/buffer fingerprints differ")
    shared.verify_index(directory/"dataset")
    return {"directory": directory, "identity": identity, "identity_sha256": manifest["identity_sha256"],
            "index_sha256": file_sha256(directory/"artifact_index.json"), "policy": policy,
            "validation_fixture": fixture}


def source_metadata(source, root):
    identity = source["identity"]
    return {"directory": source["directory"].relative_to(root).as_posix(), "identity_sha256": source["identity_sha256"],
            "artifact_index_sha256": source["index_sha256"], "checkpoint_path": identity["checkpoint_path"],
            "checkpoint_sha256": identity["checkpoint_sha256"], "policy_fingerprints": identity["policy_fingerprints"],
            "source_dataset": identity["source_dataset"], "validation_fixture": source["validation_fixture"]}


def qualification(targets, pairs, config):
    values = np.asarray(targets, dtype=np.float32).astype(np.float64)
    resolved = [p for p in pairs if p["resolved"]]
    nonexact = [p for p in pairs if not p["exact_tie"]]
    std = float(values.std())
    gaps = [abs(values[p["left"]]-values[p["right"]]) for p in resolved]
    minimum_gap = min(gaps, default=0.)
    epsilon = min(config.std_tolerance_fraction*std, config.gap_tolerance_fraction*minimum_gap)
    precision = config.precision_factor*np.finfo(np.float32).eps*max(1., float(np.abs(values).max()))
    reasons = []
    if len(set(values.tolist())) < 2:
        reasons.append("constant_float32_targets")
    if len(resolved) < config.min_resolved_pairs:
        reasons.append("too_few_resolved_pairs")
    fraction = len(resolved)/len(nonexact) if nonexact else 0.
    if fraction < config.min_resolved_fraction:
        reasons.append("insufficient_resolved_fraction")
    if epsilon < precision:
        reasons.append("float32_resolution_limit")
    return {"eligible": not reasons, "reasons": reasons, "target_std": std, "target_spread": float(np.ptp(values)),
            "resolved_pairs": len(resolved), "unresolved_pairs": len(nonexact)-len(resolved),
            "exact_tie_pairs": len(pairs)-len(nonexact), "resolved_fraction": fraction,
            "minimum_resolved_gap_q": float(minimum_gap), "fit_tolerance": float(epsilon),
            "precision_floor": float(precision)}


@torch.no_grad()
def extract_case(collection, selected, reference, losses, policy, config):
    if not isinstance(selected["state_id"], str) or re.fullmatch(r"[A-Za-z0-9_-]+", selected["state_id"]) is None:
        raise ValueError("Unsafe or invalid source state ID")
    ids = sorted({0, *selected["draw_ids"]["sigma_0.1"]})[:config.max_candidates]
    if len(ids) < config.min_candidates:
        raise ValueError("At least eight distinct main-bank matchings are required")
    packed = collection["states"][selected["state_sha256"]]
    state = _state_snapshot(_restore_state(packed))
    if _digest(_state(state)) != selected["state_sha256"]:
        raise ValueError("Saved observable state hash differs")
    project = collection["project"]
    if state.n_jobs != project["n_jobs"] or state.instance_id != project["instance_id"] or state.done:
        raise ValueError("Selected state differs from its project identity")
    predicted_buffers = policy.buffer_policy.predict(state.actor).cpu()
    truth = ranking.reference_state(selected, collection, reference, losses)
    mapping = {old: new for new, old in enumerate(ids)}
    pairs = [{**p, "source_left_id": p["left"], "source_right_id": p["right"],
              "left": mapping[p["left"]], "right": mapping[p["right"]]}
             for p in truth["pairs"] if p["left"] in mapping and p["right"] in mapping]
    candidates, actions, buffers, targets, targets64, label_rows = [], [], [], [], [], []
    for candidate_id in ids:
        candidate = selected["candidates"][candidate_id]
        if candidate["candidate_id"] != candidate_id:
            raise ValueError("Stage B candidate IDs no longer align with their stored positions")
        row = collection["trajectories"][candidate["trajectory_id"]]["transitions"][0]
        if row["state"] != selected["state_sha256"] or not row["forced"] or row["action"].tolist() != candidate["action"]:
            raise ValueError("Candidate does not represent the forced action at this fixed state")
        if not torch.equal(row["buffers"], predicted_buffers):
            raise ValueError("Frozen per-edge buffers differ from the source checkpoint")
        active = row["action"].bool()
        physical = [[int(w), int(j)] for w, j in zip(state.pair_worker_ids[active], state.pair_job_ids[active])]
        if physical != candidate["assignments"] or row["buffers"][active].tolist() != candidate["selected_buffers"]:
            raise ValueError("Physical worker/job/buffer assignments differ")
        label = reference["labels"][candidate["schedule_sha256"]]
        samples = losses[candidate["schedule_sha256"]]
        if (len(samples) != 4096 or label["n_scenarios"] != 4096 or not np.isfinite(samples).all()
                or not np.isclose(float(samples.mean()), label["J"], rtol=0, atol=1e-10)
                or not np.isclose(label["C"]+label["D"], label["J"], rtol=0, atol=1e-10)
                or label["return_float64"] != -label["J"]/100.
                or label["return_float32"] != float(torch.tensor(-label["J"]/100., dtype=torch.float32))):
            raise ValueError("Candidate MC label differs from its 4,096-scenario terminal objective")
        candidates.append(candidate)
        actions.append(row["action"].clone())
        buffers.append(row["buffers"].clone())
        targets.append(label["return_float32"])
        targets64.append(label["return_float64"])
        label_rows.append({**label, "source_candidate_id": candidate_id,
                           "scenario_losses_sha256": _digest(torch.as_tensor(samples))})
    if len({tuple(a.tolist()) for a in actions}) != len(actions):
        raise ValueError("Duplicate actions entered the capacity bank")
    batch_graph_states([state]*len(actions), actions=actions, buffers=buffers).validate()
    criteria = qualification(targets, pairs, config)
    better = worse = 0
    for index in range(1, len(ids)):
        ci = ranking.difference(pairs, 0, index)
        better += ci["lower"] > 0
        worse += ci["upper"] < 0
    return {"case_id": selected["state_id"], "project": project, "source_role": project["role"], "capacity_role": "fit",
            "phase": selected["phase"], "progress": selected["progress"], "state_sha256": selected["state_sha256"],
            "state": _state(state), "candidate_ids": ids,
            "excluded_main_candidate_ids": sorted({0, *selected["draw_ids"]["sigma_0.1"]}-set(ids)),
            "candidates": candidates, "actions": actions, "buffers": buffers,
            "targets": torch.tensor(targets, dtype=torch.float32), "targets_float64": torch.tensor(targets64, dtype=torch.float64),
            "labels": label_rows, "pairs": pairs, "criteria": criteria,
            "supported_better_than_default": int(better), "supported_worse_than_default": int(worse),
            "mixed_vs_default": bool(better and worse), "reference_scenarios": 4096,
            "reference_family_comparisons": reference["family_comparisons"], "reference_planned_looks": reference["planned_looks"],
            "source_scenario_blocks": reference["blocks"]}


def selection_key(case):
    c = case["criteria"]
    return (-int(case["mixed_vs_default"]), -c["resolved_fraction"], -c["resolved_pairs"], -c["target_spread"],
            case["project"]["n_jobs"], case["project"]["graph_fingerprint"], case["case_id"])


def case_inventory(source, config):
    inventory, eligible = [], []
    for project in source["identity"]["projects"]:
        if project["role"] != "heldout":
            continue
        directory = source["directory"]/"dataset"/"projects"/project["instance_id"]
        collection = shared.read_tensors(directory/"collection.pt")
        reference = shared.shared.read_artifact(directory/"reference.json")
        if collection["project"] != project:
            raise ValueError("Stage B collection and project manifest differ")
        losses = None
        for selected in collection["selected_states"]:
            count = len({0, *selected["draw_ids"]["sigma_0.1"]})
            row = {"case_id": selected["state_id"], "instance_id": project["instance_id"], "n_jobs": project["n_jobs"],
                   "phase": selected["phase"], "source_main_actions": count, "retained_actions": min(count, config.max_candidates),
                   "n_scenarios": reference["scenario_count"], "eligible": False, "reasons": []}
            if reference["scenario_count"] != 4096:
                row["reasons"] = ["reference_is_not_4096"]
            elif count < config.min_candidates:
                row["reasons"] = ["too_few_unique_matchings"]
            else:
                if losses is None:
                    losses = ranking.load_losses(directory, reference, collection)
                case = extract_case(collection, selected, reference, losses, source["policy"], config)
                row.update(case["criteria"])
                row.update(mixed_vs_default=case["mixed_vs_default"],
                           supported_better_than_default=case["supported_better_than_default"],
                           supported_worse_than_default=case["supported_worse_than_default"])
                if row["eligible"]:
                    eligible.append(case)
            inventory.append(row)
    if source["policy"].fingerprints() != source["identity"]["policy_fingerprints"]:
        raise ValueError("Capacity selection modified the frozen source policies")
    return inventory, sorted(eligible, key=selection_key)


def choose_cases(eligible, *, case_id=None, primary_case=None):
    if not eligible:
        raise ValueError("No eligible fixed 4,096-scenario bank; inspect the plan inventory. No new data were generated.")
    if primary_case is None:
        matching = [c for c in eligible if c["case_id"] == case_id] if case_id is not None else eligible[:1]
        if len(matching) != 1:
            raise ValueError("Requested case ID is absent, ambiguous or ineligible")
        return matching
    matches = [c for c in eligible if c["case_id"] == primary_case["case_id"] and _digest(c) == _digest(primary_case)]
    if len(matches) != 1:
        raise ValueError("Successful primary case differs from the current frozen source bank")
    selected, used = [matches[0]], {matches[0]["project"]["graph_fingerprint"]}
    for size in (32, 62):
        need = 2-sum(c["project"]["n_jobs"] == size for c in selected)
        for candidate in eligible:
            if need and candidate["project"]["n_jobs"] == size and candidate["project"]["graph_fingerprint"] not in used:
                selected.append(candidate)
                used.add(candidate["project"]["graph_fingerprint"])
                need -= 1
        if need:
            raise ValueError(f"Need two distinct eligible projects of each size for multi-state fitting; shortage at {size}")
    return selected
