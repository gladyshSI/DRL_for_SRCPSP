"""Immutable Stage B action banks for a separate supervised loss comparison."""

from collections import OrderedDict
from dataclasses import asdict, dataclass
import io
import json
from pathlib import Path

import numpy as np
import torch

from rl.instance_dataset import _project_path
from rl.policy_comparison import file_sha256
from rl.state_batching import batch_graph_states
from rl.training_checkpoint import _digest, _restore_state, _state, _tree
from srl import action_capacity_data as capacity
from srl import stage_b_common as common
from srl import stage_b_reporting as reference


VERSION = "mc-objective-comparison-v1"
DEFAULT_CONFIG = "srl/configs/mc_objectives.json"
OUTPUT_ROOT = Path("data/structured_rl/mc_objectives")
ARMS = ("MC_MSE", "CENTERED_GAP_ANCHORED")


@dataclass(frozen=True)
class ComparisonConfig:
    critic_seed: int = 0
    sampling_seed: int = 20261103
    learning_rate: float = .001
    max_grad_norm: float = 1.
    updates: int = 10000
    evaluate_every: int = 250
    normalization_floor: float = .001
    anchor_weight: float = 1.
    bootstrap_replicates: int = 10000
    nested_bootstrap_replicates: int = 2000
    torch_threads: int = 4
    interop_threads: int = 1
    batch_cache_size: int = 2

    def __post_init__(self):
        fixed = {"critic_seed": 0, "sampling_seed": 20261103, "learning_rate": .001,
                 "max_grad_norm": 1., "updates": 10000, "evaluate_every": 250,
                 "normalization_floor": .001, "anchor_weight": 1.,
                 "bootstrap_replicates": 10000, "nested_bootstrap_replicates": 2000}
        for name, expected in fixed.items():
            value = getattr(self, name)
            if isinstance(value, bool) or value != expected or (type(expected) is int and type(value) is not int):
                raise ValueError(f"Initial MC objective comparison requires {name}={expected}")
        for name in ("torch_threads", "interop_threads", "batch_cache_size"):
            if type(getattr(self, name)) is not int or getattr(self, name) < 1:
                raise ValueError(f"Positive integer {name} required")

    def to_dict(self):
        return asdict(self)

    @property
    def sha256(self):
        return common.shared.digest_json(self.to_dict())

    def settings(self, smoke=False):
        return {"smoke": smoke, "updates": 20 if smoke else self.updates,
                "evaluate_every": 10 if smoke else self.evaluate_every,
                "bootstrap_replicates": 100 if smoke else self.bootstrap_replicates,
                "nested_bootstrap_replicates": 50 if smoke else self.nested_bootstrap_replicates,
                "primary_bank": "sigma_0.1", "output_units": "-J/100",
                "primary_checkpoint": 20 if smoke else self.updates}


def load_config(path, root):
    value = json.loads(_project_path(path, root).read_bytes())
    if not isinstance(value, dict) or value.pop("schema_version", None) != 1:
        raise ValueError("Expected MC objective configuration schema 1")
    try:
        return ComparisonConfig(**value)
    except TypeError as error:
        raise ValueError(f"Invalid MC objective configuration: {error}") from error


def implementations():
    root = Path(__file__).resolve().parents[1]
    names = ("srl/mc_objective_data.py", "srl/mc_objective_fitting.py", "srl/mc_objective_reporting.py",
             "srl/compare_mc_objectives.py", "srl/cluster/compare_mc_objectives_srl.sh")
    return {**capacity.implementations(), **{name: file_sha256(root/name) for name in names}}


def output_path(path, root):
    result = _project_path(path, root)
    if result == root/OUTPUT_ROOT or not result.is_relative_to(root/OUTPUT_ROOT):
        raise ValueError(f"Use a new directory below {OUTPUT_ROOT.as_posix()}")
    return result


def save_tensors(path, payload):
    path = Path(path)
    payload = _tree(payload)
    if path.exists():
        if _digest(read_tensors(path)) != _digest(payload):
            raise ValueError(f"Existing MC comparison tensor differs: {path}")
        return
    stream = io.BytesIO()
    torch.save({"version": VERSION, "sha256": _digest(payload), "payload": payload}, stream)
    common.shared.publish(path, stream.getvalue())


def read_tensors(path):
    value = torch.load(path, map_location="cpu", weights_only=True)
    if value.get("version") != VERSION or value["sha256"] != _digest(value["payload"]):
        raise ValueError(f"MC comparison tensor integrity/version mismatch: {path}")
    return value["payload"]


def read_prior(path, source, root):
    """Read exclusion evidence, including a valid non-fit; no old weights needed."""
    directory = _project_path(path, root)
    indexed = common.shared.read_artifact(directory/"artifact_index.json")["files"]
    names = ("manifest.json", "summary.json", "frozen_cases.pt")
    for name in names:
        if name not in indexed or file_sha256(directory/name) != indexed[name]:
            raise ValueError(f"Prior capacity exclusion evidence changed: {name}")
    manifest = common.shared.read_artifact(directory/"manifest.json")
    identity = manifest["identity"]
    summary = common.shared.read_artifact(directory/"summary.json")
    cases = capacity.read_tensors(directory/"frozen_cases.pt")["cases"]
    if (manifest["identity_sha256"] != common.shared.digest_json(identity)
            or identity["version"] != capacity.VERSION or identity["experiment"] != "single"
            or identity["smoke"] or not summary["valid"] or not summary["complete"]
            or summary["smoke"] or summary["experiment"] != "single" or len(cases) != 1
            or identity["case_sha256"] != _digest(cases) or summary["case_sha256"] != _digest(cases)):
        raise ValueError("A valid completed non-smoke single-state run is required for exclusion provenance")
    if identity["source"] != capacity.source_metadata(source, root):
        raise ValueError("Prior capacity case and Stage B source identity differ")
    project = cases[0]["project"]
    matches = [p for p in source["identity"]["projects"] if p["graph_fingerprint"] == project["graph_fingerprint"]]
    if len(matches) != 1 or matches[0] != project or project["role"] != "heldout":
        raise ValueError("Prior capacity project must identify exactly one Stage B held-out project")
    return {"directory": directory.relative_to(root).as_posix(), "required_files": {n: indexed[n] for n in names},
            "artifact_index_sha256": file_sha256(directory/"artifact_index.json"),
            "case_id": cases[0]["case_id"], "graph_fingerprint": project["graph_fingerprint"],
            "instance_id": project["instance_id"], "memorization_success": summary["memorization_success"],
            "used_for": "whole-project primary-evaluation exclusion only; no fitted weights reused"}


def project_roles(source, prior, smoke=False):
    entries = []
    projects = source["identity"]["projects"]
    if len({p["graph_fingerprint"] for p in projects}) != len(projects):
        raise ValueError("Stage B projects must have unique graph fingerprints across roles")
    for p in projects:
        if p["role"] not in ("train", "heldout") or p["split"] != "train":
            raise ValueError("Only the original Stage B train/heldout roles on training topologies are allowed")
        role = "inspected" if p["graph_fingerprint"] == prior["graph_fingerprint"] else p["role"]
        entries.append({"project": p, "role": role})
    for role in ("train", "heldout"):
        for size in (32, 62):
            if not any(e["role"] == role and e["project"]["n_jobs"] == size for e in entries):
                raise ValueError(f"No {size}-job {role} projects remain; no replacement data will be generated")
    entries.sort(key=lambda e: (e["role"], e["project"]["n_jobs"], e["project"]["graph_fingerprint"]))
    if smoke:
        selected = []
        for role in ("train", "heldout"):
            for size in (32, 62):
                selected.append(next(e for e in entries if e["role"] == role and e["project"]["n_jobs"] == size))
        selected.extend(e for e in entries if e["role"] == "inspected")
        entries = selected
    return entries


@torch.no_grad()
def extract_bank(collection, selected, labels, losses, policy, role):
    """No rollout: force-action records and MC labels are read from the cache."""
    state = _restore_state(collection["states"][selected["state_sha256"]])
    packed = _state(state)
    project = collection["project"]
    if (_digest(packed) != selected["state_sha256"] or state.done
            or state.instance_id != project["instance_id"] or state.n_jobs != project["n_jobs"]):
        raise ValueError("Cached observable state differs from its Stage B project")
    predicted_buffers = policy.buffer_policy.predict(state.actor).cpu()
    actions, buffers, targets, targets64, rows = [], [], [], [], []
    candidates = selected["candidates"]
    for index, candidate in enumerate(candidates):
        if candidate["candidate_id"] != index:
            raise ValueError("Candidate IDs must align with cached Stage B positions")
        trajectory = collection["trajectories"][candidate["trajectory_id"]]
        row = trajectory["transitions"][0]
        if (row["state"] != selected["state_sha256"] or not row["forced"]
                or row["action"].tolist() != candidate["action"]
                or trajectory["schedule_sha256"] != candidate["schedule_sha256"]):
            raise ValueError("Candidate forced transition or completed-schedule identity differs")
        if not torch.equal(row["buffers"], predicted_buffers):
            raise ValueError("Cached buffers differ from the frozen COAML buffer policy")
        active = row["action"].bool()
        assignments = [[int(w), int(j)] for w, j in zip(state.pair_worker_ids[active], state.pair_job_ids[active])]
        if (assignments != candidate["assignments"] or row["buffers"][active].tolist() != candidate["selected_buffers"]
                or int(active.sum()) != candidate["cardinality"]):
            raise ValueError("Candidate physical worker/job/buffer mapping differs")
        label = labels["labels"][candidate["schedule_sha256"]]
        sample = losses[candidate["schedule_sha256"]]
        if (len(sample) != labels["scenario_count"] or label["n_scenarios"] != len(sample)
                or len(sample) < 2 or not np.isfinite(sample).all()
                or not np.isclose(sample.mean(), label["J"], rtol=0, atol=1e-10)
                or not np.isclose(label["C"]+label["D"], label["J"], rtol=0, atol=1e-10)
                or label["C"] != candidate["makespan"] or label["return_float64"] != -label["J"]/100.
                or label["return_float32"] != float(torch.tensor(-label["J"]/100., dtype=torch.float32))):
            raise ValueError("Cached candidate MC label differs from its original terminal objective")
        actions.append(row["action"].clone())
        buffers.append(row["buffers"].clone())
        targets.append(label["return_float32"])
        targets64.append(label["return_float64"])
        rows.append(label)
    if len({tuple(a.tolist()) for a in actions}) != len(actions) or not actions:
        raise ValueError("An action bank must contain distinct feasible matching actions")
    draws = selected["draw_ids"]
    if "sigma_0.1" not in draws or any(i < 0 or i >= len(actions) for values in draws.values() for i in values):
        raise ValueError("Cached candidate draw IDs are not aligned")
    batch_graph_states([state]*len(actions), actions=actions, buffers=buffers).validate()
    truth = reference.reference_state(selected, collection, labels, losses)
    return {"bank_id": selected["state_id"], "project": project, "role": role,
            "phase": selected["phase"], "progress": selected["progress"], "state_sha256": selected["state_sha256"],
            "state": packed, "candidate_ids": list(range(len(actions))), "draw_ids": draws,
            "candidates": candidates, "actions": actions, "buffers": buffers,
            "targets": torch.tensor(targets, dtype=torch.float32),
            "targets_float64": torch.tensor(targets64, dtype=torch.float64), "labels": rows,
            "pairs": truth["pairs"], "reference_scenarios": labels["scenario_count"],
            "reference_family_comparisons": labels["family_comparisons"],
            "reference_planned_looks": labels["planned_looks"], "source_scenario_blocks": labels["blocks"]}


def load_banks(source, prior, smoke=False):
    banks, inventory = [], []
    fingerprints = source["policy"].fingerprints()
    for entry in project_roles(source, prior, smoke):
        project, role = entry["project"], entry["role"]
        directory = source["directory"]/"dataset"/"projects"/project["instance_id"]
        collection = common.read_tensors(directory/"collection.pt")
        labels = common.shared.read_artifact(directory/"reference.json")
        if collection["project"] != project:
            raise ValueError("Collection project differs from Stage B manifest")
        losses = reference.load_losses(directory, labels, collection)
        selected = sorted(collection["selected_states"], key=lambda s: s["state_id"])
        if not selected:
            raise ValueError("Stage B project has no cached construction states")
        for state in selected:
            bank = extract_bank(collection, state, labels, losses, source["policy"], role)
            banks.append(bank)
            main = bank_ids(bank)
            pairs = [p for p in bank["pairs"] if p["left"] in main and p["right"] in main]
            inventory.append({"bank_id": bank["bank_id"], "instance_id": project["instance_id"],
                "graph_fingerprint": project["graph_fingerprint"], "source_role": project["role"], "role": role,
                "n_jobs": project["n_jobs"], "phase": bank["phase"], "progress": bank["progress"],
                "main_candidates": len(main), "total_cached_candidates": len(bank["actions"]),
                "reference_scenarios": bank["reference_scenarios"],
                "resolved_main_pairs": sum(p["resolved"] for p in pairs),
                "target_std_main": float(bank["targets"][main].double().std(unbiased=False)),
                "has_alternatives": len(main) >= 2})
    if source["policy"].fingerprints() != fingerprints:
        raise ValueError("Reading cached banks modified the frozen actor or buffer model")
    if len({b["bank_id"] for b in banks}) != len(banks):
        raise ValueError("Construction state IDs must be unique across cached projects")
    return banks, inventory


def bank_ids(bank, name="sigma_0.1"):
    return sorted({0, *bank["draw_ids"][name]})


def training_scales(banks, floor):
    if not np.isfinite(floor) or floor <= 0 or any(b["role"] != "train" for b in banks):
        raise ValueError("Normalization requires training banks and a positive floor")
    result = {}
    for bank in banks:
        ids = bank_ids(bank)
        std = float(bank["targets"][ids].double().std(unbiased=False))
        widths = [(p["delta_j_upper"]-p["delta_j_lower"])/200 for p in bank["pairs"]
                  if p["left"] in ids and p["right"] in ids and not p["exact_tie"]]
        uncertainty = float(np.median(widths)) if widths else 0.
        if not np.isfinite(std+uncertainty) or uncertainty < 0:
            raise ValueError("Finite training MC statistics required")
        result[bank["bank_id"]] = {"target_std": std, "absolute_floor": floor,
            "paired_mc_half_width": uncertainty, "scale": max(std, floor, uncertainty),
            "training_labels_only": True, "candidate_ids": ids}
    return result


class BatchCache:
    """Bound constructed PyG batches; immutable raw banks remain the offline store."""
    def __init__(self, limit=2):
        self.limit, self.cache = limit, OrderedDict()

    def get(self, bank, main=False):
        key = (bank["bank_id"], main)
        if key not in self.cache:
            ids = bank_ids(bank) if main else bank["candidate_ids"]
            state = _restore_state(bank["state"])
            self.cache[key] = batch_graph_states([state]*len(ids), actions=[bank["actions"][i] for i in ids],
                                                 buffers=[bank["buffers"][i] for i in ids])
            if len(self.cache) > self.limit:
                self.cache.popitem(last=False)
        self.cache.move_to_end(key)
        return self.cache[key]
