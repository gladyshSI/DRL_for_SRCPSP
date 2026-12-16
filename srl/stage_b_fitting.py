"""Matched offline TD3/MC fitting; minibatch rows never define temporal adjacency."""

from collections import Counter, OrderedDict
from dataclasses import dataclass, field
import json
import math
import random
from time import perf_counter
from uuid import uuid4

import numpy as np
import torch
from torch.nn import functional as F

from rl import critic_learning as learning
from rl.critic import build_critic
from rl.duration_samplers import derive_seed
from rl.policy_comparison import file_sha256
from rl.policy_factory import state_fingerprint
from rl.state_batching import batch_graph_states
from rl.training_checkpoint import _digest, _restore_state
from srl import stage_b_common as common
from srl import stage_b_data as data


class OfflineDataset:
    """Unbounded on disk; only a small verified project cache is resident."""

    def __init__(self, directory, identity, role="train", cache_size=32):
        if role not in ("train", "heldout") or cache_size < 1:
            raise ValueError("Invalid offline dataset role/cache")
        self.directory, self.identity, self.role = directory, identity, role
        self.index = common.verify_index(directory/"dataset")
        self.cache_size, self.cache = cache_size, OrderedDict()
        self.projects = {p["instance_id"]: p for p in identity["projects"] if p["role"] == role}
        self.examples = []
        for project_id, project in sorted(self.projects.items()):
            index = common.read_tensors(self.project_dir(project_id)/"offline_index.pt")
            for example in index["examples"]:
                if example["role"] != role or example["instance_id"] != project_id or example["n_jobs"] != project["n_jobs"]:
                    raise ValueError("Offline example crosses the Stage B project split")
                if not example["training_eligible"]:
                    raise ValueError("Probe-only example entered the optimizer dataset")
                self.examples.append(example)
        if not self.examples:
            raise ValueError("Empty Stage B offline dataset")
        self.fingerprint = _digest(self.examples)

    def project_dir(self, project_id):
        if project_id not in self.projects:
            raise ValueError("Project is outside this critic dataset role")
        return self.directory/"dataset"/"projects"/project_id

    def collection(self, project_id):
        if project_id not in self.cache:
            project_dir = self.project_dir(project_id)
            value = common.read_tensors(project_dir/"collection.pt")
            if value["project"] != self.projects[project_id]:
                raise ValueError("Collection belongs to another project or split")
            self.cache[project_id] = value
            while len(self.cache) > self.cache_size:
                self.cache.popitem(last=False)
        self.cache.move_to_end(project_id)
        return self.cache[project_id]

    def record(self, example):
        collection = self.collection(example["instance_id"])
        trajectory = collection["trajectories"][example["trajectory_id"]]
        if not trajectory["training_eligible"]:
            raise ValueError("A sigma=0.2-only trajectory cannot train either critic")
        return collection, trajectory, trajectory["transitions"][example["step"]]


def sampling_plan(dataset, config, settings):
    """Eight forced/eight continuation; equal sizes, rotating phase quotas."""
    if dataset.role != "train":
        raise ValueError("Never sample held-out critic-diagnostic examples for training")
    rng = random.Random(derive_seed(config.master_seed, "stage-b-batches"))
    buckets = {}
    for index, row in enumerate(dataset.examples):
        key = (row["n_jobs"], row["forced"], row["phase"])
        buckets.setdefault(key, {}).setdefault(row["instance_id"], []).append(index)
    plan = []
    per_stratum = settings["batch_size"]//4
    for update in range(settings["updates"]):
        chosen = []
        for size_index, size in enumerate(config.job_counts):
            for forced in (True, False):
                for slot in range(per_stratum):
                    if settings["smoke"]:
                        available = {}
                        for phase in common.PHASES:
                            for project, ids in buckets.get((size, forced, phase), {}).items():
                                available.setdefault(project, []).extend(i for i in ids if i not in chosen)
                    else:
                        phase = common.PHASES[(update+slot+size_index+int(forced)) % 3]
                        available = {project: [i for i in ids if i not in chosen]
                                     for project, ids in buckets.get((size, forced, phase), {}).items()}
                    available = {p: ids for p, ids in available.items() if ids}
                    if not available:
                        raise ValueError(f"Empty sampling stratum: size={size}, forced={forced}; inspect coverage")
                    project = rng.choice(sorted(available))
                    chosen.append(rng.choice(available[project]))
        if len(chosen) != settings["batch_size"] or len(set(chosen)) != len(chosen):
            raise ValueError("Stage B minibatch size/uniqueness mismatch")
        plan.append(chosen)
    return np.asarray(plan, dtype=np.int64)


@dataclass
class OfflineBatch:
    states: object
    reward_sums: torch.Tensor
    bootstrap_states: object
    bootstrap_indices: torch.Tensor
    mc_targets: torch.Tensor
    example_indices: list


def make_batch(dataset, indices):
    states, actions, buffers, rewards, labels = [], [], [], [], []
    successors, future_actions, future_buffers, bootstrap_indices = [], [], [], []
    for batch_index, index in enumerate(indices):
        example = dataset.examples[int(index)]
        collection, trajectory, row = dataset.record(example)
        records, step = trajectory["transitions"], example["step"]
        if row["state"] != example["state_sha256"] or row["forced"] != example["forced"]:
            raise ValueError("Indexed example differs from its trajectory")
        expected = step+3 if step+3 < len(records) else None
        if example["bootstrap_step"] != expected:
            raise ValueError("Three-step bootstrap index crosses a trajectory boundary")
        states.append(_restore_state(collection["states"][row["state"]]))
        actions.append(row["action"])
        buffers.append(row["buffers"])
        labels.append(example["mc_label"])
        reward_sum = example["mc_label"] if expected is None else 0.
        if example["reward_sum3"] != reward_sum:
            raise ValueError("Incorrect terminal reward in three-step horizon")
        rewards.append(reward_sum)
        if expected is not None:
            future = records[expected]
            successors.append(_restore_state(collection["states"][future["state"]]))
            future_actions.append(future["action"])
            future_buffers.append(future["buffers"])
            bootstrap_indices.append(batch_index)
    return OfflineBatch(batch_graph_states(states, actions=actions, buffers=buffers),
                        torch.tensor(rewards, dtype=torch.float32),
                        batch_graph_states(successors, actions=future_actions, buffers=future_buffers) if successors else None,
                        torch.tensor(bootstrap_indices, dtype=torch.long), torch.tensor(labels, dtype=torch.float32),
                        [int(i) for i in indices])


@torch.no_grad()
def td3_targets(batch, target):
    learning._frozen_target(target)
    values = batch.reward_sums.detach().clone()
    if batch.bootstrap_states is not None:
        future = target(batch.bootstrap_states)
        values.index_add_(0, batch.bootstrap_indices, future)
    if not torch.isfinite(values).all():
        raise ValueError("Nonfinite three-step targets")
    return values.detach()


@dataclass
class CriticPair:
    td3: object
    mc: object
    target: object
    td3_optimizer: object
    mc_optimizer: object
    initialization: dict
    completed_updates: dict = field(default_factory=lambda: {"TD3": 0, "MC": 0})

    def models(self):
        return {"TD3": self.td3, "MC": self.mc}


def initialize_pair(config):
    td3 = build_critic(config.critic_seed, "cpu")
    mc = build_critic(config.critic_seed, "cpu")
    target = learning.make_target_critic(td3)
    models = {"TD3": td3, "MC": mc, "TD3_target": target}
    fingerprints = {name: state_fingerprint(model.state_dict()) for name, model in models.items()}
    storages = [learning._storage_keys(model) for model in models.values()]
    if len(set(fingerprints.values())) != 1 or any(a & b for i, a in enumerate(storages) for b in storages[:i]):
        raise ValueError("Critics and target must start equal with independent tensor storage")
    a = torch.optim.Adam(td3.parameters(), lr=config.learning_rate)
    b = torch.optim.Adam(mc.parameters(), lr=config.learning_rate)
    return CriticPair(td3, mc, target, a, b, {"fingerprints": fingerprints, "critic_config": td3.config,
                     "critic_seed": config.critic_seed, "fresh_adam_states": not a.state and not b.state,
                     "polyak_rate": config.polyak_rate, "learning_rate": config.learning_rate,
                     "max_grad_norm": config.max_grad_norm, "target_no_grad_but_polyak_after_every_online_step": True})


def update_pair(pair, batch, config):
    history = []
    for name, model, optimizer in (("TD3", pair.td3, pair.td3_optimizer), ("MC", pair.mc, pair.mc_optimizer)):
        tick = perf_counter()
        model.train()
        targets = td3_targets(batch, pair.target) if name == "TD3" else batch.mc_targets
        prediction = model(batch.states)
        loss = F.mse_loss(prediction, targets)
        if not torch.isfinite(loss):
            raise ValueError(f"Nonfinite {name} loss")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), config.max_grad_norm, error_if_nonfinite=True)
        optimizer.step()
        pair.completed_updates[name] += 1
        if name == "TD3":
            learning.polyak_update(model, pair.target, config.polyak_rate)
        bias = model.q_mlp[-1].bias.grad
        history.append({"critic": name, "loss": float(loss.detach()), "mc_rmse_on_batch":
                        float((prediction.detach()-batch.mc_targets).square().mean().sqrt()),
                        "gradient_norm_before_clip": float(norm), "clipped": bool(norm > config.max_grad_norm),
                        "output_bias_gradient_after_clip": float(bias.reshape(-1)[0]) if bias is not None else None,
                        "seconds": perf_counter()-tick})
    return history


@torch.no_grad()
def audit_predictions(pair, dataset, indices, batch_size):
    rows = []
    with learning._evaluation(pair.td3, pair.mc, pair.target):
        for start in range(0, len(indices), batch_size):
            batch = make_batch(dataset, indices[start:start+batch_size])
            targets = {"TD3": td3_targets(batch, pair.target), "MC": batch.mc_targets}
            for arm, model in pair.models().items():
                q = model(batch.states)
                for offset, index in enumerate(batch.example_indices):
                    example = dataset.examples[index]
                    rows.append({"critic": arm, "example_index": index, "n_jobs": example["n_jobs"],
                                 "phase": example["phase"], "forced": example["forced"], "q": float(q[offset]),
                                 "mc_target": float(batch.mc_targets[offset]), "learning_target": float(targets[arm][offset]),
                                 "mc_error": float(q[offset]-batch.mc_targets[offset])})
    metrics = []
    for arm in common.ARMS:
        values = [r for r in rows if r["critic"] == arm]
        errors = np.array([r["mc_error"] for r in values])
        metrics.append({"critic": arm, "examples": len(values), "mc_rmse": float(np.sqrt(np.mean(errors**2))),
                        "mc_bias": float(errors.mean()), "own_target_mse": float(np.mean([
                            (r["q"]-r["learning_target"])**2 for r in values]))})
    return {"profiles": rows, "metrics": metrics}


def sampling_summary(dataset, plan):
    counts = Counter(int(i) for i in plan.flatten())
    rows, strata = [], Counter()
    for index, example in enumerate(dataset.examples):
        count = counts[index]
        rows.append({"example_index": index, "example_id": example["example_id"],
                     "instance_id": example["instance_id"], "n_jobs": example["n_jobs"],
                     "forced": example["forced"], "phase": example["phase"],
                     "raw_multiplicity": example["multiplicity"], "draws_per_critic": count})
        strata[(example["n_jobs"], example["forced"], example["phase"])] += count
    return rows, [{"n_jobs": size, "forced": forced, "phase": phase, "draws_per_critic": count}
                  for (size, forced, phase), count in sorted(strata.items())]


def checkpoint_payload(pair, update, fingerprint, sequence_sha256, snapshot):
    return {"update": update, "dataset_fingerprint": fingerprint, "sampling_sha256": sequence_sha256,
            "initialization": pair.initialization, "TD3": dict(pair.td3.state_dict()), "MC": dict(pair.mc.state_dict()),
            "TD3_target": dict(pair.target.state_dict()), "TD3_optimizer": pair.td3_optimizer.state_dict(),
            "MC_optimizer": pair.mc_optimizer.state_dict(), "completed_updates": dict(pair.completed_updates),
            "snapshot": snapshot}


def restore_pair(pair, payload, fingerprint, sequence_sha256):
    if (payload["dataset_fingerprint"] != fingerprint or payload["sampling_sha256"] != sequence_sha256
            or payload["initialization"] != pair.initialization
            or any(value != payload["update"] for value in payload["completed_updates"].values())):
        raise ValueError("Critic checkpoint differs from the matched dataset/initialization/sampling sequence")
    for name, model in (("TD3", pair.td3), ("MC", pair.mc), ("TD3_target", pair.target)):
        model.load_state_dict(payload[name], strict=True)
        if not all(torch.isfinite(v).all() for v in model.state_dict().values()):
            raise ValueError("Nonfinite saved critic state")
    pair.td3_optimizer.load_state_dict(payload["TD3_optimizer"])
    pair.mc_optimizer.load_state_dict(payload["MC_optimizer"])
    pair.completed_updates = dict(payload["completed_updates"])
    learning._compatible(pair.td3, pair.target)


def train(directory, identity, config, *, resume=False):
    tick = perf_counter()
    destination = directory/"training"
    common.verify_index(directory/"dataset")
    if (destination/"artifact_index.json").exists():
        if not resume:
            raise FileExistsError("Critic fitting is complete; use --resume to verify it")
        return common.verify_index(destination)
    if destination.exists() and not resume:
        raise FileExistsError("Partial critic fitting exists; use --resume")
    settings = identity["settings"]
    dataset = OfflineDataset(directory, identity)
    plan = sampling_plan(dataset, config, settings)
    sequence_sha = _digest(torch.from_numpy(plan))
    plan_path = destination/"minibatches.npz"
    if plan_path.exists():
        with np.load(plan_path, allow_pickle=False) as arrays:
            if not np.array_equal(arrays["example_indices"], plan):
                raise ValueError("Saved minibatch sequence differs")
    else:
        common.shared.publish(plan_path, common.shared._npz_bytes(example_indices=plan))
    pair = initialize_pair(config)
    common.shared.save_artifact(destination/"initialization.json", pair.initialization)
    audit_indices = sorted(set(int(i) for i in plan[:min(8, len(plan))].flatten()))
    checkpoints = sorted((destination/"checkpoints").glob("update_*.pt"))
    start = 0
    if checkpoints:
        if not resume:
            raise FileExistsError("Training checkpoints exist; use --resume")
        saved = common.read_tensors(checkpoints[-1])
        restore_pair(pair, saved, dataset.fingerprint, sequence_sha)
        start = saved["update"]
        if start not in range(0, settings["updates"]+1, settings["evaluate_every"]):
            raise ValueError("Saved update is outside the fixed comparison budget/cadence")
        common.shared.save_artifact(destination/"progress"/f"update_{start:06d}.json", saved["snapshot"])
        for update in range(0, start+1, settings["evaluate_every"]):
            previous = common.read_tensors(destination/"checkpoints"/f"update_{update:06d}.pt")
            if previous["update"] != update:
                raise ValueError("Checkpoint update index differs")
            common.shared.save_artifact(destination/"progress"/f"update_{update:06d}.json", previous["snapshot"])

    def measure(update, history):
        snapshot = {"update": update, **audit_predictions(pair, dataset, audit_indices, settings["batch_size"]),
                    "recent_training_history": history, "completed_updates": dict(pair.completed_updates),
                    "peak_rss_bytes": common.peak_rss_bytes()}
        common.save_tensors(destination/"checkpoints"/f"update_{update:06d}.pt",
                            checkpoint_payload(pair, update, dataset.fingerprint, sequence_sha, snapshot))
        common.shared.save_artifact(destination/"progress"/f"update_{update:06d}.json", snapshot)
        print(json.dumps({"event": "stage_b_training", "update": update, "metrics": snapshot["metrics"]}), flush=True)

    history = []
    try:
        if not checkpoints:
            measure(0, [])
        for update in range(start+1, settings["updates"]+1):
            batch = make_batch(dataset, plan[update-1])
            for row in update_pair(pair, batch, config):
                if not all(math.isfinite(row[k]) for k in ("loss", "gradient_norm_before_clip", "seconds")):
                    raise ValueError("Nonfinite optimizer diagnostics")
                history.append({"update": update, **row, "minibatch_sha256": _digest(batch.example_indices)})
            if pair.completed_updates != {"TD3": update, "MC": update}:
                raise ValueError("Critics did not receive matched optimizer updates")
            if update % settings["evaluate_every"] == 0:
                measure(update, history)
                history = []
    except Exception as error:
        common.shared.save_artifact(destination/"failures"/f"update_{sum(pair.completed_updates.values()):08d}_{uuid4().hex}.json",
                                    {"valid": False, "error": str(error), "completed_updates": pair.completed_updates})
        raise
    common.verify_index(directory/"dataset")
    snapshots = [common.shared.read_artifact(p) for p in sorted((destination/"progress").glob("*.json"))]
    from srl.critic_ranking_analysis import csv_text
    for name, rows in (("training_steps.csv", [r for s in snapshots for r in s["recent_training_history"]]),
                       ("training_audit.csv", [{"update": s["update"], **r} for s in snapshots for r in s["metrics"]])):
        common.shared.publish(destination/name, csv_text(rows).encode("utf-8"))
    exposure, strata = sampling_summary(dataset, plan)
    common.shared.publish(destination/"sampling_exposure.csv", csv_text(exposure).encode("utf-8"))
    summary = {"valid": True, "complete": True, "updates_per_critic": settings["updates"],
               "completed_updates": pair.completed_updates, "sampling_sha256": sequence_sha,
               "dataset_fingerprint": dataset.fingerprint, "sampling_exposure": strata,
               "input_examples_unchanged": _digest(dataset.examples) == dataset.fingerprint,
               "fresh_initialization": pair.initialization, "seconds_this_invocation": perf_counter()-tick,
               "optimizer_seconds": {arm: sum(r["seconds"] for s in snapshots for r in s["recent_training_history"] if r["critic"] == arm)
                                     for arm in common.ARMS}, "peak_rss_bytes": common.peak_rss_bytes(),
               "actor_optimizer_created": False, "actor_updates": 0}
    if not summary["input_examples_unchanged"]:
        raise ValueError("Offline training metadata changed")
    common.shared.save_artifact(destination/"summary.json", summary)
    common.shared.save_artifact(destination/"artifact_index.json", {"files": common.file_index(destination)})
    return common.verify_index(destination)
