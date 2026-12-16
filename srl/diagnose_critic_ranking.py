"""Inference-only critic ranking diagnostic. Default stage is a read-only plan.

Kept outside the checkpoint implementation inventory so deploying this experiment
does not invalidate existing training checkpoints. No trainer/optimizer is restored.
"""

import argparse
from contextlib import contextmanager
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import io
import json
import os
from pathlib import Path
from pickle import UnpicklingError
import sys
import tempfile
from time import perf_counter

import numpy as np
import torch

from lib.schedule import Schedule
from rl.actor_learning import MatchingSampler
from rl.baselines import scenario_fingerprint
from rl.critic import build_critic
from rl.diagnostics import schedule_payload
from rl.duration_samplers import derive_seed
from rl.experiment_config import load_experiment_config
from rl.graph_dataset import PROJECT_ROOT
from rl.instance_dataset import _project_path, load_prepared_instance
from rl.matching_adapter import solve_progress_matching
from rl.objectives import ObjectiveConfig
from rl.policy_comparison import file_sha256
from rl.policy_factory import state_fingerprint
from rl.rewards import (_execution_scenarios, _nominal_data, _schedule_data,
                        evaluate_execution_schedule)
from rl.scheduling_env import SchedulingEnv
from rl.state_batching import batch_graph_states
from rl.training_checkpoint import (TRAINING_CHECKPOINT_VERSION, _VERSIONS, _digest,
                                    _environment, _implementations, _load_weights, _restore_policy)
from srl.construct_srl_schedule import construct_schedule
from srl.critic_ranking_analysis import (analyze_state, conclusion, csv_text, markdown_report,
                                        scatter_html, summarize)


VERSION = "critic-ranking-diagnostic-v1"
DEFAULT_CONFIG = "srl/configs/weighted_diagnosis/weighted_diagnosis_aligned_independent.json"
EPISODES = (100, 200)
SELECTION_SEED = 20261102
MAIN_BANK = "sigma_0.1"
PROBE_BANK = "sigma_0.2"


def canonical(value):
    return (json.dumps(value, sort_keys=True, ensure_ascii=True, allow_nan=False,
                       separators=(",", ":"))+"\n").encode("utf-8")


def digest_json(value):
    return hashlib.sha256(canonical(value)).hexdigest()


def implementations():
    root = Path(__file__).resolve().parents[1]
    names = ("srl/diagnose_critic_ranking.py", "srl/critic_ranking_analysis.py",
             "srl/cluster/critic_ranking_srl.sh")
    return {name: file_sha256(root/name) for name in names}


def publish(path, data):
    """Publish an immutable file atomically, or verify existing identical bytes."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.read_bytes() != data:
            raise ValueError(f"Existing artifact differs: {path}")
        return
    descriptor, temporary = tempfile.mkstemp(prefix=".staging_", dir=path.parent)
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        # All run writers hold an exclusive run lock. link also guarantees that
        # publication cannot replace an existing result, including across races.
        try:
            os.link(temporary, path)
        except FileExistsError:
            if path.read_bytes() != data:
                raise ValueError(f"Artifact publication conflict: {path}")
    finally:
        os.unlink(temporary)


def save_artifact(path, value):
    publish(path, canonical({"sha256": digest_json(value), "payload": value}))


def read_artifact(path):
    record = json.loads(Path(path).read_bytes())
    if record.get("sha256") != digest_json(record["payload"]):
        raise ValueError(f"Artifact integrity mismatch: {path}")
    return record["payload"]


@contextmanager
def run_lock(directory):
    path = directory/".running"
    try:
        with path.open("x", encoding="utf-8") as handle:
            handle.write(json.dumps({"pid": os.getpid(), "slurm_job_id": os.getenv("SLURM_JOB_ID")}))
    except FileExistsError:
        raise ValueError(f"Run is locked: {path}. Remove a stale lock only after verifying the old job has stopped.") from None
    try:
        yield
    finally:
        path.unlink()


def _load_checkpoint(path, config, root):
    """Strict inference extraction; never call load_training_checkpoint()."""
    path = _project_path(path, root)
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(payload, dict) or payload.get("format_version") != TRAINING_CHECKPOINT_VERSION:
        raise ValueError(f"Expected a full v2 training checkpoint, not a policy export: {path}")
    checksum = payload.pop("sha256", None)
    if checksum != _digest(payload):
        raise ValueError(f"Checkpoint checksum mismatch: {path}")
    if payload["versions"] != _VERSIONS:
        raise ValueError(f"Checkpoint feature/learner versions differ: {path}")
    current = _implementations()
    if payload["implementation"] != current:
        changed = sorted(k for k in current.keys() | payload["implementation"].keys()
                         if current.get(k) != payload["implementation"].get(k))
        raise ValueError(f"Checkpoint implementation mismatch: {changed}. Restore the original core source bytes; "
                         "do not bypass this check.")
    episode = payload["counters"]["episodes"]
    if (type(episode) is not int or episode not in EPISODES or len(payload["episodes"]) != episode
            or [r.get("episode") for r in payload["episodes"]] != list(range(1, episode+1))):
        raise ValueError(f"Expected completed episode 100 or 200: {path}")
    meta = payload["policy"]["metadata"]
    if (meta.get("init_mode"), meta.get("buffer_mode"), meta.get("seed"), meta.get("buffer_threshold", .5)) != (
            "coaml", "pretrained", 0, .5):
        raise ValueError("Diagnostic requires COAML initialization, pretrained buffers, seed 0 and threshold 0.5")
    expected = asdict(config.training_config(0, "coaml"))
    if payload["config"] != expected:
        raise ValueError("Checkpoint training configuration does not match the selected experiment config")
    objective = ObjectiveConfig.parse(payload["config"].get("objective"))
    if objective.to_dict() != {"kind": "weighted_sum", "alpha": 1.0, "reward_scale": 100.0}:
        raise ValueError("Diagnostic requires J=C+D and reward=-J/100")
    if any(payload["config"].get(k) != v for k, v in {
            "actor_target_estimator": "independent", "forward_noise": .1,
            "backward_noise": .1, "fy_noise": .1}.items()):
        raise ValueError("Diagnostic requires Aligned Independent sampling")
    if payload["dataset"] != config.dataset(root).metadata():
        raise ValueError("Checkpoint dataset manifests or selected training pools differ")
    if meta["source_checkpoint_sha256"] != file_sha256(_project_path(config.checkpoint_path, root)):
        raise ValueError("Checkpoint COAML source identity differs from experiment config")
    bundle = _restore_policy(payload["policy"], "cpu")
    bundle.actor.eval().requires_grad_(False)
    bundle.buffer_policy.eval().requires_grad_(False)
    if bundle.fingerprints()["buffers"] != payload["initial_fingerprints"]["buffers"]:
        raise ValueError("Frozen buffer weights differ from their initial fingerprint")
    critic = build_critic(0, device="cpu")
    if (payload["critic_config"].get("gamma") != 1.0
            or payload["critic_config"].get("critic_config") != critic.config):
        raise ValueError("Critic architecture/discount is incompatible with MC reference")
    _load_weights(critic, payload["critic"])
    critic.eval().requires_grad_(False)
    metadata = {"path": path.relative_to(root).as_posix(), "checkpoint_sha256": file_sha256(path),
                "payload_sha256": checksum, "episode": episode, "fingerprints": bundle.fingerprints(),
                "critic_sha256": state_fingerprint(critic.state_dict()), "dataset": payload["dataset"],
                "training_config": payload["config"], "training_environment": payload["environment"],
                "source_checkpoint_sha256": meta["source_checkpoint_sha256"],
                "initial_fingerprints": payload["initial_fingerprints"],
                "training_counters": payload["counters"],
                "reward_draws": payload["counters"]["reward_draws"]}
    return bundle, critic, metadata


def load_checkpoint(path, config, root):
    try:
        return _load_checkpoint(path, config, root)
    except (KeyError, TypeError, AttributeError, IndexError, UnpicklingError, EOFError) as error:
        raise ValueError(f"Invalid full training checkpoint {path}: {error}") from error


def discover_checkpoints(config, root, checkpoint_paths=None):
    trial = root/config.directory/"coaml_pretrained_seed0"
    if checkpoint_paths:
        paths = [_project_path(p, root) for p in checkpoint_paths]
        if len(paths) != 2:
            raise ValueError("Pass exactly two --checkpoint-path arguments, for episodes 100 and 200")
    else:
        paths = []
        for episode in EPISODES:
            found = sorted(trial.glob(f"attempts/*/training_episode_{episode:08d}.pt"))
            if not found:
                raise ValueError(f"Missing full episode-{episode} checkpoint under {trial}/attempts/. "
                                 "Use --checkpoint-path for saved checkpoints elsewhere in this checkout; "
                                 "best-policy exports cannot supply the online critic.")
            hashes = {}
            for path in found:
                hashes.setdefault(file_sha256(path), []).append(path)
            if len(hashes) > 1:
                raise ValueError("Ambiguous checkpoint attempts; choose the same trial lineage explicitly with "
                                 "--checkpoint-path:\n"+"\n".join(str(p) for p in found))
            paths.append(found[0])
    metadata = []
    for path in paths:
        bundle, critic, meta = load_checkpoint(path, config, root)
        metadata.append(meta)
        del bundle, critic
    metadata.sort(key=lambda m: m["episode"])
    if [m["episode"] for m in metadata] != list(EPISODES):
        raise ValueError("Both episode 100 and episode 200 must be supplied")
    for key in ("dataset", "initial_fingerprints", "source_checkpoint_sha256", "training_config"):
        if metadata[0][key] != metadata[1][key]:
            raise ValueError(f"Checkpoints belong to different training cohorts: {key}")
    return metadata


def select_projects(config, root, checkpoints, *, per_size=2):
    manifest = json.loads(_project_path(config.dataset_manifest_path, root).read_bytes())
    common = set.intersection(*(set(c["dataset"]["train_instance_ids"]) for c in checkpoints))
    rows = [r for r in manifest["records"] if r["instance_id"] in common]
    if any(r["split"] != "train" for r in rows):
        raise ValueError("Selected training pool contains a non-training topology")
    selected = []
    for size in config.job_counts:
        candidates = sorted((r for r in rows if r["n_jobs"] == size), key=lambda r: (
            derive_seed(SELECTION_SEED, r["graph_fingerprint"]), r["instance_id"]))
        unique = {}
        for row in candidates:
            unique.setdefault(row["graph_fingerprint"], row)
        if len(unique) < per_size:
            raise ValueError(f"Need {per_size} distinct actual-training topologies for size {size}")
        for row in list(unique.values())[:per_size]:
            # Existing loader validates graph, observation, calibration and hidden artifacts.
            load_prepared_instance(_project_path(config.dataset_manifest_path, root), row["instance_id"], project_root=root)
            selected.append({k: row[k] for k in ("instance_id", "graph_fingerprint", "n_jobs", "split")})
    return selected


def scenario_draw_base(checkpoints):
    used = [int(v) for c in checkpoints for v in c["reward_draws"].values()]
    return max(2_000_000, max(used, default=0)+1_000_000)


def sample_block(source, *, base, index, block_size):
    draw = base+index
    seed = derive_seed(dict(source.stream_seeds)["reward"], "execution-bank", draw)
    bank = source.sample_execution(block_size, stream="reward", draw_index=draw)
    bank.flags.writeable = False
    return bank, {"stream": "reward", "draw_index": draw, "derived_seed": seed,
                  "n_scenarios": block_size, "scenario_bank_sha256": scenario_fingerprint(bank)}


def scenario_losses(schedule, bank):
    """Expose per-scenario J through the original Right-Shift kernel and validators."""
    problem = schedule.get_problem()
    nominal = _nominal_data(problem)
    durations = _execution_scenarios(bank, problem.n_jobs)
    starts, order, reverse_edges, planned = _schedule_data(schedule, problem, nominal, durations.max(axis=0))
    if np.dtype(int).itemsize != 8:
        raise ValueError("Existing Right-Shift recurrence requires 64-bit NumPy default integers")
    losses = np.empty(len(bank), dtype=np.float64)
    makespan = max(int(starts[j])+int(nominal[j]) for j in range(problem.n_jobs))
    for begin in range(0, len(bank), 256):
        chunk = durations[begin:begin+256]
        actual = Schedule.calculate_new_starting_times_after_right_shift(
            order, {j: j for j in range(problem.n_jobs)}, planned, reverse_edges, chunk)
        losses[begin:begin+len(chunk)] = makespan + (actual-starts).mean(axis=1)
    reference = evaluate_execution_schedule(schedule, bank)
    if not np.isclose(losses.mean(), reference.makespan+reference.mean_start_delay, rtol=0, atol=1e-10):
        raise RuntimeError("Per-scenario adapter disagrees with canonical evaluator")
    return losses


def _decision(graph, bundle):
    scores = bundle.actor.edge_scores(graph).detach().cpu()
    buffers = bundle.buffer_policy.predict(graph).detach().cpu()
    action = solve_progress_matching(*graph.edges_eval_index, scores).cpu().long()
    return scores, buffers, action


def _primitive(value):
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().tolist()
    if isinstance(value, dict):
        return {k: _primitive(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_primitive(v) for v in value]
    return value


def _step_payload(action, buffers):
    return {"action": action.tolist(), "buffers": buffers.tolist()}


def replay_schedule(observed, construction):
    env = SchedulingEnv()
    env.reset(observed.problem)
    for step in construction:
        env.step(torch.tensor(step["action"], dtype=torch.long), torch.tensor(step["buffers"], dtype=torch.long))
    return env.schedule


@torch.no_grad()
def build_states(observed, bundle, critic, episode, *, smoke=False):
    """Select observable states before sampling or examining action quality."""
    before = (bundle.fingerprints(), state_fingerprint(critic.state_dict()))
    env, trace, prefix = SchedulingEnv(), [], []
    graph = env.reset(observed.problem)
    while graph is not None:
        state = env.graph_state(observed)
        scores, buffers, action = _decision(graph, bundle)
        progress = (len(env.schedule.get_scheduled())-1)/(state.n_jobs-1)
        trace.append((progress, state, scores, list(prefix), action, buffers))
        prefix.append(_step_payload(action, buffers))
        graph, _, _ = env.step(action, buffers)
    baseline = schedule_payload(env.schedule)
    repeated = construct_schedule(observed.problem, bundle.actor, bundle.buffer_policy)
    if schedule_payload(repeated) != baseline:
        raise RuntimeError("Uninterrupted deterministic actor is not repeatable")
    selected = []
    for phase_index, phase in enumerate(("early", "middle", "late")):
        if smoke and phase != "middle":
            continue
        choices = [i for i, item in enumerate(trace) if min(2, int(3*item[0])) == phase_index]
        if not choices:
            raise ValueError(f"Missing {phase} nonterminal state coverage: episode {episode}, {observed.instance_id}")
        step = min(choices, key=lambda i: (abs(trace[i][0]-(phase_index+.5)/3), i))
        progress, state, scores, prefix, original, buffers = trace[step]
        seed = derive_seed(SELECTION_SEED, "matching", episode, observed.instance_id, step) % 2**63
        batch = batch_graph_states([state])
        main_draws = MatchingSampler(seed, backward_noise=.1).sample(batch, scores, stream="backward", n_samples=16)[0]
        banks = {MAIN_BANK: main_draws}
        if main_draws.unique(dim=0).shape[0] <= 3:
            probe_seed = derive_seed(seed, "probe") % 2**63
            banks[PROBE_BANK] = MatchingSampler(probe_seed, backward_noise=.2).sample(
                batch, scores, stream="backward", n_samples=16)[0]
        actions, keys, draw_ids = [original], {tuple(original.tolist()): 0}, {}
        for label, draws in banks.items():
            draw_ids[label] = []
            for action in draws:
                key = tuple(action.tolist())
                if key not in keys:
                    keys[key] = len(actions)
                    actions.append(action.clone())
                draw_ids[label].append(keys[key])
        candidates, schedules = [], {}
        for i, action in enumerate(actions):
            # The policy predicts per edge from this state; the action selects
            # its applicable entries. No post-action/default buffers are reused.
            selected_buffers = bundle.buffer_policy.predict(state.actor).cpu()
            controls = batch_graph_states([state], actions=[action], buffers=[selected_buffers])
            q = float(critic(controls)[0])
            continuation = SchedulingEnv()
            continuation.reset(observed.problem)
            construction = list(prefix)
            for item in prefix:
                continuation.step(torch.tensor(item["action"]), torch.tensor(item["buffers"]))
            replayed_state = continuation.graph_state(observed)
            if _digest(replayed_state.actor.to_dict()) != _digest(state.actor.to_dict()):
                raise RuntimeError("Replayed prefix changed the actor state/edge ordering")
            current_buffers = bundle.buffer_policy.predict(replayed_state.actor).cpu()
            if not torch.equal(current_buffers, selected_buffers):
                raise RuntimeError("Prefix replay changed frozen buffer predictions")
            successor, _, _ = continuation.step(action, current_buffers)
            construction.append(_step_payload(action, current_buffers))
            while successor is not None:
                _, future_buffers, future_action = _decision(successor, bundle)
                successor, _, _ = continuation.step(future_action, future_buffers)
                construction.append(_step_payload(future_action, future_buffers))
            schedule = continuation.schedule
            payload = schedule_payload(schedule)
            if i == 0 and payload != baseline:
                raise RuntimeError("Forced-original continuation differs from uninterrupted actor")
            schedule_hash = digest_json(payload)
            schedules.setdefault(schedule_hash, {"schedule": payload, "construction": construction})
            selected_edges = action.nonzero().flatten().tolist()
            candidates.append({"candidate_id": i, "is_default": i == 0, "action": action.tolist(),
                               "assignments": [[int(state.pair_worker_ids[e]), int(state.pair_job_ids[e])] for e in selected_edges],
                               "selected_buffers": [int(current_buffers[e]) for e in selected_edges],
                               "cardinality": len(selected_edges), "critic_q": q,
                               "makespan": payload["makespan"], "schedule_sha256": schedule_hash,
                               "multiplicity_main": draw_ids[MAIN_BANK].count(i),
                               "multiplicity_probe": draw_ids.get(PROBE_BANK, []).count(i)})
        score_std = float(scores.double().std(unbiased=False))
        state_id = f"ep{episode}_{observed.instance_id[:16]}_{phase}"
        selected.append({"state_id": state_id, "episode": episode, "instance_id": observed.instance_id,
                         "n_jobs": state.n_jobs, "graph_fingerprint": observed.graph_fingerprint,
                         "phase": phase, "progress": progress, "construction_step": step,
                         "state_sha256": _digest(state.actor.to_dict()), "prefix": prefix,
                         "critic_state_sha256": _digest(state.critic.to_dict()),
                         "actor_graph": _primitive(state.actor.to_dict()),
                         "critic_graph": _primitive(state.critic.to_dict()), "context": state.context.tolist(),
                         "pair_worker_ids": state.pair_worker_ids.tolist(), "pair_job_ids": state.pair_job_ids.tolist(),
                         "scores": scores.tolist(), "buffers": buffers.tolist(), "score_std": score_std,
                         "noise_to_score_std": .1/score_std if score_std else None,
                         "matching_seed": seed, "probe_seed": derive_seed(seed, "probe") % 2**63 if PROBE_BANK in banks else None,
                         "draw_ids": draw_ids, "candidates": candidates, "schedules": schedules,
                         "repeatability_passed": True, "original_continuation_passed": True})
    if before != (bundle.fingerprints(), state_fingerprint(critic.state_dict())):
        raise RuntimeError("Diagnostic changed model weights")
    return selected


def _npz_bytes(**arrays):
    output = io.BytesIO()
    # Uncompressed arrays avoid archive timestamp-dependent compressed artifacts.
    np.savez(output, **arrays)
    return output.getvalue()


def _load_block(directory, index, expected, schedules):
    path = directory/f"block_{index:04d}.json"
    meta = read_artifact(path)
    if meta["sampling"] != expected or meta["schedule_hashes"] != sorted(schedules):
        raise ValueError(f"Scenario block belongs to different inputs: {path}")
    bank_path, loss_path = directory/meta["bank_file"], directory/meta["loss_file"]
    if file_sha256(bank_path) != meta["bank_file_sha256"] or file_sha256(loss_path) != meta["loss_file_sha256"]:
        raise ValueError(f"Scenario/loss artifact checksum mismatch: {path}")
    with np.load(bank_path, allow_pickle=False) as archive:
        bank = archive["scenarios"]
    if scenario_fingerprint(bank) != expected["scenario_bank_sha256"]:
        raise ValueError("Scenario bank fingerprint mismatch")
    with np.load(loss_path, allow_pickle=False) as archive:
        values = {key: archive[key] for key in sorted(schedules)}
    if any(v.shape != (expected["n_scenarios"],) or not np.isfinite(v).all() for v in values.values()):
        raise ValueError("Malformed per-scenario losses")
    return values, meta


def evaluate_project(observed, source, states, directory, *, base, smoke=False):
    begin = perf_counter()
    directory.mkdir(parents=True, exist_ok=True)
    schedules = {}
    for state in states:
        schedules.update(state["schedules"])
    samples = {key: [] for key in schedules}
    block_size, targets = (64, (64,)) if smoke else (512, (512, 1024, 2048, 4096))
    block_records, look_records, analyzed = [], [], []
    completed_blocks = 0
    for target in targets:
        while completed_blocks*block_size < target:
            index = completed_blocks
            bank, sampling = sample_block(source, base=base, index=index, block_size=block_size)
            marker = directory/f"block_{index:04d}.json"
            if marker.exists():
                values, meta = _load_block(directory, index, sampling, schedules)
            else:
                tick = perf_counter()
                values = {}
                for key, item in sorted(schedules.items()):
                    schedule = replay_schedule(observed, item["construction"])
                    if digest_json(schedule_payload(schedule)) != key:
                        raise ValueError("Saved construction trace changed its completed schedule")
                    values[key] = scenario_losses(schedule, bank)
                bank_name, loss_name = f"bank_{index:04d}.npz", f"losses_{index:04d}.npz"
                publish(directory/bank_name, _npz_bytes(scenarios=bank))
                publish(directory/loss_name, _npz_bytes(**values))
                meta = {"sampling": sampling, "schedule_hashes": sorted(schedules), "bank_file": bank_name,
                        "loss_file": loss_name, "bank_file_sha256": file_sha256(directory/bank_name),
                        "loss_file_sha256": file_sha256(directory/loss_name), "seconds": perf_counter()-tick}
                save_artifact(marker, meta)
            for key in schedules:
                samples[key].append(values[key])
            block_records.append(meta)
            completed_blocks += 1
        combined = {key: np.concatenate(value) for key, value in samples.items()}
        analyzed = [analyze_state(state, combined, looks=len(targets)) for state in states]
        unresolved = sum(s["needs_refinement"] for s in analyzed)
        look_records.append({"n_scenarios": target, "states_with_unresolved_pairs": unresolved})
        print(json.dumps({"event": "project_look", "instance_id": observed.instance_id,
                          "n_scenarios": target, "unresolved_states": unresolved}), flush=True)
        if not unresolved:
            break
    return {"instance_id": observed.instance_id, "states": analyzed, "blocks": block_records,
            "looks": look_records, "scenario_count": len(next(iter(combined.values()))),
            "scenario_bank_sha256": digest_json([m["sampling"]["scenario_bank_sha256"] for m in block_records]),
            "unique_completed_schedules": len(schedules), "candidate_completions": sum(len(s["candidates"]) for s in states),
            "scenario_schedule_evaluations": len(schedules)*len(next(iter(combined.values()))),
            "seconds": sum(m["seconds"] for m in block_records), "invocation_seconds": perf_counter()-begin,
            "cap_reached_with_unresolved_pairs": bool(unresolved and not smoke and target == targets[-1])}


def _identity(config, root, checkpoints, projects, *, smoke):
    return {"version": VERSION, "config": config.to_dict(), "config_sha256": config.sha256,
            "core_implementation_sha256": _implementations(), "diagnostic_implementation_sha256": implementations(),
            "checkpoints": checkpoints, "projects": projects, "selection_seed": SELECTION_SEED,
            "scenario_draw_base": scenario_draw_base(checkpoints), "device": "cpu", "smoke": smoke,
            "evaluation_environment": _environment(),
            "settings": {"n_candidates": 16, "sigma": .1, "probe_sigma": .2, "probe_unique_threshold": 3,
                         "temperature": .01, "initial_scenarios": 64 if smoke else 512,
                         "max_scenarios": 64 if smoke else 4096,
                         "interval": "paired-t-bonferroni-all-pairs-and-planned-looks", "confidence": .95}}


def _verify_saved_run(directory):
    manifest = read_artifact(directory/"manifest.json")
    identity = manifest["identity"]
    if identity["diagnostic_implementation_sha256"] != implementations() or identity["core_implementation_sha256"] != _implementations():
        raise ValueError("Run implementation hashes differ from this checkout")
    projects, construction_seconds = [], 0.0
    for project in identity["projects"]:
        instance = project["instance_id"]
        states = []
        for checkpoint in identity["checkpoints"]:
            shard = read_artifact(directory/"states"/f"ep{checkpoint['episode']}_{instance}.json")
            if shard["input_sha256"] != manifest["identity_sha256"]:
                raise ValueError("State shard input identity mismatch")
            states.extend(shard["states"])
            construction_seconds += shard["seconds"]
        block_directory = directory/"projects"/instance
        result = read_artifact(block_directory/"result.json")
        if result["input_sha256"] != manifest["identity_sha256"]:
            raise ValueError("Project result input identity mismatch")
        schedules = {key: item for s in states for key, item in s["schedules"].items()}
        samples = {key: [] for key in schedules}
        for index, block in enumerate(result["blocks"]):
            values, verified = _load_block(block_directory, index, block["sampling"], schedules)
            if verified != block:
                raise ValueError("Project block metadata changed")
            for key in samples:
                samples[key].append(values[key])
        combined = {key: np.concatenate(value) for key, value in samples.items()}
        checked = [analyze_state(s, combined, looks=1 if identity["smoke"] else 4) for s in states]
        if checked != result["states"]:
            raise ValueError("Saved state analysis does not match scenario losses")
        projects.append(result)
    return manifest, projects, construction_seconds


def export_analysis(directory):
    manifest, projects, construction_seconds = _verify_saved_run(directory)
    states = [s for p in projects for s in p["states"]]
    summaries = summarize(states)
    candidate_rows, pair_rows, state_rows = [], [], []
    for state in states:
        label = {k: state[k] for k in ("state_id", "episode", "instance_id", "n_jobs", "phase", "progress", "n_scenarios")}
        for candidate in state["candidates"]:
            row = {**label, **candidate}
            for key in ("action", "assignments", "selected_buffers"):
                row[key] = json.dumps(row[key], separators=(",", ":"))
            candidate_rows.append(row)
        for pair in state["pairs"]:
            pair_rows.append({**label, **pair})
        for bank, metrics in state["banks"].items():
            row = {**label, "bank": bank, **metrics}
            for key in ("candidate_ids", "matching_cardinalities", "tied_top_regret_j_range", "softmax"):
                row[key] = json.dumps(row[key], separators=(",", ":"))
            state_rows.append(row)
    artifacts = {"candidates.csv": csv_text(candidate_rows), "paired_comparisons.csv": csv_text(pair_rows),
                 "state_rankings.csv": csv_text(state_rows), "summary.csv": csv_text(summaries),
                 "report.md": markdown_report(states, summaries, smoke=manifest["identity"]["smoke"])}
    for name, content in artifacts.items():
        publish(directory/name, content.encode("utf-8"))
    plot = directory/"critic_vs_mc.html"
    index_path = directory/"analysis_index.json"
    publish(plot, scatter_html(states).encode("utf-8"))
    report = {"version": VERSION, "identity_sha256": manifest["identity_sha256"], "states": states,
              "summary": summaries, "conclusion": conclusion(states),
              "workload": {k: sum(p[k] for p in projects) for k in
                           ("candidate_completions", "unique_completed_schedules", "scenario_schedule_evaluations", "seconds")},
              "diagnostic_complete": True, "smoke": manifest["identity"]["smoke"],
              "full_study_authorized": False}
    report["workload"]["evaluation_seconds"] = report["workload"].pop("seconds")
    report["workload"]["construction_seconds"] = construction_seconds
    save_artifact(directory/"analysis.json", report)
    output_files = [*artifacts, "critic_vs_mc.html", "analysis.json"]
    index = {"identity_sha256": manifest["identity_sha256"],
             "files": {name: file_sha256(directory/name) for name in output_files}}
    save_artifact(index_path, index)
    return {"stage": "smoke" if report["smoke"] else "run", "diagnostic_complete": True,
            "states": len(states), "report_path": str(directory/"report.md"), "workload": report["workload"]}


def _check_analysis_index(directory):
    path = directory/"analysis_index.json"
    if path.exists():
        index = read_artifact(path)
        for name, checksum in index["files"].items():
            if file_sha256(directory/name) != checksum:
                raise ValueError(f"Analysis artifact checksum mismatch: {name}")


def main(config_path=DEFAULT_CONFIG, *, stage="plan", output_dir=None, checkpoint_paths=None,
         resume=False, project_root=PROJECT_ROOT):
    if stage not in ("plan", "smoke", "run", "analyze"):
        raise ValueError("Choose plan, smoke, run or analyze")
    root = Path(project_root).resolve()
    if stage == "analyze":
        if output_dir is None:
            raise ValueError("--stage analyze requires --output-dir pointing to a completed diagnostic")
        directory = _project_path(output_dir, root)
        with run_lock(directory):
            _check_analysis_index(directory)
            return export_analysis(directory)
    config = load_experiment_config(config_path, project_root=root)
    previous_threads = torch.get_num_threads()
    torch.set_num_threads(config.torch_threads)
    try:
        if config.interop_threads is not None and torch.get_num_interop_threads() != config.interop_threads:
            torch.set_num_interop_threads(config.interop_threads)
        checkpoints = discover_checkpoints(config, root, checkpoint_paths)
        smoke = stage == "smoke"
        projects = select_projects(config, root, checkpoints, per_size=1 if smoke else 2)
        identity = _identity(config, root, checkpoints, projects, smoke=smoke)
        identity_hash = digest_json(identity)
        if stage == "plan":
            return {"stage": "plan", "read_only": True, "available": True, "identity": identity,
                    "identity_sha256": identity_hash, "expected_states": len(projects)*6,
                    "message": "Full checkpoints validated; no schedules evaluated and no files written."}
        if output_dir is None:
            raise ValueError("--output-dir is required for smoke/run (use a new run directory)")
        directory = _project_path(output_dir, root)
        if directory.exists() and not resume:
            raise FileExistsError(f"Output already exists; use --resume to verify and continue: {directory}")
        if resume and not (directory/"manifest.json").is_file():
            raise ValueError("Resume requires an existing published manifest.json")
        directory.mkdir(parents=True, exist_ok=True)
        with run_lock(directory):
            if resume:
                manifest = read_artifact(directory/"manifest.json")
                if manifest["identity"] != identity or manifest["identity_sha256"] != identity_hash:
                    raise ValueError("Resume inputs, settings, environment or implementation changed")
                _check_analysis_index(directory)
            else:
                manifest = {"identity": identity, "identity_sha256": identity_hash,
                            "created_utc": datetime.now(timezone.utc).isoformat(),
                            "slurm": {k: os.getenv(k) for k in ("SLURM_JOB_ID", "SLURM_JOB_NODELIST", "SLURM_CPUS_PER_TASK")}}
                save_artifact(directory/"manifest.json", manifest)
            for checkpoint in checkpoints:
                bundle, critic, loaded = load_checkpoint(checkpoint["path"], config, root)
                if loaded != checkpoint:
                    raise ValueError("Checkpoint changed after planning")
                for project in projects:
                    instance = project["instance_id"]
                    shard_path = directory/"states"/f"ep{checkpoint['episode']}_{instance}.json"
                    if shard_path.exists():
                        shard = read_artifact(shard_path)
                        if shard["input_sha256"] != identity_hash:
                            raise ValueError("Saved state shard belongs to different inputs")
                    else:
                        observed, _ = load_prepared_instance(_project_path(config.dataset_manifest_path, root), instance, project_root=root)
                        tick = perf_counter()
                        states = build_states(observed, bundle, critic, checkpoint["episode"], smoke=smoke)
                        shard = {"input_sha256": identity_hash, "states": states, "seconds": perf_counter()-tick}
                        save_artifact(shard_path, shard)
                    print(json.dumps({"event": "states_ready", "episode": checkpoint["episode"],
                                      "instance_id": instance, "states": len(shard["states"])}), flush=True)
                del bundle, critic
            for project in projects:
                instance = project["instance_id"]
                project_dir = directory/"projects"/instance
                if (project_dir/"result.json").exists():
                    result = read_artifact(project_dir/"result.json")
                    if result["input_sha256"] != identity_hash:
                        raise ValueError("Saved project belongs to different inputs")
                    continue
                states = []
                for checkpoint in checkpoints:
                    states.extend(read_artifact(directory/"states"/f"ep{checkpoint['episode']}_{instance}.json")["states"])
                observed, source = load_prepared_instance(_project_path(config.dataset_manifest_path, root), instance, project_root=root)
                result = evaluate_project(observed, source, states, project_dir,
                                          base=identity["scenario_draw_base"], smoke=smoke)
                result["input_sha256"] = identity_hash
                save_artifact(project_dir/"result.json", result)
            return export_analysis(directory)
    finally:
        torch.set_num_threads(previous_threads)


def cli():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=DEFAULT_CONFIG)
    parser.add_argument("--stage", choices=("plan", "smoke", "run", "analyze"), default="plan")
    parser.add_argument("--output-dir")
    parser.add_argument("--checkpoint-path", action="append")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    try:
        result = main(args.config, stage=args.stage, output_dir=args.output_dir,
                      checkpoint_paths=args.checkpoint_path, resume=args.resume)
    except (ValueError, FileNotFoundError, FileExistsError, RuntimeError) as error:
        print(json.dumps({"stage": args.stage, "diagnostic_complete": False, "error": str(error)}, indent=2), flush=True)
        return 2
    print(json.dumps(result, indent=2, allow_nan=False), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(cli())
