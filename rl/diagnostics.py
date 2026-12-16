"""Read-only model probes; outputs are new JSON artifacts, never training updates."""

from contextlib import contextmanager
from dataclasses import asdict
import json
import os
from pathlib import Path
import tempfile
from time import perf_counter
from uuid import uuid4

import numpy as np
import torch

from rl.actor_learning import MatchingSampler
from rl.baselines import scenario_fingerprint
from rl.critic import build_critic
from rl.instance_dataset import _project_path, load_prepared_instance
from rl.matching_adapter import solve_progress_matching
from rl.objectives import ObjectiveConfig
from rl.policy_comparison import _cases, file_sha256, save_json_new
from rl.policy_factory import build_policy, load_policy, save_policy
from rl.rewards import evaluate_execution_schedule
from rl.scheduling_env import SchedulingEnv
from rl.state_batching import batch_graph_states
from rl.training_checkpoint import _digest, _implementations, _load_weights, _restore_policy
from srl.construct_srl_schedule import construct_schedule


@contextmanager
def deterministic_cuda(enabled):
    """Strict diagnostic mode is explicit and restores all process settings."""
    if not enabled:
        yield
        return
    previous = (torch.are_deterministic_algorithms_enabled(), torch.is_deterministic_algorithms_warn_only_enabled(),
                torch.backends.cudnn.benchmark, torch.backends.cudnn.deterministic,
                torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32)
    workspace = os.environ.get("CUBLAS_WORKSPACE_CONFIG")
    try:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        torch.use_deterministic_algorithms(True)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        yield
    finally:
        torch.use_deterministic_algorithms(previous[0], warn_only=previous[1])
        (torch.backends.cudnn.benchmark, torch.backends.cudnn.deterministic,
         torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32) = previous[2:]
        if workspace is None:
            os.environ.pop("CUBLAS_WORKSPACE_CONFIG", None)


def _context(config, root):
    training = config.training_config(config.seeds[0])
    return {"dataset_manifest_sha256": file_sha256(_project_path(config.dataset_manifest_path, root)),
            "source_checkpoint_sha256": file_sha256(_project_path(config.checkpoint_path, root)),
            "implementation_sha256": _implementations(), "objective_kind": config.objective_config.kind,
            "reward_scale": config.objective_config.reward_scale,
            "actor_sampling": {k: getattr(training, k) for k in
                               ("actor_target_estimator", "skip_flat_actor_updates", "forward_noise", "backward_noise", "fy_noise")}}


def verify_ranking_gate(config, root):
    path = _project_path(config.ranking_gate_path, root)
    report = json.loads(path.read_bytes())
    if (report.get("diagnostic") != "critic" or not report.get("passed")
            or report.get("context") != _context(config, root)):
        raise ValueError("Critic ranking gate failed or its code/data/objective context changed")
    return file_sha256(path)


def schedule_payload(schedule):
    return {"starts": {str(j): int(schedule.get_scheduled_start_time(j)) for j in sorted(schedule.get_scheduled())},
            "worker_orders": schedule.get_execution_orders(), "makespan": int(schedule.get_makespan())}


def _trace_row(graph, scores, buffers, action):
    return {"graph_sha256": _digest(graph.to_dict()), "scores": scores.detach().cpu().tolist(),
            "buffers": buffers.detach().cpu().tolist(), "action": action.detach().cpu().tolist()}


def _first_difference(first, other):
    for index in range(max(len(first), len(other))):
        a, b = first[index] if index < len(first) else None, other[index] if index < len(other) else None
        if a != b:
            return {"step": index, "first": a, "other": b}
    return None


def repeatability_probe(config, *, root, device="cpu", policy_paths=None, repetitions=None):
    path, _, all_cases = _cases(config, root, "validation")
    cases = [r for size in config.job_counts for r in [c for c in all_cases if c["n_jobs"] == size][:2]]
    repetitions = config.diagnostic_repetitions if repetitions is None else repetitions
    if type(repetitions) is not int or repetitions < 2:
        raise ValueError("Repeatability needs at least two repetitions")
    rows = []
    specifications = [(f"initial:{init}:{mode}", init, mode, None)
                      for mode in config.buffer_modes for init in ("scratch", "coaml")]
    specifications += [(str(p), None, None, _project_path(p, root)) for p in (policy_paths or [])]
    for label, init, mode, policy_path in specifications:
        bundle = (load_policy(policy_path, device=device) if policy_path else
                  build_policy(init, mode, config.seeds[0], _project_path(config.checkpoint_path, root),
                               device=device, buffer_threshold=config.buffer_threshold))
        before = bundle.fingerprints()
        with tempfile.TemporaryDirectory(prefix="srl_inference_roundtrip_") as directory:
            saved = save_policy(bundle, Path(directory)/"policy.pt")
            loaded = load_policy(saved, device=device)
            if loaded.fingerprints() != before or loaded.metadata != bundle.metadata:
                raise RuntimeError("Policy changed during inference roundtrip")
            for case in cases:
                observed, source = load_prepared_instance(path, case["instance_id"], project_root=root)
                bank = source.sample_execution(config.validation_scenarios, stream="validation",
                                               draw_index=config.evaluation_draw_index)
                bank_hash = scenario_fingerprint(bank)
                bank.flags.writeable = False
                hashes, score_hashes, first_trace, difference = [], [], None, None
                begin = perf_counter()
                for index in range(repetitions):
                    trace = []
                    active = bundle if index % 2 == 0 else loaded
                    schedule = construct_schedule(observed.problem, active.actor, active.buffer_policy,
                                                  trace=lambda *items: trace.append(_trace_row(*items)))
                    hashes.append(_digest(schedule_payload(schedule)))
                    evaluation = evaluate_execution_schedule(schedule, bank)
                    score_hashes.append(_digest(asdict(evaluation)))
                    if first_trace is None:
                        first_trace = trace
                    elif difference is None:
                        difference = _first_difference(first_trace, trace)
                if scenario_fingerprint(bank) != bank_hash:
                    raise RuntimeError("Repeatability probe mutated its bank")
                rows.append({"policy": label, "instance_id": case["instance_id"], "n_jobs": case["n_jobs"],
                             "repetitions": repetitions, "schedule_hashes": sorted(set(hashes)),
                             "evaluation_hashes": sorted(set(score_hashes)), "first_difference": difference,
                             "scenario_bank_sha256": bank_hash, "fingerprints": before,
                             "passed": len(set(hashes)) == len(set(score_hashes)) == 1 and difference is None,
                             "seconds": perf_counter()-begin})
        if bundle.fingerprints() != before:
            raise RuntimeError("Repeatability probe changed policy weights")
    return {"diagnostic": "repeatability", "device": str(device), "records": rows,
            "passed": bool(rows) and all(row["passed"] for row in rows)}


def baseline_probe(config, *, root, device="cpu", thresholds=(0.25, 0.5, 0.75, 1.0)):
    path, _, cases = _cases(config, root, "validation")
    records = []
    for threshold in (None, *thresholds):
        mode = "zero" if threshold is None else "pretrained"
        bundle = build_policy("coaml", mode, 0, _project_path(config.checkpoint_path, root), device=device,
                              buffer_threshold=0.5 if threshold is None else threshold)
        before = bundle.fingerprints()
        for case in cases:
            observed, source = load_prepared_instance(path, case["instance_id"], project_root=root)
            bank = source.sample_execution(config.validation_scenarios, stream="validation",
                                           draw_index=config.evaluation_draw_index)
            bank.flags.writeable = False
            schedule = construct_schedule(observed.problem, bundle.actor, bundle.buffer_policy)
            evaluation = evaluate_execution_schedule(schedule, bank)
            records.append({"method": "coaml_zero_shot", "buffer_mode": mode, "buffer_threshold": threshold,
                            "policy_id": "coaml_zero_shot:zero:0" if threshold is None else f"coaml_threshold:{threshold}",
                            "seed": 0, "instance_id": observed.instance_id, "n_jobs": case["n_jobs"],
                            "graph_fingerprint": observed.graph_fingerprint, "evaluation": asdict(evaluation),
                            "objective_value": config.objective_config.value(evaluation),
                            "scenario_bank_sha256": scenario_fingerprint(bank), "feasible": True})
        if before != bundle.fingerprints():
            raise RuntimeError("Baseline probe changed policy weights")
    return {"diagnostic": "baselines", "split": "validation", "records": records, "passed": True}


def ranking_metrics(q_values, returns):
    """Higher Q and higher (negative-cost) return should agree; ignore true ties."""
    pairs, correct = 0, 0.0
    for i in range(len(returns)):
        for j in range(i):
            delta = returns[i]-returns[j]
            if abs(delta) <= 1e-12:
                continue
            predicted = q_values[i]-q_values[j]
            pairs += 1
            correct += 0.5 if predicted == 0 else float(predicted*delta > 0)
    best = int(np.argmax(q_values))
    return {"non_tied_pairs": pairs, "correct_pairs": correct,
            "pairwise_accuracy": correct/pairs if pairs else None,
            "chosen_return_regret": float(max(returns)-returns[best]),
            "chosen_minus_uniform_return": float(returns[best]-np.mean(returns))}


def _complete(env, graph, bundle):
    while graph is not None:
        scores = bundle.actor.edge_scores(graph)
        graph, _, _ = env.step(solve_progress_matching(*graph.edges_eval_index, scores),
                               bundle.buffer_policy.predict(graph))
    return env.schedule


@torch.no_grad()
def critic_probe(config, checkpoint_path, *, root, device="cpu"):
    """Counterfactual training-only continuations, with no updates or replay/RNG consumption."""
    path = _project_path(checkpoint_path, root)
    payload = torch.load(path, map_location="cpu", weights_only=True)
    checksum = payload.pop("sha256", None)
    if checksum != _digest(payload):
        raise ValueError("Critic probe checkpoint checksum mismatch")
    objective = ObjectiveConfig.parse(payload["config"].get("objective"))
    if objective.to_dict() != config.objective_config.to_dict():
        raise ValueError("Probe objective must match the checkpoint's training objective")
    data = config.dataset(root)
    if not data.diagnostic_ids:
        raise ValueError("Reserve training topologies with diagnostic_instances_per_size before critic probing")
    if payload["dataset"]["dataset_manifest_sha256"] != data.metadata()["dataset_manifest_sha256"]:
        raise ValueError("Probe and checkpoint datasets differ")
    trained = set(payload["dataset"]["train_instance_ids"])
    manifest_path = _project_path(config.dataset_manifest_path, root)
    manifest = json.loads(manifest_path.read_bytes())
    trained_topologies = {r["graph_fingerprint"] for r in manifest["records"] if r["instance_id"] in trained}
    probes = {r["instance_id"]: r for r in manifest["records"] if r["instance_id"] in data.diagnostic_ids}
    if any(r["split"] != "train" or r["graph_fingerprint"] in trained_topologies for r in probes.values()):
        raise ValueError("Critic probes must use training topologies excluded from replay")
    bundle = _restore_policy(payload["policy"], device)
    expected = config.training_config(bundle.metadata["seed"], bundle.metadata["init_mode"])
    for key in ("actor_target_estimator", "skip_flat_actor_updates", "forward_noise", "backward_noise", "fy_noise"):
        if payload["config"].get(key) != getattr(expected, key):
            raise ValueError("Critic checkpoint actor-sampling settings differ from the diagnostic configuration")
    with torch.random.fork_rng(devices=[]):
        critic = build_critic(bundle.metadata["seed"], device=device)
    _load_weights(critic, payload["critic"])
    critic.eval()
    sampler = MatchingSampler(20261027, backward_noise=0.1, fy_noise=0.1)
    records = []
    for instance in data.diagnostic_ids:
        observed, source = load_prepared_instance(manifest_path, instance, project_root=root)
        bank = source.sample_execution(1024, stream="reward", draw_index=1_000_000)
        bank.flags.writeable = False
        env, prefix, fraction_index = SchedulingEnv(), [], 0
        graph = env.reset(observed.problem)
        while graph is not None:
            state = env.graph_state(observed)
            progress = (len(env.schedule.get_scheduled())-1)/(observed.problem.n_jobs-1)
            scores = bundle.actor.edge_scores(graph)
            buffers = bundle.buffer_policy.predict(graph)
            greedy = solve_progress_matching(*graph.edges_eval_index, scores).cpu().long()
            if fraction_index < 4 and progress >= (0, .25, .5, .75)[fraction_index]:
                batch = batch_graph_states([state])
                others = sampler.sample(batch, scores, stream="backward", n_samples=7)[0]
                candidates = torch.cat((greedy.unsqueeze(0), others))
                controls = batch_graph_states([state]*8, actions=list(candidates), buffers=[buffers.cpu()]*8).to(device)
                q_values = critic(controls).cpu().tolist()
                returns, evaluations = [], []
                for candidate in candidates:
                    continuation = SchedulingEnv()
                    continuation.reset(observed.problem)
                    for action, saved_buffers in prefix:
                        continuation.step(action, saved_buffers)
                    successor, _, _ = continuation.step(candidate, buffers)
                    schedule = _complete(continuation, successor, bundle)
                    evaluation = evaluate_execution_schedule(schedule, bank)
                    returns.append(objective.reward(evaluation))
                    evaluations.append(asdict(evaluation))
                records.append({"instance_id": instance, "graph_fingerprint": observed.graph_fingerprint,
                                "n_jobs": observed.problem.n_jobs, "progress": progress,
                                "q_values": q_values, "returns": returns, "evaluations": evaluations,
                                "scenario_bank_sha256": scenario_fingerprint(bank),
                                **ranking_metrics(q_values, returns)})
                fraction_index += 1
            prefix.append((greedy.clone(), buffers.cpu().clone()))
            graph, _, _ = env.step(greedy, buffers)
    pairs = sum(row["non_tied_pairs"] for row in records)
    accuracy = sum(row["correct_pairs"] for row in records)/pairs if pairs else None
    compatible = payload["implementation"] == _implementations()
    return {"checkpoint_path": str(path), "checkpoint_sha256": file_sha256(path),
            "task": {k: bundle.metadata[k] for k in ("init_mode", "buffer_mode", "seed")},
            "objective": objective.to_dict(), "records": records, "probe_states": len(records),
            "pairwise_accuracy": accuracy, "implementation_matches": compatible,
            "passed": compatible and len(records) >= 32 and accuracy is not None and accuracy >= .60}


def run_diagnostics(config, diagnostic, *, root, device="cpu", policy_paths=None,
                    checkpoint_paths=None, strict_cuda=False):
    with deterministic_cuda(strict_cuda):
        if diagnostic == "repeatability":
            report = repeatability_probe(config, root=root, device=device, policy_paths=policy_paths)
        elif diagnostic == "baselines":
            report = baseline_probe(config, root=root, device=device)
        elif diagnostic == "critic":
            if not checkpoint_paths:
                raise ValueError("Critic diagnostics require --checkpoint-path for each paired arm")
            checks = [critic_probe(config, p, root=root, device=device) for p in checkpoint_paths]
            initializations = {row["task"]["init_mode"] for row in checks}
            report = {"diagnostic": "critic", "checks": checks,
                      "passed": initializations == {"scratch", "coaml"} and all(row["passed"] for row in checks)}
        else:
            raise ValueError("Choose repeatability, baselines or critic diagnostics")
    report.update(config=config.to_dict(), config_sha256=config.sha256, context=_context(config, root),
                  device=str(device), strict_cuda=strict_cuda)
    output = root/config.directory/"diagnostics"/f"{diagnostic}_{uuid4().hex}.json"
    save_json_new(report, output)
    return {"stage": "diagnostics", "diagnostic": diagnostic, "passed": report["passed"], "report_path": str(output)}
