"""Disposable reward, actor-direction and TD-only CUDA checks."""

from dataclasses import asdict
import math
from time import perf_counter

import numpy as np
import torch

from rl.actor_learning import ActorTargets, actor_surrogate, softmax_matching_target
from rl.policy_factory import clone_policy
from rl.state_batching import batch_graph_states
from srl.large_scale_coaml.trainer import collect_episode
from srl.large_scale_coaml.banks import collect_bank
from srl.large_scale_coaml.rewards import decompose_rewards


def direction_check(policy, bank):
    """Frozen candidates/MC targets: finite difference and a controlled GNN step.

    These are actor-surrogate checks, not a claim about a fresh critic's ranking
    or about the true objective after a single update.
    """
    clone = clone_policy(policy, "cpu")
    state = batch_graph_states([bank.state])
    actions = torch.stack(bank.actions)
    q = bank.targets("dense").detach().cpu().double()
    weighted, weights = softmax_matching_target(actions, q, .01)
    fy = actions.double().mean(0)
    targets = ActorTargets(weighted, fy, (actions,), q[None], weights[None], bank.buffers[0])
    # The score-space derivative is exact, including its maximization sign.
    scores = clone.actor.edge_scores(state.actor)
    loss = actor_surrogate(scores, targets, 1)
    derivative = torch.autograd.grad(loss, scores, retain_graph=True)[0]
    expected = (fy-weighted).to(scores)
    exact_gradient = bool(torch.allclose(derivative, expected, rtol=1e-6, atol=1e-8))
    parameters = list(clone.actor.parameters())
    grads = torch.autograd.grad(loss, parameters, allow_unused=True)
    grad_norm = math.sqrt(sum(float(g.double().square().sum()) for g in grads if g is not None))
    before = float(loss.detach())
    original = [p.detach().clone() for p in parameters]
    after, step = before, 0.
    # A diagnostic-only line search keeps a nonlinear network's finite step local.
    # Production Adam, learning rate and update count are untouched.
    if grad_norm > 1e-12:
        for attempt in range(16):
            step = 3e-6*(.5**attempt)
            with torch.no_grad():
                for p, old, grad in zip(parameters, original, grads):
                    p.copy_(old if grad is None else old-step*grad)
                after = float(actor_surrogate(clone.actor.edge_scores(state.actor), targets, 1))
            if after < before:
                break
    # Also verify an exactly representable score-space descent, even if all GNN
    # changes round to zero in float32 or the sampled bank is degenerate.
    score64 = scores.detach().double().requires_grad_()
    value = actor_surrogate(score64, targets, 1)
    grad64 = torch.autograd.grad(value, score64)[0]
    next_value = actor_surrogate(score64.detach()-.01*grad64, targets, 1)
    score_descent = bool(next_value <= value.detach()+1e-14)
    order = torch.argsort(q)
    monotone = bool((weights[order][1:] >= weights[order][:-1]-1e-14).all())
    resolved = float(q.max()-q.min()) > 1e-8
    return {"passed": exact_gradient and score_descent and monotone and
                (grad_norm <= 1e-12 or after <= before+1e-7),
        "exact_surrogate_gradient": exact_gradient, "score_space_descent": score_descent,
        "higher_return_has_higher_or_equal_oracle_weight": monotone,
        "nondegenerate_bank": resolved, "q_MC": q.tolist(), "oracle_weights": weights.tolist(),
        "actor_gradient_norm": grad_norm, "controlled_GNN_surrogate_before": before,
        "controlled_GNN_surrogate_after": after, "diagnostic_step_size": step,
        "true_J_improvement_guaranteed": False}


def fixed_action_test(observed, source, policy, config, scale, gap_weight):
    """Check dense reward signs and the actor surrogate without any critic fitting."""
    from rl.rewards import evaluate_execution_schedule
    tick = perf_counter()
    fingerprints = policy.fingerprints()
    episode, schedule = collect_episode(observed, source, policy, 0, 0, "dense", 32, 7741)
    scenarios = source.sample_execution(32, stream="reward", draw_index=7741)
    evaluation = evaluate_execution_schedule(schedule, scenarios)
    sparse, _ = decompose_rewards(schedule, evaluation, episode.step_jobs, "sparse")
    increments = [-(b-a)/100 for a, b in zip(episode.prefix_costs, episode.prefix_costs[1:])]
    parity = abs(sum(episode.rewards)+(evaluation.makespan+evaluation.mean_start_delay)/100)
    checks = {"dense_terminal_parity": parity <= 1e-10,
        "dense_sparse_same_return": abs(sum(sparse)-sum(episode.rewards)) <= 1e-10,
        "increments": bool(np.allclose(episode.rewards, increments, rtol=0, atol=1e-12)),
        "nonpositive_rewards": max(episode.rewards) <= 1e-12}
    bank = None
    for step in np.linspace(0, len(episode.states)-1, min(6, len(episode.states)), dtype=int):
        bank = collect_bank(observed, source, policy, episode, int(step), config,
            seed=99173+int(step), bank_id=f"sign_{step}", role="training_monitor")
        if len(bank.actions) > 1 and float(bank.targets("dense").std(unbiased=False)) > 1e-5:
            break
    direction = direction_check(policy, bank)
    checks["actor_direction"] = direction["passed"]
    checks["remaining_return_sign"] = bool(torch.allclose(bank.targets("dense").double(),
        -(bank.objectives.mean(1)-bank.prefix_costs.mean())/100, atol=1e-6, rtol=1e-6))
    checks["policy_unchanged"] = fingerprints == policy.fingerprints()
    return {"passed": all(checks.values()), "checks": checks, "direction": direction,
        "telescoping_error": parity, "disposable_critic_updates": 0,
        "balanced_fitting_used": False, "diagnostic_bank_never_used_for_optimizer": True,
        "instance_id": observed.instance_id, "seconds": perf_counter()-tick,
        "test_scenarios_opened": False}


def cuda_probe(config, dataset, constants, directory, run_identity):
    """Production-size TD-only and actor optimizer calls on a disposable session."""
    from srl.large_scale_scratch_b.trainer import Session
    from srl.large_scale_scratch_b.common import publish_tensors, read_tensors
    from srl.large_scale_coaml.replay import make_batch
    from rl.training_checkpoint import _digest
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA smoke requested, but no GPU is available")
    tick = perf_counter()
    session = Session(config, dataset, "B", 0, directory, scale=constants["scale"],
        gap_weight=constants["gap_weight"], calibration_identity="CUDA_SMOKE_ONLY", run_identity=run_identity)
    examples = []
    for size in (32, 62):
        identifier = next(i for i in dataset.train_ids if dataset.rows[i]["n_jobs"] == size)
        observed, source = dataset.load(identifier, role="train")
        episode, _ = collect_episode(observed, source, session.policy, size, 0, "dense", config.train_scenarios, 8831)
        examples.extend((episode, min(k, len(episode.states)-1)) for k in range(config.batch_size//2))
    batch = make_batch(examples, config.device)
    critic = session.learner.update(batch, diagnostics=True)
    critic_digest = _digest(dict(session.critic.state_dict()))
    actor = session.actor.update(batch.states)
    torch.cuda.synchronize()
    isolated = critic_digest == _digest(dict(session.critic.state_dict()))
    states = {name: dict(model.state_dict()) for name, model in (("actor", session.policy.actor),
        ("critic", session.critic), ("target", session.learner.target), ("buffers", session.policy.buffer_policy))}
    target = directory/"cuda_reload.pt"
    publish_tensors(target, states)
    exact = _digest(read_tensors(target)) == _digest(states)
    frozen = session.policy.fingerprints()["buffers"] == session.initial_fingerprints["buffers"]
    td_only = not critic["bank_ids"] and all(critic[k] == 0 for k in ("anchor_loss", "gap_loss", "weighted_gap_loss"))
    finite = all(torch.isfinite(v).all() for values in states.values() for v in values.values())
    if not all((exact, frozen, td_only, isolated, finite)):
        raise ValueError("CUDA scratch B integrity/TD-only probe failed")
    return {"passed": True, "gpu": torch.cuda.get_device_name(0), "cuda_runtime": torch.version.cuda,
        "batch_size": config.batch_size, "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated(),
        "checkpoint_reload_exact": exact, "frozen_buffers": frozen, "td_only": td_only,
        "actor_did_not_update_critic": isolated, "finite_parameters": bool(finite),
        "critic": critic, "actor": asdict(actor), "seconds": perf_counter()-tick,
        "test_scenarios_opened": False}


