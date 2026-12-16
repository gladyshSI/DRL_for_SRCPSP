"""Bounded, disposable sign/direction checks, outside production optimization."""

from dataclasses import asdict
from collections import Counter
import math
from time import perf_counter

import numpy as np
import torch

from rl.actor_learning import ActorTargets, actor_surrogate, softmax_matching_target
from rl.critic import build_critic
from rl.policy_factory import clone_policy, state_fingerprint
from rl.state_batching import batch_graph_states
from srl.large_scale_coaml.learning import bank_components, BalancedCriticLearner
from srl.large_scale_coaml.rewards import decompose_rewards
from srl.large_scale_coaml.replay import make_batch
from srl.large_scale_coaml.trainer import collect_episode
from srl.large_scale_coaml.banks import collect_bank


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


def fixed_action_test(observed, source, policy, config, scale, gap_weight, *, fitting_steps=100):
    """Measure preference before/after fitting a disposable whole-matching critic."""
    tick = perf_counter()
    fingerprints = policy.fingerprints()
    episode, schedule = collect_episode(observed, source, policy, 0, 0, "dense", 32, 7741)
    scenarios = source.sample_execution(32, stream="reward", draw_index=7741)
    from rl.rewards import evaluate_execution_schedule
    evaluation = evaluate_execution_schedule(schedule, scenarios)
    sparse, _ = decompose_rewards(schedule, evaluation, episode.step_jobs, "sparse")
    increments = [-(b-a)/100 for a, b in zip(episode.prefix_costs, episode.prefix_costs[1:])]
    parity = abs(sum(episode.rewards)+(evaluation.makespan+evaluation.mean_start_delay)/100)
    checks = {"dense_terminal_parity": parity <= 1e-10,
        "dense_sparse_same_return": abs(sum(sparse)-sum(episode.rewards)) <= 1e-10,
        "increments": np.allclose(episode.rewards, increments, rtol=0, atol=1e-12),
        "nonpositive_rewards": max(episode.rewards) <= 1e-12}
    # Search a bounded number of states; equality at a bank is not an error.
    bank, costs = None, Counter(episode.provenance["calls"])
    for step in np.linspace(0, len(episode.states)-1, min(6, len(episode.states)), dtype=int):
        candidate = collect_bank(observed, source, policy, episode, int(step), config,
            seed=99173+int(step), bank_id=f"sign_{step}", role="training_monitor")
        bank = candidate
        costs.update({"bank_"+k: v for k, v in candidate.provenance["calls"].items()})
        if len(candidate.actions) > 1 and float(candidate.targets("dense").std(unbiased=False)) > 1e-5:
            break
    direction = direction_check(policy, bank)
    checks["actor_direction"] = direction["passed"]
    checks["nondegenerate_action_test"] = direction["nondegenerate_bank"]
    q_MC = bank.targets("dense")
    j = bank.objectives.mean(1)
    label_order = bool(torch.allclose(q_MC.double(), -(j-bank.prefix_costs.mean())/100, atol=1e-6, rtol=1e-6))
    checks["remaining_return_sign"] = label_order
    disposable = build_critic(0, "cpu")
    before = disposable(bank.batch()).detach()
    optimizer = torch.optim.Adam(disposable.parameters(), lr=config.critic_lr)
    history = []
    for _ in range(fitting_steps):
        prediction = disposable(bank.batch())
        anchor, _, gap = bank_components(prediction, q_MC, scale, gap_weight)
        loss = anchor+gap
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(disposable.parameters(), config.max_grad_norm, error_if_nonfinite=True)
        optimizer.step()
        history.append(float(loss.detach()))
    after = disposable(bank.batch()).detach()
    best = int(q_MC.argmax())
    best_worst = bank.objectives[int(q_MC.argmin())]-bank.objectives[best]
    paired_mean = float(best_worst.mean())
    paired_se = float(best_worst.std(unbiased=True))/best_worst.numel()**.5 if best_worst.numel() > 1 else 0.
    preference = {"fitting_steps": fitting_steps, "scope": "disposable_bank_only_not_production",
        "q_before": before.tolist(), "q_after": after.tolist(), "MC_best_index": best,
        "preferred_before": int(before.argmax()), "preferred_after": int(after.argmax()),
        "MC_best_preferred_after": int(after.argmax()) == best, "loss_history": history,
        "paired_MC_best_worst_J_gap": paired_mean,
        "paired_MC_gap_normal_CI95": [paired_mean-1.96*paired_se, paired_mean+1.96*paired_se],
        "interpretation": "Fitting/ranking is diagnostic; it does not gate actor learning or prove a code defect."}
    checks["policy_unchanged"] = fingerprints == policy.fingerprints()
    return {"passed": all(bool(v) for v in checks.values()), "checks": {k: bool(v) for k, v in checks.items()},
        "telescoping_error": parity, "direction": direction, "critic_preference": preference,
        "instance_id": observed.instance_id, "scenario_bank_sha256": bank.provenance["scenario_bank_sha256"],
        "seconds": perf_counter()-tick, "test_scenarios_opened": False,
        "compute": {"disposable_critic_updates": fitting_steps, "controlled_actor_checks": 1,
            "reward_parity_extra_scenario_evaluations": len(scenarios), **costs}}


def cuda_probe(config, dataset, constants, directory, run_identity):
    """Actual production-size optimizer calls on copies, then restricted reload."""
    from srl.large_scale_scratch.trainer import Session
    from srl.large_scale_scratch.common import publish_tensors, read_tensors
    from rl.training_checkpoint import _digest
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA smoke requested, but no GPU is available")
    tick = perf_counter()
    session = Session(config, dataset, "D", 0, directory, scale=constants["scale"],
        gap_weight=constants["gap_weight"], calibration_identity="CUDA_SMOKE_ONLY", run_identity=run_identity)
    examples, banks, costs = [], [], Counter()
    for size in (32, 62):
        identifier = next(i for i in dataset.train_ids if dataset.rows[i]["n_jobs"] == size)
        observed, source = dataset.load(identifier, role="train")
        episode, _ = collect_episode(observed, source, session.policy, size, 0, "dense", config.train_scenarios, 8831)
        costs.update(episode.provenance["calls"])
        examples.extend((episode, min(k, len(episode.states)-1)) for k in range(config.batch_size//2))
        banks.append(collect_bank(observed, source, session.policy, episode, 0, config,
            seed=8831+size, bank_id=f"cuda_{size}", role="training_monitor"))
        costs.update({"bank_"+k: v for k, v in banks[-1].provenance["calls"].items()})
    batch = make_batch(examples, config.device)
    critic = session.learner.update(batch, banks[:config.bank_batch_size], diagnostics=True)
    actor = session.actor.update(batch.states)
    torch.cuda.synchronize()
    states = {name: dict(model.state_dict()) for name, model in (("actor", session.policy.actor),
        ("critic", session.critic), ("target", session.learner.target), ("buffers", session.policy.buffer_policy))}
    target = directory/"cuda_reload.pt"
    publish_tensors(target, states)
    restored = read_tensors(target)
    exact = _digest(restored) == _digest(states)
    frozen = session.policy.fingerprints()["buffers"] == session.initial_fingerprints["buffers"]
    if not exact or not frozen:
        raise ValueError("CUDA scratch checkpoint/buffer integrity failed")
    return {"passed": True, "gpu": torch.cuda.get_device_name(0), "batch_size": config.batch_size,
        "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated(), "checkpoint_reload_exact": exact,
        "frozen_buffers": frozen, "critic": critic, "actor": asdict(actor),
        "compute": {**costs, "disposable_critic_updates": 1, "disposable_actor_updates": actor.update_index},
        "seconds": perf_counter()-tick, "test_scenarios_opened": False}
