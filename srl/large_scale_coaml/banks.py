"""Current-policy counterfactual labels with paired hidden execution scenarios."""

from collections import Counter
from dataclasses import dataclass
import random
from time import perf_counter

import numpy as np
import torch

from rl.actor_learning import MatchingSampler
from rl.baselines import scenario_fingerprint
from rl.duration_samplers import derive_seed
from rl.matching_adapter import solve_progress_matching
from rl.policy_factory import clone_policy
from rl.scheduling_env import SchedulingEnv
from rl.state_batching import batch_graph_states
from rl.training_checkpoint import _state, _restore_state, _digest
from srl.large_scale_coaml.rewards import right_shift_starts, scenario_objectives, remaining_targets


@torch.no_grad()
def decision(graph, policy):
    scores = policy.actor.edge_scores(graph).detach().cpu()
    buffers = policy.buffer_policy.predict(graph).detach().cpu()
    action = solve_progress_matching(*graph.edges_eval_index, scores).cpu().long()
    return scores, buffers, action


def worker_reassignments(state, default):
    """Same selected jobs, different feasible workers with nonidentical histories."""
    pairs = {(int(w), int(j)): i for i, (w, j) in enumerate(zip(state.pair_worker_ids, state.pair_job_ids))}
    selected = [(int(state.pair_worker_ids[i]), int(state.pair_job_ids[i])) for i in default.nonzero().flatten()]
    used = {w for w, _ in selected}
    tails = state.worker_tail_jobs.tolist()
    results = []
    for left, (worker, job) in enumerate(selected):
        for other in range(state.n_workers):
            if other in used or tails[worker] == tails[other] or (other, job) not in pairs:
                continue
            changed = list(selected)
            changed[left] = (other, job)
            results.append(changed)
        for right in range(left+1, len(selected)):
            other, other_job = selected[right]
            if tails[worker] == tails[other] or (worker, other_job) not in pairs or (other, job) not in pairs:
                continue
            changed = list(selected)
            changed[left], changed[right] = (other, job), (worker, other_job)
            results.append(changed)
    actions = []
    for assignments in results:
        action = torch.zeros_like(default)
        for pair in assignments:
            action[pairs[pair]] = 1
        actions.append(action)
    return actions


def propose(state, scores, default, config, seed):
    sampler = MatchingSampler(seed % 2**63, backward_noise=config.sigma)
    draws = sampler.sample(batch_graph_states([state]), scores, stream="backward", n_samples=config.bank_max_proposals)[0]
    actions, origins, seen = [default.clone()], ["deterministic"], {tuple(default.tolist())}
    reassignment_count = 0
    for action in worker_reassignments(state, default):
        key = tuple(action.tolist())
        if key not in seen and len(actions) < config.bank_max_actions and reassignment_count < 2:
            actions.append(action.clone())
            origins.append("worker_reassignment")
            seen.add(key)
            reassignment_count += 1
    for action in draws:
        key = tuple(action.tolist())
        if key not in seen and len(actions) < config.bank_max_actions:
            actions.append(action.clone())
            origins.append("gaussian_0.1" if config.sigma == .1 else "gaussian")
            seen.add(key)
    return actions, {"origins": origins, "gaussian_draws": len(draws),
        "gaussian_unique": len(draws.unique(dim=0)), "gaussian_duplicates": len(draws)-len(draws.unique(dim=0)),
        "worker_reassignment_actions": reassignment_count, "evaluated_actions": len(actions), "proposal_seed": seed}


@dataclass
class ActionBank:
    bank_id: str
    state: object
    actions: list
    buffers: list
    objectives: torch.Tensor
    prefix_costs: torch.Tensor
    policy_version: int
    provenance: dict

    def targets(self, mode, device="cpu"):
        values = remaining_targets(self.objectives.numpy(), self.prefix_costs.numpy()[None, :], mode)
        return torch.tensor(values.mean(axis=1), dtype=torch.float32, device=device)

    def batch(self, device="cpu"):
        return batch_graph_states([self.state]*len(self.actions), actions=self.actions, buffers=self.buffers).to(device)

    def payload(self):
        return {**vars(self), "state": _state(self.state)}

    @classmethod
    def restore(cls, payload):
        result = cls(**{**payload, "state": _restore_state(payload["state"])})
        result.state.validate()
        if (result.objectives.ndim != 2 or result.objectives.shape[0] != len(result.actions)
                or result.objectives.shape[1] != result.prefix_costs.numel() or
                not torch.isfinite(result.objectives).all() or not torch.isfinite(result.prefix_costs).all()):
            raise ValueError("Invalid action-bank labels")
        result.batch()
        return result


@torch.no_grad()
def collect_bank(observed, source, policy, episode, step, config, *, seed, bank_id,
                 role="train", scenarios=None, scenario_draw_index=None):
    tick = perf_counter()
    if role not in ("train", "validation", "training_monitor", "calibration"):
        raise ValueError("Test action banks are not collected")
    snapshot = clone_policy(policy, next(policy.actor.parameters()).device)
    snapshot.actor.requires_grad_(False).eval()
    fingerprint = snapshot.fingerprints()
    env = SchedulingEnv()
    graph = env.reset(observed.problem)
    for action, buffers in zip(episode.actions[:step], episode.buffers[:step]):
        graph, _, _ = env.step(action, buffers)
    state = env.graph_state(observed)
    if _digest(_state(state)) != _digest(_state(episode.states[step])):
        raise ValueError("Counterfactual prefix changed state/worker histories")
    prefix = env.schedule
    scores, _, default = decision(graph, snapshot)
    actions, diversity = propose(state, scores, default, config, seed)
    provided = scenarios is not None
    draw = (scenario_draw_index if scenario_draw_index is not None else
            (None if provided else derive_seed(seed, "counterfactual-bank", observed.instance_id, bank_id)))
    stream = "validation" if role == "validation" else "reward"
    scenarios = source.sample_execution(config.bank_scenarios, stream=stream, draw_index=draw) if scenarios is None else scenarios
    scenarios = np.array(scenarios, copy=True)
    scenarios.flags.writeable = False
    bank_hash = scenario_fingerprint(scenarios)
    prefix_jobs = sorted(prefix.get_scheduled())
    prefix_actual = right_shift_starts(prefix, scenarios, partial=True)
    prefix_starts = np.array([prefix.get_scheduled_start_time(j) for j in prefix_jobs])
    before = max(prefix.get_scheduled_end_time(j) for j in prefix_jobs)+(prefix_actual[:, prefix_jobs]-prefix_starts).sum(axis=1)/state.n_jobs
    objectives, controls, schedules, constructions = [], [], [], []
    calls = {"prefix_steps": step, "suffix_steps": 0, "schedule_constructions": 0,
             "scenario_banks_generated": int(not provided), "joint_scenarios_generated": 0 if provided else len(scenarios),
             "scenario_schedule_evaluations": 0, "prefix_scenario_evaluations": len(scenarios)}
    for action in actions:
        branch = SchedulingEnv()
        current = branch.reset(observed.problem)
        trace = []
        for previous_action, previous_buffers in zip(episode.actions[:step], episode.buffers[:step]):
            current, _, _ = branch.step(previous_action, previous_buffers)
            trace.append({"action": previous_action.tolist(), "buffers": previous_buffers.tolist()})
        calls["prefix_steps"] += step
        # Frozen buffer decisions are recomputed for every forced matching.
        _, buffers, _ = decision(current, snapshot)
        controls.append(buffers.clone())
        current, _, _ = branch.step(action, buffers)
        trace.append({"action": action.tolist(), "buffers": buffers.tolist()})
        calls["suffix_steps"] += 1
        while current is not None:
            _, future_buffers, future = decision(current, snapshot)
            current, _, _ = branch.step(future, future_buffers)
            trace.append({"action": future.tolist(), "buffers": future_buffers.tolist()})
            calls["suffix_steps"] += 1
        schedule = branch.schedule
        # A construction may never insert a future job ahead of a prefix job.
        for worker, sequence in enumerate(prefix.get_execution_orders()):
            if schedule.get_execution_orders()[worker][:len(sequence)] != sequence:
                raise ValueError("Future action rewrote worker prefix")
        full_actual = right_shift_starts(schedule, scenarios)
        if not np.array_equal(prefix_actual[:, prefix_jobs], full_actual[:, prefix_jobs]):
            raise ValueError("Future construction changed prefix execution starts")
        objectives.append(scenario_objectives(schedule, scenarios))
        schedules.append({"worker_orders": schedule.get_execution_orders(),
            "starts": [int(schedule.get_scheduled_start_time(j)) for j in range(state.n_jobs)],
            "C": int(schedule.get_makespan())})
        constructions.append(trace)
        calls["schedule_constructions"] += 1
        # One full right-shift for the prefix check, one for objective labels.
        calls["scenario_schedule_evaluations"] += 2*len(scenarios)
    if snapshot.fingerprints() != fingerprint or scenario_fingerprint(scenarios) != bank_hash:
        raise ValueError("Continuation snapshot or paired execution bank changed")
    progress = (int(state.critic.x[:state.n_jobs, 2].sum())-1)/(state.n_jobs-1)
    provenance = {"instance_id": observed.instance_id, "graph_fingerprint": observed.graph_fingerprint,
        "n_jobs": state.n_jobs, "role": role, "episode": episode.episode_id, "step": step,
        "progress": progress, "phase": min(2, int(3*progress)), "continuation_actor_sha256": fingerprint["actor"],
        "buffer_sha256": fingerprint["buffers"], "continuation_device": str(next(snapshot.actor.parameters()).device),
        "scenario_stream": stream if draw is not None else "provided", "scenario_draw_index": draw,
        "scenario_bank_source": "provided" if provided else "hidden_source",
        "scenario_seed": derive_seed(dict(source.stream_seeds)[stream], "execution-bank", draw) if draw is not None else None,
        "scenario_bank_sha256": bank_hash, "n_scenarios": len(scenarios), "diversity": diversity,
        "schedules": schedules, "constructions": constructions, "calls": calls, "seconds": perf_counter()-tick}
    return ActionBank(bank_id, state.snapshot(), actions, controls,
        torch.tensor(np.stack(objectives), dtype=torch.float64), torch.tensor(before, dtype=torch.float64),
        episode.policy_version, provenance)


def choose_step(episode, phase, rng):
    progress = [(int(s.critic.x[:s.n_jobs, 2].sum())-1)/(s.n_jobs-1) for s in episode.states]
    eligible = [i for i, p in enumerate(progress) if min(2, int(3*p)) == phase]
    return rng.choice(eligible or list(range(len(progress))))


class BankPool:
    def __init__(self, capacity, max_age, seed):
        self.capacity, self.max_age = capacity, max_age
        self.banks, self.queue, self.visits = [], [], Counter()
        self.rng = random.Random(seed)
        self.expired = 0

    def add(self, bank):
        if bank.provenance["role"] not in ("train", "calibration"):
            raise ValueError("Held-out bank cannot enter training")
        if any(b.bank_id == bank.bank_id for b in self.banks):
            raise ValueError("Duplicate bank identifier")
        self.banks.append(bank)
        self.banks = self.banks[-self.capacity:]
        self.queue = []

    def sample(self, version, count=1):
        if any(b.policy_version > version for b in self.banks):
            raise ValueError("Bank continuation comes from a future actor")
        eligible = {b.bank_id: b for b in self.banks if version-b.policy_version <= self.max_age}
        self.expired += len(self.banks)-len(eligible)
        self.banks = list(eligible.values())
        self.queue = [identifier for identifier in self.queue if identifier in eligible]
        if not eligible:
            raise ValueError("No sufficiently recent counterfactual labels; collect a current-policy bank")
        result = []
        for _ in range(count):
            if not self.queue:
                self.queue = sorted(eligible)
                self.rng.shuffle(self.queue)
            identifier = self.queue.pop()
            self.visits[identifier] += 1
            result.append(eligible[identifier])
        return result
