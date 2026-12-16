"""Retrospective reward redistribution using the original right-shift objective."""

import math
import numpy as np

from lib.schedule import Schedule
from rl.rewards import evaluate_execution_schedule, _nominal_data, _execution_scenarios, _schedule_data


def right_shift_starts(schedule, scenarios, *, partial=False):
    """Runner-only starts, using the legacy recurrence; never model features."""
    problem = schedule.get_problem()
    durations = _execution_scenarios(scenarios, problem.n_jobs)
    nominal = _nominal_data(problem)
    if not partial:
        starts, order, reverse, planned = _schedule_data(schedule, problem, nominal, durations.max(axis=0))
    else:
        scheduled = schedule.get_scheduled()
        preds = {j: set(problem.graph.get_predecessors(j)) for j in scheduled}
        for sequence in schedule.get_execution_orders():
            for left, right in zip(sequence, sequence[1:]):
                preds[right].add(left)
        if any(not p <= scheduled for p in preds.values()):
            raise ValueError("Prefix is not predecessor-closed")
        order, remaining = [], set(scheduled)
        while remaining:
            ready = sorted(j for j in remaining if preds[j] <= set(order))
            if not ready:
                raise ValueError("Cyclic worker/precedence prefix")
            order.extend(ready)
            remaining.difference_update(ready)
        planned = {j: (schedule.get_scheduled_worker(j), schedule.get_scheduled_start_time(j)) for j in scheduled}
        reverse = {j: {p: 0 for p in ps} for j, ps in preds.items()}
    actual = Schedule.calculate_new_starting_times_after_right_shift(
        order, {j: j for j in range(problem.n_jobs)}, planned, reverse, durations)
    if partial:
        actual[:, sorted(set(range(problem.n_jobs))-schedule.get_scheduled())] = 0
    return actual


def scenario_objectives(schedule, scenarios):
    actual = right_shift_starts(schedule, scenarios)
    n = schedule.get_problem().n_jobs
    starts = np.array([schedule.get_scheduled_start_time(j) for j in range(n)], dtype=np.int64)
    makespan = max(schedule.get_scheduled_end_time(j) for j in range(n))
    return makespan + (actual-starts).sum(axis=1, dtype=np.float64)/n


def prefix_cost(schedule, scenarios):
    n = schedule.get_problem().n_jobs
    jobs = sorted(schedule.get_scheduled())
    if not jobs:
        return np.zeros(len(scenarios), dtype=np.float64)
    actual = right_shift_starts(schedule, scenarios, partial=True)
    starts = np.array([schedule.get_scheduled_start_time(j) for j in jobs], dtype=np.int64)
    makespan = max(schedule.get_scheduled_end_time(j) for j in jobs)
    return makespan + (actual[:, jobs]-starts).sum(axis=1, dtype=np.float64)/n


def decompose_rewards(schedule, evaluation, step_jobs, mode="dense"):
    """Return rewards and G_0..G_T; source is fixed at zero before any action."""
    if mode not in ("dense", "sparse"):
        raise ValueError("Unknown reward mode")
    n = schedule.get_problem().n_jobs
    if (schedule.get_scheduled_start_time(0) != 0 or schedule.get_scheduled_end_time(0) != 0
            or evaluation.expected_start_delays[0] != 0):
        raise ValueError("G_0=0 requires the original zero-duration source convention")
    fixed, costs = {0}, [0.]
    for group in step_jobs:
        jobs = set(group)
        if not jobs or len(jobs) != len(group) or jobs & fixed or not jobs <= set(range(n)):
            raise ValueError("Each transition must fix new, distinct jobs")
        fixed.update(jobs)
        c = max(schedule.get_scheduled_end_time(j) for j in fixed)
        delay = math.fsum(evaluation.expected_start_delays[j] for j in fixed)/n
        costs.append(float(c+delay))
    if fixed != set(range(n)):
        raise ValueError("Construction trace omits jobs, including source/sink")
    objective = evaluation.makespan+evaluation.mean_start_delay
    if not math.isclose(costs[-1], objective, abs_tol=1e-10, rel_tol=0):
        raise ValueError("Prefix decomposition differs from full sampled objective")
    rewards = ([-(right-left)/100 for left, right in zip(costs, costs[1:])] if mode == "dense"
               else [0.]*(len(costs)-2)+[-objective/100])
    error = abs(math.fsum(rewards)+objective/100)
    if error > 1e-10:
        raise ValueError(f"Rewards do not telescope: {error}")
    return rewards, costs


def remaining_targets(objectives, before, mode):
    values = np.asarray(objectives, dtype=np.float64)
    prefix = np.asarray(before, dtype=np.float64)
    if mode not in ("dense", "sparse") or not np.isfinite(values).all() or not np.isfinite(prefix).all():
        raise ValueError("Finite objectives and a known reward convention required")
    return -(values-(prefix if mode == "dense" else 0))/100
