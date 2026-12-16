"""The attached CP formulation, with exactly two choices of objective."""

from dataclasses import dataclass
import re

import numpy as np
from docplex.cp.model import CpoModel
from docplex.cp.solution import CpoModelSolution

from srl.cplex_scratch_comparison.common import digest_json


@dataclass
class CPModel:
    model: object
    problem: object
    durations: np.ndarray
    objective: str
    buffer_total: int
    mode_count: int
    x: dict
    modes: dict
    assignments: dict
    sequences: dict
    actual: dict
    actual_assignments: dict
    actual_sequences: dict
    ticks_per_unit: int = 1


def build_model(problem, durations, objective, *, num_of_buf_modes=2, sum_of_buf=None, ticks_per_unit=1):
    """No extra source/dummy/horizon/buffer/recourse constraints are introduced."""
    durations = np.asarray(durations)
    n, workers = problem.n_jobs, problem.n_workers
    if (objective not in ("LEX", "J") or durations.ndim != 2 or durations.shape[1] != n or
            len(durations) < 2 or durations.dtype.kind not in "iu" or (durations < 0).any()):
        raise ValueError("Known objective and integer nominal-plus-stochastic bank required")
    nominal = [j.get_duration() for j in problem.jobs]
    if durations[0].tolist() != nominal or num_of_buf_modes < 1:
        raise ValueError("First scenario must be nominal; modes include zero")
    if type(ticks_per_unit) is not int or ticks_per_unit < 1 or any(v % ticks_per_unit for v in nominal):
        raise ValueError("Nominal durations in ticks must lie on the original integer grid")
    p = [v // ticks_per_unit for v in nominal]
    tasks, resources = list(range(n)), list(range(workers))
    sinks = problem.graph.get_end_ids()
    if len(sinks) != 1:
        raise ValueError("The attached formulation requires one sink")
    last_task = next(iter(sinks))
    edges = [(i, j) for i, js in problem.graph.get_copy_of_all_edges().items() for j in js]
    scenarios_num = len(durations)
    m = num_of_buf_modes
    budget = 5*workers if sum_of_buf is None else sum_of_buf
    mdl = CpoModel()
    x, modes, assignments = {}, {}, {}
    for i in tasks:
        x[i] = mdl.interval_var()
        for mode in range(m):
            modes[i, mode] = mdl.interval_var(size=p[i]+mode, optional=True)
        for k in resources:
            assignments[i, k] = mdl.interval_var(optional=True)
    sequences = {k: mdl.sequence_var([assignments[i, k] for i in tasks],
        name="init_resource_"+str(k)+"_scenario_0") for k in resources}
    actual, actual_assignments = {}, {}
    for s in range(1, scenarios_num):
        for i in tasks:
            actual[i, s] = mdl.interval_var(size=int(durations[s, i]))
            for k in resources:
                actual_assignments[i, k, s] = mdl.interval_var(optional=True)
    actual_sequences = {(k, s): mdl.sequence_var([actual_assignments[i, k, s] for i in tasks],
        name="resource_"+str(k)+"_scenario_"+str(s))
        for s in range(1, scenarios_num) for k in resources}
    for i in tasks:
        mdl.add(mdl.alternative(x[i], [modes[i, mode] for mode in range(m)]))
        mdl.add(mdl.alternative(x[i], [assignments[i, k] for k in resources]))
    for i, j in edges:
        mdl.add(mdl.end_before_start(x[i], x[j]))
    for k in resources:
        mdl.add(mdl.no_overlap(sequences[k]))
    for i in tasks:
        for s in range(1, scenarios_num):
            mdl.add(mdl.alternative(actual[i, s], [actual_assignments[i, k, s] for k in resources]))
    for i, j in edges:
        for s in range(1, scenarios_num):
            mdl.add(mdl.end_before_start(actual[i, s], actual[j, s]))
    for k in resources:
        for s in range(1, scenarios_num):
            mdl.add(mdl.no_overlap(actual_sequences[k, s]))
    for k in resources:
        for s in range(1, scenarios_num):
            mdl.add(mdl.same_sequence(sequences[k], actual_sequences[k, s]))
    planned_start = {j: mdl.start_of(x[j]) for j in tasks}
    if ticks_per_unit != 1:
        planned_start = {j: ticks_per_unit*start for j, start in planned_start.items()}
    for j in tasks:
        for s in range(1, scenarios_num):
            if ticks_per_unit == 1:
                mdl.add(mdl.start_before_start(x[j], actual[j, s]))
            else:
                mdl.add(mdl.start_of(actual[j, s]) >= planned_start[j])
    mdl.add(mdl.sum(bj*mdl.presence_of(modes[i, bj]) for i in tasks for bj in range(m)) == budget)
    if objective == "LEX":
        sink_delays = mdl.sum(mdl.start_of(actual[last_task, s])-planned_start[last_task]
            for s in range(1, scenarios_num))
        mdl.add(mdl.minimize_static_lex([mdl.end_of(x[last_task]), sink_delays]))
    else:
        nominal_c = mdl.max(planned_start[j]+nominal[j] for j in tasks)
        all_delays = mdl.sum(mdl.start_of(actual[j, s])-planned_start[j]
            for s in range(1, scenarios_num) for j in tasks)
        mdl.add(mdl.minimize((scenarios_num-1)*n*nominal_c+all_delays))
    return CPModel(mdl, problem, durations.astype(np.int64), objective, budget, m, x, modes,
        assignments, sequences, actual, actual_assignments, actual_sequences, ticks_per_unit)


def fix_worker_order(cp, workers, worker_orders, *, buffers=None):
    """Restrict a teacher instance to the supplied nominal assignment and order."""
    mdl = cp.model
    for job, worker in enumerate(workers):
        mdl.add(mdl.presence_of(cp.assignments[job, worker]) == 1)
    for worker, queue in enumerate(worker_orders):
        for left, right in zip(queue, queue[1:]):
            mdl.add(mdl.before(cp.sequences[worker], cp.assignments[left, worker], cp.assignments[right, worker]))
    if buffers is not None:
        for job, mode in enumerate(buffers):
            mdl.add(mdl.presence_of(cp.modes[job, mode]) == 1)


def constraint_text(model):
    """Compile explicit constraints without objective for an equivalence audit."""
    mdl = CpoModel()
    for expression, _ in model.get_all_expressions():
        if expression is not model.get_objective():
            mdl.add(expression)
    text = mdl.get_cpo_string(add_source_location=False)
    return "\n".join(line.strip() for line in text.splitlines()
        if line.strip() and not line.strip().startswith(("//", "#line")))


def constraint_fingerprint(model):
    return digest_json(constraint_text(model))


def apply_starting_point(cp, snapshot):
    """Partial interval starting point from this task's own earlier incumbent."""
    solution = CpoModelSolution()
    n, w = cp.problem.n_jobs, cp.problem.n_workers
    scale = cp.ticks_per_unit
    if snapshot.get("ticks_per_unit", 1) != scale or any(start % scale for start in snapshot["starts"]):
        raise ValueError("Starting point does not match the CP time grid")
    for j in range(n):
        start = snapshot["starts"][j] // scale
        worker, mode = snapshot["workers"][j], snapshot["buffers"][j]
        size = int(cp.durations[0, j]) // scale + mode
        solution.add_interval_var_solution(cp.x[j], presence=True, start=start, end=start+size, size=size)
        for k in range(w):
            solution.add_interval_var_solution(cp.assignments[j, k], presence=k == worker,
                **({"start": start, "end": start+size, "size": size} if k == worker else {}))
        for b in range(cp.mode_count):
            solution.add_interval_var_solution(cp.modes[j, b], presence=b == mode,
                **({"start": start, "end": start+size, "size": size} if b == mode else {}))
        for s in range(1, len(cp.durations)):
            actual = snapshot["scenario_starts"][s-1][j]
            size_s = int(cp.durations[s, j])
            solution.add_interval_var_solution(cp.actual[j, s], presence=True,
                start=actual, end=actual+size_s, size=size_s)
            for k in range(w):
                solution.add_interval_var_solution(cp.actual_assignments[j, k, s], presence=k == worker,
                    **({"start": actual, "end": actual+size_s, "size": size_s} if k == worker else {}))
    cp.model.set_starting_point(solution)
