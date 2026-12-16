"""Preserve solver decisions, validate baselines and replay with nominal durations."""

import heapq
import numpy as np

from lib.schedule import Schedule
from rl.rewards import evaluate_execution_schedule
from srl.large_scale_coaml.rewards import right_shift_starts


def topological_order(problem, worker_orders=None):
    n = problem.n_jobs
    predecessors = [set(problem.graph.get_predecessors(j)) for j in range(n)]
    for order in worker_orders or []:
        for left, right in zip(order, order[1:]):
            predecessors[right].add(left)
    successors = [set() for _ in range(n)]
    degree = [len(v) for v in predecessors]
    for j, preds in enumerate(predecessors):
        for p in preds:
            successors[p].add(j)
    ready = [j for j in range(n) if not degree[j]]
    heapq.heapify(ready)
    result = []
    while ready:
        j = heapq.heappop(ready)
        result.append(j)
        for k in sorted(successors[j]):
            degree[k] -= 1
            if degree[k] == 0:
                heapq.heappush(ready, k)
    if len(result) != n:
        raise ValueError("Worker/precedence graph is cyclic")
    return result


def extract_snapshot(cp, result):
    if not result.is_solution():
        raise ValueError("No feasible CP incumbent")
    n, w = cp.problem.n_jobs, cp.problem.n_workers
    scale = cp.ticks_per_unit
    starts, workers, buffers = [], [], []
    for j in range(n):
        chosen_w = [k for k in range(w) if result.get_var_solution(cp.assignments[j, k]).is_present()]
        chosen_b = [b for b in range(cp.mode_count) if result.get_var_solution(cp.modes[j, b]).is_present()]
        if len(chosen_w) != 1 or len(chosen_b) != 1:
            raise ValueError("CP alternatives did not select one worker/mode")
        job = result.get_var_solution(cp.x[j])
        starts.append(int(job.get_start())*scale)
        workers.append(chosen_w[0])
        buffers.append(chosen_b[0])
        if job.get_end()-job.get_start() != int(cp.durations[0, j]) // scale + chosen_b[0]:
            raise ValueError("CP nominal interval is not p+buffer")
    if sum(buffers) != cp.buffer_total:
        raise ValueError("Exact buffer budget changed")
    def sequence_jobs(sequence, variables):
        mapping = {id(var): j for j, var in variables.items()}
        names = {var.get_name(): j for j, var in variables.items() if var.get_name() is not None}
        values = result.get_var_solution(sequence).get_value()
        decoded = []
        for item in values:
            var = item.get_expr() if hasattr(item, "get_expr") else item
            if id(var) in mapping:
                decoded.append(mapping[id(var)])
            elif hasattr(var, "get_name") and var.get_name() in names:
                decoded.append(names[var.get_name()])
            else:
                raise ValueError("Unmapped CP sequence interval")
        return decoded
    orders = [sequence_jobs(cp.sequences[k], {j: cp.assignments[j, k] for j in range(n)}) for k in range(w)]
    if any(set(order) != {j for j in range(n) if workers[j] == k} for k, order in enumerate(orders)):
        raise ValueError("Sequence presence and assignment identities differ")
    actual = []
    for s in range(1, len(cp.durations)):
        row = []
        for j in range(n):
            chosen = [k for k in range(w) if result.get_var_solution(cp.actual_assignments[j, k, s]).is_present()]
            if chosen != [workers[j]]:
                raise ValueError("Assignment changed across scenarios")
            row.append(int(result.get_var_solution(cp.actual[j, s]).get_start()))
        for k in range(w):
            order = sequence_jobs(cp.actual_sequences[k, s], {j: cp.actual_assignments[j, k, s] for j in range(n)})
            if order != orders[k]:
                raise ValueError("Worker sequence changed across scenarios")
        actual.append(row)
    snapshot = {"starts": starts, "workers": workers, "buffers": buffers, "worker_orders": orders,
        "scenario_starts": actual}
    if scale != 1:
        snapshot["ticks_per_unit"] = scale
    audit_snapshot(cp, snapshot)
    return snapshot


def audit_snapshot(cp, snapshot):
    starts = np.asarray(snapshot["starts"], dtype=np.int64)
    actual = np.asarray(snapshot["scenario_starts"], dtype=np.int64)
    n = cp.problem.n_jobs
    if starts.shape != (n,) or actual.shape != (len(cp.durations)-1, n) or (starts < 0).any() or (actual < starts).any():
        raise ValueError("Invalid right-shift bounds")
    if snapshot.get("ticks_per_unit", 1) != cp.ticks_per_unit or (starts % cp.ticks_per_unit).any():
        raise ValueError("Exported CP point is outside the nominal time grid")
    padded = cp.durations[0]+cp.ticks_per_unit*np.asarray(snapshot["buffers"])
    for j in range(n):
        for p in cp.problem.graph.get_predecessors(j):
            if starts[p]+padded[p] > starts[j] or (actual[:, p]+cp.durations[1:, p] > actual[:, j]).any():
                raise ValueError("Exported CP point violates precedence")
    # Positive intervals must not overlap; raw zero-length sequence placement is
    # retained, then audited independently against the repository's execution rule.
    for order in snapshot["worker_orders"]:
        positive = [j for j in order if padded[j] > 0]
        if any(starts[a]+padded[a] > starts[b] for a, b in zip(positive, positive[1:])):
            raise ValueError("Nominal padded intervals overlap")
        for s, row in enumerate(actual):
            positive = [j for j in order if cp.durations[s+1, j] > 0]
            if any(row[a]+cp.durations[s+1, a] > row[b] for a, b in zip(positive, positive[1:])):
                raise ValueError("Scenario intervals overlap")


def schedule_from_snapshot(problem, snapshot):
    n, w = problem.n_jobs, problem.n_workers
    starts, workers = snapshot["starts"], snapshot["workers"]
    if len(starts) != n or len(workers) != n or any(not 0 <= k < w for k in workers):
        raise ValueError("Schedule identity fields differ")
    rank = {j: k for k, j in enumerate(topological_order(problem))}
    orders = [sorted((j for j in range(n) if workers[j] == k), key=lambda j: (starts[j], rank[j])) for k in range(w)]
    raw = snapshot.get("worker_orders", orders)
    for original, canonical in zip(raw, orders):
        # Only zero-duration tie ordering may change in nominal schedule import.
        positive = lambda order: [j for j in order if problem.jobs[j].get_duration() > 0]
        if positive(original) != positive(canonical):
            raise ValueError("Schedule import would reorder real processing jobs")
    schedule = Schedule(problem)
    for j in topological_order(problem, orders):
        schedule.schedule_job(workers[j], j, starts[j])
    if schedule.get_execution_orders() != orders:
        raise ValueError("Schedule import lost worker identities/order")
    return schedule, {"raw_worker_orders": raw, "replay_worker_orders": orders,
        "zero_duration_order_canonicalized": raw != orders}


def sampled_objectives(problem, starts, buffers, scenario_starts, *, ticks_per_unit=1):
    starts = np.asarray(starts, dtype=np.int64)
    actual = np.asarray(scenario_starts, dtype=np.int64)
    p = np.array([j.get_duration() for j in problem.jobs])
    sink = next(iter(problem.graph.get_end_ids()))
    c = int(np.max(starts+p))
    d = float((actual-starts).mean())
    return {"C_nominal": c, "D": d, "J": c+d,
        "buffered_sink_end": int(starts[sink]+p[sink]+ticks_per_unit*buffers[sink]),
        "sink_delay_sum": int((actual[:, sink]-starts[sink]).sum()),
        "mean_sink_delay": float((actual[:, sink]-starts[sink]).mean()),
        "J_scaled": int(actual.shape[0]*problem.n_jobs*c+(actual-starts).sum())}


def replay_audit(cp, snapshot):
    schedule, importer = schedule_from_snapshot(cp.problem, snapshot)
    actual = right_shift_starts(schedule, cp.durations[1:])
    raw = np.asarray(snapshot["scenario_starts"])
    native = sampled_objectives(cp.problem, snapshot["starts"], snapshot["buffers"], raw,
                                ticks_per_unit=cp.ticks_per_unit)
    replay = sampled_objectives(cp.problem, snapshot["starts"], snapshot["buffers"], actual,
                                ticks_per_unit=cp.ticks_per_unit)
    difference = actual-raw
    return {"import": importer, "native_scenario_objectives": native, "replayed_optimization_objectives": replay,
        **({"ticks_per_unit": cp.ticks_per_unit} if cp.ticks_per_unit != 1 else {}),
        "replay_after_native_entries": int((difference > 0).sum()),
        "replay_before_native_entries": int((difference < 0).sum()),
        "maximum_replay_minus_native_start": int(difference.max()),
        "recourse_dates_match_earliest_replay": bool(np.array_equal(actual, raw)),
        "interpretation": "Original recourse constraints are preserved; solver values and physical replay are distinct measurements."}


def evaluate_snapshot(problem, snapshot, scenarios):
    schedule, importer = schedule_from_snapshot(problem, snapshot)
    evaluation = evaluate_execution_schedule(schedule, scenarios)
    sink = next(iter(problem.graph.get_end_ids()))
    return {"C": evaluation.makespan, "D": evaluation.mean_start_delay,
        "J": evaluation.makespan+evaluation.mean_start_delay,
        "sink_delay": evaluation.expected_start_delays[sink], "n_scenarios": len(scenarios),
        "import": importer}, schedule
