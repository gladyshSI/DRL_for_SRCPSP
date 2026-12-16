"""Batched Right-Shift scoring and dense rewards on explicit scenario banks."""

from dataclasses import dataclass
from graphlib import TopologicalSorter
import hashlib

import numpy as np

from lib.schedule import Schedule
from srl.cpaior.protocol import PlanSnapshot, ScenarioBankRef, ScoreRecord, integer

EMPIRICAL_PURPOSES = ("empirical_reward", "empirical_check", "cp_optimization")
SCORER_VERSION = "cpaior-right-shift-v1"
AGGREGATE_SCORER_VERSION = "cpaior-checkpoint-right-shift-v1"
INT64_MAX = np.iinfo(np.int64).max
LEGACY_OBJECTIVE = "planned_makespan_plus_delay"
EXPECTED_MAKESPAN = "expected_makespan"
TRAINING_OBJECTIVES = (LEGACY_OBJECTIVE, EXPECTED_MAKESPAN)


def reward_version(objective):
    if objective not in TRAINING_OBJECTIVES:
        raise ValueError(f"Unknown training objective {objective!r}")
    if objective == EXPECTED_MAKESPAN:
        return "cpaior-dense-expected-makespan-v1"
    return "cpaior-dense-mc-v1"


def _validated_rows(rows, n_jobs):
    data = np.asarray(rows)
    if (data.ndim != 2 or data.shape[1] != n_jobs or not len(data)
            or data.dtype.kind not in "iu" or np.any(data > INT64_MAX)
            or np.any(data[:, [0, -1]] != 0) or np.any(data[:, 1:-1] <= 0)):
        raise ValueError("Scenario rows require aligned positive integers and zero dummies")
    return data.astype(np.int64, copy=False)


@dataclass(frozen=True)
class ExplicitBank:
    """An owned scenario array or a single row with logical multiplicity."""

    ref: ScenarioBankRef
    _data: np.ndarray

    @classmethod
    def from_rows(cls, project, rows, *, purpose, source_id, repeat=1, **provenance):
        repeat = integer(repeat, "Scenario multiplicity", 1)
        if not isinstance(rows, np.ndarray):
            rows = tuple(project.duration_row(row) for row in rows)
        data = _validated_rows(rows, project.n_jobs).astype("<i8", copy=False)
        if repeat > 1 and len(data) != 1:
            raise ValueError("A repeated bank must contain one stored row")
        payload = data.tobytes()
        owned = np.frombuffer(payload, dtype="<i8").reshape(data.shape)
        ref = ScenarioBankRef(project.project_hash, purpose, source_id, hashlib.sha256(payload).hexdigest(),
                              len(data) * repeat, **provenance)
        return cls(ref, owned)

    def iter_rows(self, chunk_size=4096):
        chunk_size = integer(chunk_size, "Chunk size", 1)
        data = np.broadcast_to(self._data, (self.ref.scenario_count, self._data.shape[1]))
        for start in range(0, len(data), chunk_size):
            yield data[start:start + chunk_size]

    def compressed(self):
        if len(self._data) == 1:
            return self._data, np.array([self.ref.scenario_count], dtype=np.int64)
        rows, counts = np.unique(self._data, axis=0, return_counts=True)
        return rows, counts


@dataclass(frozen=True)
class _Topology:
    starts: dict[int, int]
    predecessors: dict[int, dict[int, int]]
    order: tuple[int, ...]
    planned_length: int


def _compile(project, nominal, starts, worker_orders, planned_length=None):
    n = project.n_jobs
    starts = {integer(job, "Job"): integer(start, "Planned start") for job, start in starts.items()}
    queues = tuple(tuple(integer(job, "Queued job") for job in queue) for queue in worker_orders)
    if (len(queues) != project.n_workers or any(job >= n for job in starts)
            or sorted(job for queue in queues for job in queue) != sorted(starts)):
        raise ValueError("Worker queues must contain exactly the scheduled jobs")
    if any(worker not in project.eligible_workers[job] for worker, queue in enumerate(queues) for job in queue):
        raise ValueError("A scheduled job is ineligible for its worker")
    predecessors = {job: {} for job in starts}
    worker_edges = tuple(edge for queue in queues for edge in zip(queue, queue[1:]))
    for left, right in (*project.edges, *worker_edges):
        if left in starts and right in starts:
            if starts[left] + nominal[left] > starts[right]:
                raise ValueError("Saved starts violate precedence or worker order")
            predecessors[right][left] = 0
    order = tuple(TopologicalSorter(predecessors).static_order())
    length = planned_length if planned_length is not None else max(
        (starts[job] + nominal[job] for job in starts), default=0)
    return _Topology(starts, predecessors, order, length)


def _safe_times(topology, rows):
    if max(topology.starts.values(), default=0) + sum(map(int, rows.max(axis=0))) > INT64_MAX:
        raise ValueError("Right-Shift time could overflow int64")


def _shift(topology, rows, actual, dirty=None):
    order = topology.order if dirty is None else dirty
    identity = {job: job for job in topology.order}
    planned = {job: (0, topology.starts[job]) for job in order}
    Schedule.calculate_new_starting_times_after_right_shift(
        order, identity, planned, topology.predecessors, rows, actual_starts=actual)


def _score(project, plan, bank, *, chunk_size, compress, scenario_sink, job_delay_sink):
    if not isinstance(plan, PlanSnapshot):
        raise TypeError("Complete-plan scoring requires an immutable PlanSnapshot")
    if plan.project_hash != project.project_hash or bank.ref.project_hash != project.project_hash:
        raise ValueError("Plan and bank must match the public project")
    if len(plan.starts) != project.n_jobs:
        raise ValueError("Complete plan must schedule every project job")
    starts = dict(enumerate(plan.starts))
    topology = _compile(project, plan.nominal_durations, starts, plan.worker_orders, plan.planned_length)
    chunk_size = integer(chunk_size, "Chunk size", 1)
    delay_sum = 0.0
    count = 0
    job_delay_sums = np.zeros(project.n_jobs) if job_delay_sink is not None else None
    planned_starts = np.asarray(plan.starts, dtype=np.int64)

    def score_rows(rows, weights=None, inverse=None):
        nonlocal delay_sum, count
        rows = _validated_rows(rows, project.n_jobs)
        _safe_times(topology, rows)
        actual = np.empty_like(rows)
        _shift(topology, rows, actual)
        delays = actual - planned_starts
        delay_totals = delays.sum(axis=1, dtype=np.float64)
        if weights is None:
            delay_sum += float(delay_totals.sum())
            count += len(rows)
            if job_delay_sums is not None:
                job_delay_sums[:] += delays.sum(axis=0, dtype=np.float64)
        else:
            delay_sum += float(delay_totals @ weights)
            count += int(weights.sum())
            if job_delay_sums is not None:
                job_delay_sums[:] += weights.astype(np.float64) @ delays
        if scenario_sink is not None:
            ordered = delay_totals if inverse is None else delay_totals[inverse.ravel()]
            scenario_sink(plan.planned_length + ordered / project.n_jobs)

    if compress and scenario_sink is None and isinstance(bank, ExplicitBank) and len(bank._data) == 1:
        score_rows(*bank.compressed())
    else:
        for chunk in bank.iter_rows(chunk_size=chunk_size):
            if compress:
                rows = _validated_rows(chunk, project.n_jobs)
                unique, inverse, weights = np.unique(rows, axis=0, return_inverse=True, return_counts=True)
                score_rows(unique, weights, inverse)
            else:
                score_rows(chunk)
    if count != bank.ref.scenario_count:
        raise ValueError("Consumed row count differs from the bank reference")
    if job_delay_sink is not None:
        job_delay_sink(tuple(job_delay_sums / count))
    return ScoreRecord(plan.plan_hash, bank.ref.bank_id, bank.ref.purpose, SCORER_VERSION, project.time_unit,
                       count, plan.planned_length, delay_sum / (count * project.n_jobs))


def score_empirical(project, plan, bank, *, chunk_size=4096, compress=True, scenario_sink=None,
                    job_delay_sink=None):
    if bank.ref.purpose not in EMPIRICAL_PURPOSES:
        raise ValueError("Empirical scoring requires an empirical bank")
    return _score(project, plan, bank, chunk_size=chunk_size, compress=compress,
                  scenario_sink=scenario_sink, job_delay_sink=job_delay_sink)


def score_held_out(project, plan, bank, *, chunk_size=4096, compress=False, scenario_sink=None,
                   job_delay_sink=None):
    if bank.ref.purpose != "held_out":
        raise ValueError("Held-out scoring requires a held-out bank")
    return _score(project, plan, bank, chunk_size=chunk_size, compress=compress,
                  scenario_sink=scenario_sink, job_delay_sink=job_delay_sink)


def score_checkpoint_plan(project, plan, bank, *, chunk_size=4096):
    """Compute delay and makespan means in one CPU pass with bounded working memory."""
    if bank.ref.purpose != "held_out" or bank.ref.project_hash != project.project_hash:
        raise ValueError("Scoring requires a held-out bank for this project")
    return _plan_metrics(project, plan, bank, chunk_size=chunk_size)


def score_training_plan(project, plan, bank, objective=LEGACY_OBJECTIVE):
    """Evaluate the selected objective using an empirical bank exclusively."""
    reward_version(objective)
    if bank.ref.purpose not in EMPIRICAL_PURPOSES or bank.ref.project_hash != project.project_hash:
        raise ValueError("Training scoring requires an empirical bank for this project")
    metrics = _plan_metrics(project, plan, bank, chunk_size=4096)
    key = "expected_makespan" if objective == EXPECTED_MAKESPAN else "objective"
    return {**metrics, "cost": metrics[key], "training_objective": objective}


def _plan_metrics(project, plan, bank, *, chunk_size):
    plan.validate(project)
    topology = _compile(project, plan.nominal_durations, dict(enumerate(plan.starts)),
                        plan.worker_orders, plan.planned_length)
    steps = [(job, plan.starts[job], tuple(topology.predecessors[job])) for job in topology.order]
    chunk_size = integer(chunk_size, "Chunk size", 1)
    finishes = np.empty((project.n_jobs, chunk_size), dtype=np.int64)
    delay = np.empty(chunk_size, dtype=np.int64)
    delay_sum = makespan_sum = 0.0
    count = 0
    for chunk in bank.iter_rows(chunk_size=chunk_size):
        rows = _validated_rows(chunk, project.n_jobs)
        _safe_times(topology, rows)
        durations = np.ascontiguousarray(rows.T)
        width = len(rows)
        finish = finishes[:, :width]
        for job, planned, predecessors in steps:
            current = finish[job]
            current.fill(planned)
            for predecessor in predecessors:
                np.maximum(current, finish[predecessor], out=current)
            np.subtract(current, planned, out=delay[:width])
            delay_sum += delay[:width].sum(dtype=np.float64)
            np.add(current, durations[job], out=current)
        makespan_sum += finish.max(axis=0).sum(dtype=np.float64)
        count += width
    if count != bank.ref.scenario_count:
        raise ValueError("Consumed row count differs from the bank reference")
    mean_delay = float(delay_sum / (count * project.n_jobs))
    return {"plan_hash": plan.plan_hash, "bank_id": bank.ref.bank_id, "scenario_count": count,
            "evaluator_version": AGGREGATE_SCORER_VERSION, "time_unit": project.time_unit,
            "planned_makespan": plan.planned_length, "expected_start_deviation": mean_delay,
            "objective": plan.planned_length + mean_delay, "expected_makespan": float(makespan_sum / count)}


def score_realized(project, plan, observation, *, job_delay_sink=None):
    bank = ExplicitBank.from_rows(project, (observation.durations,), purpose="realized",
                                  source_id=observation.series_id, observation_index=observation.observation_index)
    return _score(project, plan, bank, chunk_size=1, compress=False,
                  scenario_sink=None, job_delay_sink=job_delay_sink)


class DenseEpisodeReward:
    """Incremental partial scores for one episode, prefix and fixed empirical bank."""

    def __init__(self, project, history, bank: ExplicitBank, objective=LEGACY_OBJECTIVE):
        reward_version(objective)
        self.objective = objective
        if (bank.ref.purpose != "empirical_reward" or history.prefix.project_hash != project.project_hash
                or bank.ref.project_hash != project.project_hash or bank.ref.source_id != history.prefix.prefix_id):
            raise ValueError("Episode reward requires a bank tied to the current empirical prefix")
        self.project = project
        self.nominal = history.nominal_durations
        self.bank_ref = bank.ref
        self._rows, self._weights = bank.compressed()
        self._weights = self._weights.astype(np.float64)
        self._actual = np.zeros_like(self._rows)
        self._delay_sums = np.zeros(project.n_jobs)
        self._topology = _Topology({}, {}, (), 0)
        self.cost = 0.0
        self.done = False

    def _advance(self, topology):
        if self.done:
            raise ValueError("Episode reward has already finished")
        _safe_times(topology, self._rows)
        previous = self._topology
        dirty = set()
        for job in topology.order:
            predecessors = topology.predecessors[job]
            if (previous.starts.get(job) != topology.starts[job]
                    or previous.predecessors.get(job) != predecessors or any(p in dirty for p in predecessors)):
                dirty.add(job)
        order = tuple(job for job in topology.order if job in dirty)
        _shift(topology, self._rows, self._actual, order)
        for job in order:
            self._delay_sums[job] = (self._actual[:, job] - topology.starts[job]) @ self._weights
        total_delay = float(sum(self._delay_sums[job] for job in topology.order))
        cost = topology.planned_length + total_delay / (self.bank_ref.scenario_count * self.project.n_jobs)
        if self.objective == EXPECTED_MAKESPAN:
            scheduled = list(topology.order)
            finishes = self._actual[:, scheduled] + self._rows[:, scheduled]
            makespans = finishes.max(axis=1, initial=0)
            cost = float(makespans @ self._weights / self.bank_ref.scenario_count)
        reward = -(cost - self.cost) / 100
        self._topology = topology
        self.cost = cost
        return reward

    def step(self, starts, worker_orders):
        if len(starts) == self.project.n_jobs:
            raise ValueError("Use finish() with the committed snapshot for the last transition")
        return self._advance(_compile(self.project, self.nominal, starts, worker_orders))

    def finish(self, plan: PlanSnapshot):
        if not isinstance(plan, PlanSnapshot):
            raise TypeError("The final transition requires an immutable PlanSnapshot")
        if plan.project_hash != self.project.project_hash or plan.nominal_durations != self.nominal:
            raise ValueError("Final plan must match the episode project and original nominal durations")
        topology = _compile(self.project, self.nominal, dict(enumerate(plan.starts)),
                            plan.worker_orders, plan.planned_length)
        reward = self._advance(topology)
        self.done = True
        return reward
