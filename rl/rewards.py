"""Joint-scenario Right-Shift evaluation and the makespan-first terminal reward."""

from collections import deque
from dataclasses import dataclass
from math import isfinite
from numbers import Integral

import numpy as np

from lib.distribution import DiscreteDistribution
from lib.problem import Problem
from lib.schedule import Schedule


SUPPORT_INDEPENDENT_REWARD_VERSION = "makespan-bounded-mean-delay-v1"


@dataclass(frozen=True)
class ScheduleEvaluation:
    """Scenario estimates, including source and sink, for one complete schedule."""

    makespan: int
    mean_total_start_delay: float
    mean_start_delay: float
    expected_start_delays: tuple[float, ...]
    max_expected_job_delay: float
    expected_max_start_delay: float
    worst_sampled_start_delay: int
    n_scenarios: int
    # None when execution scenarios come from an independent, possibly unbounded law.
    stability_upper_bound: int | None
    horizon_scale: int


def _integer(value, name: str, minimum: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise ValueError(f"{name} must be an integer")
    value = int(value)
    if value < minimum or value > np.iinfo(np.int64).max:
        raise ValueError(f"{name} must be between {minimum} and the int64 maximum")
    return value


def _nominal_data(problem: Problem) -> np.ndarray:
    n = _integer(problem.n_jobs, "n_jobs", minimum=1)
    _integer(problem.n_workers, "n_workers", minimum=1)
    if len(problem.jobs) != n:
        raise ValueError("n_jobs must match the number of jobs")
    nominal = []
    for j, job in enumerate(problem.jobs):
        if job.get_id() != j:
            raise ValueError("Job IDs must match list positions 0..n_jobs-1")
        nominal.append(_integer(job.get_duration(), "Nominal duration"))
    return np.array(nominal, dtype=np.int64)


def _problem_data(problem: Problem):
    nominal = _nominal_data(problem)
    supports, probabilities = [], []
    for job in problem.jobs:
        distribution = job.get_distribution()
        if not isinstance(distribution, DiscreteDistribution):
            raise ValueError("Scenario sampling requires discrete duration distributions")
        values, probs = np.asarray(distribution.values), np.asarray(distribution.probs, dtype=np.float64)
        if values.ndim != 1 or values.size == 0 or values.shape != probs.shape:
            raise ValueError("Duration supports and probabilities must be nonempty vectors of equal length")
        values = np.array([_integer(v, "Duration support value") for v in values.tolist()], dtype=np.int64)
        if np.unique(values).size != values.size:
            raise ValueError("Duration support values must be unique")
        if not np.isfinite(probs).all() or (probs < 0).any() or not np.isclose(probs.sum(), 1, rtol=0, atol=1e-12):
            raise ValueError("Duration probabilities must be finite, nonnegative, and sum to one")
        supports.append(values)
        probabilities.append(probs)
    return nominal, supports, probabilities


def _execution_scenarios(scenarios, n_jobs: int) -> np.ndarray:
    values = np.asarray(scenarios)
    if values.ndim != 2 or values.shape[0] == 0 or values.shape[1] != n_jobs:
        raise ValueError("Scenarios must have nonempty shape [R, n_jobs], with job IDs as columns")
    if values.dtype.kind not in "iu" or (values < 0).any():
        raise ValueError("Scenario durations must be nonnegative integers")
    if int(values.max()) > np.iinfo(np.int64).max:
        raise ValueError("Scenario durations exceed the int64 range")
    return values.astype(np.int64, copy=False)


def _validated_scenarios(scenarios, supports: list[np.ndarray]) -> np.ndarray:
    values = _execution_scenarios(scenarios, len(supports))
    for j, support in enumerate(supports):
        if not np.isin(values[:, j], support).all():
            raise ValueError(f"Scenario durations for job {j} are outside its declared support")
    return values.astype(np.int64, copy=False)


def validate_scenarios(problem: Problem, scenarios) -> np.ndarray:
    """Return an independent int64 copy of a valid [R, n_jobs] duration bank."""
    _, supports, _ = _problem_data(problem)
    return _validated_scenarios(scenarios, supports).copy()


def validate_execution_scenarios(problem: Problem, scenarios) -> np.ndarray:
    """Own a nonnegative int64 [R,n_jobs] bank without empirical support checks.

    Column j is job j. This validates numeric representation and nominal job
    indexing; it does not claim that samples belong to any particular law.
    No distributions are read, refitted, or used as true duration bounds.
    """
    nominal = _nominal_data(problem)
    return _execution_scenarios(scenarios, len(nominal)).copy()


def make_scenarios(
    problem: Problem,
    n_scenarios: int = 64,
    *,
    seed: int | None = None,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Sample independent job durations with a local RNG; never use global state.

    Provide a seed for a repeatable bank, or reuse a Generator for fresh banks
    from a reproducible stream. Each row is one joint duration realization.
    """
    count = _integer(n_scenarios, "n_scenarios", minimum=1)
    if seed is not None and rng is not None:
        raise ValueError("Provide either seed or rng, not both")
    if rng is not None and not isinstance(rng, np.random.Generator):
        raise TypeError("rng must be a NumPy Generator")
    _, supports, probabilities = _problem_data(problem)
    generator = np.random.default_rng(seed) if rng is None else rng
    scenarios = np.empty((count, problem.n_jobs), dtype=np.int64)
    for j, (support, probs) in enumerate(zip(supports, probabilities)):
        scenarios[:, j] = generator.choice(support, size=count, p=probs)
    return scenarios


def _schedule_data(schedule: Schedule, problem: Problem, nominal: np.ndarray, duration_maxima):
    n = problem.n_jobs
    jobs = set(range(n))
    if schedule.get_scheduled() != jobs:
        raise ValueError("Right-Shift evaluation requires a complete schedule")
    starts = np.array([_integer(schedule.get_scheduled_start_time(j), "Planned start") for j in range(n)], dtype=np.int64)
    sequences = schedule.get_execution_orders()
    flat = [j for sequence in sequences for j in sequence]
    if len(sequences) != problem.n_workers or len(flat) != n or set(flat) != jobs:
        raise ValueError("Worker sequences must contain every job exactly once")
    predecessors = [set() for _ in range(n)]
    for source, destinations in problem.graph.get_copy_of_all_edges().items():
        if source not in jobs or not set(destinations) <= jobs:
            raise ValueError("Precedence edges refer to unknown jobs")
        for destination in destinations:
            predecessors[destination].add(source)
    for worker, sequence in enumerate(sequences):
        if any(schedule.get_scheduled_worker(j) != worker for j in sequence):
            raise ValueError("Worker sequences and scheduled worker IDs disagree")
        for left, right in zip(sequence, sequence[1:]):
            predecessors[right].add(left)
    successors = [set() for _ in range(n)]
    for j, preds in enumerate(predecessors):
        for pred in preds:
            if int(starts[pred]) + int(nominal[pred]) > int(starts[j]):
                raise ValueError("Baseline violates precedence or worker non-overlap")
            successors[pred].add(j)
    degrees = [len(preds) for preds in predecessors]
    ready = deque(j for j, degree in enumerate(degrees) if degree == 0)
    order = []
    while ready:
        j = ready.popleft()
        order.append(j)
        for successor in sorted(successors[j]):
            degrees[successor] -= 1
            if degrees[successor] == 0:
                ready.append(successor)
    if len(order) != n:
        raise ValueError("Precedence and worker-order edges must form an acyclic graph")
    max_time = int(starts.max()) + sum(max(int(d), int(p)) for d, p in zip(duration_maxima, nominal))
    if max_time > np.iinfo(np.int64).max:
        raise ValueError("Schedule and duration bounds could overflow int64 times")
    reverse_edges = {j: {i: 0 for i in sorted(preds)} for j, preds in enumerate(predecessors)}
    planned = {j: (schedule.get_scheduled_worker(j), int(starts[j])) for j in range(n)}
    return starts, order, reverse_edges, planned


def evaluate_schedule(
    schedule: Schedule, scenarios: np.ndarray, *, chunk_size: int = 256
) -> ScheduleEvaluation:
    """Evaluate fixed Right-Shift execution under a supplied joint scenario bank.

    Precedence and consecutive worker edges are reconstructed from public data.
    Planned starts are lower bounds; buffers are not added a second time.
    Scenario processing is chunked, with no mutation of the schedule or bank.
    """
    chunk_size = _integer(chunk_size, "chunk_size", minimum=1)
    problem = schedule.get_problem()
    nominal, supports, _ = _problem_data(problem)
    durations = _validated_scenarios(scenarios, supports)
    maxima = [int(s.max()) for s in supports]
    excess = sum(max(0, maximum - int(p)) for maximum, p in zip(maxima, nominal))
    return _evaluate_bank(schedule, problem, nominal, durations, maxima, chunk_size, problem.n_jobs * excess)


def evaluate_execution_schedule(
    schedule: Schedule, scenarios: np.ndarray, *, chunk_size: int = 256
) -> ScheduleEvaluation:
    """Joint Right-Shift under independent execution scenarios, including zeros.

    Accept samples beyond empirical extrema without reading marginal PMFs.
    Per-column bank maxima are used ONLY for a conservative int64 time-overflow
    check, never as reward scales or true support bounds. The returned
    stability_upper_bound is None. No schedule, bank, or proxy is modified.
    """
    chunk_size = _integer(chunk_size, "chunk_size", minimum=1)
    problem = schedule.get_problem()
    nominal = _nominal_data(problem)
    durations = _execution_scenarios(scenarios, problem.n_jobs)
    maxima = durations.max(axis=0)
    return _evaluate_bank(schedule, problem, nominal, durations, maxima, chunk_size, None)


def _evaluate_bank(schedule, problem, nominal, durations, maxima, chunk_size, stability_upper_bound):
    starts, order, reverse_edges, planned = _schedule_data(schedule, problem, nominal, maxima)
    # NumPy 2 uses a 64-bit default integer on supported 64-bit platforms; the
    # reused legacy recurrence allocates its output with dtype=int.
    if np.dtype(int).itemsize != 8:
        raise ValueError("The legacy Right-Shift recurrence requires 64-bit NumPy default integers")
    identity = {j: j for j in range(problem.n_jobs)}
    job_sums = np.zeros(problem.n_jobs, dtype=np.float64)
    maximum_sum = 0.0
    worst = 0
    for begin in range(0, durations.shape[0], chunk_size):
        chunk = durations[begin:begin + chunk_size]
        actual = Schedule.calculate_new_starting_times_after_right_shift(
            order, identity, planned, reverse_edges, chunk
        )
        delays = actual - starts
        job_sums += delays.sum(axis=0, dtype=np.float64)
        scenario_maxima = delays.max(axis=1)
        maximum_sum += float(scenario_maxima.sum(dtype=np.float64))
        worst = max(worst, int(scenario_maxima.max()))
    expected = job_sums / durations.shape[0]
    total_delay = float(expected.sum())
    return ScheduleEvaluation(
        makespan=max(int(starts[j]) + int(nominal[j]) for j in range(problem.n_jobs)),
        mean_total_start_delay=total_delay,
        mean_start_delay=total_delay / problem.n_jobs,
        expected_start_delays=tuple(float(value) for value in expected),
        max_expected_job_delay=float(expected.max()),
        expected_max_start_delay=maximum_sum / durations.shape[0],
        worst_sampled_start_delay=worst,
        n_scenarios=int(durations.shape[0]),
        stability_upper_bound=stability_upper_bound,
        horizon_scale=sum(int(p) for p in nominal) + problem.n_jobs,
    )


def terminal_reward(evaluation: ScheduleEvaluation) -> float:
    """Return -(Cmax + 0.5 * mean_total_delay / (U + 1)) / H.

    U = n_jobs * sum(max(0, maximum_duration - nominal_duration)).
    H = sum(nominal_duration) + n_jobs. Reward is not clipped. For incomplete
    schedules the environment supplies zero without invoking this function.
    """
    _integer(evaluation.makespan, "makespan")
    upper = _integer(evaluation.stability_upper_bound, "stability_upper_bound")
    horizon = _integer(evaluation.horizon_scale, "horizon_scale", minimum=1)
    delay = evaluation.mean_total_start_delay
    if not isfinite(delay) or delay < 0 or delay > upper:
        raise ValueError("Mean total start delay must be finite and between zero and U")
    return -(evaluation.makespan + 0.5 * delay / (upper + 1)) / horizon


def support_independent_reward(evaluation: ScheduleEvaluation) -> float:
    """Return -(Cmax + 0.5 * Lhat / (n_jobs * H + Lhat)) / H.

    H=sum(nominal durations)+n_jobs is fixed for a problem. Transform the mean
    total delay AFTER averaging joint scenarios. This also applies to finite
    controls; stability_upper_bound is deliberately unused. The version is
    SUPPORT_INDEPENDENT_REWARD_VERSION. Return zero separately before terminal.
    """
    makespan = _integer(evaluation.makespan, "makespan")
    horizon = _integer(evaluation.horizon_scale, "horizon_scale", minimum=1)
    n_jobs = _integer(len(evaluation.expected_start_delays), "n_jobs", minimum=1)
    delay = evaluation.mean_total_start_delay
    if not isfinite(delay) or delay < 0:
        raise ValueError("Mean total start delay must be finite and nonnegative")
    secondary = delay / (n_jobs * horizon + delay)
    return -(makespan + 0.5 * secondary) / horizon
