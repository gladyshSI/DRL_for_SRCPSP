"""Construction-only scheduling environment; no model or reward is required."""

from collections import deque
from copy import deepcopy
from numbers import Integral

import torch
from torch_geometric.data import Data

from experiments.use_coaml_model_for_sch import (
    get_j_id_node_id_relationship,
    partial_sch_to_cropped_data_with_com_node,
    schedule_edges,
)
from lib.distribution import DiscreteDistribution
from lib.problem import Problem
from lib.schedule import Schedule


class SchedulingEnv:
    """Apply matchings to a baseline schedule using legacy COAML semantics.

    reset(problem) returns the current legacy actor graph (a CPU PyG Data).
    step(action, buffers=None) returns (next_graph, done, info), with None as
    the terminal graph. This construction interface does not compute rewards.

    action is binary [P], aligned with the latest graph.edges_eval_index.
    buffers is an optional binary [P] vector of already-thresholded buffer
    values in that same order; it defaults to zero. Future frozen-model raw
    predictions must be converted with (prediction > 0.5) by the caller.
    Actions and buffers may be on CPU or GPU. Returned observations and the
    schedule property are independent snapshots, safe to inspect or modify.

    Supports dense job IDs 0..n_jobs-1, a DAG with sole source 0, and finite,
    nonnegative integer durations/discrete supports. Degenerate problems with
    zero longest-path normalization are rejected before legacy graph building.
    """

    def __init__(self, *, ticks_per_unit: int = 1):
        if type(ticks_per_unit) is not int or ticks_per_unit < 1:
            raise ValueError("ticks_per_unit must be a positive integer")
        self._ticks_per_unit = ticks_per_unit
        self._schedule: Schedule | None = None
        self._graph: Data | None = None

    @property
    def schedule(self) -> Schedule:
        """Return an independent snapshot of the current partial schedule."""
        if self._schedule is None:
            raise RuntimeError("Call reset(problem) before accessing the schedule")
        return deepcopy(self._schedule)

    def graph_state(self, observed, *, makespan_cap: int | None = None):
        """Return an owned actor/full-critic snapshot without changing step/reset.

        The observable instance supplies calibration history only. Terminal
        snapshots retain the full critic graph and have actor=None.
        """
        if self._schedule is None:
            raise RuntimeError("Call reset(problem) before accessing graph state")
        from rl.graph_state import build_graph_state

        return build_graph_state(observed, self._schedule, actor_graph=self._graph, makespan_cap=makespan_cap)

    def reset(self, problem: Problem) -> Data:
        """Start an episode with source job 0 scheduled on worker 0 at time 0."""
        self._validate_problem(problem)
        schedule = Schedule(problem)
        schedule.schedule_job(worker_id=0, job_id=0, start_time=0)
        self._check_feasibility(schedule)
        graph = self._observe(schedule)
        self._schedule, self._graph = schedule, graph
        return graph.clone()

    def step(
        self, action: torch.Tensor, buffers: torch.Tensor | None = None
    ) -> tuple[Data | None, bool, dict]:
        """Validate and apply one matching without changing state on failure.

        info contains scheduled_count, selected_count, and assignments as
        (worker_id, job_id, buffer_value) tuples in ascending worker order.
        IDLE workers retain their machine tails; no physical clock is advanced.
        """
        if self._schedule is None:
            raise RuntimeError("Call reset(problem) before step()")
        if self._graph is None:
            raise RuntimeError("Episode is complete; call reset(problem) before step()")

        pairs = self._graph.edges_eval_index
        count = pairs.shape[1]
        self._validate_binary_vector(action, count, "action")
        selected = torch.nonzero(action.detach().cpu(), as_tuple=False).flatten()
        if selected.numel() == 0:
            raise ValueError("An action must schedule at least one job")
        if buffers is None:
            buffers = torch.zeros(count, dtype=torch.long)
        self._validate_binary_vector(buffers, count, "buffers")
        buffers = buffers.detach().cpu()

        # Decode EVERYTHING against the same pre-transition node mapping.
        schedule = self._schedule
        problem = schedule.get_problem()
        machine_shift = problem.n_jobs - len(schedule.get_scheduled())
        _, node_to_job = get_j_id_node_id_relationship(schedule)
        candidates = schedule.get_candidates()
        assignments = []
        for edge in selected.tolist():
            machine_node, candidate_node = pairs[:, edge].tolist()
            worker = machine_node - machine_shift
            job = node_to_job.get(candidate_node)
            if not 0 <= worker < problem.n_workers or job not in candidates:
                raise ValueError("Selected edge does not identify a current worker/candidate pair")
            assignments.append((worker, job, int(buffers[edge].item())))
        if len({w for w, _, _ in assignments}) != len(assignments):
            raise ValueError("A matching may assign each worker at most once")
        if len({j for _, j, _ in assignments}) != len(assignments):
            raise ValueError("A matching may assign each job at most once")
        assignments.sort()

        # Commit only after scheduling, feasibility checks, and graph building
        # succeed, so a rejected transition cannot leave a partial mutation.
        updated = deepcopy(schedule)
        schedule_edges(
            updated,
            [(machine_shift + w, j, b*self._ticks_per_unit) for w, j, b in assignments],
            machine_node_shift=machine_shift,
        )
        self._check_feasibility(updated)
        scheduled_count = len(updated.get_scheduled())
        if scheduled_count != len(schedule.get_scheduled()) + len(assignments):
            raise RuntimeError("Transition did not schedule every selected job exactly once")
        done = scheduled_count == problem.n_jobs
        graph = None if done else self._observe(updated)
        self._schedule, self._graph = updated, graph
        return (
            None if graph is None else graph.clone(),
            done,
            {"scheduled_count": scheduled_count, "selected_count": len(assignments),
             "assignments": assignments},
        )

    @staticmethod
    def _validate_binary_vector(vector: torch.Tensor, count: int, name: str) -> None:
        if not isinstance(vector, torch.Tensor):
            raise TypeError(f"{name} must be a tensor")
        if vector.ndim != 1 or vector.numel() != count:
            raise ValueError(f"{name} must have shape [{count}]")
        if vector.is_complex() or not ((vector == 0) | (vector == 1)).all().item():
            raise ValueError(f"{name} must contain only binary values 0 and 1")

    def _observe(self, schedule: Schedule) -> Data:
        if not schedule.get_candidates():
            raise RuntimeError("No ready candidates remain while some jobs are unscheduled")
        if self._ticks_per_unit == 1:
            return partial_sch_to_cropped_data_with_com_node(schedule)
        return partial_sch_to_cropped_data_with_com_node(schedule, ticks_per_unit=self._ticks_per_unit)

    @staticmethod
    def _check_feasibility(schedule: Schedule) -> None:
        """Check public schedule data independently of legacy feasibility helpers."""
        problem = schedule.get_problem()
        scheduled = schedule.get_scheduled()
        for job in scheduled:
            if schedule.get_scheduled_start_time(job) < 0:
                raise RuntimeError("Scheduled jobs must have nonnegative start times")
            for predecessor in problem.graph.get_predecessors(job):
                if predecessor not in scheduled:
                    raise RuntimeError("A scheduled job has an unscheduled predecessor")
                if schedule.get_scheduled_end_time(predecessor) > schedule.get_scheduled_start_time(job):
                    raise RuntimeError("Schedule violates precedence constraints")
        for sequence in schedule.get_execution_orders():
            for left, right in zip(sequence, sequence[1:]):
                if schedule.get_scheduled_end_time(left) > schedule.get_scheduled_start_time(right):
                    raise RuntimeError("Schedule contains overlapping jobs on a worker")

    @staticmethod
    def _validate_problem(problem: Problem) -> None:
        if not isinstance(problem.n_workers, Integral) or problem.n_workers < 1:
            raise ValueError("A problem must have at least one worker")
        if not isinstance(problem.n_jobs, Integral) or problem.n_jobs < 2:
            raise ValueError("At least two jobs are required by the legacy graph representation")
        if len(problem.jobs) != problem.n_jobs:
            raise ValueError("n_jobs must match the number of jobs")
        for index, job in enumerate(problem.jobs):
            if job.get_id() != index:
                raise ValueError("Job IDs must match their positions, 0..n_jobs-1")
            duration = job.get_duration()
            if not isinstance(duration, Integral) or duration < 0:
                raise ValueError("Nominal durations must be nonnegative integers")
            distribution = job.get_distribution()
            if not isinstance(distribution, DiscreteDistribution) or not all(
                isinstance(v, Integral) and v >= 0 for v in distribution.values.tolist()
            ):
                raise ValueError("Duration supports must contain nonnegative integers")

        graph = problem.graph
        if graph.get_all_ids() != set(range(problem.n_jobs)):
            raise ValueError("The precedence graph must contain exactly the problem's job IDs")
        indegree = {j: len(graph.get_predecessors(j)) for j in range(problem.n_jobs)}
        ready = deque(j for j, degree in indegree.items() if degree == 0)
        if set(ready) != {0}:
            raise ValueError("The precedence graph must have source job 0 as its sole source")
        distances = [0] * problem.n_jobs
        visited = 0
        while ready:
            job = ready.popleft()
            visited += 1
            for successor in graph.get_successors(job):
                distances[successor] = max(
                    distances[successor], distances[job] + problem.jobs[job].get_duration()
                )
                indegree[successor] -= 1
                if indegree[successor] == 0:
                    ready.append(successor)
        if visited != problem.n_jobs:
            raise ValueError("The precedence graph must be acyclic")
        if max(distances) <= 0:
            raise ValueError("Legacy graph features require a positive longest-path normalization")
