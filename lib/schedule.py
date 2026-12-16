import copy
import json
import math
from collections import defaultdict, deque
from graphlib import TopologicalSorter
from itertools import repeat, starmap

from lib.graph import PrecedenceGraph
from lib.job import Job
from lib.problem import Problem
from lib.distribution import Distribution, DiscreteDistribution, max_of_discr_distributions

import numpy as np
import pandas as pd
import numpy.typing as npt
import typing as tt
from tqdm import tqdm
import multiprocessing as mp
import time
import plotly.express as px
import plotly.graph_objects as go


class Schedule:
    def __init__(self, problem: Problem) -> None:
        self._problem = copy.deepcopy(problem)
        self._w_exec_seq: tt.List[tt.List[int]] = [[] for _ in
                                                   range(self._problem.n_workers)]  # worker_id: [job_id] SORTED BY TIME
        self._w_st_times: tt.List[tt.List[int]] = [[] for _ in range(
            self._problem.n_workers)]  # worker_id: [starting time] SORTED BY TIME
        self._scheduled: tt.Set[int] = set()  # {ids of scheduled job}
        self._candidates: tt.Set[
            int] = self._problem.graph.get_start_ids()  # jobs that can be scheduled on the next step
        self._j_schedule = defaultdict(tt.Tuple[int, int])  # job_id -> (worker_id, start_time)
        self._edges = dict()  # job_id -> successor_id -> time_lag
        self._reverse_edges = dict()  # job_id -> predecessor_id -> time_lag

        for fr_id, to_ids in self._problem.graph.get_copy_of_all_edges().items():
            self._edges[fr_id] = dict()
            for to_id in to_ids:
                self._edges[fr_id][to_id] = 0
                self._reverse_edges[to_id] = dict()
                self._reverse_edges[to_id][fr_id] = 0

    def clear(self) -> None:
        self._w_exec_seq = [[] for _ in range(self._problem.n_workers)]
        self._w_st_times = [[] for _ in range(self._problem.n_workers)]
        self._scheduled.clear()
        self._candidates = self._problem.graph.get_start_ids()
        self._j_schedule.clear()
        self._edges.clear()
        self._reverse_edges.clear()

        for fr_id, to_ids in self._problem.graph.get_copy_of_all_edges().items():
            self._edges[fr_id] = dict()
            for to_id in to_ids:
                self._edges[fr_id][to_id] = 0
                self._reverse_edges[to_id] = dict()
                self._reverse_edges[to_id][fr_id] = 0

    def nearest_left_and_right_job_ids(self, worker_id: int, time_to_sch: int) -> (int | None, int | None):
        idx = np.searchsorted(self._w_st_times[worker_id], time_to_sch)
        left_job_id = self._w_exec_seq[worker_id][idx - 1] if idx - 1 >= 0 else None
        if idx < len(self._w_exec_seq[worker_id]):
            if self._w_st_times[worker_id][idx] == time_to_sch:
                idx_right = np.searchsorted(self._w_st_times[worker_id], time_to_sch, side='right')
                right_job_id = self._w_exec_seq[worker_id][idx_right] if idx_right < len(
                    self._w_exec_seq[worker_id]) else None
            else:
                right_job_id = self._w_exec_seq[worker_id][idx]
        else:
            right_job_id = None
        return left_job_id, right_job_id

    def check_is_there_space(self, worker_id: int, time_to_sch: int, duration: int) -> bool:
        """Returns False if there is free space < duration in the schedule starting from time_to_sch."""
        # _w_st_times[worker_id][idx-1] <= time_to_sch < _w_st_times[worker_id][idx-1]
        idx = np.searchsorted(self._w_st_times[worker_id], time_to_sch, side='right')
        left_job_id = self._w_exec_seq[worker_id][idx - 1] if idx - 1 >= 0 else None
        left_st_time = self._w_st_times[worker_id][idx - 1] if left_job_id else 0
        left_duration = self._problem.jobs[left_job_id].get_duration() if left_job_id else 0
        right_job_id = self._w_exec_seq[worker_id][idx] if idx < len(self._w_exec_seq[worker_id]) else None
        right_st_time = self._w_st_times[worker_id][idx] if right_job_id else None
        return (left_st_time + left_duration <= time_to_sch and
                (not right_st_time or time_to_sch + duration <= right_st_time))

    def check_precedence_relationships(self, job_id: int, time_to_sch: int) -> bool:
        duration = self._problem.jobs[job_id].get_duration()
        end_time = time_to_sch + duration
        for suc_id in self._problem.graph.get_all_successors(job_id):
            if suc_id in self._scheduled and self._j_schedule[suc_id][1] < end_time:
                return False
        for pred_id in self._problem.graph.get_all_predecessors(job_id):
            pred_duration = self._problem.jobs[pred_id].get_duration()
            if pred_id in self._scheduled and self._j_schedule[pred_id][1] + pred_duration > time_to_sch:
                return False
        return True

    def get_first_possible_st_t(self, worker_id: int, job_id: int) -> int:
        left_neighbor_id = self._w_exec_seq[worker_id][-1] if len(self._w_exec_seq[worker_id]) > 0 else None
        predecessors = self._problem.graph.get_predecessors(job_id)
        if left_neighbor_id:
            predecessors.add(left_neighbor_id)
        max_end_time = 0
        for pred_id in predecessors:
            if pred_id in self._scheduled:
                pred_st_time = self._j_schedule[pred_id][1]
                pred_duration = self._problem.jobs[pred_id].get_duration()
                max_end_time = max(pred_st_time + pred_duration, max_end_time)
        return max_end_time

    def schedule_job(self, worker_id: int, job_id: int, start_time: int | None = None):
        """Schedules job, if start_time = None, we schedule job at the end to the first possible time + time_lag"""
        if worker_id >= self._problem.n_workers or worker_id < 0:
            raise ValueError(f'Worker id {worker_id} out of range [0 - {self._problem.n_workers}]')
        if job_id >= self._problem.n_jobs or job_id < 0:
            raise ValueError(f'Job id {job_id} out of range [0 - {self._problem.n_jobs}]')
        if job_id not in self._candidates:
            raise ValueError(f'Task id {job_id} not in the candidates set: {self._candidates}')
        if start_time is not None and not self.check_is_there_space(worker_id, start_time,
                                                                    self._problem.jobs[job_id].get_duration()):
            raise ValueError(
                f'There is no space between tasks {self.nearest_left_and_right_job_ids(worker_id, start_time)}')
        if start_time is not None and not self.check_precedence_relationships(job_id, start_time):
            raise ValueError(f'There is precedence relationship error while scheduling {job_id}')

        # UPDATE: self._scheduled:
        self._scheduled.add(job_id)
        # UPDATE: self._w_exec_seq:    # worker_id: [job_id] SORTED BY TIME
        # UPDATE: self._w_st_times:    # worker_id: [starting time] SORTED BY TIME
        if start_time is not None:
            idx_to_insert = np.searchsorted(self._w_st_times[worker_id], start_time, side='right')
            self._w_st_times[worker_id].insert(idx_to_insert, start_time)
            self._w_exec_seq[worker_id].insert(idx_to_insert, job_id)
        else:
            start_time = self.get_first_possible_st_t(worker_id, job_id)
            self._w_st_times[worker_id].append(start_time)
            self._w_exec_seq[worker_id].append(job_id)
        # UPDATE: self._candidates:    # jobs that can be scheduled on the next step
        self._candidates.remove(job_id)
        for suc_id in self._problem.graph.get_successors(job_id):
            if self._problem.graph.get_predecessors(suc_id) <= self._scheduled:
                self._candidates.add(suc_id)
        # UPDATE: self._j_schedule:    # job_id -> (worker_id, start_time)
        self._j_schedule[job_id] = (worker_id, start_time)
        # UPDATE: self._edges:         # job_id -> successor_id -> time_lag
        # UPDATE: self._reverse_edges  # job_id -> predecessor_id -> time_lag
        # - update time lags for graph predecessors and successors:
        if start_time is not None:
            left_neighbor_id, right_neighbor_id = self.nearest_left_and_right_job_ids(worker_id, start_time)
        else:
            left_neighbor_id = self._w_exec_seq[worker_id][-2] if len(self._w_exec_seq[worker_id]) > 1 else None
            right_neighbor_id = None
        predecessors = self._problem.graph.get_predecessors(job_id)
        if left_neighbor_id:
            predecessors.add(left_neighbor_id)
        for pred_id in predecessors:
            if pred_id in self._scheduled:
                pred_start_time = self._j_schedule[pred_id][1]
                pred_duration = self._problem.jobs[pred_id].get_duration()
                time_lag = start_time - (pred_start_time + pred_duration)
                if pred_id not in self._edges.keys():
                    self._edges[pred_id] = dict()
                self._edges[pred_id][job_id] = time_lag
                if job_id not in self._reverse_edges.keys():
                    self._reverse_edges[job_id] = dict()
                self._reverse_edges[job_id][pred_id] = time_lag
        # - add right neighbor_id:
        if start_time and right_neighbor_id:
            duration = self._problem.jobs[job_id].get_duration()
            right_st_time = self._j_schedule[right_neighbor_id][1]
            time_lag = right_st_time - (start_time + duration)
            if job_id not in self._edges.keys():
                self._edges[job_id] = dict()
            self._edges[job_id][right_neighbor_id] = time_lag
            if right_neighbor_id not in self._reverse_edges.keys():
                self._reverse_edges[right_neighbor_id] = dict()
            self._reverse_edges[right_neighbor_id][job_id] = time_lag

    def get_problem(self):
        return copy.deepcopy(self._problem)

    def get_scheduled(self):
        return copy.deepcopy(self._scheduled)

    def get_candidates(self):
        return copy.deepcopy(self._candidates)

    def get_execution_orders(self):
        return copy.deepcopy(self._w_exec_seq)

    def get_scheduled_worker(self, job_id: int) -> None | int:
        return None if job_id not in self._scheduled else self._j_schedule[job_id][0]

    def get_scheduled_start_time(self, job_id: int) -> None | int:
        return None if job_id not in self._scheduled else self._j_schedule[job_id][1]

    def get_scheduled_end_time(self, job_id: int) -> None | int:
        return None if job_id not in self._scheduled else self._j_schedule[job_id][1] + self._problem.jobs[job_id].get_duration()

    def get_first_jobs(self) -> tt.Set[int]:
        return set([w_sch[0] for w_sch in self._w_exec_seq if len(w_sch) > 0])

    def get_last_jobs(self) -> tt.Set[int]:
        return set([w_sch[-1] for w_sch in self._w_exec_seq if len(w_sch) > 0])

    def get_makespan(self):
        return np.max([self._w_st_times[i][-1] + self._problem.jobs[self._w_exec_seq[i][-1]].get_duration()
                       for i in range(len(self._w_st_times)) if len(self._w_st_times[i]) > 0] + [0])

    def topological_sort(self, reverse: bool = False) -> tt.List[int]:
        graph = self._problem.graph
        start_nodes = graph.get_start_ids()
        working_subset_of_jobs = self._scheduled
        edges = self._edges
        reverse_edges = self._reverse_edges

        order = list(start_nodes.intersection(working_subset_of_jobs))
        considered = start_nodes
        candidates = set()
        for i in order:
            candidates = candidates.union(set(edges[i].keys()).intersection(working_subset_of_jobs))
        while candidates:
            for c in candidates:
                if set(reverse_edges[c].keys() & working_subset_of_jobs) <= considered:
                    order.append(c)
                    considered.add(c)
                    candidates.remove(c)
                    new_candidates = set() if c not in edges.keys() else set(edges[c].keys())
                    candidates = candidates.union(new_candidates.intersection(working_subset_of_jobs))
                    break
        return order if not reverse else list(reversed(order))

    def calculate_exact_overlap_distributions(self, error_value: float = 1e-6) -> tt.Dict[int, Distribution]:
        end_times_distribution = dict()  # task_id -> Distribution
        overlap_distributions = dict()  # task_id -> Distribution

        order = self.topological_sort()
        for j in order:
            scheduled_start_time = self._j_schedule[j][1]
            predecessors_dict = dict() if j not in self._reverse_edges.keys() else self._reverse_edges[j]
            pred_delta_distributions = [DiscreteDistribution(values=np.array([0]), probs=np.array([1.]))]
            for pred, time_lag in predecessors_dict.items():
                # scheduled_pred_end_time = self._j_schedule[pred][1] + self._problem.jobs[pred].get_duration()
                delta_dist = end_times_distribution[pred].shift(-scheduled_start_time)
                pred_delta_distributions.append(delta_dist)

            overlap_distributions[j] = max_of_discr_distributions(pred_delta_distributions)
            overlap_distributions[j].normalize(epsilon=error_value)

            duration_distribution = self._problem.jobs[j].get_distribution()
            end_times_distribution[j] = scheduled_start_time + overlap_distributions[j] + duration_distribution

        return overlap_distributions

    def calculate_expected_start_delay_bounds(self) -> dict[int, tuple[float, float]]:
        """Return job IDs mapped to (lower, upper) mean delay bounds in time units.

        Assumes independent discrete job durations, integer time, and fixed
        planned starts and worker order. Each job waits for all predecessors.
        """
        predecessors = {
            job_id: tuple(sorted(self._reverse_edges.get(job_id, {}).keys() & self._scheduled))
            for job_id in sorted(self._scheduled)
        }
        return self._calculate_start_delay_cdf_bounds(predecessors)

    def _calculate_start_delay_cdf_bounds(self, predecessors):
        bounds = {}
        finish_cdfs = {}
        random_sources = {}

        for job_id in TopologicalSorter(predecessors).static_order():
            planned_start = self._j_schedule[job_id][1]
            sources = set()
            shared_source = False
            start_points = {planned_start}
            for pred_id in predecessors[job_id]:
                pred_sources = random_sources[pred_id]
                shared_source |= not sources.isdisjoint(pred_sources)
                sources.update(pred_sources)
                finish_points, _ = finish_cdfs[pred_id]
                start_points.update(finish_points[finish_points > planned_start])

            start_times = np.array(sorted(start_points))
            start_lower = np.ones(start_times.size)
            start_upper = np.ones(start_times.size)
            for pred_id in predecessors[job_id]:
                finish_times, finish_cdf = finish_cdfs[pred_id]
                # Column zero represents times before the first finish event.
                indices = np.searchsorted(finish_times, start_times, side='right')
                start_lower *= finish_cdf[0, indices]
                if shared_source:
                    np.minimum(start_upper, finish_cdf[1, indices], out=start_upper)
                else:
                    start_upper *= finish_cdf[1, indices]

            widths = np.diff(start_times)
            bounds[job_id] = (
                float((1.0 - start_upper[:-1]) @ widths),
                float((1.0 - start_lower[:-1]) @ widths),
            )

            duration = self._problem.jobs[job_id].get_distribution()
            positive = duration.probs > 0.0
            duration_values = duration.values[positive]
            duration_probs = duration.probs[positive]
            if duration_values.size > 1:
                sources.add(job_id)
            random_sources[job_id] = sources

            # Each start CDF jump contributes a shifted jump for every duration.
            lower_jumps = np.diff(start_lower, prepend=0.0)
            upper_jumps = np.diff(start_upper, prepend=0.0)
            jumps = [
                (int(time), lower, upper)
                for time, lower, upper in zip(start_times, lower_jumps, upper_jumps)
                if lower != 0.0 or upper != 0.0
            ]
            finish_jumps = defaultdict(lambda: [0.0, 0.0])
            for value, probability in zip(duration_values.tolist(), duration_probs):
                for time, lower, upper in jumps:
                    mass = finish_jumps[time + value]
                    mass[0] += probability * lower
                    mass[1] += probability * upper

            finish_times = sorted(finish_jumps)
            finish_cdf = np.cumsum([finish_jumps[time] for time in finish_times], axis=0).T
            # The final point includes the whole support. Pin it to remove roundoff.
            np.clip(finish_cdf, 0.0, 1.0, out=finish_cdf)
            np.maximum(finish_cdf[1], finish_cdf[0], out=finish_cdf[1])
            finish_cdf[:, -1] = 1.0
            finish_cdfs[job_id] = (np.array(finish_times), np.pad(finish_cdf, ((0, 0), (1, 0))))

        return bounds

    def _execution_predecessors(self) -> dict[int, dict[int, int]]:
        predecessors = {
            job_id: dict.fromkeys(sorted(self._problem.graph.get_predecessors(job_id)), 0)
            for job_id in sorted(self._scheduled)
        }
        for sequence in self._w_exec_seq:
            for before, after in zip(sequence, sequence[1:]):
                predecessors[after][before] = 0
        return predecessors

    def _simplify_execution_graph(self, predecessors):
        expected_finishes = {
            job_id: self._j_schedule[job_id][1] + self._problem.jobs[job_id].get_distribution().e()
            for job_id in predecessors
        }
        simplified = {}
        for job_id, parents in predecessors.items():
            simplified[job_id] = {}
            if parents:
                parent = max(parents, key=lambda p: (expected_finishes[p], -p))
                simplified[job_id][parent] = 0
        return simplified

    def _validate_duration_scenarios(self, scenarios: npt.ArrayLike) -> npt.NDArray[np.int64]:
        durations = np.asarray(scenarios)
        if durations.ndim != 2 or durations.shape[0] == 0 or durations.shape[1] != self._problem.n_jobs:
            raise ValueError("Expected a nonempty duration matrix with one column per job ID")
        if durations.dtype.kind not in "iu" or np.any(durations < 0):
            raise ValueError("Scenario durations must be nonnegative integers")
        if durations.size and int(durations.max()) > np.iinfo(np.int64).max:
            raise ValueError("Scenario durations exceed the int64 range")
        if self._scheduled:
            latest_start = max(int(self._j_schedule[job_id][1]) for job_id in self._scheduled)
            maxima = durations.max(axis=0)
            latest_finish = latest_start + sum(int(maxima[job_id]) for job_id in self._scheduled)
            if latest_finish > np.iinfo(int).max:
                raise ValueError("Scenario execution could overflow integer times")
        return durations.astype(np.int64, copy=False)

    def _execution_starts(self, durations, predecessors, order):
        return self.calculate_new_starting_times_after_right_shift(
            order, {job_id: job_id for job_id in order}, self._j_schedule, predecessors, durations,
        )

    def estimate_expected_start_delays_cdf_mc(self, scenarios: npt.ArrayLike) -> dict[int, float]:
        """Estimate scheduled jobs' mean start delays in time units.

        Each scenario row gives integer durations in job-ID column order.
        Sample the rows from the independent duration PMFs used for the CDF.
        """
        durations = self._validate_duration_scenarios(scenarios)
        full_graph = self._execution_predecessors()
        order = list(TopologicalSorter(full_graph).static_order())
        simple_graph = self._simplify_execution_graph(full_graph)
        simple_bounds = self._calculate_start_delay_cdf_bounds(simple_graph)
        full_starts = self._execution_starts(durations, full_graph, order)
        simple_starts = self._execution_starts(durations, simple_graph, order)
        # Both delays subtract the same planned start, which cancels in the difference.
        corrections = (full_starts[:, order] - simple_starts[:, order]).mean(axis=0)
        return {
            job_id: simple_bounds[job_id][0] + float(correction)
            for job_id, correction in zip(order, corrections)
        }

    def calculate_exact_end_time_distributions(self, error_value: float = 1e-6) -> tt.Dict[int, Distribution]:
        overlaps = self.calculate_exact_overlap_distributions(error_value)
        end_t_distributions = dict()
        for i, overlap_distribution in overlaps.items():
            scheduled_st_t = self.get_scheduled_start_time(i)
            dur_distribution = self._problem.jobs[i].get_distribution()
            end_t_distributions[i] = scheduled_st_t + overlap_distribution + dur_distribution
        return end_t_distributions

    @staticmethod
    def calculate_new_starting_times_after_right_shift(order: tt.List[int],
                                                       sch_j_to_id: tt.Dict[int, int],
                                                       j_schedule: tt.DefaultDict,
                                                       reverse_edges: tt.Dict[int, tt.Dict[int, int]],
                                                       new_durations: npt.NDArray,
                                                       *, actual_starts: npt.NDArray | None = None) -> npt.NDArray:
        new_sts = np.empty(new_durations.shape, dtype=int) if actual_starts is None else actual_starts
        for j_id in order:
            # Do not intersect with self._scheduled since we suppose that job can be scheduled
            # only if all its predecessors are already scheduled
            predecessors_list = [] if j_id not in reverse_edges.keys() else (
                [sch_j_to_id[p] for p in reverse_edges[j_id].keys()])
            pred_ets = new_sts[:, predecessors_list] + new_durations[:, predecessors_list]
            new_sts[:, j_id] = np.max(pred_ets, axis=1, initial=j_schedule[j_id][1])  # We Don't move to the left
        return new_sts

    @staticmethod
    def calculate_ovp_distr_from_samples(ovp_s: npt.NDArray, j_id: int, error_value: float = 1e-6) -> tt.Tuple[int, DiscreteDistribution]:
        num_points = ovp_s.size
        values, counts = np.unique(ovp_s, return_counts=True)
        ovp_distribution = DiscreteDistribution(values=values, probs=counts / num_points)
        ovp_distribution.normalize(epsilon=error_value)
        return j_id, ovp_distribution

    def estimate_discr_overlap_distributions_by_monte_carlo(self, num_points: int, error_value=1e-6) -> tt.Dict[
        int, DiscreteDistribution]:
        t0 = time.time()

        id_to_sch_j = []
        sch_j_to_id = {}
        for i, j_id in enumerate(self._scheduled):
            id_to_sch_j.append(j_id)
            sch_j_to_id[j_id] = i

        scheduled_start_times = np.array([self._j_schedule[j_id][1] for j_id in id_to_sch_j])
        new_durations = np.empty(shape=(len(id_to_sch_j), num_points), dtype=np.uint8)
        for i, j_id in enumerate(id_to_sch_j):
            new_durations[i] = self._problem.jobs[j_id]._distribution.generate(num_points)
        order = self.topological_sort()

        t1 = time.time()
        print(f'new durations generation: {t1 - t0}')
        overlaps = self.calculate_new_starting_times_after_right_shift(order,
                                                                       sch_j_to_id,
                                                                       self._j_schedule,
                                                                       self._reverse_edges,
                                                                       new_durations.T)
        overlaps = np.maximum(0, overlaps - scheduled_start_times)  # Calculate overlaps
        t2 = time.time()
        print(f"overlaps computation: {t2 - t1}")
        print(f"total time: {t2 - t0}")
        overlap_distributions: tt.Dict[int, DiscreteDistribution] = dict()

        args = [(overlaps[:, sch_j_to_id[j_id]], j_id) for j_id in self._scheduled]
        for j_id, d in starmap(self.calculate_ovp_distr_from_samples, args):
            overlap_distributions[j_id] = d

        return overlap_distributions

    def is_complete(self) -> bool:
        return True if len(self._candidates) == 0 else False

    def to_pandas(self):
        df = pd.DataFrame(columns=['Task', 'Start', 'Finish', 'Resource'])
        for j, (w, st) in self._j_schedule.items():
            duration = self._problem.jobs[j].get_duration()
            df.loc[-1] = [j, st, st + duration, w]
            df.index = df.index + 1
            df = df.sort_index()
        return df

    def to_dict(self):
        return {'problem': self._problem.to_dict(),
                'j_schedule': [(j, w, st) for j, (w, st) in self._j_schedule.items()]}

    @classmethod
    def from_dict(cls, data: dict):
        problem = Problem.from_dict(data['problem'])
        sch = cls(problem=problem)
        for j, w, st in data['j_schedule']:
            sch.schedule_job(worker_id=w, job_id=j, start_time=st)
        return sch

    def save_to_file(self, path_to_file: str):
        class NumpyEncoder(json.JSONEncoder):
            def default(self, o):
                if isinstance(o, np.integer):
                    return int(o)
                if isinstance(o, np.floating):
                    return float(o)
                if isinstance(o, np.ndarray):
                    return o.tolist()
                return super().default(o)

        with open(path_to_file, "w") as f:
            json.dump(self.to_dict(), f, cls=NumpyEncoder)

    @classmethod
    def read_from_file(cls, path_to_file: str):
        with open(path_to_file, "r") as f:
            data = json.load(f)

        return cls.from_dict(data)

def draw_schedule(schedule: Schedule, colors=None) -> None:
    df = schedule.to_pandas().copy()
    # Ensure numeric types
    df["Start"] = pd.to_numeric(df["Start"])
    df["Finish"] = pd.to_numeric(df["Finish"])
    # Duration
    df["delta"] = df["Finish"] - df["Start"]
    # Color mapping
    if colors is None:
        n_tasks = df["Task"].nunique()
        colors = {task: i / max(1, n_tasks - 1) for i, task in enumerate(sorted(df["Task"].unique()))}
    df["Color"] = df["Task"].map(colors)
    # Build figure
    fig = go.Figure()
    for _, row in df.iterrows():
        fig.add_trace(go.Bar(
            x=[row["delta"]],  # width of bar
            y=[row["Resource"]],  # resource on y-axis
            base=row["Start"],  # bar starts at "Start"
            orientation="h",  # horizontal bars
            text=str(int(row["Task"])),  # label with Task
            marker=dict(
                color=row["Color"],
                colorscale=[(0, "green"), (0.5, "yellow"), (1, "red")],
                cmin=0,
                cmax=1
            ),
            hovertemplate=(
                f"Task: {row['Task']}<br>"
                f"Resource: {row['Resource']}<br>"
                f"Start: {row['Start']}<br>"
                f"Finish: {row['Finish']}<br>"
                f"Duration: {row['delta']}<extra></extra>"
            ),
        ))
    # Layout
    fig.update_layout(
        barmode="stack",
        xaxis=dict(title="Time", type="linear"),
        yaxis=dict(title="Resource", autorange="reversed"),
        title="Schedule Gantt Chart",
        showlegend=False,
        bargap=0.2,
        height=400 + 30 * df["Resource"].nunique()
    )
    fig.show()


def sch_top_sort_from_st_id(sch: Schedule, start_id: int, reverse: bool = False) -> tt.List[int]:
    edges = sch._reverse_edges if reverse else sch._edges
    scheduled = sch.get_scheduled()

    if start_id not in edges:
        return [start_id]

    order = []
    visited = set()
    stack = [(start_id, False)]  # (node, processed)

    while stack:
        v, processed = stack.pop()
        if processed:
            order.append(v)
            continue
        if v in visited:
            continue
        visited.add(v)
        stack.append((v, True))  # push again to append after children
        for next_v in edges.get(v, {}):
            if next_v not in visited and next_v in scheduled:
                stack.append((next_v, False))

    return order[::-1]


def get_max_possible_right_shift(schedule: Schedule, job_id: int) -> int:
    lag = math.inf
    st_t = schedule.get_scheduled_start_time(job_id)
    dur = schedule.get_problem().jobs[job_id].get_duration()
    w_id = schedule.get_scheduled_worker(job_id)
    next_id = schedule.get_execution_orders()[w_id].index(job_id) + 1
    if next_id < len(schedule.get_execution_orders()[w_id]):
        next_job = schedule.get_execution_orders()[w_id][next_id]
        lag = schedule.get_scheduled_start_time(next_job) - st_t - dur

    for successor in schedule.get_problem().graph.get_successors(job_id):
        lag = min(lag, schedule.get_scheduled_start_time(successor) - st_t - dur)
    return lag


def sensitivity_test(sch: Schedule, job_id: int, shift: float) -> list[float]:
    """
    Move the subset of the scheduled jobs to right (shift > 0) or left (shift < 0) and return the list of all start_time deviations.
    If job has not been scheduled, its deviation is always 0

    :param sch:
    :param job_id:
    :param shift:
    :return:
    """
    deviations = [0. for _ in range(sch.get_problem().n_jobs)]
    if job_id not in sch.get_scheduled() or shift == 0.:
        return deviations
    if job_id >= len(deviations):
        raise ValueError(f"Job {job_id} greater than the number of jobs")
    deviations[job_id] = shift
    reverse = False if shift > 0. else True
    alpha = -1 if reverse else 0
    rev_edges = sch._edges if reverse else sch._reverse_edges
    order = sch_top_sort_from_st_id(sch, job_id, reverse)

    for i, j_id in enumerate(order[1:]):
        ids_to_check = set(order[:i+1]) & set(rev_edges.get(j_id, {}))
        pushes = [0.] + [deviations[id] - alpha * rev_edges[j_id][id] for id in ids_to_check]
        dev = max(pushes) if not reverse else min(pushes)
        deviations[j_id] = dev
    return deviations


def get_exact_left_shift_overlap_distributions(sch: Schedule, error_value: float = 1e-6) -> tt.Dict[int, Distribution]:
    """
    We fix the completion times of the last scheduled jobs, and if its duration increase,
    we move predecessors to the left.

    :return:
    """
    start_times_distribution_norm = dict()  # task_id -> Distribution
    overlap_distributions = dict()  # task_id -> Distribution
    problem = sch.get_problem()
    scheduled = sch.get_scheduled()
    zero_dist = DiscreteDistribution(values=np.array([0]), probs=np.array([1.]))
    order = sch.topological_sort(reverse=True)
    for j in order:
        dur = problem.jobs[j].get_duration()
        successors_dict = {k: v for k, v in sch._edges.get(j, {}).items() if k in scheduled}
        suc_delta_distributions = [zero_dist]
        for suc, time_lag in successors_dict.items():
            delta_dist = start_times_distribution_norm[suc].shift(-time_lag)
            suc_delta_distributions.append(delta_dist)
        overlap_distributions[j] = max_of_discr_distributions(suc_delta_distributions)
        overlap_distributions[j].normalize(epsilon=error_value)

        duration_distribution_norm = sch._problem.jobs[j].get_distribution().shift(-dur)
        start_times_distribution_norm[j] = overlap_distributions[j].max_with(zero_dist) + duration_distribution_norm
    return overlap_distributions
