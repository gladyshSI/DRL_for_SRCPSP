"""Compare paired estimates of mean start delay on the saved toy problem."""

import argparse
from graphlib import TopologicalSorter
from itertools import combinations, product
from math import prod
from pathlib import Path
from time import perf_counter

import numpy as np

from lib.schedule import Schedule
from rl.rewards import make_scenarios


SAMPLE_SIZES = (16, 32, 64)
TIE_TOLERANCE = 1e-12
TOY_SOLUTION = Path(__file__).resolve().parents[1] / "data" / "toy_solutions" / "sol_toy1.json"


def buffer_layouts(base):
    problem = base.get_problem()
    predecessors = base._execution_predecessors()
    order = tuple(TopologicalSorter(predecessors).static_order())
    nominal = [job.get_duration() for job in problem.jobs]
    worker_order = base.get_execution_orders()
    makespan = base.get_makespan()
    starts = [0] * problem.n_jobs

    def enumerate_starts(index):
        if index == len(order):
            if max(start + duration for start, duration in zip(starts, nominal)) == makespan:
                yield tuple(starts)
            return
        job_id = order[index]
        parents = predecessors[job_id]
        first_start = max((starts[p] + nominal[p] for p in parents), default=0)
        if parents:
            possible_starts = range(first_start, makespan - nominal[job_id] + 1)
        else:
            possible_starts = (base.get_scheduled_start_time(job_id),)
        for start in possible_starts:
            starts[job_id] = start
            yield from enumerate_starts(index + 1)

    layouts = []
    for planned in enumerate_starts(0):
        schedule = Schedule(problem)
        for job_id in order:
            schedule.schedule_job(base.get_scheduled_worker(job_id), job_id, planned[job_id])
        if schedule.get_execution_orders() != worker_order:
            raise ValueError("Buffer placement changed the worker order")
        execution = schedule._execution_predecessors()
        if any(set(parents) != schedule._reverse_edges.get(j, {}).keys() for j, parents in execution.items()):
            raise ValueError("The CDF bounds and execution must use the same graph")
        layouts.append(schedule)
    return layouts


def scenario_delays(schedule, scenarios):
    durations = schedule._validate_duration_scenarios(scenarios)
    graph = schedule._execution_predecessors()
    order = list(TopologicalSorter(graph).static_order())
    actual = schedule._execution_starts(durations, graph, order)
    planned = np.array([schedule.get_scheduled_start_time(j) for j in range(actual.shape[1])])
    return actual - planned


def mc_objective(schedule, scenarios):
    return float(scenario_delays(schedule, scenarios).mean())


def hybrid_objective(schedule, scenarios):
    delays = schedule.estimate_expected_start_delays_cdf_mc(scenarios)
    return float(np.mean(list(delays.values())))


def clipped_mc_objective(schedule, scenarios):
    delays = scenario_delays(schedule, scenarios).mean(axis=0)
    bounds = schedule.calculate_expected_start_delay_bounds()
    lower, upper = zip(*(bounds[j] for j in range(delays.size)))
    return float(np.clip(delays, lower, upper).mean())


def exact_objectives(layouts, problem):
    supports = [
        [(value, prob) for value, prob in job.get_distribution().to_tuples() if prob > 0]
        for job in problem.jobs
    ]
    joint = list(product(*supports))
    durations = np.array([[value for value, _ in scenario] for scenario in joint])
    weights = np.array([prod(prob for _, prob in scenario) for scenario in joint])
    values = [scenario_delays(schedule, durations).mean(axis=1) @ weights for schedule in layouts]
    return np.array(values), len(joint)


def compare_estimates(layouts, problem, sample_size, repeats, rng, pair_indices, true_gaps):
    estimators = {"MC": mc_objective, "CDF+MC": hybrid_objective, "clipped MC": clipped_mc_objective}
    gaps = {name: np.empty((repeats, true_gaps.size)) for name in estimators}
    seconds = dict.fromkeys(estimators, 0.0)
    sampling_seconds = 0.0
    for repeat in range(repeats):
        start = perf_counter()
        scenarios = make_scenarios(problem, sample_size, rng=rng)
        sampling_seconds += perf_counter() - start
        for name, estimate in estimators.items():
            start = perf_counter()
            values = np.array([estimate(schedule, scenarios) for schedule in layouts])
            seconds[name] += perf_counter() - start
            gaps[name][repeat] = values[pair_indices[0]] - values[pair_indices[1]]

    exact_ties = np.abs(true_gaps) <= TIE_TOLERANCE
    for name, estimated_gaps in gaps.items():
        errors = estimated_gaps - true_gaps
        predicted_ties = np.abs(estimated_gaps) <= TIE_TOLERANCE
        correct = (~predicted_ties) & (np.sign(estimated_gaps) == np.sign(true_gaps))
        accuracy = correct[:, ~exact_ties].mean()
        tie_rate = predicted_ties[:, exact_ties].mean()
        # Each pair needs two complete evaluations. A layout's result is shared across pairs.
        ms_per_pair = 2_000 * seconds[name] / (repeats * len(layouts))
        print(f"{sample_size:3}  {name:10}  {np.abs(errors).mean():.6f}  "
              f"{np.sqrt(np.square(errors).mean()):.6f}  {accuracy:7.2%}  "
              f"{tie_rate:7.2%}  {ms_per_pair:8.3f}")
    print(f"     Shared scenario generation: {1_000 * sampling_seconds / repeats:.3f} ms per repeat")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=1729)
    parser.add_argument("--repeats", type=int, default=512)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    rng = np.random.default_rng(args.seed)
    base = Schedule.read_from_file(TOY_SOLUTION)
    problem = base.get_problem()
    start = perf_counter()
    layouts = buffer_layouts(base)
    layout_seconds = perf_counter() - start
    start = perf_counter()
    exact, scenario_count = exact_objectives(layouts, problem)
    oracle_seconds = perf_counter() - start
    pair_indices = np.array(list(combinations(range(len(layouts)), 2))).T
    true_gaps = exact[pair_indices[0]] - exact[pair_indices[1]]
    ties = np.count_nonzero(np.abs(true_gaps) <= TIE_TOLERANCE)
    print(f"Seed {args.seed}, {args.repeats} repeats, J = mean start delay")
    print(f"{len(layouts)} layouts, {true_gaps.size} pairs ({ties} exact ties), "
          f"{scenario_count} exhaustive scenarios per layout")
    print(f"Layout preparation: {layout_seconds:.3f} s, exact J calculation: {oracle_seconds:.3f} s")
    print("  N  Method      Gap MAE   Gap RMSE  Correct   Tie hit   ms/pair")
    for sample_size in SAMPLE_SIZES:
        compare_estimates(layouts, problem, sample_size, args.repeats, rng, pair_indices, true_gaps)


if __name__ == "__main__":
    main()
