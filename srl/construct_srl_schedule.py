"""Construct one schedule with the pretrained SRL actor/buffer bundle."""

import json
from pathlib import Path
from typing import Protocol

import torch

from lib.distribution import DiscreteDistribution
from lib.graph import PrecedenceGraph
from lib.job import Job
from lib.problem import Problem
from lib.schedule import Schedule
from rl.actor import DEFAULT_CHECKPOINT, PROJECT_ROOT, StructuredActor, load_pretrained_bundle
from rl.matching_adapter import solve_progress_matching
from rl.scheduling_env import SchedulingEnv


class BufferPolicy(Protocol):
    def predict(self, graph) -> torch.Tensor: ...


@torch.no_grad()
def construct_schedule(
    problem: Problem, actor: StructuredActor, buffer_policy: BufferPolicy, *, trace=None, ticks_per_unit=1,
    on_assignments=None,
) -> Schedule:
    """Decode the actor deterministically with pretrained or zero binary buffers.

    Preserve the actor's previous training/evaluation mode. The environment
    validates every transition and completes within n_jobs - 1 steps.
    """
    env = SchedulingEnv(ticks_per_unit=ticks_per_unit)
    graph = env.reset(problem)
    was_training = actor.training
    actor.eval()
    try:
        done = False
        while not done:
            src, dst = graph.edges_eval_index
            theta = actor.edge_scores(graph)
            buffers = buffer_policy.predict(graph)
            action = solve_progress_matching(src, dst, theta)
            if trace is not None:
                trace(graph, theta, buffers, action)
            graph, done, info = env.step(action, buffers=buffers)
            if on_assignments is not None:
                on_assignments(info["assignments"])
        return env.schedule
    finally:
        actor.train(was_training)


def _demo_problem() -> Problem:
    durations = (1, 3, 2, 1)
    return Problem(
        n_workers=2,
        n_jobs=4,
        graph=PrecedenceGraph.set_from_edges_list([(0, 1), (0, 2), (1, 3), (2, 3)]),
        jobs=[Job(j, d, DiscreteDistribution.set_uniform(d, d)) for j, d in enumerate(durations)],
    )


def main(
    checkpoint: str | Path = DEFAULT_CHECKPOINT,
    problem: str | Path | None = None,
    device: str | torch.device = "cpu",
) -> Schedule:
    """Construct and print a schedule, returning it for inspection in PyCharm.

    checkpoint: Model checkpoint path; relative paths use the project root.
    problem: Serialized Problem JSON path, or None for the four-job demo.
    device: PyTorch device, for example "cpu" or "cuda".
    """
    if problem is None:
        problem_instance = _demo_problem()
    else:
        path = Path(problem)
        if not path.is_absolute():
            path = PROJECT_ROOT / path
        problem_instance = Problem.read_from_file(str(path))
    actor, buffer_policy = load_pretrained_bundle(checkpoint, device=device)
    schedule = construct_schedule(problem_instance, actor, buffer_policy)
    print(json.dumps({
        "model_config": actor.model.config,
        "scheduled_count": len(schedule.get_scheduled()),
        "makespan": int(schedule.get_makespan()),
        "execution_orders": schedule.get_execution_orders(),
        "starting_times": {j: int(schedule.get_scheduled_start_time(j)) for j in sorted(schedule.get_scheduled())},
    }, indent=2))
    return schedule


if __name__ == "__main__":
    main(
        checkpoint=DEFAULT_CHECKPOINT,
        problem=None,
        device="cpu",
    )
