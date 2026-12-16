"""Run a pretrained construction and stochastic evaluation directly in PyCharm."""

from dataclasses import asdict
import json
from pathlib import Path

import torch

from srl.construct_srl_schedule import _demo_problem, construct_schedule
from lib.problem import Problem
from rl.actor import DEFAULT_CHECKPOINT, PROJECT_ROOT, load_pretrained_bundle
from rl.rewards import ScheduleEvaluation, evaluate_schedule, make_scenarios, terminal_reward


def main(
    checkpoint: str | Path = DEFAULT_CHECKPOINT,
    problem: str | Path | None = None,
    device: str | torch.device = "cpu",
    n_scenarios: int = 512,
    seed: int = 0,
    chunk_size: int = 256,
) -> tuple[ScheduleEvaluation, float]:
    """Print evaluation/reward and return both; all settings are function arguments.

    problem=None uses the existing deterministic four-job demo. Supply a
    serialized uncertain Problem JSON for a nonzero stochastic stability term.
    Relative checkpoint and problem paths resolve from the project root.
    """
    if problem is None:
        instance = _demo_problem()
    else:
        path = Path(problem)
        instance = Problem.read_from_file(str(path if path.is_absolute() else PROJECT_ROOT / path))
    actor, buffers = load_pretrained_bundle(checkpoint, device=device)
    schedule = construct_schedule(instance, actor, buffers)
    scenarios = make_scenarios(instance, n_scenarios, seed=seed)
    evaluation = evaluate_schedule(schedule, scenarios, chunk_size=chunk_size)
    reward = terminal_reward(evaluation)
    print(json.dumps({"evaluation": asdict(evaluation), "reward": reward, "scenario_seed": seed}, indent=2))
    return evaluation, reward


if __name__ == "__main__":
    main(checkpoint=DEFAULT_CHECKPOINT, problem=None, device="cpu", n_scenarios=512, seed=0)
