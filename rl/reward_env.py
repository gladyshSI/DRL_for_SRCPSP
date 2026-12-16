"""Add terminal rewards without changing the construction environment API."""

import numpy as np
import torch

from lib.problem import Problem
from lib.schedule import Schedule
from rl.rewards import (
    _integer,
    evaluate_schedule,
    make_scenarios,
    terminal_reward,
    validate_scenarios,
)
from rl.scheduling_env import SchedulingEnv


class RewardSchedulingEnv:
    """Wrap SchedulingEnv with zero intermediate and makespan-first final rewards.

    step(action, buffers=None) returns (next_graph, reward, done, info).
    Terminal info['evaluation'] is a frozen ScheduleEvaluation. reset() samples
    a fresh bank from a local seeded stream unless a fixed bank is supplied.
    """

    def __init__(self, n_scenarios: int = 64, seed: int = 0, chunk_size: int = 256):
        self.n_scenarios = _integer(n_scenarios, "n_scenarios", minimum=1)
        self.chunk_size = _integer(chunk_size, "chunk_size", minimum=1)
        self._rng = np.random.default_rng(seed)
        self._env = SchedulingEnv()
        self._scenarios: np.ndarray | None = None

    @property
    def schedule(self) -> Schedule:
        return self._env.schedule

    @property
    def scenarios(self) -> np.ndarray:
        """Return an independent copy of this episode's duration bank."""
        if self._scenarios is None:
            raise RuntimeError("Call reset(problem) before accessing scenarios")
        return self._scenarios.copy()

    def reset(self, problem: Problem, *, scenarios: np.ndarray | None = None):
        env = SchedulingEnv()
        graph = env.reset(problem)
        bank = (
            make_scenarios(problem, self.n_scenarios, rng=self._rng)
            if scenarios is None else validate_scenarios(problem, scenarios)
        )
        self._env, self._scenarios = env, bank
        return graph

    def step(self, action: torch.Tensor, buffers: torch.Tensor | None = None):
        graph, done, info = self._env.step(action, buffers=buffers)
        reward = 0.0
        if done:
            evaluation = evaluate_schedule(self._env.schedule, self._scenarios, chunk_size=self.chunk_size)
            reward = terminal_reward(evaluation)
            info = {**info, "evaluation": evaluation}
        return graph, reward, done, info
