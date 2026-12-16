"""Terminal rewards from hidden execution, with calibration-only actor graphs."""

import numpy as np
import torch

from lib.schedule import Schedule
from rl.rewards import (
    SUPPORT_INDEPENDENT_REWARD_VERSION,
    _integer,
    evaluate_execution_schedule,
    support_independent_reward,
    validate_execution_scenarios,
)
from rl.scheduling_env import SchedulingEnv
from rl.objectives import ObjectiveConfig
from rl.stochastic_instances import HiddenScenarioSource, ObservableInstance


class HiddenRewardSchedulingEnv:
    """Construct from observed.problem and evaluate a separate execution bank.

    Automatic reward draws advance per instance on successful resets. Validation
    and test default to fixed draw index 0. Supply an explicit draw_index for
    paired comparisons/resume, or scenarios for an owned fixed external bank.
    Hidden source parameters and realizations never enter returned actor graphs.
    """

    reward_version = SUPPORT_INDEPENDENT_REWARD_VERSION

    def __init__(self, n_scenarios: int = 64, chunk_size: int = 256, objective=None):
        self.objective = ObjectiveConfig.parse(objective)
        self.reward_version = self.objective.version
        self.n_scenarios = _integer(n_scenarios, "n_scenarios", minimum=1)
        self.chunk_size = _integer(chunk_size, "chunk_size", minimum=1)
        self._env = SchedulingEnv()
        self._scenarios: np.ndarray | None = None
        self._next_reward_draw: dict[str, int] = {}
        self._stream: str | None = None
        self._draw_index: int | None = None

    @property
    def schedule(self) -> Schedule:
        return self._env.schedule

    def graph_state(self, observed: ObservableInstance, *, makespan_cap: int | None = None):
        """Observable-only snapshot; execution banks and source never enter it."""
        return self._env.graph_state(observed, makespan_cap=makespan_cap)

    @property
    def scenarios(self) -> np.ndarray:
        """Runner-only snapshot; do not include execution samples in model inputs."""
        if self._scenarios is None:
            raise RuntimeError("Call reset(observed, source) before accessing scenarios")
        return self._scenarios.copy()

    def reset(
        self,
        observed: ObservableInstance,
        source: HiddenScenarioSource,
        *,
        stream: str = "reward",
        draw_index: int | None = None,
        scenarios: np.ndarray | None = None,
    ):
        if not isinstance(observed, ObservableInstance) or not isinstance(source, HiddenScenarioSource):
            raise TypeError("reset requires an ObservableInstance and HiddenScenarioSource")
        if observed.instance_id != source.instance_id:
            raise ValueError("Observation and hidden source must belong to the same instance")
        if stream not in ("reward", "validation", "test"):
            raise ValueError("Execution stream must be reward, validation, or test")
        if draw_index is not None:
            draw_index = _integer(draw_index, "draw_index")
        if scenarios is not None and draw_index is not None:
            raise ValueError("An external scenario bank has no hidden-source draw_index")
        problem = observed.problem
        if tuple(job.get_duration() for job in problem.jobs) != source.sampler.nominal_durations:
            raise ValueError("Observation and hidden source nominal job columns disagree")
        auto_reward = scenarios is None and stream == "reward" and draw_index is None
        if scenarios is None:
            index = (self._next_reward_draw.get(observed.instance_id, 0) if stream == "reward" else 0)
            if draw_index is not None:
                index = draw_index
            bank = source.sample_execution(self.n_scenarios, stream=stream, draw_index=index)
        else:
            index = None
            bank = scenarios
        bank = validate_execution_scenarios(problem, bank)
        env = SchedulingEnv()
        graph = env.reset(problem)
        # A failed reset leaves the episode and automatic reward counter intact.
        bank.flags.writeable = False
        self._env, self._scenarios = env, bank
        self._stream = stream if scenarios is None else "provided"
        self._draw_index = index
        if auto_reward:
            self._next_reward_draw[observed.instance_id] = index + 1
        return graph

    def step(self, action: torch.Tensor, buffers: torch.Tensor | None = None):
        """Return (next_graph, reward, done, info); only terminal rewards are nonzero."""
        graph, done, info = self._env.step(action, buffers=buffers)
        reward = 0.0
        if done:
            evaluation = evaluate_execution_schedule(self._env.schedule, self._scenarios, chunk_size=self.chunk_size)
            reward = self.objective.reward(evaluation)
            info = {**info, "evaluation": evaluation, "reward_version": self.reward_version,
                    "scenario_stream": self._stream, "scenario_draw_index": self._draw_index}
        return graph, reward, done, info
