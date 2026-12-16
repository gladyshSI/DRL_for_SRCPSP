"""One objective definition shared by collection, selection and comparison."""

from dataclasses import asdict, dataclass
import math

from rl.rewards import SUPPORT_INDEPENDENT_REWARD_VERSION, support_independent_reward

WEIGHTED_OBJECTIVE_VERSION = "weighted-makespan-mean-start-delay-v1"


@dataclass(frozen=True)
class ObjectiveConfig:
    # Existing configurations retain their original objective.
    kind: str = "legacy"
    alpha: float = 1.0
    reward_scale: float = 100.0

    def __post_init__(self):
        if self.kind not in ("legacy", "weighted_sum"):
            raise ValueError("objective.kind must be legacy or weighted_sum")
        for name in ("alpha", "reward_scale"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (float, int)) or not math.isfinite(value):
                raise ValueError(f"objective.{name} must be finite and numeric")
            if value < 0 or (name == "reward_scale" and value == 0):
                raise ValueError(f"Invalid objective.{name}")
            object.__setattr__(self, name, float(value))

    @classmethod
    def parse(cls, value=None):
        if isinstance(value, cls):
            return value
        if value is None:
            return cls()
        if not isinstance(value, dict):
            raise ValueError("objective must be a settings object")
        try:
            return cls(**value)
        except TypeError as error:
            raise ValueError(f"Invalid objective settings: {error}") from error

    @property
    def weighted(self):
        return self.kind == "weighted_sum"

    @property
    def version(self):
        return WEIGHTED_OBJECTIVE_VERSION if self.weighted else SUPPORT_INDEPENDENT_REWARD_VERSION

    def to_dict(self):
        return asdict(self)

    def value(self, evaluation):
        makespan, delay = float(evaluation.makespan), float(evaluation.mean_start_delay)
        if not math.isfinite(makespan) or not math.isfinite(delay) or min(makespan, delay) < 0:
            raise ValueError("Objective requires finite nonnegative makespan and mean start delay")
        result = makespan + self.alpha * delay
        if not math.isfinite(result):
            raise ValueError("Weighted objective overflow")
        return result

    def reward(self, evaluation):
        return -self.value(evaluation) / self.reward_scale if self.weighted else support_independent_reward(evaluation)

    def selection_key(self, records):
        if not records:
            raise ValueError("Cannot select a policy without validation records")
        if self.weighted:
            return (sum(row["objective_value"] for row in records) / len(records),)
        return (sum(row["evaluation"]["makespan"] for row in records),
                sum(row["normalized_delay"] for row in records) / len(records))
