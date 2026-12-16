"""Expand a cohort and derive stable identifiers without generating projects."""

from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
from typing import ClassVar

from rl.duration_samplers import derive_seed
from srl.cpaior.protocol import integer
from srl.cpaior.scoring import LEGACY_OBJECTIVE, TRAINING_OBJECTIVES

DEFAULT_MANIFEST = Path(__file__).resolve().parents[1] / "configs" / "cpaior" / "main.json"
LAW_IDS = ("uniform", "two_point", "lognormal", "gamma")


def manifest_settings(manifest):
    """Preserve archived identities when the objective has its legacy default."""
    settings = asdict(manifest)
    if manifest.training_objective == LEGACY_OBJECTIVE:
        settings.pop("training_objective")
    return settings


def training_checkpoints(max_history: int) -> tuple[int, ...]:
    horizon = integer(max_history, "History horizon", 1)
    checkpoints = []
    h = 1
    while h <= horizon:
        checkpoints.append(h)
        h = 2 * h + 1
    return tuple(checkpoints)


@dataclass(frozen=True)
class GraphSettings:
    n_workers: int
    start_n_node_range: tuple[int, int]
    end_n_node_range: tuple[int, int]

    def __post_init__(self):
        object.__setattr__(self, "n_workers", integer(self.n_workers, "Worker count", 1))
        for name in ("start_n_node_range", "end_n_node_range"):
            low, high = (integer(value, name, 1) for value in getattr(self, name))
            if low > high:
                raise ValueError(f"{name} must be ordered")
            object.__setattr__(self, name, (low, high))


@dataclass(frozen=True)
class CPSettings:
    refresh_interval: int = 32
    optimization_scenarios: int = 29
    workers: int = 2
    seed: int = 0
    time_limit_seconds: int = 7200

    def __post_init__(self):
        for name in ("refresh_interval", "optimization_scenarios", "workers", "time_limit_seconds"):
            object.__setattr__(self, name, integer(getattr(self, name), name, 1))
        object.__setattr__(self, "seed", integer(self.seed, "Solver seed"))

    def due(self, h, horizon):
        horizon = integer(horizon, "History horizon", 1)
        h = integer(h, "Current history", 1)
        if h > horizon:
            raise ValueError("Current history exceeds the horizon")
        return h == horizon or (h - 1) % self.refresh_interval == 0


@dataclass(frozen=True)
class AssignmentSettings:
    episode_cap: int = 500
    batch_size: int = 16
    critic_updates_per_episode: int = 4
    warmup_episodes: int = 20
    warmup_critic_updates: int = 64
    replay_max_entries: int = 5000
    replay_max_bytes: int = 512 * 1024**2
    actor_learning_rate: float = 1e-5
    critic_learning_rate: float = 1e-3
    n_candidates: int = 16
    n_fy_samples: int = 16

    def __post_init__(self):
        for name in ("episode_cap", "batch_size", "critic_updates_per_episode", "replay_max_entries",
                     "replay_max_bytes", "n_candidates", "n_fy_samples"):
            integer(getattr(self, name), name, 1)
        for name in ("warmup_episodes", "warmup_critic_updates"):
            integer(getattr(self, name), name)
        if self.episode_cap > 500 or self.batch_size > self.replay_max_entries:
            raise ValueError("Assignment SRL budgets exceed the checkpoint cap or replay capacity")


@dataclass(frozen=True)
class BufferPPOSettings:
    episode_cap: int = 500
    epochs: int = 4
    minibatch_size: int = 32
    learning_rate: float = 1e-5
    clip_range: float = 0.2
    value_coefficient: float = 0.5
    entropy_coefficient: float = 0.001
    max_grad_norm: float = 1.0
    gae_lambda: float = 0.95

    def __post_init__(self):
        for name in ("episode_cap", "epochs", "minibatch_size"):
            integer(getattr(self, name), name, 1)
        if self.episode_cap > 500:
            raise ValueError("Buffer PPO episodes exceed the checkpoint cap")
        for name in ("learning_rate", "clip_range", "value_coefficient", "entropy_coefficient",
                     "max_grad_norm", "gae_lambda"):
            value = getattr(self, name)
            if isinstance(value, bool) or not math.isfinite(value) or value < 0:
                raise ValueError(f"Invalid Buffer PPO {name}")
        if not (self.learning_rate > 0 and 0 < self.clip_range < 1
                and self.max_grad_norm > 0 and self.gae_lambda <= 1):
            raise ValueError("Invalid Buffer PPO optimization settings")


@dataclass(frozen=True)
class GraphSpec:
    master_seed: int
    split: str
    productive_size: int
    graph_index: int
    settings: GraphSettings

    def seed_for(self, purpose: str, *labels) -> int:
        return derive_seed(self.master_seed, self.split, self.productive_size, self.graph_index, purpose, *labels)

    @property
    def graph_id(self) -> str:
        return f"graph-{self.seed_for('graph-id'):016x}"


@dataclass(frozen=True)
class CaseSpec:
    graph: GraphSpec
    law_id: str

    @property
    def case_id(self) -> str:
        return f"case-{self.seed_for('case-id'):016x}"

    def series_id(self, replicate: int) -> str:
        index = integer(replicate, "Replicate index")
        return f"series-{self.seed_for('series-id', index):016x}"

    def seed_for(self, purpose: str, *labels) -> int:
        return self.graph.seed_for(purpose, self.law_id, *labels)


def _sizes(mapping):
    sizes = {}
    for key, value in mapping.items():
        size = integer(int(key) if isinstance(key, str) else key, "Productive size", 1)
        if size in sizes:
            raise ValueError("Duplicate productive size")
        sizes[size] = value
    return sizes


@dataclass(frozen=True)
class CohortManifest:
    checkpoint_rule: ClassVar[str] = "pow2_minus_one"
    split: str
    seed: int
    graphs_by_size: tuple[tuple[int, int], ...]
    graph_settings_by_size: tuple[tuple[int, GraphSettings], ...]
    laws: tuple[str, ...]
    max_history: int
    reward_scenarios: int
    held_out_scenarios: int
    cp: CPSettings = CPSettings()
    assignment_srl: AssignmentSettings = AssignmentSettings()
    buffer_ppo: BufferPPOSettings = BufferPPOSettings()
    training_objective: str = LEGACY_OBJECTIVE

    def __post_init__(self):
        if self.training_objective not in TRAINING_OBJECTIVES:
            raise ValueError("Unsupported training objective")

    @classmethod
    def from_dict(cls, data):
        if data["schema_version"] != 1 or data["checkpoint_rule"] != cls.checkpoint_rule:
            raise ValueError("Unsupported manifest version or checkpoint rule")
        counts = _sizes(data["graphs_by_size"])
        settings = _sizes(data["graph_settings_by_size"])
        if not counts or counts.keys() != settings.keys():
            raise ValueError("Supply graph counts and settings for the same productive sizes")
        laws = tuple(data["laws"])
        if not laws or len(set(laws)) != len(laws) or any(law not in LAW_IDS for law in laws):
            raise ValueError("Supply unique supported duration laws")
        split = data["split"]
        if not isinstance(split, str) or not split:
            raise ValueError("Supply a split name")
        return cls(
            split,
            integer(data["seed"], "Master seed"),
            tuple((size, integer(counts[size], "Graph count", 1)) for size in sorted(counts)),
            tuple((size, GraphSettings(**settings[size])) for size in sorted(settings)),
            laws,
            integer(data["max_history"], "History horizon", 1),
            integer(data["reward_scenarios"], "Reward scenario count", 1),
            integer(data["held_out_scenarios"], "Held-out scenario count", 1),
            CPSettings(**data.get("cp", {})),
            AssignmentSettings(**data.get("assignment_srl", {})),
            BufferPPOSettings(**data.get("buffer_ppo", {})),
            data.get("training_objective", LEGACY_OBJECTIVE),
        )

    @property
    def checkpoints(self) -> tuple[int, ...]:
        return training_checkpoints(self.max_history)

    def graphs(self) -> tuple[GraphSpec, ...]:
        settings = dict(self.graph_settings_by_size)
        return tuple(GraphSpec(self.seed, self.split, size, index, settings[size])
                     for size, count in self.graphs_by_size for index in range(count))

    def cases(self) -> tuple[CaseSpec, ...]:
        return tuple(CaseSpec(graph, law) for graph in self.graphs() for law in self.laws)


class CheckpointManifest(CohortManifest):
    checkpoint_rule = "powers_of_two"

    @property
    def checkpoints(self) -> tuple[int, ...]:
        return tuple(1 << k for k in range(self.max_history.bit_length()))


def load_manifest(path: str | Path = DEFAULT_MANIFEST) -> CohortManifest:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    manifest_type = CheckpointManifest if data["checkpoint_rule"] == CheckpointManifest.checkpoint_rule else CohortManifest
    return manifest_type.from_dict(data)
