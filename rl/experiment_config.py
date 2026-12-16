"""Versioned, scheduler-independent settings for paired SRL experiments."""

from dataclasses import asdict, dataclass, field
import hashlib
import json
from pathlib import Path
import re

from rl.graph_dataset import PROJECT_ROOT
from rl.instance_dataset import _project_path
from rl.objectives import ObjectiveConfig
from rl.trainer import TrainingConfig, TrainingDataset, _int


EXPERIMENT_VERSION = "paired-srl-experiment-v1"
DEFAULT_CONFIG = "srl/configs/cluster_pilot.json"


def json_copy(value):
    return json.loads(json.dumps(value, sort_keys=True, allow_nan=False))


@dataclass(frozen=True)
class ExperimentConfig:
    name: str = "normal_exponential_pilot"
    dataset_manifest_path: str = "data/structured_rl/stochastic_instances_v2/instance_manifest.json"
    checkpoint_path: str = "checkpoints/SimpleLinkValuePredictor_Coaml.pth"
    job_counts: tuple = (32, 62)
    seeds: tuple = (0,)
    buffer_modes: tuple = ("pretrained", "zero")
    episodes: int = 200
    train_instances_per_size: int | None = 4
    validation_instances_per_size: int | None = 2
    max_cached_instances: int = 8
    checkpoint_every: int = 25
    device: str = "cuda:0"
    torch_threads: int = 4
    interop_threads: int | None = 1
    training: dict = field(default_factory=dict)
    evaluation_instances_per_size: int | None = 2
    validation_scenarios: int = 512
    test_scenarios: int = 4096
    evaluation_draw_index: int = 0
    bootstrap_samples: int = 1000
    objective: dict | None = None
    evaluation_device: str | None = None
    buffer_threshold: float = 0.5
    diagnostic_instances_per_size: int = 0
    diagnostic_repetitions: int = 20
    ranking_gate_path: str | None = None
    training_overrides: dict = field(default_factory=dict)

    def __post_init__(self):
        if not isinstance(self.name, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,79}", self.name):
            raise ValueError("Experiment name must be a short filename-safe identifier")
        for name in ("job_counts", "seeds", "buffer_modes"):
            values = tuple(getattr(self, name))
            if not values or len(set(values)) != len(values):
                raise ValueError(f"{name} must be nonempty and distinct")
            object.__setattr__(self, name, values)
        for size in self.job_counts:
            _int(size, "job count", 2)
        for seed in self.seeds:
            _int(seed, "seed")
        if any(mode not in ("pretrained", "zero") for mode in self.buffer_modes):
            raise ValueError("Unknown buffer mode")
        for name in ("episodes", "max_cached_instances", "checkpoint_every", "torch_threads",
                     "validation_scenarios", "test_scenarios", "bootstrap_samples"):
            _int(getattr(self, name), name, 1)
        for name in ("train_instances_per_size", "validation_instances_per_size",
                     "evaluation_instances_per_size", "interop_threads"):
            if getattr(self, name) is not None:
                _int(getattr(self, name), name, 1)
        _int(self.evaluation_draw_index, "evaluation_draw_index")
        _int(self.diagnostic_instances_per_size, "diagnostic_instances_per_size")
        _int(self.diagnostic_repetitions, "diagnostic_repetitions", 1)
        objective = ObjectiveConfig.parse(self.objective)
        if self.objective is not None:
            object.__setattr__(self, "objective", objective.to_dict())
        import math
        if isinstance(self.buffer_threshold, bool) or not isinstance(self.buffer_threshold, (int, float)) or not math.isfinite(self.buffer_threshold):
            raise ValueError("buffer_threshold must be finite and numeric")
        if self.evaluation_device is not None:
            import torch
            torch.device(self.evaluation_device)
        if self.ranking_gate_path is not None and (not isinstance(self.ranking_gate_path, str) or not self.ranking_gate_path):
            raise ValueError("ranking_gate_path must be a nonempty path")
        settings = json_copy(self.training)
        if not isinstance(settings, dict) or {"seed", "device", "objective", "evaluation_device"} & set(settings):
            raise ValueError("training must be a settings object; seed/device have dedicated fields")
        object.__setattr__(self, "training", settings)
        overrides = json_copy(self.training_overrides)
        if (not isinstance(overrides, dict) or set(overrides)-{"scratch", "coaml"}
                or any(not isinstance(v, dict) or set(v)-{"actor_learning_rate", "temperature"}
                       for v in overrides.values())):
            raise ValueError("training_overrides supports only per-initialization actor LR and temperature")
        object.__setattr__(self, "training_overrides", overrides)
        for init in ("scratch", "coaml"):
            self.training_config(self.seeds[0], init)

    def training_config(self, seed, init_mode=None):
        settings = {**self.training, **self.training_overrides.get(init_mode, {})}
        return TrainingConfig(seed=seed, device=self.device, objective=self.objective,
                              evaluation_device=self.evaluation_device, **settings)

    @property
    def objective_config(self):
        return ObjectiveConfig.parse(self.objective)

    def to_dict(self):
        values = asdict(self)
        # Preserve the original pilot's canonical configuration/hash.
        defaults = {"objective": None, "evaluation_device": None, "buffer_threshold": 0.5,
                    "diagnostic_instances_per_size": 0, "diagnostic_repetitions": 20,
                    "ranking_gate_path": None, "training_overrides": {}}
        for key, value in defaults.items():
            if values[key] == value:
                values.pop(key)
        return json_copy(values)

    @property
    def sha256(self):
        return hashlib.sha256(json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":")).encode()).hexdigest()

    @property
    def directory(self):
        return Path("data/structured_rl/experiments") / f"{self.name}_{self.sha256[:12]}"

    @property
    def tasks(self):
        tasks = []
        for buffer_mode in self.buffer_modes:
            for seed in self.seeds:
                for init_mode in ("scratch", "coaml"):
                    tasks.append({"index": len(tasks), "init_mode": init_mode, "buffer_mode": buffer_mode,
                                  "seed": seed, "trial_id": f"{init_mode}_{buffer_mode}_seed{seed}"})
        return tuple(tasks)

    def dataset(self, root):
        return TrainingDataset(self.dataset_manifest_path, job_counts=self.job_counts,
                               train_instances_per_size=self.train_instances_per_size,
                               validation_instances_per_size=self.validation_instances_per_size,
                                diagnostic_instances_per_size=self.diagnostic_instances_per_size,
                               max_cached_instances=self.max_cached_instances, project_root=root)


def load_experiment_config(path=DEFAULT_CONFIG, *, project_root=PROJECT_ROOT):
    root = Path(project_root).resolve()
    payload = json.loads(_project_path(path, root).read_bytes())
    if not isinstance(payload, dict) or payload.pop("schema_version", None) != 1:
        raise ValueError("Unsupported experiment configuration schema")
    try:
        return ExperimentConfig(**payload)
    except TypeError as error:
        raise ValueError(f"Invalid experiment settings: {error}") from error


def experiment_plan(config, *, project_root=PROJECT_ROOT):
    root = Path(project_root).resolve()
    data = config.dataset(root)
    source = _project_path(config.checkpoint_path, root)
    if not source.is_file():
        raise FileNotFoundError(source)
    return {"version": EXPERIMENT_VERSION, "stage": "dry_run_no_training", "config": config.to_dict(),
            "config_sha256": config.sha256, "directory": config.directory.as_posix(),
            "checkpoint_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
            "dataset": data.metadata(), "tasks": list(config.tasks), "task_count": len(config.tasks)}
