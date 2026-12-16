"""Protocol, immutable publication, and runner-only provenance."""

from dataclasses import asdict, dataclass, replace
import hashlib
import json
import re
from pathlib import Path

from rl.graph_dataset import PROJECT_ROOT
from rl.training_checkpoint import _atomic_new, _digest, _environment, _implementations, _tree
from srl.stage_b_common import peak_rss_bytes, save_csv
from srl.large_scale_coaml import VERSION


DEFAULT_CONFIG = "srl/configs/large_scale_coaml/main.json"
NAMESPACE = "data/structured_rl/large_scale_coaml"
ARMS = {"A": ("sparse", False), "B": ("dense", False),
        "C": ("sparse", True), "D": ("dense", True)}


def digest_json(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def file_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def publish_json(path, value):
    path = Path(path)
    payload = (json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()
    if path.exists():
        if path.read_bytes() != payload:
            raise FileExistsError(f"Immutable artifact differs: {path}")
        return path
    return _atomic_new(path, lambda p: p.write_bytes(payload))


def publish_tensors(path, payload):
    import torch
    value = _tree(payload)
    envelope = {"version": VERSION, "sha256": _digest(value), "payload": value}
    path = Path(path)
    if path.exists():
        if _digest(read_tensors(path)) != envelope["sha256"]:
            raise FileExistsError(path)
        return path
    # Avoid the C++ zip writer's path handling; evaluation basenames also stay
    # short enough for Windows installations without extended-path support.
    def write(destination):
        with destination.open("wb") as handle:
            torch.save(envelope, handle)
    return _atomic_new(path, write)


def read_tensors(path):
    import torch
    envelope = torch.load(path, map_location="cpu", weights_only=True)
    if envelope["version"] != VERSION or envelope["sha256"] != _digest(envelope["payload"]):
        raise ValueError(f"Checkpoint/shard integrity failure: {path}")
    return envelope["payload"]


def implementations():
    return {**_implementations(), **{p.relative_to(PROJECT_ROOT).as_posix(): file_hash(p)
            for p in sorted((PROJECT_ROOT/"srl/large_scale_coaml").glob("*.py"))}}


@dataclass(frozen=True)
class Config:
    name: str = "coaml_200_dense_balanced_v1"
    dataset_seed: int = 20261103
    source_manifest: str = "data/structured_rl/stochastic_instances_v2/instance_manifest.json"
    checkpoint: str = "checkpoints/SimpleLinkValuePredictor_Coaml.pth"
    seeds: tuple = (0, 1, 2)
    arms: tuple = ("A", "B", "C", "D")
    train_per_size: int = 100
    validation_per_size: int = 32
    test_per_size: int = 32
    episodes: int = 2000
    train_scenarios: int = 256
    bank_scenarios: int = 512
    validation_scenarios: int = 1024
    test_scenarios: int = 4096
    replay_warmup_projects: int = 200
    critic_warmup_updates: int = 1000
    critic_updates_per_episode: int = 32
    actor_update_every: int = 2
    batch_size: int = 16
    replay_max_entries: int = 10000
    replay_max_bytes: int = 1024**3
    bank_every: int = 2
    bank_max_actions: int = 8
    bank_max_proposals: int = 128
    bank_capacity: int = 128
    bank_max_actor_age: int = 32
    bank_batch_size: int = 1
    validate_every: int = 100
    checkpoint_every: int = 100
    gradient_every: int = 100
    diagnostic_projects_per_size: int = 2
    actor_lr: float = 3e-6
    critic_lr: float = 1e-3
    polyak: float = .005
    gamma: float = 1.
    alpha: float = 1.
    reward_scale: float = 100.
    beta: float = 1.
    gap_floor: float = .01
    max_grad_norm: float = 1.
    n_candidates: int = 16
    sigma: float = .1
    fy_sigma: float = .1
    temperature: float = .01
    critic_chunk_size: int = 16
    bootstrap_replicates: int = 10000
    calibration_projects_per_size: int = 10
    calibration_updates: int = 500
    calibration_seed: int = 99173
    device: str = "cuda:0"
    evaluation_device: str = "cpu"
    torch_threads: int = 4
    interop_threads: int = 1

    def __post_init__(self):
        object.__setattr__(self, "seeds", tuple(self.seeds))
        object.__setattr__(self, "arms", tuple(self.arms))
        if not self.seeds or len(set(self.seeds)) != len(self.seeds) or any(type(s) is not int or s < 0 for s in self.seeds):
            raise ValueError("Distinct nonnegative seeds required")
        if not self.arms or len(set(self.arms)) != len(self.arms) or any(a not in ARMS for a in self.arms):
            raise ValueError("Choose distinct A/B/C/D arms")
        if not isinstance(self.name, str) or not re.fullmatch(r"[A-Za-z0-9_-]+", self.name):
            raise ValueError("Experiment name must be a plain namespace identifier")
        for key, value in asdict(self).items():
            expected = self.__annotations__[key]
            if expected is int:
                minimum = 0 if key in ("dataset_seed", "calibration_seed", "diagnostic_projects_per_size") else 1
                if type(value) is not int or value < minimum:
                    raise ValueError(f"{key} must be an integer >= {minimum}")
            if expected is float:
                import math
                if type(value) not in (float, int) or not math.isfinite(value) or value <= 0:
                    raise ValueError(f"{key} must be positive and finite")
        if self.gamma != 1 or self.alpha != 1 or self.reward_scale != 100:
            raise ValueError("This protocol fixes gamma=1, alpha=1, reward_scale=100")
        if self.sigma != self.fy_sigma or not 0 < self.polyak <= 1:
            raise ValueError("Shared FY scales must agree; Polyak must lie in (0,1]")
        if self.bank_max_actions < 2 or self.batch_size % 2:
            raise ValueError("At least two bank actions and an even TD batch required")
        if self.replay_warmup_projects > 2*self.train_per_size:
            raise ValueError("Warmup exceeds training pool")

    @property
    def sha256(self):
        return digest_json(asdict(self))

    @property
    def directory(self):
        return Path(NAMESPACE)/f"{self.name}_{self.sha256[:12]}"

    def to_dict(self):
        return json.loads(json.dumps(asdict(self)))

    @property
    def tasks(self):
        return [{"index": i, "arm": arm, "seed": seed, "trial_id": f"{arm}_seed{seed}"}
                for i, (arm, seed) in enumerate((a, s) for a in self.arms for s in self.seeds)]

    def profile(self, name):
        if name == "main":
            return self
        if name == "smoke":
            return replace(self, name=self.name+"_smoke", device="cpu", evaluation_device="cpu", seeds=(0,),
                train_per_size=2, validation_per_size=1, episodes=8, replay_warmup_projects=4,
                critic_warmup_updates=8, critic_updates_per_episode=4, batch_size=2,
                train_scenarios=16, bank_scenarios=32, validation_scenarios=32, validate_every=2,
                checkpoint_every=2, gradient_every=2, diagnostic_projects_per_size=0, bootstrap_replicates=100)
        if name == "pilot":
            return replace(self, name=self.name+"_pilot", device="cpu", evaluation_device="cpu", seeds=(0,), arms=("D",),
                train_per_size=10, validation_per_size=4, episodes=60, replay_warmup_projects=20,
                critic_warmup_updates=128, critic_updates_per_episode=8, batch_size=4,
                train_scenarios=64, bank_scenarios=128, validation_scenarios=128,
                validate_every=10, checkpoint_every=10, gradient_every=16, diagnostic_projects_per_size=1)
        raise ValueError("Unknown profile")


def load_config(path=DEFAULT_CONFIG):
    value = json.loads((PROJECT_ROOT/path).read_bytes())
    if value.pop("schema_version", None) != 1:
        raise ValueError("Expected configuration schema 1")
    return Config(**value)
