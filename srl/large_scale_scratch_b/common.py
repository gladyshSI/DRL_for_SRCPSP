"""Immutable scratch artifacts and read-only binding to the pretrained protocol."""

from dataclasses import asdict, dataclass
import json
from pathlib import Path
import re

from rl.graph_dataset import PROJECT_ROOT
from rl.training_checkpoint import _atomic_new, _digest, _tree
from srl.large_scale_coaml.common import (
    ARMS, Config, digest_json, file_hash, implementations as shared_implementations,
    publish_json, peak_rss_bytes, save_csv,
)
from srl.large_scale_coaml.data import SelectedDataset
from srl.large_scale_coaml.calibration import load_calibration, calibration_path
from srl.large_scale_scratch_b import VERSION


DEFAULT_CONFIG = "srl/configs/large_scale_scratch_b/seed0.json"
NAMESPACE = Path("data/structured_rl/large_scale_scratch_b")


@dataclass(frozen=True)
class ScratchSpec:
    name: str
    source_config: str
    source_config_sha256: str
    source_selection_sha256: str
    arm: str = "B"
    seed: int = 0
    actor_init: str = "scratch"
    buffer_init: str = "pretrained"
    partition: str = "RTX8000Nodes"

    def __post_init__(self):
        if (self.arm, self.seed, self.actor_init, self.buffer_init, self.partition) != (
                "B", 0, "scratch", "pretrained", "RTX8000Nodes") or type(self.seed) is not int:
            raise ValueError("This diagnostic is exactly scratch B/seed0 on RTX8000Nodes")
        if not re.fullmatch(r"[A-Za-z0-9_-]+", self.name):
            raise ValueError("Use a plain scratch namespace")
        for value in (self.source_config_sha256, self.source_selection_sha256):
            if not re.fullmatch(r"[0-9a-f]{64}", value):
                raise ValueError("Pin source protocol and selection SHA256 values")

    def to_dict(self):
        return asdict(self)

    @property
    def directory(self):
        return NAMESPACE/f"{self.name}_{digest_json(self.to_dict())[:12]}"


def load_spec(path=DEFAULT_CONFIG):
    value = json.loads((PROJECT_ROOT/path).read_bytes())
    if value.pop("schema_version", None) != 1:
        raise ValueError("Expected scratch specification schema 1")
    return ScratchSpec(**value)


def implementations():
    # Adding this sibling package does not change any original C/D code identity.
    return {**shared_implementations(), **{
        p.relative_to(PROJECT_ROOT).as_posix(): file_hash(p)
        for p in sorted((PROJECT_ROOT/"srl/large_scale_scratch_b").glob("*.py"))}}


def publish_tensors(path, payload):
    import torch
    value = _tree(payload)
    envelope = {"version": VERSION, "sha256": _digest(value), "payload": value}
    path = Path(path)
    if path.exists():
        if _digest(read_tensors(path)) != envelope["sha256"]:
            raise FileExistsError(path)
        return path
    def write(destination):
        with destination.open("wb") as handle:
            torch.save(envelope, handle)
    return _atomic_new(path, write)


def read_tensors(path):
    import torch
    envelope = torch.load(path, map_location="cpu", weights_only=True)
    if envelope["version"] != VERSION or envelope["sha256"] != _digest(envelope["payload"]):
        raise ValueError(f"Scratch checkpoint/shard integrity failure: {path}")
    return envelope["payload"]


def bind_protocol(spec):
    """Never select/regenerate projects, recalibrate constants, or open test scenarios."""
    value = json.loads((PROJECT_ROOT/spec.source_config).read_bytes())
    if value.pop("schema_version", None) != 1:
        raise ValueError("Source configuration schema differs")
    config = Config(**value)
    if config.sha256 != spec.source_config_sha256 or config.episodes != 2000:
        raise ValueError("Source configuration differs from approved Arm B protocol")
    selection = PROJECT_ROOT/config.directory/"dataset/selection.json"
    if not selection.exists():
        raise FileNotFoundError(f"Authoritative selection is missing: {selection}; do not regenerate it")
    if file_hash(selection) != spec.source_selection_sha256:
        raise ValueError("Authoritative dataset selection differs")
    dataset = SelectedDataset(selection)
    if dataset.monitor_only or len(dataset.train_ids) != 200 or len(dataset.validation_ids) != 64:
        raise ValueError("Expected the unchanged 200/64 selected projects")
    constants, calibration_identity = load_calibration(config, dataset)
    proof = {"spec": spec.to_dict(), "config": config.to_dict(), "dataset": dataset.metadata(),
        "calibration_identity": calibration_identity,
        "calibration_path": calibration_path(config, dataset)[0].relative_to(PROJECT_ROOT).as_posix(),
        "scale": constants["scale"], "gap_weight": constants["gap_weight"], "beta": config.beta,
        "source_checkpoint_sha256": file_hash(PROJECT_ROOT/config.checkpoint),
        "comparison_directory": config.directory.as_posix(), "code": implementations()}
    source_trial = PROJECT_ROOT/config.directory/"trials/B_seed0"
    result = source_trial/"result.json"
    candidates = sorted((source_trial/"checkpoints").glob("*.pt"), key=lambda p: p.stat().st_mtime_ns)
    if result.exists() or candidates:
        from srl.large_scale_coaml.common import read_tensors as read_source
        source = json.loads(result.read_bytes()) if result.exists() else read_source(candidates[-1])
        if (source["config"] != config.to_dict() or source["dataset"] != dataset.metadata() or
                source["calibration_identity"] != calibration_identity or
                source["arm"] != "B" or source["seed"] != 0):
            raise ValueError("Pretrained B seed0 uses a different protocol")
    # Source run progress is deliberately excluded: its completion must not invalidate resume.
    return config, dataset, constants, proof


def smoke_identity(spec, proof):
    return digest_json({"spec": spec.to_dict(), "binding": proof, "format": VERSION})


def require_smoke(spec, proof, *, require_cuda=True, check_device=False):
    """Check portable proof on login; enforce runtime/GPU inside the allocation."""
    import torch
    from rl.training_checkpoint import _environment
    directory = PROJECT_ROOT/spec.directory
    for path in sorted((directory/"smoke").glob("*/smoke_result.json"), reverse=True):
        value = json.loads(path.read_bytes())
        if (value.get("passed") and value.get("identity") == smoke_identity(spec, proof) and
                (not require_cuda or (value.get("production_eligible") and value.get("cuda_probe", {}).get("passed")))):
            if check_device and (value.get("environment") != _environment() or not torch.cuda.is_available() or
                    value["cuda_probe"]["gpu"] != torch.cuda.get_device_name(0)):
                continue
            return path
    raise ValueError("Run a matching scratch smoke on this cluster before production submission")
