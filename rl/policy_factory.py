"""Reproducible actor initialization and self-contained inference bundles."""

from copy import deepcopy
from dataclasses import dataclass, field
import hashlib
import io
import json
from pathlib import Path
from pickle import UnpicklingError

import torch
from torch import nn
from torch_geometric.data import Data
from torch_geometric.nn import GATv2Conv

from gnn_models.link_value_prediction import SimpleLinkValuePredictor
from rl.actor import DEFAULT_CHECKPOINT, PROJECT_ROOT, FrozenBufferPolicy, StructuredActor, _validate_config, load_pretrained_bundle
from rl.rewards import SUPPORT_INDEPENDENT_REWARD_VERSION, _integer
from rl.objectives import WEIGHTED_OBJECTIVE_VERSION
from rl.stochastic_instances import OBSERVATION_VERSION


POLICY_FORMAT_VERSION = "structured-policy-v1"


def _new_model(config):
    _validate_config(config)
    return SimpleLinkValuePredictor(
        GATv2Conv, **{key: config[key] for key in ("in_dim", "hid_dim", "out_dim", "num_layers", "edge_dim", "heads")}
    )


def _modes(init_mode, buffer_mode):
    if init_mode not in ("scratch", "coaml"):
        raise ValueError("init_mode must be scratch or coaml")
    if buffer_mode not in ("pretrained", "zero"):
        raise ValueError("buffer_mode must be pretrained or zero")


def _json_copy(data):
    return json.loads(json.dumps(data, sort_keys=True, allow_nan=False))


def state_fingerprint(state: dict) -> str:
    """Hash tensor names, dtypes, shapes, and values independently of torch.save."""
    digest = hashlib.sha256()
    for name, value in sorted(state.items()):
        if not isinstance(value, torch.Tensor) or not torch.isfinite(value).all().item():
            raise ValueError("Policy state must contain finite tensors")
        tensor = value.detach().cpu().contiguous()
        digest.update(json.dumps([name, str(tensor.dtype), list(tensor.shape)]).encode())
        digest.update(tensor.reshape(-1).view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


class ZeroBufferPolicy(nn.Module):
    """Parameter-free binary zero buffers in the current prediction-edge order."""

    def __init__(self):
        super().__init__()
        self.train(False)

    def train(self, mode: bool = True):
        super().train(False)
        return self

    @torch.no_grad()
    def predict(self, graph: Data) -> torch.Tensor:
        pairs = getattr(graph, "edges_eval_index", None)
        if (not isinstance(pairs, torch.Tensor) or pairs.ndim != 2 or pairs.shape[0] != 2
                or pairs.shape[1] == 0 or pairs.dtype != torch.long):
            raise ValueError("Prediction edges must be nonempty torch.long [2,P]")
        return torch.zeros(pairs.shape[1], dtype=torch.long, device=pairs.device)

    def forward(self, graph: Data) -> torch.Tensor:
        return self.predict(graph)


@dataclass(frozen=True)
class PolicyBundle:
    actor: StructuredActor
    buffer_policy: FrozenBufferPolicy | ZeroBufferPolicy
    _metadata: dict = field(repr=False)
    _provenance: dict = field(default_factory=dict, repr=False)

    def __post_init__(self):
        object.__setattr__(self, "_metadata", _json_copy(self._metadata))
        object.__setattr__(self, "_provenance", _json_copy(self._provenance))

    @property
    def metadata(self) -> dict:
        return deepcopy(self._metadata)

    @property
    def provenance(self) -> dict:
        return deepcopy(self._provenance)

    def fingerprints(self) -> dict:
        return {"actor": state_fingerprint(self.actor.model.state_dict()),
                "buffers": state_fingerprint(self.buffer_policy.model.state_dict())
                if isinstance(self.buffer_policy, FrozenBufferPolicy) else None}


def build_policy(
    init_mode: str = "coaml",
    buffer_mode: str = "pretrained",
    seed: int = 0,
    checkpoint_path: str | Path = DEFAULT_CHECKPOINT,
    device: str | torch.device = "cpu",
    buffer_threshold: float = 0.5,
) -> PolicyBundle:
    """Build independent trainable actor/frozen buffers without advancing RNGs.

    The checkpoint supplies the SAME architecture for both initialization modes.
    Scratch constructs a new CPU model using each layer's default initializer;
    no checkpoint actor tensors are copied. Zero-initialized biases remain zero.
    The COAML actor is also the starting point for future fine-tuning. Pretrained
    buffers always come from the original checkpoint, independently of the actor.
    """
    _modes(init_mode, buffer_mode)
    seed = _integer(seed, "seed")
    path = Path(checkpoint_path)
    path = (path if path.is_absolute() else PROJECT_ROOT / path).resolve()
    source_hash = hashlib.sha256(path.read_bytes()).hexdigest()
    # Models initialize on CPU. Seed only the CPU generator, preserving CUDA
    # streams as well as Python/NumPy state, even when device is CUDA.
    with torch.random.fork_rng(devices=[]):
        actor, pretrained_buffers = load_pretrained_bundle(path, device="cpu")
        config = deepcopy(actor.model.config)
        if init_mode == "scratch":
            torch.random.default_generator.manual_seed(seed)
            actor = StructuredActor(_new_model(config))
        buffers = pretrained_buffers if buffer_mode == "pretrained" else ZeroBufferPolicy()
        if buffer_mode == "pretrained":
            buffers = FrozenBufferPolicy(buffers.model, buffer_threshold)
        actor = actor.to(device).eval()
        buffers = buffers.to(device)
    if hashlib.sha256(path.read_bytes()).hexdigest() != source_hash:
        raise ValueError("Source checkpoint changed during policy initialization")
    implementation = {
        name: hashlib.sha256((PROJECT_ROOT / name).read_bytes()).hexdigest()
        for name in ("rl/policy_factory.py", "rl/actor.py", "gnn_models/link_value_prediction.py")
    }
    metadata = {"init_mode": init_mode, "buffer_mode": buffer_mode, "seed": seed,
                "model_config": config, "source_checkpoint": str(path), "source_checkpoint_sha256": source_hash,
                "observation_version": OBSERVATION_VERSION, "reward_version": SUPPORT_INDEPENDENT_REWARD_VERSION,
                "implementation_sha256": implementation}
    if buffer_threshold != 0.5:
        metadata["buffer_threshold"] = float(buffer_threshold)
    return PolicyBundle(actor, buffers, metadata)


def clone_policy(bundle: PolicyBundle, device="cpu") -> PolicyBundle:
    """Independent inference copy without moving the live model or consuming RNGs."""
    metadata = bundle.metadata
    with torch.random.fork_rng(devices=[]):
        actor = StructuredActor(_new_model(metadata["model_config"]))
        actor.load_state_dict(bundle.actor.state_dict())
        if metadata["buffer_mode"] == "pretrained":
            buffers = FrozenBufferPolicy(_new_model(metadata["model_config"]),
                                         metadata.get("buffer_threshold", 0.5))
            buffers.model.load_state_dict(bundle.buffer_policy.model.state_dict())
        else:
            buffers = ZeroBufferPolicy()
    return PolicyBundle(actor.to(device).eval(), buffers.to(device), metadata, bundle.provenance)


def save_policy(bundle: PolicyBundle, path: str | Path, *, provenance: dict | None = None) -> Path:
    """Write a new inference bundle; never overwrite any existing file.

    Saved state includes independent actor and (when used) frozen buffer tensors,
    architecture, initialization metadata, versions, and caller provenance.
    Optimizers/replay/RNG continuation belong to future training checkpoints.
    """
    metadata = bundle.metadata
    _modes(metadata["init_mode"], metadata["buffer_mode"])
    if bundle.actor.model.config != metadata["model_config"]:
        raise ValueError("Actor configuration disagrees with policy metadata")
    expected_type = FrozenBufferPolicy if metadata["buffer_mode"] == "pretrained" else ZeroBufferPolicy
    if not isinstance(bundle.buffer_policy, expected_type):
        raise ValueError("Buffer policy disagrees with its recorded mode")
    if isinstance(bundle.buffer_policy, FrozenBufferPolicy) and bundle.buffer_policy.model.config != metadata["model_config"]:
        raise ValueError("Buffer model configuration disagrees with policy metadata")
    fingerprints = bundle.fingerprints()
    if isinstance(bundle.buffer_policy, FrozenBufferPolicy) and bundle.buffer_policy.threshold != metadata.get("buffer_threshold", 0.5):
        raise ValueError("Buffer threshold disagrees with policy metadata")
    state = lambda model: {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}
    payload = {"format_version": POLICY_FORMAT_VERSION, "metadata": metadata,
               "actor_state_dict": state(bundle.actor.model),
               "buffer_state_dict": state(bundle.buffer_policy.model) if metadata["buffer_mode"] == "pretrained" else None,
               "state_sha256": fingerprints, "provenance": _json_copy(bundle.provenance if provenance is None else provenance)}
    buffer = io.BytesIO()
    torch.save(payload, buffer)
    output = Path(path)
    output = output if output.is_absolute() else PROJECT_ROOT / output
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("xb") as handle:
        handle.write(buffer.getvalue())
    return output


def load_policy(path: str | Path, device: str | torch.device = "cpu") -> PolicyBundle:
    """Strict restricted load, independent of the original checkpoint file.

    Starts in eval mode with actor gradients enabled and buffers frozen. Does
    not advance global RNGs or install extra deserialization globals. This is
    inference persistence, not training resume.
    """
    path = Path(path)
    path = path if path.is_absolute() else PROJECT_ROOT / path
    try:
        payload = torch.load(path, map_location="cpu", weights_only=True)
    except UnpicklingError as error:
        raise ValueError("Policy bundle contains unsupported serialized metadata") from error
    if not isinstance(payload, dict) or payload.get("format_version") != POLICY_FORMAT_VERSION:
        raise ValueError("Unsupported policy bundle format")
    metadata = _json_copy(payload["metadata"])
    _modes(metadata["init_mode"], metadata["buffer_mode"])
    _integer(metadata["seed"], "seed")
    if (metadata["observation_version"] != OBSERVATION_VERSION
            or metadata["reward_version"] not in (SUPPORT_INDEPENDENT_REWARD_VERSION, WEIGHTED_OBJECTIVE_VERSION)):
        raise ValueError("Policy observation/reward version is incompatible")
    with torch.random.fork_rng(devices=[]):
        actor = StructuredActor(_new_model(metadata["model_config"]))
        buffers = (FrozenBufferPolicy(_new_model(metadata["model_config"]), metadata.get("buffer_threshold", 0.5))
                   if metadata["buffer_mode"] == "pretrained" else ZeroBufferPolicy())
        try:
            actor.model.load_state_dict(payload["actor_state_dict"], strict=True)
            if metadata["buffer_mode"] == "pretrained":
                buffers.model.load_state_dict(payload["buffer_state_dict"], strict=True)
            elif payload["buffer_state_dict"] is not None:
                raise ValueError("Zero-buffer bundles must not contain buffer model weights")
        except (RuntimeError, TypeError) as error:
            raise ValueError("Policy weights disagree with their saved architecture") from error
        bundle = PolicyBundle(actor.to(device).eval(), buffers.to(device), metadata, payload["provenance"])
    if bundle.fingerprints() != payload["state_sha256"]:
        raise ValueError("Policy state fingerprint mismatch")
    return bundle
