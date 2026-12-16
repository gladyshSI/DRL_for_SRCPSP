"""Pretrained COAML utilities and an independent frozen buffer policy."""

from copy import deepcopy
import math
from pathlib import Path
from pickle import UnpicklingError

import numpy as np
from numpy._core.multiarray import scalar as numpy_scalar
import torch
from torch import nn
from torch_geometric.data import Data
from torch_geometric.nn import GATv2Conv

from gnn_models.link_value_prediction import SimpleLinkValuePredictor


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CHECKPOINT = PROJECT_ROOT / "checkpoints" / "SimpleLinkValuePredictor_Coaml.pth"


def _validate_config(config: dict) -> None:
    if not isinstance(config, dict):
        raise ValueError("Checkpoint config must be a dictionary")
    required = {"conv_class", "in_dim", "hid_dim", "out_dim", "num_layers", "edge_dim", "heads"}
    missing = required - config.keys()
    if missing:
        raise ValueError(f"Checkpoint config is missing fields: {sorted(missing)}")
    if config["conv_class"] != "GATv2Conv":
        raise ValueError("Only GATv2Conv checkpoints are supported")
    if config["in_dim"] != 12 or config["edge_dim"] != 6:
        raise ValueError("The legacy actor requires 12 node features and 6 edge features")
    for name in ("in_dim", "hid_dim", "out_dim", "num_layers", "edge_dim", "heads"):
        if type(config[name]) is not int or config[name] <= 0:
            raise ValueError(f"Checkpoint config {name} must be a positive integer")
    if config["num_layers"] < 2:
        raise ValueError("Checkpoint config num_layers must be at least 2")


def _encode_pairs(model: SimpleLinkValuePredictor, graph: Data):
    """Transfer tensors without mutating the caller's PyG observation."""
    pairs = getattr(graph, "edges_eval_index", None)
    if not isinstance(pairs, torch.Tensor) or pairs.ndim != 2 or pairs.shape[0] != 2:
        raise ValueError("Actor graph must have edges_eval_index with shape [2, P]")
    if pairs.dtype != torch.long or pairs.shape[1] == 0:
        raise ValueError("Prediction edges must be nonempty and have dtype torch.long")
    x = getattr(graph, "x", None)
    edge_attr = getattr(graph, "edge_attr", None)
    edge_index = getattr(graph, "edge_index", None)
    if not isinstance(x, torch.Tensor) or x.ndim != 2 or x.shape[1] != 12:
        raise ValueError("Actor graph must have 12 node features")
    if not isinstance(edge_index, torch.Tensor) or edge_index.ndim != 2 or edge_index.shape[0] != 2:
        raise ValueError("Actor graph must have edge_index with shape [2, E]")
    if not isinstance(edge_attr, torch.Tensor) or edge_attr.shape != (edge_index.shape[1], 6):
        raise ValueError("Actor graph must have 6 attributes per encoder edge")
    parameter = next(model.parameters())
    device, dtype = parameter.device, parameter.dtype
    z = model(x.to(device=device, dtype=dtype), edge_index.to(device),
              edge_attr=edge_attr.to(device=device, dtype=dtype))
    src, dst = pairs.to(device)
    return z[src], z[dst]


def _score_and_value(model: SimpleLinkValuePredictor, graph: Data):
    theta, values = model.score_and_value(*_encode_pairs(model, graph))
    if not torch.isfinite(theta).all().item() or not torch.isfinite(values).all().item():
        raise ValueError("Model produced nonfinite edge scores or buffer predictions")
    return theta, values


class StructuredActor(nn.Module):
    """Expose raw utilities in graph.edges_eval_index order, retaining gradients."""

    def __init__(self, model: SimpleLinkValuePredictor):
        super().__init__()
        _validate_config(model.config)
        self.model = model

    def edge_scores(self, graph: Data) -> torch.Tensor:
        theta, _ = _score_and_value(self.model, graph)
        return theta

    def forward(self, graph: Data) -> torch.Tensor:
        return self.edge_scores(graph)


class FrozenBufferPolicy(nn.Module):
    """Predict binary buffers from a frozen model in evaluation mode.

    Pass a model owned exclusively by this policy. load_pretrained_bundle()
    creates an independent copy rather than sharing actor parameters.
    Calling train(), including through a parent module, retains evaluation mode.
    """

    def __init__(self, model: SimpleLinkValuePredictor, threshold: float = 0.5):
        super().__init__()
        if isinstance(threshold, bool) or not isinstance(threshold, (int, float)) or not math.isfinite(threshold):
            raise ValueError("Buffer threshold must be finite and numeric")
        self.threshold = float(threshold)
        _validate_config(model.config)
        self.model = model
        self.model.requires_grad_(False)
        self.train(False)

    def train(self, mode: bool = True):
        super().train(False)
        return self

    @torch.no_grad()
    def predict(self, graph: Data) -> torch.Tensor:
        self.model.eval()
        _, values = _score_and_value(self.model, graph)
        return (values > self.threshold).to(torch.long)

    def forward(self, graph: Data) -> torch.Tensor:
        return self.predict(graph)


def load_pretrained_bundle(
    checkpoint_path: str | Path = DEFAULT_CHECKPOINT,
    device: str | torch.device = "cpu",
) -> tuple[StructuredActor, FrozenBufferPolicy]:
    """Strictly load two independent models from the checkpoint's saved config.

    Relative paths resolve from the project root, independent of the working
    directory. Both models start in evaluation mode; the actor still supports
    gradients and can be switched to training mode. Nothing is written back.

    Restricted deserialization permits only the known NumPy float64 scalar
    metadata in the legacy checkpoint in addition to PyTorch's defaults.
    It never falls back to unrestricted pickle loading.
    """
    path = Path(checkpoint_path)
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    # The legacy AUC metric is a NumPy float64. Scope the known metadata types
    # to this load rather than changing the process-wide default allowlist.
    metadata_types = [
        (numpy_scalar, "numpy.core.multiarray.scalar"),
        (numpy_scalar, "numpy._core.multiarray.scalar"),
        np.dtype,
        type(np.dtype(np.float64)),
    ]
    try:
        with torch.serialization.safe_globals(metadata_types):
            checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    except UnpicklingError as error:
        raise ValueError("Checkpoint contains unsupported metadata for restricted loading") from error
    if not isinstance(checkpoint, dict) or checkpoint.get("model_name") != "SimpleLinkValuePredictor":
        raise ValueError("Expected a SimpleLinkValuePredictor checkpoint")
    config = checkpoint.get("config")
    _validate_config(config)
    if not isinstance(checkpoint.get("model_state_dict"), dict):
        raise ValueError("Checkpoint must contain model_state_dict")
    model = SimpleLinkValuePredictor(
        conv_layer=GATv2Conv,
        **{name: config[name] for name in ("in_dim", "hid_dim", "out_dim", "num_layers", "edge_dim", "heads")},
    )
    try:
        model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    except RuntimeError as error:
        raise ValueError(f"Checkpoint weights do not match its saved configuration: {error}") from error
    actor = StructuredActor(model).to(device).eval()
    buffers = FrozenBufferPolicy(deepcopy(model)).to(device)
    return actor, buffers
