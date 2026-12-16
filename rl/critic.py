"""Fresh whole-matching Q network over observable, calibrated graph states."""

import torch
from torch import nn
from torch_geometric.nn import GATv2Conv, global_add_pool, global_max_pool, global_mean_pool

from rl.graph_state import CONTEXT_FEATURES, CRITIC_EDGE_TYPES, CRITIC_FEATURES, CRITIC_STATE_VERSION
from rl.state_batching import GraphStateBatch


CRITIC_MODEL_VERSION = "whole-matching-gatv2-v1"
ACTION_COVERAGE_FEATURES = ("matched_candidate_fraction", "assigned_worker_fraction")
_WIDTH = 64


class WholeMatchingCritic(nn.Module):
    """Predict one Q value per graph from its complete binary matching/buffers.

    Pass a GraphStateBatch containing actions and buffers on the model's device.
    Observations and discrete controls are detached; only critic parameters
    receive gradients. Unselected buffers are ignored, IDLE workers have zero
    selected-job/buffer/assignment fields, and terminal Q values are exactly zero.
    This network owns no actor, buffer policy, execution sampler, or checkpoint.
    """

    def __init__(self):
        super().__init__()
        self.convs = nn.ModuleList([
            GATv2Conv(len(CRITIC_FEATURES) if i == 0 else _WIDTH, _WIDTH,
                      heads=2, concat=False, edge_dim=len(CRITIC_EDGE_TYPES),
                      dropout=0.0, add_self_loops=True, fill_value=0.0)
            for i in range(3)
        ])
        self.worker_mlp = nn.Sequential(
            nn.Linear(2 * _WIDTH + 2, _WIDTH), nn.ReLU(),
            nn.Linear(_WIDTH, _WIDTH), nn.ReLU(),
        )
        pooled_width = 4 * _WIDTH + len(CONTEXT_FEATURES) + len(ACTION_COVERAGE_FEATURES)
        self.q_mlp = nn.Sequential(
            nn.Linear(pooled_width, 128), nn.ReLU(),
            nn.Linear(128, 64), nn.ReLU(), nn.Linear(64, 1),
        )

    @property
    def config(self):
        """Independent plain metadata for future training checkpoints."""
        return {
            "model_version": CRITIC_MODEL_VERSION, "feature_version": CRITIC_STATE_VERSION,
            "node_features": list(CRITIC_FEATURES), "edge_types": list(CRITIC_EDGE_TYPES),
            "context_features": list(CONTEXT_FEATURES), "coverage_features": list(ACTION_COVERAGE_FEATURES),
            "conv_class": "GATv2Conv", "num_layers": 3, "width": _WIDTH, "heads": 2,
            "concat": False, "dropout": 0.0, "self_loop_fill_value": 0.0,
            "worker_mlp": [130, 64, 64], "q_mlp": [264, 128, 64, 1],
            "state_pooling": ["mean", "max"], "action_pooling": ["sum", "mean"],
        }

    def _worker_tokens(self, batch, embeddings):
        """Worker order follows worker_ptr; prediction-column order is arbitrary."""
        device, dtype = embeddings.device, embeddings.dtype
        worker_graph = torch.repeat_interleave(torch.arange(batch.num_graphs, device=device), batch.n_workers)
        selected = batch.actions.detach().bool().nonzero().flatten()
        selected_graph = batch.pair_batch[selected]
        worker_ids = batch.worker_ptr[selected_graph] + batch.pair_worker_ids[selected]
        count = batch.worker_to_critic.numel()
        jobs = embeddings.new_zeros((count, _WIDTH)).index_copy(
            0, worker_ids, embeddings[batch.critic_pairs[1, selected]])
        buffers = embeddings.new_zeros((count, 1)).index_copy(
            0, worker_ids, (batch.buffers.detach()[selected].to(dtype) /
                           batch.horizon_scales[selected_graph].to(dtype)).unsqueeze(1))
        assigned = embeddings.new_zeros((count, 1)).index_fill(0, worker_ids, 1)
        return torch.cat((embeddings[batch.worker_to_critic], jobs, buffers, assigned), dim=1), worker_graph

    def forward(self, batch: GraphStateBatch) -> torch.Tensor:
        if not isinstance(batch, GraphStateBatch):
            raise TypeError("WholeMatchingCritic requires a GraphStateBatch")
        if batch.actions is None or batch.buffers is None:
            raise ValueError("Critic input requires aligned actions and buffers")
        batch.validate()
        parameter = next(self.parameters())
        device, dtype = parameter.device, parameter.dtype
        if any(value.device != device for value in (batch.critic.x, batch.actions, batch.buffers)):
            raise ValueError("Move the batch and critic to the same device before scoring")
        x = batch.critic.x.detach().to(dtype)
        edges, attributes = batch.critic.edge_index, batch.critic.edge_attr.detach().to(dtype)
        embeddings = x
        for conv in self.convs:
            embeddings = conv(embeddings, edges, edge_attr=attributes).relu()
        tokens, worker_graph = self._worker_tokens(batch, embeddings)
        action_embeddings = self.worker_mlp(tokens)
        g = batch.num_graphs
        matched = global_add_pool(tokens[:, -1:], worker_graph, size=g)
        candidates = global_add_pool(x[:, 3:4], batch.critic.batch, size=g)
        coverage = torch.cat((matched / candidates.clamp_min(1),
                              matched / batch.n_workers.to(dtype).unsqueeze(1)), dim=1)
        pooled = torch.cat((
            global_mean_pool(embeddings, batch.critic.batch, size=g),
            global_max_pool(embeddings, batch.critic.batch, size=g),
            global_add_pool(action_embeddings, worker_graph, size=g),
            global_mean_pool(action_embeddings, worker_graph, size=g),
            batch.context.detach().to(dtype), coverage,
        ), dim=1)
        values = self.q_mlp(pooled).squeeze(1)
        if not torch.isfinite(values).all():
            raise ValueError("Critic produced nonfinite Q values")
        return values.masked_fill(batch.done, 0)


def build_critic(seed: int = 0, device: str | torch.device = "cpu") -> WholeMatchingCritic:
    """Fresh, trainable critic for either actor arm; preserve global RNG streams.

    Initialization takes place on CPU with its generator isolated. Moving to
    CUDA does not reseed CUDA. No pretrained actor/buffer weights are loaded.
    Calling WholeMatchingCritic() directly uses PyTorch's normal global RNG.
    """
    if type(seed) is not int or not 0 <= seed < 2**63:
        raise ValueError("Critic seed must be an integer in [0, 2**63)")
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        critic = WholeMatchingCritic()
    return critic.to(device)
