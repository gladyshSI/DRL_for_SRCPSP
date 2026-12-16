"""Explicit independent offsets for actor nodes, critic nodes, and actions."""

from dataclasses import dataclass, fields, replace

import torch
from torch_geometric.data import Data

from rl.graph_state import CRITIC_STATE_VERSION, GraphState, _owned


# name -> slicing pointer, destination-node offset (None means local physical IDs)
_MAPS = {
    "job_to_actor": ("job_ptr", "actor_node_ptr"),
    "worker_to_actor": ("worker_ptr", "actor_node_ptr"),
    "job_to_critic": ("job_ptr", "critic_node_ptr"),
    "worker_to_critic": ("worker_ptr", "critic_node_ptr"),
    "actor_to_critic": ("actor_node_ptr", "critic_node_ptr"),
    "critic_to_actor": ("critic_node_ptr", "actor_node_ptr"),
    "worker_tail_jobs": ("worker_ptr", None),
    "pair_job_ids": ("pair_ptr", None), "pair_worker_ids": ("pair_ptr", None),
}


def _shift(values, offset):
    return torch.where(values >= 0, values + offset, values)


def _ptr(lengths):
    return torch.tensor([0, *lengths], dtype=torch.long).cumsum(0)


def _binary(value, count, name):
    if (not isinstance(value, torch.Tensor) or value.shape != (count,) or value.is_complex()
            or not ((value == 0) | (value == 1)).all()):
        raise ValueError(f"{name} must be a binary vector of length {count}")
    return value.detach().cpu().long().clone()


def _controls(state, action, buffers):
    action = _binary(action, state.pair_count, "action")
    buffers = _binary(buffers, state.pair_count, "buffers")
    selected = action.nonzero().flatten()
    if (not state.done and selected.numel() == 0) or (state.done and selected.numel()):
        raise ValueError("A nonterminal action must make progress; terminal actions are empty")
    for ids in (state.pair_job_ids.cpu(), state.pair_worker_ids.cpu()):
        if ids[selected].unique().numel() != selected.numel():
            raise ValueError("Selected action is not a worker/job matching")
    return action, buffers


@dataclass(frozen=True)
class GraphStateBatch:
    actor: Data
    critic: Data
    context: torch.Tensor
    job_to_actor: torch.Tensor
    worker_to_actor: torch.Tensor
    job_to_critic: torch.Tensor
    worker_to_critic: torch.Tensor
    actor_to_critic: torch.Tensor
    critic_to_actor: torch.Tensor
    worker_tail_jobs: torch.Tensor
    pair_job_ids: torch.Tensor
    pair_worker_ids: torch.Tensor
    critic_pairs: torch.Tensor
    pair_batch: torch.Tensor
    actor_node_ptr: torch.Tensor
    actor_edge_ptr: torch.Tensor
    critic_node_ptr: torch.Tensor
    critic_edge_ptr: torch.Tensor
    pair_ptr: torch.Tensor
    job_ptr: torch.Tensor
    worker_ptr: torch.Tensor
    n_jobs: torch.Tensor
    n_workers: torch.Tensor
    horizon_scales: torch.Tensor
    done: torch.Tensor
    instance_ids: tuple[str, ...]
    actions: torch.Tensor | None = None
    buffers: torch.Tensor | None = None
    feature_version: str = CRITIC_STATE_VERSION

    @property
    def num_graphs(self):
        return len(self.instance_ids)

    def to(self, device) -> "GraphStateBatch":
        return replace(self, **{f.name: _owned(getattr(self, f.name), device) for f in fields(self)})

    def snapshot(self) -> "GraphStateBatch":
        return self.to("cpu")

    def split_pair_values(self, values: torch.Tensor) -> tuple[torch.Tensor, ...]:
        """Slice model scores per graph without detaching their gradients."""
        if not isinstance(values, torch.Tensor) or values.ndim < 1 or values.shape[0] != int(self.pair_ptr[-1]):
            raise ValueError("Pair values must have one row per batched prediction edge")
        offsets = self.pair_ptr.tolist()
        return tuple(values[left:right] for left, right in zip(offsets, offsets[1:]))

    def unbatch_controls(self):
        if self.actions is None:
            return None, None
        return ([v.detach().clone() for v in self.split_pair_values(self.actions)],
                [v.detach().clone() for v in self.split_pair_values(self.buffers)])

    def unbatch(self) -> list[GraphState]:
        """Reconstruct from merged tensors, never from cached input objects."""
        result = []
        for i in range(self.num_graphs):
            a, az = (int(v) for v in self.actor_node_ptr[i:i+2])
            e, ez = (int(v) for v in self.actor_edge_ptr[i:i+2])
            c, cz = (int(v) for v in self.critic_node_ptr[i:i+2])
            f, fz = (int(v) for v in self.critic_edge_ptr[i:i+2])
            p, pz = (int(v) for v in self.pair_ptr[i:i+2])
            actor = None if bool(self.done[i]) else Data(
                x=self.actor.x[a:az].clone(), edge_index=self.actor.edge_index[:, e:ez].clone() - a,
                edge_attr=self.actor.edge_attr[e:ez].clone(), edges_eval_index=self.actor.edges_eval_index[:, p:pz].clone() - a)
            critic = Data(x=self.critic.x[c:cz].clone(), edge_index=self.critic.edge_index[:, f:fz].clone() - c,
                          edge_attr=self.critic.edge_attr[f:fz].clone(), edge_type=self.critic.edge_type[f:fz].clone())
            mappings = {}
            for name, (pointer, destination) in _MAPS.items():
                left, right = (int(v) for v in getattr(self, pointer)[i:i+2])
                values = getattr(self, name)[left:right].clone()
                mappings[name] = values if destination is None else _shift(values, -int(getattr(self, destination)[i]))
            state = GraphState(actor=actor, critic=critic, context=self.context[i].clone(), **mappings,
                               critic_pairs=self.critic_pairs[:, p:pz].clone() - c,
                               n_jobs=int(self.n_jobs[i]), n_workers=int(self.n_workers[i]),
                               horizon_scale=int(self.horizon_scales[i]), done=bool(self.done[i]),
                               instance_id=self.instance_ids[i], feature_version=self.feature_version)
            state.validate()
            result.append(state)
        return result

    def validate(self):
        g, device = self.num_graphs, self.critic.x.device
        if not g or self.feature_version != CRITIC_STATE_VERSION or self.context.shape != (g, 6):
            raise ValueError("Invalid batch version, size, or context")
        totals = {"actor_node_ptr": self.actor.num_nodes, "actor_edge_ptr": self.actor.edge_index.shape[1],
                  "critic_node_ptr": self.critic.num_nodes, "critic_edge_ptr": self.critic.edge_index.shape[1],
                  "pair_ptr": self.pair_job_ids.numel(), "job_ptr": int(self.n_jobs.sum()),
                  "worker_ptr": int(self.n_workers.sum())}
        for name, total in totals.items():
            pointer = getattr(self, name)
            if (pointer.dtype != torch.long or pointer.shape != (g + 1,) or pointer.device != device
                    or int(pointer[0]) != 0 or int(pointer[-1]) != total or (pointer.diff() < 0).any()):
                raise ValueError(f"Invalid {name}")
        for name, (pointer, _) in _MAPS.items():
            value = getattr(self, name)
            if value.shape != (int(getattr(self, pointer)[-1]),) or value.dtype != torch.long or value.device != device:
                raise ValueError(f"Invalid batched {name}")
        if any(value.dtype != torch.long or value.device != device for value in (self.n_jobs, self.n_workers, self.horizon_scales)):
            raise ValueError("Batch counts/scales must be long tensors on the batch device")
        if (self.done.shape != (g,) or self.done.dtype != torch.bool or self.n_jobs.shape != (g,)
                or self.n_workers.shape != (g,) or self.horizon_scales.shape != (g,)
                or not torch.equal(self.job_ptr.diff(), self.n_jobs) or not torch.equal(self.worker_ptr.diff(), self.n_workers)
                or not torch.equal(self.critic_node_ptr.diff(), self.n_jobs + self.n_workers)):
            raise ValueError("Batch counts disagree with pointers")
        for pointer in (self.actor_node_ptr, self.actor_edge_ptr, self.pair_ptr):
            if (pointer.diff()[self.done] != 0).any():
                raise ValueError("Terminal states must have empty actor and pair slices")
        for graph, pointer in ((self.actor, self.actor_node_ptr), (self.critic, self.critic_node_ptr)):
            expected = torch.repeat_interleave(torch.arange(g, device=device), pointer.diff())
            if not torch.equal(graph.batch, expected) or not torch.equal(graph.ptr, pointer):
                raise ValueError("Graph membership labels disagree with node offsets")
        expected_pairs = torch.repeat_interleave(torch.arange(g, device=device), self.pair_ptr.diff())
        if (not torch.equal(self.pair_batch, expected_pairs) or self.actor.edges_eval_index.shape != self.critic_pairs.shape
                or self.actor.edges_eval_index.shape != (2, int(self.pair_ptr[-1]))):
            raise ValueError("Prediction-edge slices disagree")
        states = self.unbatch()  # Each local edge and mapping must stay within its own graph.
        if self.actions is None:
            if self.buffers is not None:
                raise ValueError("Buffers require matching actions")
        else:
            actions, buffers = self.unbatch_controls()
            for state, action, buffer in zip(states, actions, buffers):
                _controls(state, action, buffer)


def batch_graph_states(states, *, actions=None, buffers=None) -> GraphStateBatch:
    """Own detached CPU snapshots and explicitly offset all graph index spaces.

    Binary actions/buffers, when provided, are canonicalized to long and aligned
    by pair_ptr. Physical job/worker/tail IDs remain LOCAL within each instance;
    all node mappings and critic_pairs use batched node IDs. Terminal actor and
    prediction slices are empty. Call to(device) on the completed batch for ML.
    """
    states = tuple(states)
    if not states or any(not isinstance(state, GraphState) for state in states):
        raise ValueError("Provide a nonempty sequence of GraphState objects")
    states = tuple(state.snapshot() for state in states)
    for state in states:
        state.validate()
    pointers = {
        "actor_node_ptr": _ptr([0 if s.actor is None else s.actor.num_nodes for s in states]),
        "actor_edge_ptr": _ptr([0 if s.actor is None else s.actor.edge_index.shape[1] for s in states]),
        "critic_node_ptr": _ptr([s.critic.num_nodes for s in states]),
        "critic_edge_ptr": _ptr([s.critic.edge_index.shape[1] for s in states]),
        "pair_ptr": _ptr([s.pair_count for s in states]),
        "job_ptr": _ptr([s.n_jobs for s in states]), "worker_ptr": _ptr([s.n_workers for s in states]),
    }
    mappings = {name: torch.cat([getattr(state, name) if destination is None else
                               _shift(getattr(state, name), int(pointers[destination][i]))
                               for i, state in enumerate(states)]) for name, (_, destination) in _MAPS.items()}
    actor_graphs = [s.actor if s.actor is not None else Data(x=torch.empty((0, 12)), edge_index=torch.empty((2, 0), dtype=torch.long),
                    edge_attr=torch.empty((0, 6)), edges_eval_index=torch.empty((2, 0), dtype=torch.long)) for s in states]
    graphs = []
    for graph_list, node_ptr in ((actor_graphs, pointers["actor_node_ptr"]), ([s.critic for s in states], pointers["critic_node_ptr"])):
        graphs.append(Data(x=torch.cat([g.x for g in graph_list]),
                           edge_index=torch.cat([g.edge_index + node_ptr[i] for i, g in enumerate(graph_list)], dim=1),
                           edge_attr=torch.cat([g.edge_attr for g in graph_list]),
                           batch=torch.repeat_interleave(torch.arange(len(states)), node_ptr.diff()), ptr=node_ptr.clone()))
    actor, critic = graphs
    actor.edges_eval_index = torch.cat([g.edges_eval_index + pointers["actor_node_ptr"][i] for i, g in enumerate(actor_graphs)], dim=1)
    critic.edge_type = torch.cat([s.critic.edge_type for s in states])
    packed_actions = packed_buffers = None
    if actions is None and buffers is not None:
        raise ValueError("Buffers require matching actions")
    if actions is not None:
        actions = tuple(actions)
        buffers = tuple(torch.zeros(s.pair_count, dtype=torch.long) for s in states) if buffers is None else tuple(buffers)
        if len(actions) != len(states) or len(buffers) != len(states):
            raise ValueError("Actions and buffers must have one vector per state")
        controls = [_controls(s, a, b) for s, a, b in zip(states, actions, buffers)]
        packed_actions, packed_buffers = (torch.cat([pair[i] for pair in controls]) for i in (0, 1))
    result = GraphStateBatch(actor=actor, critic=critic, context=torch.stack([s.context for s in states]), **mappings, **pointers,
                            critic_pairs=torch.cat([s.critic_pairs + pointers["critic_node_ptr"][i] for i, s in enumerate(states)], dim=1),
                            pair_batch=torch.repeat_interleave(torch.arange(len(states)), pointers["pair_ptr"].diff()),
                            n_jobs=torch.tensor([s.n_jobs for s in states]), n_workers=torch.tensor([s.n_workers for s in states]),
                            horizon_scales=torch.tensor([s.horizon_scale for s in states]), done=torch.tensor([s.done for s in states]),
                            instance_ids=tuple(s.instance_id for s in states), actions=packed_actions, buffers=packed_buffers)
    result.validate()
    return result
