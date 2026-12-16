"""Owned observable CPU replay, bounded by both entry count and retained bytes."""

from collections import deque
from dataclasses import dataclass, fields
import math
from numbers import Real
import random
import sys

import torch
from torch_geometric.data import Data

from rl.graph_state import GraphState
from rl.state_batching import GraphStateBatch, _controls, batch_graph_states


REPLAY_FORMAT_VERSION = "observable-cpu-replay-v2"
DEFAULT_MAX_ENTRIES = 5000
DEFAULT_MAX_BYTES = 512 * 1024**2


def _positive_int(value, name):
    if type(value) is not int or value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return value


def _state_snapshot(state):
    if type(state) is not GraphState:
        raise TypeError("Replay states must be GraphState objects")
    if type(state.instance_id) is not str or not state.instance_id:
        raise ValueError("Replay states require a nonempty instance identifier")
    if type(state.feature_version) is not str:
        raise ValueError("Replay states require a feature version string")
    for name in ("n_jobs", "n_workers", "horizon_scale"):
        if type(getattr(state, name)) is not int:
            raise ValueError(f"Replay state {name} must be an integer")
    graphs = {}
    for name, expected in (("actor", {"x", "edge_index", "edge_attr", "edges_eval_index"}),
                           ("critic", {"x", "edge_index", "edge_attr", "edge_type"})):
        graph = getattr(state, name)
        if name == "actor" and graph is None:
            graphs[name] = None
            continue
        if type(graph) is not Data or set(graph.keys()) != expected:
            raise ValueError("Replay graphs must contain only the declared observable tensor fields")
        if any(not isinstance(graph[key], torch.Tensor) for key in expected):
            raise ValueError("Replay graph attributes must be tensors")
        graphs[name] = Data(**{key: graph[key].detach().cpu().contiguous().clone() for key in sorted(expected)})
    # Reconstruct declared fields only; discard arbitrary attributes on the
    # input dataclass. All tensors, including GPU/autograd inputs, are copied.
    values = {}
    for field in fields(GraphState):
        value = getattr(state, field.name)
        values[field.name] = (graphs[field.name] if field.name in graphs else
                              value.detach().cpu().contiguous().clone() if isinstance(value, torch.Tensor) else value)
    result = GraphState(**values)
    result.validate()
    return result


def _reward(value):
    if isinstance(value, torch.Tensor):
        if value.ndim != 0 or value.is_complex() or value.dtype == torch.bool:
            raise ValueError("Reward must be a finite real scalar")
        value = value.detach().cpu().item()
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError("Reward must be a finite real scalar")
    try:
        result = float(value)
    except OverflowError as error:
        raise ValueError("Reward must be representable as float32") from error
    if not math.isfinite(result) or abs(result) > torch.finfo(torch.float32).max:
        raise ValueError("Reward must be finite and representable as float32")
    return result


def _same_episode(state, successor, selected_jobs, selected_workers):
    if any(getattr(state, name) != getattr(successor, name) for name in
           ("instance_id", "n_jobs", "n_workers", "horizon_scale", "feature_version")):
        raise ValueError("Successor belongs to a different instance or state schema")
    if successor.done:
        raise ValueError("A terminal successor must be represented by next_state=None and done=True")
    expected = state.critic.x[:, 2].clone()
    expected[selected_jobs] = 1
    if not torch.equal(successor.critic.x[:, 2], expected):
        raise ValueError("Successor scheduled jobs disagree with the selected matching")
    # Static calibration/nominal features and cap context cannot change within
    # an episode. Worker availability and planned timing are dynamic.
    static = [0, 1, 4, 5, 6, 7, 8, 12, 13, 14, 15, 16, 17, 18]
    if (not torch.equal(state.critic.x[:, static], successor.critic.x[:, static])
            or not torch.equal(state.context[2:], successor.context[2:])):
        raise ValueError("Observable problem/calibration or cap changed within the episode")
    tails = state.worker_tail_jobs.clone()
    tails[selected_workers] = selected_jobs
    if not torch.equal(tails, successor.worker_tail_jobs):
        raise ValueError("Successor worker tails disagree with the selected matching")
    expected_edges = list(zip(state.critic.edge_index[0].tolist(), state.critic.edge_index[1].tolist(),
                              state.critic.edge_type.tolist()))
    for job, worker in zip(selected_jobs.tolist(), selected_workers.tolist()):
        node, tail = state.n_jobs + worker, int(state.worker_tail_jobs[worker])
        expected_edges.extend(((job, node, 4), (node, job, 5)))
        if tail >= 0:
            expected_edges.extend(((tail, job, 2), (job, tail, 3)))
    actual_edges = zip(successor.critic.edge_index[0].tolist(), successor.critic.edge_index[1].tolist(),
                       successor.critic.edge_type.tolist())
    if sorted(expected_edges) != sorted(actual_edges):
        raise ValueError("Successor precedence/worker relations disagree with the selected matching")


def _retained_bytes(value, seen=None, storages=None):
    """Storage bytes plus recursive Python object sizes, without double counting.

    Each record is measured independently (shared immutable metadata may be
    conservatively counted again). Allocator caches, replay deque/RNG overhead,
    temporary insert/sample copies, and training batches are outside this budget.
    """
    # Count immutable metadata per reference. Pickle and CPython may intern or
    # split equal scalar/string objects differently on reload; their identities
    # must not affect replay eviction. Class __dict__ returns a temporary proxy,
    # whose recycled id must never enter the identity-deduplication set either.
    if value is None or type(value) in (str, int, float, bool, type):
        return sys.getsizeof(value)
    seen = set() if seen is None else seen
    storages = set() if storages is None else storages
    if id(value) in seen:
        return 0
    seen.add(id(value))
    size = sys.getsizeof(value)
    if isinstance(value, torch.Tensor):
        storage = value.untyped_storage()
        key = (value.device, storage.data_ptr())
        if key not in storages:
            storages.add(key)
            size += storage.nbytes()
    elif isinstance(value, dict):
        # Explicit comprehension constructs a canonical combined dictionary.
        # dict(value) can retain CPython shared-key allocation differences.
        size = sys.getsizeof({key: None for key in value})
        size += sum(_retained_bytes(k, seen, storages) + _retained_bytes(v, seen, storages)
                    for k, v in value.items())
    elif isinstance(value, (list, tuple)):
        size += sum(_retained_bytes(v, seen, storages) for v in value)
    elif hasattr(value, "__dict__"):
        size += _retained_bytes(vars(value), seen, storages)
    return size


@dataclass(frozen=True)
class Transition:
    """Construction record; snapshot() validates and owns detached CPU copies.

    The lightweight constructor holds the supplied references. ReplayBuffer.add,
    sample and batch_transitions always snapshot, so no caller receives a live
    reference to a retained entry. Buffers must align to the state's pair order.
    """

    state: GraphState
    action: torch.Tensor
    buffers: torch.Tensor
    reward: float
    next_state: GraphState | None
    done: bool

    def snapshot(self) -> "Transition":
        if type(self.done) is not bool:
            raise ValueError("Transition done must be a boolean")
        state = _state_snapshot(self.state)
        if state.done:
            raise ValueError("A transition must start from a nonterminal state")
        action, buffers = _controls(state, self.action, self.buffers)
        selected_jobs = state.pair_job_ids[action.bool()]
        completes = int(state.critic.x[:state.n_jobs, 2].sum()) + selected_jobs.numel() == state.n_jobs
        if self.done != completes:
            raise ValueError("Transition done disagrees with matching completion")
        if self.done:
            if self.next_state is not None:
                raise ValueError("Terminal transitions require next_state=None")
            successor = None
        else:
            if self.next_state is None:
                raise ValueError("Nonterminal transitions require a successor")
            successor = _state_snapshot(self.next_state)
            _same_episode(state, successor, selected_jobs, state.pair_worker_ids[action.bool()])
        return Transition(state, action, buffers, _reward(self.reward), successor, self.done)

    @property
    def nbytes(self) -> int:
        """Retained-size estimate of this record, including actual tensor storage."""
        return _retained_bytes(self)


@dataclass(frozen=True)
class ReplayBatch:
    """Current controls plus compact successors for nonterminal rows only."""

    states: GraphStateBatch
    rewards: torch.Tensor
    done: torch.Tensor
    next_states: GraphStateBatch | None
    next_indices: torch.Tensor

    @property
    def num_transitions(self):
        return self.rewards.numel()

    def to(self, device) -> "ReplayBatch":
        return ReplayBatch(self.states.to(device), self.rewards.detach().to(device).clone(),
                           self.done.detach().to(device).clone(),
                           None if self.next_states is None else self.next_states.to(device),
                           self.next_indices.detach().to(device).clone())

    def snapshot(self) -> "ReplayBatch":
        return self.to("cpu")


def batch_transitions(transitions, device: str | torch.device = "cpu") -> ReplayBatch:
    """Batch current actions/buffers; never decode or pad terminal successors.

    next_states has no controls, ready for a future next-action decoder.
    next_indices maps its graph rows back to the original sampled transitions.
    For an all-terminal batch it is empty and next_states is None.
    """
    transitions = tuple(transitions)
    if not transitions or any(type(t) is not Transition for t in transitions):
        raise ValueError("Provide a nonempty sequence of Transition objects")
    transitions = tuple(t.snapshot() for t in transitions)
    current = batch_graph_states([t.state for t in transitions], actions=[t.action for t in transitions],
                                 buffers=[t.buffers for t in transitions])
    indices = [i for i, t in enumerate(transitions) if not t.done]
    successors = batch_graph_states([transitions[i].next_state for i in indices]) if indices else None
    batch = ReplayBatch(current, torch.tensor([t.reward for t in transitions], dtype=torch.float32),
                        torch.tensor([t.done for t in transitions], dtype=torch.bool), successors,
                        torch.tensor(indices, dtype=torch.long))
    return batch.to(device) if torch.device(device) != torch.device("cpu") else batch


class ReplayBuffer:
    """Uniform sampling without replacement and oldest-first bounded eviction.

    The byte limit applies to retained transition estimates (nbytes), not process
    RSS or transient batches. Oversized/invalid inserts fail before eviction.
    No disk persistence, checkpoint loading, or optimization occurs here.
    """

    def __init__(self, max_entries: int = DEFAULT_MAX_ENTRIES, max_bytes: int = DEFAULT_MAX_BYTES, seed: int = 0):
        self._max_entries = _positive_int(max_entries, "max_entries")
        self._max_bytes = _positive_int(max_bytes, "max_bytes")
        if type(seed) is not int or not 0 <= seed < 2**63:
            raise ValueError("Replay seed must be an integer in [0, 2**63)")
        self._rng = random.Random(seed)
        self._entries = deque()
        self._size_bytes = 0

    @property
    def max_entries(self):
        return self._max_entries

    @property
    def max_bytes(self):
        return self._max_bytes

    @property
    def size_bytes(self):
        return self._size_bytes

    def __len__(self):
        return len(self._entries)

    def add(self, transition: Transition) -> int:
        """Own a validated snapshot; return the number of oldest entries evicted."""
        if type(transition) is not Transition:
            raise TypeError("ReplayBuffer.add requires a Transition")
        owned = transition.snapshot()
        size = owned.nbytes
        if size > self.max_bytes:
            raise ValueError("Transition exceeds replay max_bytes; existing entries are unchanged")
        evicted = 0
        while len(self) >= self.max_entries or self.size_bytes + size > self.max_bytes:
            _, old_size = self._entries.popleft()
            self._size_bytes -= old_size
            evicted += 1
        self._entries.append((owned, size))
        self._size_bytes += size
        return evicted

    def sample(self, batch_size: int) -> tuple[Transition, ...]:
        """Return independent CPU copies; invalid requests do not advance RNG."""
        _positive_int(batch_size, "batch_size")
        if batch_size > len(self):
            raise ValueError("batch_size exceeds the number of retained transitions")
        indices = self._rng.sample(range(len(self)), batch_size)
        return tuple(self._entries[i][0].snapshot() for i in indices)

    def sample_batch(self, batch_size: int, device: str | torch.device = "cpu") -> ReplayBatch:
        return batch_transitions(self.sample(batch_size), device=device)

    def clear(self):
        """Release entries and byte accounting; keep the local sampling RNG stream."""
        self._entries.clear()
        self._size_bytes = 0
