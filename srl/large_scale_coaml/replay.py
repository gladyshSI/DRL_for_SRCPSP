"""Episode-indexed replay with project-balanced sampling and safe TD horizons."""

from collections import Counter
from dataclasses import dataclass
import random

import torch

from rl.replay_buffer import Transition
from rl.state_batching import batch_graph_states
from rl.training_checkpoint import _state, _restore_state


@dataclass
class EpisodeRecord:
    episode_id: int
    instance_id: str
    n_jobs: int
    policy_version: int
    states: list
    actions: list
    buffers: list
    rewards: list
    step_jobs: list
    prefix_costs: list
    provenance: dict

    def validate(self):
        count = len(self.states)
        if count < 1 or any(len(values) != count for values in (self.actions, self.buffers, self.rewards, self.step_jobs)):
            raise ValueError("Misaligned episode fields")
        if len(self.prefix_costs) != count+1 or self.prefix_costs[0] != 0:
            raise ValueError("Invalid prefix cost indexing")
        for t, state in enumerate(self.states):
            if state.instance_id != self.instance_id or state.n_jobs != self.n_jobs:
                raise ValueError("Episode identity changed")
            Transition(state, self.actions[t], self.buffers[t], self.rewards[t],
                       self.states[t+1] if t+1 < count else None, t+1 == count).snapshot()
            jobs = state.pair_job_ids[self.actions[t].bool()].tolist()
            if sorted(jobs) != sorted(self.step_jobs[t]):
                raise ValueError("Matching job identities differ from reward attribution")
        return self

    def payload(self):
        return {**vars(self), "states": [_state(state) for state in self.states]}

    @classmethod
    def restore(cls, value):
        return cls(**{**value, "states": [_restore_state(s) for s in value["states"]]}).validate()

    @property
    def nbytes(self):
        # Python allocation identities/PyG weakrefs change after serialization.
        # Fixed metadata overheads make eviction independent of allocator history.
        return retained_bytes(self.payload())


def retained_bytes(value):
    """Conservative logical storage estimate, distinct from measured peak RSS."""
    if isinstance(value, torch.Tensor):
        return 512+value.numel()*value.element_size()+16*value.ndim
    if isinstance(value, dict):
        return 512+sum(64+retained_bytes(k)+retained_bytes(v) for k, v in value.items())
    if isinstance(value, (list, tuple)):
        return 128+sum(16+retained_bytes(v) for v in value)
    if isinstance(value, str):
        return 128+len(value.encode("utf-8"))
    if value is None or type(value) in (int, float, bool):
        return 64
    raise ValueError("Unexpected replay storage value")


@dataclass
class NStepBatch:
    states: object
    reward_sums: torch.Tensor
    bootstrap_states: object
    bootstrap_indices: torch.Tensor
    horizons: torch.Tensor
    references: list


def make_batch(examples, device="cpu", *, horizon=3):
    if type(horizon) is not int or horizon < 1:
        raise ValueError("TD horizon must be a positive integer")
    states, actions, buffers, sums, futures, indices, horizons, refs = [], [], [], [], [], [], [], []
    for i, (episode, t) in enumerate(examples):
        length = len(episode.states)
        if not 0 <= t < length:
            raise ValueError("Replay index outside episode")
        end = min(t + horizon, length)
        states.append(episode.states[t])
        actions.append(episode.actions[t])
        buffers.append(episode.buffers[t])
        sums.append(sum(episode.rewards[t:end]))
        horizons.append(end-t)
        refs.append((episode.episode_id, episode.instance_id, t))
        if end < length:
            indices.append(i)
            futures.append(episode.states[end])
    if not states:
        raise ValueError("Empty replay batch")
    return NStepBatch(batch_graph_states(states, actions=actions, buffers=buffers).to(device),
        torch.tensor(sums, dtype=torch.float32, device=device),
        batch_graph_states(futures).to(device) if futures else None,
        torch.tensor(indices, dtype=torch.long, device=device),
        torch.tensor(horizons, dtype=torch.long, device=device), refs)


class EpisodeReplay:
    def __init__(self, project_sizes, max_entries, max_bytes, seed):
        self.project_sizes = dict(project_sizes)
        self.max_entries, self.max_bytes = max_entries, max_bytes
        self.rng = random.Random(seed)
        self.episodes, self.queues = [], {32: [], 62: []}
        self.sample_visits, self.evictions = Counter(), 0
        self.sizes = {}

    @property
    def entries(self):
        return sum(len(e.states) for e in self.episodes)

    @property
    def size_bytes(self):
        return sum(self.sizes.values())

    def add(self, episode):
        episode.validate()
        if episode.instance_id not in self.project_sizes or self.project_sizes[episode.instance_id] != episode.n_jobs:
            raise ValueError("Replay accepts selected training projects only")
        if any(e.episode_id == episode.episode_id for e in self.episodes):
            raise ValueError("Duplicate episode")
        size = episode.nbytes
        proposed = self.episodes+[episode]
        sizes = {**self.sizes, episode.episode_id: size}
        evicted = []
        while sum(len(e.states) for e in proposed) > self.max_entries or sum(sizes.values()) > self.max_bytes:
            counts = Counter(e.instance_id for e in proposed)
            index = next((i for i, e in enumerate(proposed) if counts[e.instance_id] > 1), None)
            if index is None:
                raise ValueError("Replay limits cannot retain the latest trajectory of every exposed project")
            old = proposed.pop(index)
            evicted.append(old.episode_id)
            sizes.pop(old.episode_id)
        self.episodes, self.sizes = proposed, sizes
        self.evictions += len(evicted)
        return evicted

    def sample(self, batch_size, device="cpu"):
        if batch_size % 2:
            raise ValueError("Balanced replay requires an even batch")
        available = {p: [e for e in self.episodes if e.instance_id == p] for p in self.project_sizes}
        result = []
        for size in (32, 62):
            eligible = sorted(p for p, episodes in available.items() if episodes and self.project_sizes[p] == size)
            if not eligible:
                raise ValueError("Missing replay size stratum")
            for _ in range(batch_size//2):
                if not self.queues[size]:
                    self.queues[size] = eligible.copy()
                    self.rng.shuffle(self.queues[size])
                project = self.queues[size].pop()
                if project not in eligible:
                    raise ValueError("Stale project replay queue")
                episode = self.rng.choice(available[project])
                t = self.rng.randrange(len(episode.states))
                self.sample_visits[project] += 1
                result.append((episode, t))
        return make_batch(result, device)

    def metadata(self):
        return {"project_sizes": self.project_sizes, "max_entries": self.max_entries, "max_bytes": self.max_bytes,
            "rng": self.rng.getstate(), "queues": self.queues, "sample_visits": dict(self.sample_visits),
            "evictions": self.evictions, "episode_ids": [e.episode_id for e in self.episodes]}
