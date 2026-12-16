"""Critic-only TD learning with deterministic policy actions and a frozen target."""

from contextlib import contextmanager
from copy import deepcopy
from dataclasses import dataclass, replace
import math
from numbers import Real

import torch
from torch import nn
from torch.nn import functional as F

from rl.critic import WholeMatchingCritic
from rl.matching_adapter import solve_progress_matching
from rl.replay_buffer import ReplayBatch
from rl.state_batching import GraphStateBatch


CRITIC_LEARNING_VERSION = "critic-td-policy-gamma1-v1"


def _number(value, name, *, positive=False, unit_interval=False):
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(f"{name} must be finite and real")
    try:
        value = float(value)
    except OverflowError as error:
        raise ValueError(f"{name} must be finite and real") from error
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite and real")
    if (positive and value <= 0) or (unit_interval and not 0 <= value <= 1):
        raise ValueError(f"Invalid {name}")
    return value


def _spec(critic):
    if not isinstance(critic, WholeMatchingCritic):
        raise TypeError("Expected a WholeMatchingCritic")
    tensors = list(critic.state_dict().values())
    spec = {(t.device, t.dtype) for t in tensors if t.is_floating_point()}
    if len(spec) != 1 or not all(torch.isfinite(t).all() for t in tensors):
        raise ValueError("Critic tensors must be finite and use one device/dtype")
    return next(iter(spec))


def _storage_keys(model):
    if not isinstance(model, nn.Module):
        return set()
    return {(v.device, v.untyped_storage().data_ptr()) for v in model.state_dict().values() if v.numel()}


def _frozen_target(target):
    _spec(target)
    if any(m.training for m in target.modules()) or any(p.requires_grad or p.grad is not None for p in target.parameters()):
        raise ValueError("Target critic must be frozen, in eval mode, and have no gradients")


def _compatible(critic, target):
    if _spec(critic) != _spec(target) or critic.config != target.config:
        raise ValueError("Online and target critic configurations/device/dtype must match")
    source, destination = critic.state_dict(), target.state_dict()
    if source.keys() != destination.keys() or any(source[k].shape != destination[k].shape for k in source):
        raise ValueError("Online and target critic state schemas must match")
    if _storage_keys(critic) & _storage_keys(target):
        raise ValueError("Online and target critic must own independent tensor storage")
    _frozen_target(target)


def make_target_critic(critic: WholeMatchingCritic) -> WholeMatchingCritic:
    """Independent exact copy; no RNG consumption or changes to the source."""
    _spec(critic)
    # PyG Linear.__deepcopy__ initializes temporary CPU layers before copying
    # their weights. Preserve the caller's RNG despite those discarded draws.
    with torch.random.fork_rng(devices=[]):
        target = deepcopy(critic).eval().requires_grad_(False)
    target.zero_grad(set_to_none=True)
    _compatible(critic, target)
    return target


@torch.no_grad()
def polyak_update(critic: WholeMatchingCritic, target: WholeMatchingCritic, rate: float = 0.005):
    """target <- (1-rate)*target + rate*online, after the online update."""
    rate = _number(rate, "Polyak rate", unit_interval=True)
    _compatible(critic, target)
    source_state = critic.state_dict()
    for name, destination in target.state_dict().items():
        source = source_state[name]
        if destination.is_floating_point():
            destination.lerp_(source, rate)
        else:
            destination.copy_(source)


def _policy(actor, buffer_policy):
    if not isinstance(actor, nn.Module) or not callable(getattr(actor, "edge_scores", None)):
        raise TypeError("Actor must be an nn.Module exposing edge_scores(graph)")
    if not callable(getattr(buffer_policy, "predict", None)):
        raise TypeError("Buffer policy must expose predict(graph)")
    if isinstance(buffer_policy, nn.Module) and any(p.requires_grad for p in buffer_policy.parameters()):
        raise ValueError("Buffer policy parameters must be frozen")
    if _storage_keys(actor) & _storage_keys(buffer_policy):
        raise ValueError("Actor and buffer policy must own independent tensor storage")


@contextmanager
def _evaluation(*models):
    # Restore individual flags, including a caller's mixed submodule modes.
    modes = {m: m.training for model in models if isinstance(model, nn.Module) for m in model.modules()}
    try:
        for model in models:
            if isinstance(model, nn.Module):
                model.eval()
        yield
    finally:
        for module, training in modes.items():
            module.training = training


@torch.no_grad()
def decode_next_actions(states: GraphStateBatch, actor, buffer_policy) -> GraphStateBatch:
    """Decode each compact successor independently, preserving its pair order.

    Actor/buffer inference is in evaluation mode without autograd; original
    module modes and input tensors are preserved. No noise or Q maximization.
    """
    if not isinstance(states, GraphStateBatch):
        raise TypeError("Successors must be a GraphStateBatch")
    states.validate()
    if states.done.any() or states.actions is not None or states.buffers is not None:
        raise ValueError("Decode only nonterminal successors without existing controls")
    _policy(actor, buffer_policy)
    owned = states.to(states.critic.x.device)
    with _evaluation(actor, buffer_policy):
        scores = actor.edge_scores(owned.actor)
        buffers = buffer_policy.predict(owned.actor)
    count = int(owned.pair_ptr[-1])
    if (not isinstance(scores, torch.Tensor) or scores.shape != (count,) or not scores.is_floating_point()
            or not torch.isfinite(scores).all()):
        raise ValueError("Actor must return finite floating scores in prediction-edge order")
    if (not isinstance(buffers, torch.Tensor) or buffers.shape != (count,) or buffers.is_complex()
            or not ((buffers == 0) | (buffers == 1)).all()):
        raise ValueError("Buffer policy must return aligned binary predictions")
    actions = []
    for i, part in enumerate(owned.split_pair_values(scores)):
        left, right = (int(v) for v in owned.pair_ptr[i:i+2])
        src, dst = owned.actor.edges_eval_index[:, left:right]
        actions.append(solve_progress_matching(src, dst, part).detach().to(device=owned.critic.x.device, dtype=torch.long))
    result = replace(owned, actions=torch.cat(actions),
                     buffers=buffers.detach().to(device=owned.critic.x.device, dtype=torch.long).clone())
    result.validate()
    return result


def _checked_batch(batch, device):
    if not isinstance(batch, ReplayBatch):
        raise TypeError("Critic learning requires a ReplayBatch")
    if not isinstance(batch.states, GraphStateBatch):
        raise ValueError("Current states must be a GraphStateBatch")
    batch.states.validate()
    n = batch.states.num_graphs
    if batch.states.actions is None or batch.states.buffers is None or batch.states.done.any():
        raise ValueError("Current states must be nonterminal with actions and buffers")
    input_device = batch.states.critic.x.device
    if (not isinstance(batch.rewards, torch.Tensor) or batch.rewards.shape != (n,)
            or not batch.rewards.is_floating_point() or not torch.isfinite(batch.rewards).all()
            or not isinstance(batch.done, torch.Tensor) or batch.done.shape != (n,) or batch.done.dtype != torch.bool
            or not isinstance(batch.next_indices, torch.Tensor) or batch.next_indices.dtype != torch.long
            or batch.next_indices.ndim != 1
            or any(t.device != input_device for t in (batch.rewards, batch.done, batch.next_indices))):
        raise ValueError("Invalid replay rewards, terminal flags, or successor indices")
    expected = (~batch.done).nonzero().flatten()
    if not torch.equal(expected, batch.next_indices):
        raise ValueError("Successor indices must identify precisely the nonterminal transitions")
    if expected.numel() == 0:
        if batch.next_states is not None:
            raise ValueError("All-terminal batches must have no successor graphs")
    else:
        successors = batch.next_states
        if not isinstance(successors, GraphStateBatch) or successors.num_graphs != expected.numel():
            raise ValueError("Missing or misaligned nonterminal successor graphs")
        successors.validate()
        if (successors.done.any() or successors.actions is not None or successors.buffers is not None
                or successors.critic.x.device != input_device):
            raise ValueError("Successors must be undecoded nonterminal graphs on the batch device")
        for name in ("n_jobs", "n_workers", "horizon_scales"):
            if not torch.equal(getattr(batch.states, name)[expected], getattr(successors, name)):
                raise ValueError("Successor graph counts/scales do not align with transitions")
        if tuple(batch.states.instance_ids[i] for i in expected.tolist()) != successors.instance_ids:
            raise ValueError("Successor instance identifiers do not align with transitions")
    return batch.to(device)


@torch.no_grad()
def compute_td_targets(batch: ReplayBatch, target: WholeMatchingCritic, actor, buffer_policy) -> torch.Tensor:
    """Detached gamma=1 targets; terminal rows equal their rewards exactly."""
    _frozen_target(target)
    device, dtype = _spec(target)
    owned = _checked_batch(batch, device)
    values = owned.rewards.to(dtype).clone()
    if owned.next_states is not None:
        decoded = decode_next_actions(owned.next_states, actor, buffer_policy)
        bootstrap = target(decoded)
        values.index_add_(0, owned.next_indices, bootstrap)
    if not torch.isfinite(values).all():
        raise ValueError("TD targets must be finite")
    return values.detach()


@dataclass(frozen=True)
class CriticUpdate:
    loss: float
    q_mean: float
    target_mean: float
    mean_abs_td_error: float
    grad_norm: float  # Before clipping.
    update_index: int
    batch_size: int
    bootstrap_count: int


@torch.no_grad()
def compute_n_step_targets(batch, target, actor, buffer_policy):
    """Add one current-policy bootstrap to gamma-one reward sums."""
    _frozen_target(target)
    device, dtype = _spec(target)
    values = batch.reward_sums.detach().to(device=device, dtype=dtype).clone()
    if batch.bootstrap_states is not None:
        decoded = decode_next_actions(batch.bootstrap_states, actor, buffer_policy)
        values.index_add_(0, batch.bootstrap_indices.to(device), target(decoded))
    if not torch.isfinite(values).all():
        raise ValueError("N-step TD targets must be finite")
    return values


class CriticLearner:
    """Own Adam/target state; update only the supplied online critic in place.

    Actor and frozen buffers are referenced for no-grad next-action inference.
    No actor optimizer, collection loop, replay persistence, or resume is added.
    """

    def __init__(self, critic: WholeMatchingCritic, actor, buffer_policy, learning_rate: float = 1e-3,
                 polyak_rate: float = 0.005, max_grad_norm: float = 1.0):
        _spec(critic)
        _policy(actor, buffer_policy)
        if not all(p.requires_grad for p in critic.parameters()):
            raise ValueError("Online critic parameters must be trainable")
        if _storage_keys(critic) & (_storage_keys(actor) | _storage_keys(buffer_policy)):
            raise ValueError("Critic parameters must be independent of actor and buffer weights")
        self._learning_rate = _number(learning_rate, "learning rate", positive=True)
        self._polyak_rate = _number(polyak_rate, "Polyak rate", unit_interval=True)
        self._max_grad_norm = _number(max_grad_norm, "gradient norm limit", positive=True)
        self.critic, self.actor, self.buffer_policy = critic, actor, buffer_policy
        self.target = make_target_critic(critic)
        self.optimizer = torch.optim.Adam(critic.parameters(), lr=self._learning_rate)
        self._update_count = 0

    @property
    def update_count(self):
        return self._update_count

    @property
    def config(self):
        return {"version": CRITIC_LEARNING_VERSION, "gamma": 1.0, "optimizer": "Adam",
                "learning_rate": self._learning_rate, "polyak_rate": self._polyak_rate,
                "max_grad_norm": self._max_grad_norm, "critic_config": self.critic.config}

    def update(self, batch: ReplayBatch) -> CriticUpdate:
        _compatible(self.critic, self.target)
        _policy(self.actor, self.buffer_policy)
        device, _ = _spec(self.critic)
        owned = _checked_batch(batch, device)
        targets = compute_td_targets(owned, self.target, self.actor, self.buffer_policy)
        return self._update_targets(owned.states, targets, owned.next_indices.numel())

    def update_n_step(self, batch) -> CriticUpdate:
        _compatible(self.critic, self.target)
        _policy(self.actor, self.buffer_policy)
        device, _ = _spec(self.critic)
        targets = compute_n_step_targets(batch, self.target, self.actor, self.buffer_policy)
        return self._update_targets(batch.states.to(device), targets, batch.bootstrap_indices.numel())

    def _update_targets(self, states, targets, bootstrap_count):
        predictions = self.critic(states)
        loss = F.mse_loss(predictions, targets)
        if not torch.isfinite(loss):
            raise ValueError("Critic loss must be finite")
        self.optimizer.zero_grad(set_to_none=True)
        try:
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(self.critic.parameters(), self._max_grad_norm,
                                                 error_if_nonfinite=True)
        except Exception:
            self.optimizer.zero_grad(set_to_none=True)
            raise
        self.optimizer.step()
        polyak_update(self.critic, self.target, self._polyak_rate)
        self._update_count += 1
        return CriticUpdate(float(loss.detach()), float(predictions.detach().mean()), float(targets.mean()),
                            float((predictions.detach()-targets).abs().mean()), float(norm), self.update_count,
                            states.num_graphs, bootstrap_count)
