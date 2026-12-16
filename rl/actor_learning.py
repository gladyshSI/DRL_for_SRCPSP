"""Structured actor updates with independent Gaussian matching/FY streams."""

from dataclasses import dataclass, replace
import hashlib

import torch
from torch import nn

from rl.critic_learning import _evaluation, _number, _policy, _spec, _storage_keys
from rl.matching_adapter import solve_progress_matching
from rl.replay_buffer import _positive_int
from rl.state_batching import GraphStateBatch, _binary, batch_graph_states


ACTOR_LEARNING_VERSION = "actor-critic-weighted-fy-v1"
ACTOR_TARGET_VERSION = "actor-target-estimators-v2"
_STREAMS = ("forward", "backward", "fy")


def _states(batch):
    if not isinstance(batch, GraphStateBatch):
        raise TypeError("Actor learning requires a GraphStateBatch")
    batch.validate()
    if batch.done.any():
        raise ValueError("Actor sampling/updates require nonterminal states")
    return replace(batch.snapshot(), actions=None, buffers=None)


def _scores(scores, count):
    if (not isinstance(scores, torch.Tensor) or scores.shape != (count,) or not scores.is_floating_point()
            or not torch.isfinite(scores).all()):
        raise ValueError("Actor scores must be finite floating values aligned with prediction edges")


class MatchingSampler:
    """Local CPU RNGs: forward rollout, backward candidates, independent FY.

    Sampling returns a tuple of binary long [n_samples,P_g] CPU matrices,
    retaining duplicate matchings and each graph's original prediction order.
    Gaussian draws use float64 on CPU, independently of the model device.
    """

    def __init__(self, seed: int = 0, forward_noise: float = 0.1, backward_noise: float = 0.2,
                 fy_noise: float = 0.1):
        if type(seed) is not int or not 0 <= seed < 2**63:
            raise ValueError("Actor sampler seed must be an integer in [0, 2**63)")
        self._seed = seed
        self._noise = {name: _number(value, f"{name} noise") for name, value in
                       zip(_STREAMS, (forward_noise, backward_noise, fy_noise))}
        if any(value < 0 for value in self._noise.values()):
            raise ValueError("Noise scales must be nonnegative")
        self._generators = {}
        for name in _STREAMS:
            digest = hashlib.sha256(f"{ACTOR_LEARNING_VERSION}:{seed}:{name}".encode()).digest()
            stream_seed = int.from_bytes(digest[:8], "little") % 2**63
            self._generators[name] = torch.Generator(device="cpu").manual_seed(stream_seed)

    @property
    def config(self):
        return {"version": ACTOR_LEARNING_VERSION, "seed": self._seed, "distribution": "gaussian",
                "forward_noise": self._noise["forward"], "backward_noise": self._noise["backward"],
                "fy_noise": self._noise["fy"], "sampling_device": "cpu", "sampling_dtype": "float64"}

    def get_rng_state(self) -> dict[str, torch.Tensor]:
        return {name: generator.get_state().clone() for name, generator in self._generators.items()}

    def set_rng_state(self, states):
        """Restore all streams transactionally; no global RNG is touched."""
        if not isinstance(states, dict) or set(states) != set(_STREAMS):
            raise ValueError("Provide precisely the forward/backward/fy RNG states")
        staged = {}
        for name, state in states.items():
            if (not isinstance(state, torch.Tensor) or state.device.type != "cpu"
                    or state.dtype != torch.uint8 or state.ndim != 1):
                raise ValueError("Sampler RNG states must be CPU byte vectors")
            generator = torch.Generator(device="cpu")
            generator.set_state(state.clone())
            staged[name] = generator
        self._generators = staged

    @torch.no_grad()
    def sample(self, states: GraphStateBatch, scores: torch.Tensor, *, stream: str, n_samples: int = 1):
        if stream not in _STREAMS:
            raise ValueError("Unknown actor sampling stream")
        _positive_int(n_samples, "n_samples")
        owned = _states(states)
        _scores(scores, int(owned.pair_ptr[-1]))
        scores = scores.detach().cpu().double()
        result = []
        for i, part in enumerate(owned.split_pair_values(scores)):
            left, right = (int(v) for v in owned.pair_ptr[i:i+2])
            src, dst = owned.actor.edges_eval_index[:, left:right]
            actions = []
            for _ in range(n_samples):
                noise = torch.randn(part.shape, dtype=torch.float64, generator=self._generators[stream])
                utility = part + self._noise[stream] * noise
                actions.append(solve_progress_matching(src, dst, utility).long())
            result.append(torch.stack(actions))
        return tuple(result)


@torch.no_grad()
def softmax_matching_target(actions: torch.Tensor, q_values: torch.Tensor, temperature: float = 0.01):
    """One graph's convex matching target; preserve duplicate multiplicity."""
    temperature = _number(temperature, "temperature", positive=True)
    if (not isinstance(actions, torch.Tensor) or actions.ndim != 2 or min(actions.shape) < 1
            or actions.is_complex() or not ((actions == 0) | (actions == 1)).all() or not actions.any(dim=1).all()):
        raise ValueError("Candidate actions must be nonempty binary rows")
    if (not isinstance(q_values, torch.Tensor) or q_values.shape != (actions.shape[0],)
            or not q_values.is_floating_point() or not torch.isfinite(q_values).all()):
        raise ValueError("Provide one finite Q value per candidate")
    q_values = q_values.detach().cpu().double()
    weights = torch.softmax((q_values - q_values.max()) / temperature, dim=0)
    target = (weights[:, None] * actions.detach().cpu().double()).sum(0)
    if not torch.isfinite(weights).all() or not torch.isfinite(target).all():
        raise ValueError("Nonfinite critic-weighted matching target")
    return target, weights


@dataclass(frozen=True)
class ActorTargets:
    weighted_actions: torch.Tensor  # [P_total], CPU float64, detached.
    fy_actions: torch.Tensor
    candidates: tuple[torch.Tensor, ...]  # One [K,P_g] long tensor per graph.
    q_values: torch.Tensor  # [G,K]
    weights: torch.Tensor  # [G,K]
    buffers: torch.Tensor  # [P_total], current frozen predictions, not replay controls.


@torch.no_grad()
def build_actor_targets(states, scores, critic, buffer_policy, sampler: MatchingSampler, *,
                        n_candidates: int = 16, n_fy_samples: int = 16, temperature: float = 0.01,
                        critic_chunk_size: int = 16, target_estimator: str = "independent") -> ActorTargets:
    """Critic-weighted backward candidates and an independent FY response.

    Flatten candidates in graph-major order and score bounded chunks. Each
    candidate is a complete matching with the SAME aligned frozen buffers for
    its source state. Neither source models nor input tensors are modified.
    """
    for name, value in (("n_candidates", n_candidates), ("n_fy_samples", n_fy_samples),
                        ("critic_chunk_size", critic_chunk_size)):
        _positive_int(value, name)
    temperature = _number(temperature, "temperature", positive=True)
    if target_estimator not in ("independent", "shared_samples"):
        raise ValueError("Unknown actor target estimator")
    if target_estimator == "shared_samples" and sampler.config["backward_noise"] != sampler.config["fy_noise"]:
        raise ValueError("Shared samples require matching perturbation scales")
    if not isinstance(sampler, MatchingSampler):
        raise TypeError("Provide a MatchingSampler")
    device, _ = _spec(critic)
    if not callable(getattr(buffer_policy, "predict", None)):
        raise TypeError("Buffer policy must expose predict(graph)")
    if isinstance(buffer_policy, nn.Module) and any(p.requires_grad for p in buffer_policy.parameters()):
        raise ValueError("Buffer policy parameters must be frozen")
    owned = _states(states)
    count = int(owned.pair_ptr[-1])
    _scores(scores, count)
    with _evaluation(critic, buffer_policy):
        buffers = _binary(buffer_policy.predict(owned.actor), count, "predicted buffers")
        candidates = sampler.sample(owned, scores, stream="backward", n_samples=n_candidates)
        fy = (candidates if target_estimator == "shared_samples"
              else sampler.sample(owned, scores, stream="fy", n_samples=n_fy_samples))
        local_states = owned.unbatch()
        local_buffers = owned.split_pair_values(buffers)
        values = []
        total = owned.num_graphs * n_candidates
        for start in range(0, total, critic_chunk_size):
            positions = range(start, min(total, start + critic_chunk_size))
            graph_ids = [position // n_candidates for position in positions]
            controls = [candidates[g][position % n_candidates] for position, g in zip(positions, graph_ids)]
            batch = batch_graph_states([local_states[g] for g in graph_ids], actions=controls,
                                       buffers=[local_buffers[g] for g in graph_ids]).to(device)
            predicted = critic(batch)
            if predicted.shape != (len(graph_ids),) or not torch.isfinite(predicted).all():
                raise ValueError("Critic must return one finite Q value per candidate matching")
            values.append(predicted.detach().cpu().double())
    q_values = torch.cat(values).reshape(owned.num_graphs, n_candidates)
    targets, weights = zip(*(softmax_matching_target(action, q, temperature)
                             for action, q in zip(candidates, q_values)))
    return ActorTargets(torch.cat(targets), torch.cat([a.double().mean(0) for a in fy]), candidates,
                        q_values, torch.stack(weights), buffers)


def actor_surrogate(scores: torch.Tensor, targets: ActorTargets, num_graphs: int) -> torch.Tensor:
    """Gradient is (FY mean - weighted matching)/G; sum edges within a graph."""
    _positive_int(num_graphs, "num_graphs")
    _scores(scores, targets.weighted_actions.numel())
    if (targets.fy_actions.shape != scores.shape or not torch.isfinite(targets.fy_actions).all()
            or not torch.isfinite(targets.weighted_actions).all()):
        raise ValueError("Invalid actor target dimensions/values")
    direction = (targets.fy_actions - targets.weighted_actions).detach().to(device=scores.device, dtype=scores.dtype)
    return torch.sum(scores * direction) / num_graphs


@dataclass(frozen=True)
class ActorUpdate:
    loss: float  # A surrogate, not a validation/model-selection objective.
    grad_norm: float  # Before clipping.
    mean_candidate_q: float
    mean_weight_entropy: float
    mean_unique_candidates: float
    direction_norm: float
    update_index: int
    num_graphs: int
    skipped: bool = False
    mean_q_spread: float = 0.0
    mean_q_spread_over_temperature: float = 0.0
    mean_score_std: float = 0.0
    mean_noise_to_score_std: float = 0.0
    mean_greedy_candidate_fraction: float = 0.0
    mean_top_candidate_weight: float = 0.0


class ActorLearner:
    """Actor-only Adam; read-only critic/frozen buffers and isolated RNG streams.

    The future trainer enforces critic warmup and actor update cadence. This
    class implements a single requested update and never writes checkpoints.
    """

    def __init__(self, actor, critic, buffer_policy, *, seed: int = 0, learning_rate: float = 1e-5,
                 temperature: float = 0.01, n_candidates: int = 16, n_fy_samples: int = 16,
                 forward_noise: float = 0.1, backward_noise: float = 0.2, fy_noise: float = 0.1,
                 max_grad_norm: float = 1.0, critic_chunk_size: int = 16,
                 target_estimator: str = "independent", skip_flat_updates: bool = False):
        _policy(actor, buffer_policy)
        _spec(critic)
        parameters = list(actor.parameters())
        if not parameters or not all(p.requires_grad for p in parameters):
            raise ValueError("Actor parameters must be trainable")
        if _storage_keys(critic) & (_storage_keys(actor) | _storage_keys(buffer_policy)):
            raise ValueError("Actor, critic and buffer policy must own independent storage")
        self._learning_rate = _number(learning_rate, "learning rate", positive=True)
        self._temperature = _number(temperature, "temperature", positive=True)
        self._max_grad_norm = _number(max_grad_norm, "gradient norm limit", positive=True)
        self._n_candidates = _positive_int(n_candidates, "n_candidates")
        self._n_fy_samples = _positive_int(n_fy_samples, "n_fy_samples")
        self._critic_chunk_size = _positive_int(critic_chunk_size, "critic_chunk_size")
        self.sampler = MatchingSampler(seed, forward_noise, backward_noise, fy_noise)
        if target_estimator not in ("independent", "shared_samples"):
            raise ValueError("Unknown actor target estimator")
        if target_estimator == "shared_samples" and backward_noise != fy_noise:
            raise ValueError("Shared samples require matching perturbation scales")
        if type(skip_flat_updates) is not bool:
            raise ValueError("skip_flat_updates must be boolean")
        self.target_estimator, self.skip_flat_updates = target_estimator, skip_flat_updates
        self.actor, self.critic, self.buffer_policy = actor, critic, buffer_policy
        self.optimizer = torch.optim.Adam(parameters, lr=self._learning_rate)
        self._update_count = 0

    @property
    def update_count(self):
        return self._update_count

    @property
    def config(self):
        return {**self.sampler.config, "learning_rate": self._learning_rate, "temperature": self._temperature,
                "n_candidates": self._n_candidates, "n_fy_samples": self._n_fy_samples,
                "max_grad_norm": self._max_grad_norm, "critic_chunk_size": self._critic_chunk_size,
                "optimizer": "Adam", "target_version": ACTOR_TARGET_VERSION,
                "target_estimator": self.target_estimator, "skip_flat_updates": self.skip_flat_updates}

    @torch.no_grad()
    def sample_forward(self, states: GraphStateBatch) -> GraphStateBatch:
        """One exploratory rollout matching per graph using only the forward RNG."""
        _policy(self.actor, self.buffer_policy)
        owned = _states(states)
        with _evaluation(self.actor, self.buffer_policy):
            scores = self.actor.edge_scores(owned.actor)
            buffers = _binary(self.buffer_policy.predict(owned.actor), int(owned.pair_ptr[-1]), "predicted buffers")
        actions = self.sampler.sample(owned, scores, stream="forward", n_samples=1)
        result = replace(owned, actions=torch.cat([a[0] for a in actions]), buffers=buffers)
        result.validate()
        return result

    def update(self, states: GraphStateBatch) -> ActorUpdate:
        _policy(self.actor, self.buffer_policy)
        owned = _states(states)
        rng_before = self.sampler.get_rng_state()
        try:
            with _evaluation(self.actor):
                scores = self.actor.edge_scores(owned.actor)
            _scores(scores, int(owned.pair_ptr[-1]))
            if not scores.requires_grad:
                raise ValueError("Actor scores must retain their autograd graph")
            targets = build_actor_targets(owned, scores, self.critic, self.buffer_policy, self.sampler,
                                          n_candidates=self._n_candidates, n_fy_samples=self._n_fy_samples,
                                          temperature=self._temperature, critic_chunk_size=self._critic_chunk_size,
                                          target_estimator=self.target_estimator)
            loss = actor_surrogate(scores, targets, owned.num_graphs)
            if not torch.isfinite(loss):
                raise ValueError("Actor surrogate must be finite")
            self.optimizer.zero_grad(set_to_none=True)
            spread = targets.q_values.max(1).values-targets.q_values.min(1).values
            skipped = self.skip_flat_updates and bool((spread == 0).all())
            if skipped:
                norm = 0.0
            else:
                loss.backward()
                norm = torch.nn.utils.clip_grad_norm_(self.actor.parameters(), self._max_grad_norm,
                                                     error_if_nonfinite=True)
        except Exception:
            self.optimizer.zero_grad(set_to_none=True)
            self.sampler.set_rng_state(rng_before)
            raise
        if not skipped:
            self.optimizer.step()
            self._update_count += 1
        probabilities = targets.weights.detach()
        entropy = -(probabilities * probabilities.clamp_min(torch.finfo(torch.float64).tiny).log()).sum(1)
        score_stds, greedy_fractions = [], []
        for i, part in enumerate(owned.split_pair_values(scores.detach())):
            score_stds.append(float(part.double().std(unbiased=False)))
            left, right = int(owned.pair_ptr[i]), int(owned.pair_ptr[i+1])
            src, dst = owned.actor.edges_eval_index[:, left:right]
            greedy = solve_progress_matching(src, dst, part).cpu().long()
            greedy_fractions.append(float((targets.candidates[i] == greedy).all(1).double().mean()))
        mean_std = sum(score_stds)/len(score_stds)
        return ActorUpdate(float(loss.detach()), float(norm), float(targets.q_values.detach().mean()), float(entropy.mean()),
                           sum(a.unique(dim=0).shape[0] for a in targets.candidates) / owned.num_graphs,
                           float((targets.fy_actions-targets.weighted_actions).detach().norm()), self.update_count,
                           owned.num_graphs, skipped, float(spread.mean()), float(spread.mean())/self._temperature,
                           mean_std, self.sampler.config["backward_noise"]/max(mean_std, 1e-12),
                           sum(greedy_fractions)/len(greedy_fractions), float(probabilities.max(1).values.mean()))
