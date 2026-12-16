"""Owned actor/full-critic tensor snapshots from observable calibration only."""

from dataclasses import dataclass, fields, replace
from math import log1p

import numpy as np
import torch
from torch_geometric.data import Data

from experiments.use_coaml_model_for_sch import partial_sch_to_cropped_data_with_com_node
from lib.schedule import Schedule
from rl.rewards import _integer, _problem_data
from rl.scheduling_env import SchedulingEnv
from rl.stochastic_instances import ObservableInstance


CRITIC_STATE_VERSION = "critic-calibration-state-v1"
CRITIC_FEATURES = (
    "is_job", "is_worker", "scheduled", "candidate", "nominal_duration",
    "observed_min", "observed_max", "observed_mean", "observed_variance",
    "planned_start", "planned_end", "worker_availability", "is_source", "is_sink",
    "observed_q10", "observed_q50", "observed_q90", "observed_q99", "log_calibration_count",
)
CRITIC_EDGE_TYPES = ("precedence", "reverse_precedence", "worker_order", "reverse_worker_order",
                     "job_worker", "worker_job")
CONTEXT_FEATURES = ("scheduled_fraction", "candidate_fraction", "log_jobs", "log_workers", "capped", "cap_over_horizon")


def _owned(value, device):
    if isinstance(value, torch.Tensor):
        return value.detach().to(device).clone()
    if isinstance(value, Data):
        return value.clone().apply(lambda tensor: tensor.detach().to(device).clone())
    return value


def _graph_copy(graph):
    if not isinstance(graph, Data) or any(not isinstance(graph[key], torch.Tensor) for key in ("x", "edge_index", "edge_attr", "edges_eval_index")):
        raise ValueError("Actor graph must contain node, encoder, and prediction tensors")
    return Data(**{key: _owned(graph[key], "cpu") for key in ("x", "edge_index", "edge_attr", "edges_eval_index")})


def _encoder_signature(graph):
    if (graph.edge_index.dtype != torch.long or graph.edge_index.ndim != 2 or graph.edge_index.shape[0] != 2
            or graph.edge_attr.shape != (graph.edge_index.shape[1], 6)):
        raise ValueError("Invalid actor encoder edges")
    return sorted(tuple(pair) + tuple(attributes) for pair, attributes in
                  zip(graph.edge_index.T.tolist(), graph.edge_attr.tolist()))


@dataclass(frozen=True)
class GraphState:
    actor: Data | None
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
    n_jobs: int
    n_workers: int
    horizon_scale: int
    done: bool
    instance_id: str
    feature_version: str = CRITIC_STATE_VERSION

    @property
    def pair_count(self):
        return self.pair_job_ids.numel()

    def to(self, device) -> "GraphState":
        """Independent detached copy, including when the device is unchanged."""
        return replace(self, **{f.name: _owned(getattr(self, f.name), device) for f in fields(self)})

    def snapshot(self) -> "GraphState":
        return self.to("cpu")

    def validate(self):
        """Check identities, edge alignment, masks, and device consistency."""
        n, m = _integer(self.n_jobs, "n_jobs", 2), _integer(self.n_workers, "n_workers", 1)
        _integer(self.horizon_scale, "horizon_scale", 1)
        if self.feature_version != CRITIC_STATE_VERSION or type(self.done) is not bool:
            raise ValueError("Unsupported critic feature version or done flag")
        device = self.critic.x.device
        for graph, width in ((self.critic, 19), (self.actor, 12)):
            if graph is None:
                continue
            if graph.x.ndim != 2 or graph.x.shape[1] != width or graph.x.dtype != torch.float32:
                raise ValueError("Invalid node feature shape/dtype")
            if graph.edge_index.dtype != torch.long or graph.edge_index.ndim != 2 or graph.edge_index.shape[0] != 2:
                raise ValueError("Edges must be torch.long [2,E]")
            if graph.edge_attr.shape != (graph.edge_index.shape[1], 6):
                raise ValueError("Encoder edges require six attributes")
            if graph.edge_index.numel() and (graph.edge_index.min() < 0 or graph.edge_index.max() >= graph.num_nodes):
                raise ValueError("Encoder edge outside its graph")
            for _, value in graph:
                if isinstance(value, torch.Tensor) and (value.device != device or value.requires_grad or not torch.isfinite(value).all()):
                    raise ValueError("State tensors must be finite, detached, and on one device")
        if self.critic.num_nodes != n + m or self.context.shape != (6,):
            raise ValueError("Full critic graph/context dimensions disagree")
        if self.context.dtype != torch.float32 or self.context.device != device or self.context.requires_grad or not torch.isfinite(self.context).all():
            raise ValueError("Invalid context tensor")
        edge_type = self.critic.edge_type
        if (edge_type.dtype != torch.long or edge_type.shape != (self.critic.edge_index.shape[1],)
                or (edge_type < 0).any() or (edge_type >= 6).any()
                or not torch.equal(self.critic.edge_attr, torch.nn.functional.one_hot(edge_type, num_classes=6).float())):
            raise ValueError("Critic edge labels and attributes disagree")
        x = self.critic.x
        if not ((x[:n, 0] == 1).all() and (x[:n, 1] == 0).all() and (x[n:, 0] == 0).all() and (x[n:, 1] == 1).all()):
            raise ValueError("Critic job/worker node flags disagree")
        if not (((x[:, 2:4] == 0) | (x[:, 2:4] == 1)).all()):
            raise ValueError("Scheduling masks must be binary")
        a = 0 if self.actor is None else self.actor.num_nodes
        lengths = {"job_to_actor": n, "worker_to_actor": m, "job_to_critic": n, "worker_to_critic": m,
                   "actor_to_critic": a, "critic_to_actor": n + m, "worker_tail_jobs": m,
                   "pair_job_ids": self.pair_count, "pair_worker_ids": self.pair_count}
        for name, length in lengths.items():
            value = getattr(self, name)
            if value.shape != (length,) or value.dtype != torch.long or value.device != device or value.requires_grad:
                raise ValueError(f"Invalid {name} mapping")
        if self.critic_pairs.shape != (2, self.pair_count) or self.critic_pairs.dtype != torch.long or self.critic_pairs.device != device:
            raise ValueError("Invalid critic prediction pairs")
        jobs = torch.arange(n, device=device)
        workers = torch.arange(m, device=device)
        if not torch.equal(self.job_to_critic, jobs) or not torch.equal(self.worker_to_critic, n + workers):
            raise ValueError("Critic IDs must be all jobs followed by all workers")
        if (self.worker_tail_jobs < -1).any() or (self.worker_tail_jobs >= n).any():
            raise ValueError("Invalid worker tail job IDs")
        scheduled = self.critic.x[:n, 2].bool()
        candidate = self.critic.x[:n, 3].bool()
        if (scheduled & candidate).any() or self.done != bool(scheduled.all()):
            raise ValueError("Scheduling masks and terminal flag disagree")
        if self.done:
            if self.actor is not None or self.pair_count or (self.job_to_actor != -1).any() or (self.worker_to_actor != -1).any() or (self.critic_to_actor != -1).any():
                raise ValueError("Terminal states must have no actor graph or prediction pairs")
            return
        unscheduled = jobs[~scheduled]
        u = unscheduled.numel()
        expected_jobs = torch.full((n,), -1, dtype=torch.long, device=device)
        expected_jobs[unscheduled] = torch.arange(u, device=device)
        expected_a2c = torch.cat((unscheduled, n + workers, torch.tensor([-1], device=device)))
        expected_c2a = torch.cat((expected_jobs, u + workers))
        if (self.actor is None or a != u + m + 1 or not torch.equal(self.job_to_actor, expected_jobs)
                or not torch.equal(self.worker_to_actor, u + workers) or not torch.equal(self.actor_to_critic, expected_a2c)
                or not torch.equal(self.critic_to_actor, expected_c2a)):
            raise ValueError("Actor/critic node mappings disagree")
        if ((self.pair_worker_ids < 0).any() or (self.pair_worker_ids >= m).any()
                or (self.pair_job_ids < 0).any() or (self.pair_job_ids >= n).any()):
            raise ValueError("Prediction pairs refer to unknown jobs/workers")
        keys = self.pair_worker_ids * n + self.pair_job_ids
        if (self.pair_count != m * int(candidate.sum()) or self.pair_count == 0
                or keys.unique().numel() != self.pair_count or not candidate[self.pair_job_ids].all()):
            raise ValueError("Prediction pairs must form the complete worker/candidate graph")
        actor_pairs = torch.stack((self.worker_to_actor[self.pair_worker_ids], self.job_to_actor[self.pair_job_ids]))
        critic_pairs = torch.stack((self.worker_to_critic[self.pair_worker_ids], self.job_to_critic[self.pair_job_ids]))
        if not torch.equal(self.actor.edges_eval_index, actor_pairs) or not torch.equal(self.critic_pairs, critic_pairs):
            raise ValueError("Prediction-edge ordering is inconsistent with physical IDs")


def build_graph_state(
    observed: ObservableInstance, schedule: Schedule, *, actor_graph: Data | None = None,
    makespan_cap: int | None = None,
) -> GraphState:
    """Snapshot all observable state, with unchanged legacy actor features.

    Full critic nodes: job j -> j, worker w -> n_jobs+w. A machine's actor node
    maps to its WORKER, not its last job; the communication node maps to -1.
    Supplied actor graphs may permute prediction edges; encoder/features must
    match the current schedule. Terminal states have actor=None and no pairs.
    """
    if not isinstance(observed, ObservableInstance) or not isinstance(schedule, Schedule):
        raise TypeError("Expected ObservableInstance and Schedule; hidden sources are not state inputs")
    problem, reference = schedule.get_problem(), observed.problem
    nominal, supports, probs = _problem_data(problem)
    reference_nominal, reference_supports, reference_probs = _problem_data(reference)
    edges = lambda p: {(j, k) for j, successors in p.graph.get_copy_of_all_edges().items() for k in successors}
    if (problem.n_workers != reference.n_workers or not np.array_equal(nominal, reference_nominal)
            or edges(problem) != edges(reference) or problem.graph.get_all_ids() != reference.graph.get_all_ids()):
        raise ValueError("Schedule and observable instance describe different problems")
    for values, probabilities, rv, rp in zip(supports, probs, reference_supports, reference_probs):
        order, ro = np.argsort(values), np.argsort(rv)
        if not np.array_equal(values[order], rv[ro]) or not np.allclose(probabilities[order], rp[ro], rtol=0, atol=1e-12):
            raise ValueError("Schedule distributions differ from observable calibration")
    SchedulingEnv._validate_problem(problem)
    SchedulingEnv._check_feasibility(schedule)
    n, m = problem.n_jobs, problem.n_workers
    calibration = observed.calibration_samples
    if calibration.dtype != np.int64 or calibration.ndim != 2 or calibration.shape[1] != n or calibration.shape[0] < 1 or (calibration < 0).any():
        raise ValueError("Calibration must be nonempty nonnegative int64 [K,n_jobs]")
    for j in range(n):
        values, counts = np.unique(calibration[:, j], return_counts=True)
        order = np.argsort(reference_supports[j])
        if not np.array_equal(values, reference_supports[j][order]) or not np.allclose(counts / len(calibration), reference_probs[j][order], rtol=0, atol=1e-12):
            raise ValueError("Empirical PMFs disagree with the calibration bank")
    horizon = _integer(sum(int(p) for p in nominal) + n, "horizon_scale", 1)
    cap = None if makespan_cap is None else _integer(makespan_cap, "makespan_cap")
    scheduled, candidates = schedule.get_scheduled(), schedule.get_candidates()
    done = len(scheduled) == n
    if candidates != {j for j in range(n) if j not in scheduled and problem.graph.get_predecessors(j) <= scheduled}:
        raise ValueError("Schedule candidates are inconsistent with precedence")
    features = np.zeros((n + m, 19), dtype=np.float64)
    features[:n, 0] = 1
    features[n:, 1] = 1
    features[:n, 4] = nominal / horizon
    samples = calibration.astype(np.float64)
    features[:n, 5:9] = np.stack((samples.min(0) / horizon, samples.max(0) / horizon,
                                 samples.mean(0) / horizon, samples.var(0) / horizon**2), axis=1)
    features[:n, 14:18] = np.quantile(samples, [0.1, 0.5, 0.9, 0.99], axis=0, method="inverted_cdf").T / horizon
    features[:n, 18] = log1p(len(calibration))
    for j in range(n):
        features[j, 2:4] = (j in scheduled, j in candidates)
        features[j, 12:14] = (not problem.graph.get_predecessors(j), not problem.graph.get_successors(j))
        if j in scheduled:
            start = _integer(schedule.get_scheduled_start_time(j), "planned start")
            end = _integer(start + int(nominal[j]), "planned end")
            features[j, 9:11] = (start / horizon, end / horizon)
    sequences = schedule.get_execution_orders()
    flat = [j for seq in sequences for j in seq]
    if len(sequences) != m or len(flat) != len(set(flat)) or set(flat) != scheduled:
        raise ValueError("Worker sequences must contain every scheduled job once")
    tails = torch.tensor([seq[-1] if seq else -1 for seq in sequences], dtype=torch.long)
    relations = [[] for _ in CRITIC_EDGE_TYPES]
    for j, k in sorted(edges(problem)):
        relations[0].append((j, k))
        relations[1].append((k, j))
    for w, seq in enumerate(sequences):
        if seq:
            features[n + w, 11] = _integer(schedule.get_scheduled_end_time(seq[-1]), "worker availability") / horizon
        for left, right in zip(seq, seq[1:]):
            relations[2].append((left, right))
            relations[3].append((right, left))
        for j in seq:
            if schedule.get_scheduled_worker(j) != w:
                raise ValueError("Worker membership disagrees with schedule")
            relations[4].append((j, n + w))
            relations[5].append((n + w, j))
    edge_list = [pair for relation in relations for pair in relation]
    edge_type = torch.tensor([i for i, relation in enumerate(relations) for _ in relation], dtype=torch.long)
    critic = Data(x=torch.tensor(features, dtype=torch.float32),
                  edge_index=torch.tensor(edge_list, dtype=torch.long).reshape(-1, 2).T.contiguous(),
                  edge_attr=torch.nn.functional.one_hot(edge_type, num_classes=6).float(), edge_type=edge_type)
    job_to_actor = torch.full((n,), -1, dtype=torch.long)
    worker_to_actor = torch.full((m,), -1, dtype=torch.long)
    critic_to_actor = torch.full((n + m,), -1, dtype=torch.long)
    job_to_critic, worker_to_critic = torch.arange(n), n + torch.arange(m)
    actor_to_critic = torch.empty(0, dtype=torch.long)
    pair_job_ids = pair_worker_ids = torch.empty(0, dtype=torch.long)
    critic_pairs = torch.empty((2, 0), dtype=torch.long)
    actor = None
    if done:
        if actor_graph is not None:
            raise ValueError("A terminal state has no actor graph")
    else:
        canonical = partial_sch_to_cropped_data_with_com_node(schedule)
        actor = _graph_copy(canonical if actor_graph is None else actor_graph)
        # Deep-copying Python sets can change legacy encoder-edge order. Keep
        # the supplied order exactly, but compare typed edge multisets.
        if not torch.equal(actor.x, canonical.x) or _encoder_signature(actor) != _encoder_signature(canonical):
            raise ValueError("Supplied actor graph does not match the current schedule")
        unscheduled = torch.tensor([j for j in range(n) if j not in scheduled])
        u = len(unscheduled)
        job_to_actor[unscheduled] = torch.arange(u)
        worker_to_actor = u + torch.arange(m)
        actor_to_critic = torch.cat((unscheduled, worker_to_critic, torch.tensor([-1])))
        critic_to_actor = torch.cat((job_to_actor, worker_to_actor))
        pairs = actor.edges_eval_index
        if pairs.dtype != torch.long or pairs.ndim != 2 or pairs.shape[0] != 2:
            raise ValueError("Invalid actor prediction edges")
        if pairs.numel() == 0 or (pairs[0] < u).any() or (pairs[0] >= u + m).any() or (pairs[1] < 0).any() or (pairs[1] >= u).any():
            raise ValueError("Actor prediction edges must connect workers to unscheduled jobs")
        pair_worker_ids = pairs[0] - u
        pair_job_ids = unscheduled[pairs[1]]
        critic_pairs = torch.stack((worker_to_critic[pair_worker_ids], job_to_critic[pair_job_ids]))
    state = GraphState(actor, critic,
                       torch.tensor([len(scheduled)/n, len(candidates)/n, log1p(n), log1p(m), cap is not None,
                                     0 if cap is None else cap/horizon], dtype=torch.float32),
                       job_to_actor, worker_to_actor, job_to_critic, worker_to_critic, actor_to_critic,
                       critic_to_actor, tails, pair_job_ids, pair_worker_ids, critic_pairs,
                       n, m, horizon, done, observed.instance_id)
    state.validate()
    return state
