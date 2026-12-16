# Observable graph state and paired batching

Updated: 2026-10-26 (documentation only; no checks rerun). [Start here](SRL_READMY.md).

Implemented in `rl/graph_state.py` and `rl/state_batching.py`. A state owns an
unchanged legacy actor graph, a full critic input graph, observable context, and
explicit physical job/worker mappings. It stores tensors and scalar metadata;
no live Schedule/Problem, raw calibration bank, hidden law, or execution bank
is retained. The Q network, replay store, actor/critic learners, trainer,
checkpoint/resume, and paired comparison runner are implemented separately.

## Capture a scheduling state

```python
from rl.graph_state import build_graph_state
from rl.hidden_reward_env import HiddenRewardSchedulingEnv

# observed, source come from load_prepared_instance(...).
env = HiddenRewardSchedulingEnv()
graph = env.reset(observed, source, draw_index=0)
state = env.graph_state(observed)

# The reusable builder also accepts a public partial Schedule snapshot:
same_state = build_graph_state(observed, env.schedule, actor_graph=graph)
```

`SchedulingEnv.graph_state(observed, makespan_cap=None)` and the corresponding
hidden-reward wrapper method return independent CPU snapshots. Existing reset
and step return values are unchanged. The builder verifies nominal durations,
worker counts, precedence, empirical PMFs, calibration counts, baseline
feasibility, worker membership, and candidate readiness. The instance must be
an `ObservableInstance`; hidden sources are not accepted as builder inputs.

The actor keeps 12 node features and six encoder edge attributes. Supplied
features must match the current schedule, and typed encoder-edge multisets
must agree. Python set copies can reorder legacy edges, so equivalent edge
orderings are accepted while the supplied tensors/order are retained exactly.
Prediction-edge permutations are supported and preserved. Extra supplied graph
attributes are not copied into the state.

The builder currently recomputes the legacy actor graph to validate consistency;
this adds feature-building cost. Individual zero durations are valid. The
existing all-zero nominal-horizon restriction in actor construction remains.

## Full critic graph

Feature version: `critic-calibration-state-v1`. Job `j` always has critic node
`j`; worker `w` has node `n_jobs+w`. All jobs remain present after scheduling,
including source, sink, and earlier worker history. There is no critic
communication node.

With `H=sum(nominal durations)+n_jobs`, node features follow `CRITIC_FEATURES`:

| Indices | Features | Values/scaling |
|---|---|---|
| 0–3 | Job, worker, scheduled, candidate flags | Binary; scheduling flags apply to jobs. |
| 4 | Nominal duration | Divide by H. |
| 5–7 | Calibration minimum, maximum, mean | Divide by H. |
| 8 | Calibration population variance | Divide by H², `ddof=0`. |
| 9–10 | Planned start, nominal end | Divide by H; zero for unscheduled jobs. |
| 11 | Worker availability | Last planned nominal end / H; zero for empty workers and job rows. |
| 12–13 | Source and sink flags | Derived from original precedence. |
| 14–17 | Observed q10, q50, q90, q99 | Empirical inverse-CDF (`inverted_cdf`) quantiles / H. |
| 18 | Calibration count summary | `log1p(K)` for jobs. |

Worker rows contain only their worker flag and availability; unavailable job
summaries are zero. Job rows have their own flags/statistics and no worker
availability value. Scheduled flags distinguish a genuine zero planned start
from a missing unscheduled start.

Six relation types are encoded by `critic.edge_type` and six-column one-hot
`critic.edge_attr`, in `CRITIC_EDGE_TYPES` order:

1. Original precedence.
2. Reverse precedence.
3. Consecutive jobs on each worker.
4. Reverse worker order.
5. Scheduled job to its worker.
6. Worker to each of its scheduled jobs.

Different relations between the same nodes are retained. Context contains
scheduled fraction, candidate fraction, `log1p(n_jobs)`, `log1p(n_workers)`, a
capped flag, and `B/H` (zero when uncapped). `makespan_cap` adds context only;
it does not enforce a cap or implement the future capped reward.

## Physical mappings and edge alignment

`job_to_actor` maps unscheduled physical job IDs to actor nodes and is `-1` for
scheduled jobs. `worker_to_actor` maps physical workers to machine nodes.
`job_to_critic` and `worker_to_critic` identify their separate full-graph nodes.
`actor_to_critic` maps unscheduled job nodes to jobs, machine nodes to WORKERS,
and the communication node to `-1`. `critic_to_actor` is the reverse mapping
for represented jobs/workers; scheduled critic jobs map to `-1` even if they
are the last job on a worker. `worker_tail_jobs` records those physical tails
separately, using `-1` for empty workers.

For each prediction edge, `pair_job_ids` and `pair_worker_ids` retain physical
IDs and `critic_pairs[:,e]` points to the corresponding worker/job critic nodes.
Column e always corresponds to `actor.edges_eval_index[:,e]`, action e, and
buffer e. Completeness/uniqueness of the worker × ready-job graph is validated.

`state.snapshot()` returns an independent detached CPU copy. `state.to(device)`
also clones, even on the same device. Dataclass fields are frozen; tensor
contents are still mutable, so request a copy before modifying a state.

## Batch different-size states

```python
from rl.state_batching import batch_graph_states

# Each action/buffer vector belongs to the corresponding state's edge order.
batch = batch_graph_states(states, actions=actions, buffers=buffers)
device_batch = batch.to("cpu")  # use the model's device in training
scores = actor.edge_scores(device_batch.actor)
per_state_scores = device_batch.split_pair_values(scores)
restored_states = batch.unbatch()
restored_actions, restored_buffers = batch.unbatch_controls()
```

Inputs are cloned/detached onto CPU before packing. Actor nodes, critic nodes,
encoder edges, prediction pairs, physical job lists, and worker lists have
separate explicit prefix pointers. Actor/critic graphs expose node `batch`
labels and `ptr`; `pair_batch` labels prediction-edge ownership. All node
mappings and `critic_pairs` use offset batched node IDs. Physical job/worker
and tail IDs remain local to their instance; use their pointers/graph labels.
Sentinel `-1` values are never offset.

Optional binary actions/buffers are copied into canonical long tensors.
Nonterminal actions must be nonempty matchings; terminal actions are empty.
Buffers default to zero when actions are supplied. Buffers cannot be supplied
without actions. `split_pair_values()` preserves model gradients and supports
trailing value dimensions. Decode each graph's score slice independently; the
whole batch is not one complete bipartite matching problem.

`unbatch()` reconstructs from merged tensors and reversed offsets, without a
cache of input objects. Returned states/controls own their storage. Validation
checks pointer/count consistency, graph labels, local edge bounds, mappings,
and action feasibility. `snapshot()`/`to(device)` on a batch also clone/detach.

## Terminal states, replay, and TD targets

A completed state has `done=True`, a full critic graph, `actor=None`, zero
prediction edges, and `-1` actor mappings. Mixed/all-terminal batches have empty
actor/pair slices for terminal graphs. An all-terminal batch has actor feature
shape `[0,12]`; actor inference/decoding must skip that case. The implemented
TD learner masks terminal transitions. Replay transitions use
`next_state=None` on completion; terminal snapshots are available for inspection.

This state/batching step provides replay-suitable snapshots. The whole-matching
critic and bounded CPU replay are now implemented separately; see
`structured_rl_critic.md` and `structured_rl_replay.md`. Critic-only TD updates
are implemented in `structured_rl_critic_learning.md` and structured actor
updates in `structured_rl_actor_learning.md`; training orchestration and
fixed-bank validation are implemented in [structured_rl_training.md](structured_rl_training.md),
with persistence/resume in [structured_rl_checkpoints.md](structured_rl_checkpoints.md).
Production pilot results and GPU validation remain pending.

## Historical verification and remaining work

At the state/batching milestone, the focused suite ran **162 methods: 160 passed,
2 skipped** (CUDA and Windows symlink creation). The 23 state/batching cases cover hand-checked features/quantiles/context,
zero durations, all edge relations, tails and mappings, supplied actor order,
stale/mismatched observations, independent snapshots, hidden-bank isolation,
terminal states, exact heterogeneous round-trips, actions/buffers, corrupted
offsets/cross-graph edges, gradient-preserving score slices, and separate versus
batched actor/critic message passing.

A real batch combined initial 32-job/four-worker and 62-job/five-worker states
with a completed 32-job state: 139 critic nodes, 19 critic features, 103 actor
nodes, and pair offsets `[0,12,27,27]`. Every feature/mapping reconstructed
exactly, and batched pretrained actor scores matched individual scores within
float32 tolerance. Dataset/source/checkpoint hashes stayed unchanged.

At the actor-learning milestone, the recorded suite ran **248 methods: 242
passed, 6 skipped** (five CUDA cases and Windows symlink creation).
Later recorded foundation and cluster checks are summarized in
[the plan](structured_rl_plan.md). Next is cluster verification and the
controlled pilot, followed by the final study. Save further Markdown under
`md_files/`.
