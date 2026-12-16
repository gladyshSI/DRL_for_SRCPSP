# Minimal scheduling construction

Updated: 2026-10-26 (documentation only; no checks rerun). [Start here](SRL_READMY.md).

`rl.scheduling_env.SchedulingEnv` applies binary machine/job matchings to a
partial baseline schedule. It reuses the existing COAML graph builder and
`schedule_edges()` without changing their implementations. No checkpoint,
neural model, reward, or critic is required.

**Current status:** construction is implemented and tested; pretrained actor and
frozen-buffer integration exists in `rl/actor.py` and
`srl/construct_srl_schedule.py`. The final goal is to compare random actor
initialization and uniform-COAML initialization under unknown non-uniform laws.
This environment is the construction foundation for that comparison.
The actor/critic learners, trainer, checkpoint/resume, paired comparison runner,
and cluster launchers are implemented separately; production results remain pending.

```python
import torch

from rl.matching_adapter import solve_progress_matching
from rl.scheduling_env import SchedulingEnv

# problem is an existing lib.problem.Problem instance.
env = SchedulingEnv()
graph = env.reset(problem)  # Source job 0 starts on worker 0 at time zero.
done = False

while not done:
    src, dst = graph.edges_eval_index
    # Manual demonstration scores; actor.edge_scores(graph) supplies learned scores.
    theta = torch.full((src.numel(),), -1.0)
    action = solve_progress_matching(src, dst, theta)
    graph, done, info = env.step(action)
    print(info["assignments"])  # (worker_id, job_id, buffer_value)

schedule = env.schedule
print(schedule.get_makespan())
```

`reset(problem)` returns a CPU PyG graph with the legacy `edges_eval_index`.
`step(action, buffers=None)` returns `(next_graph, done, info)`. At completion,
`next_graph` is `None`, and every problem job has been scheduled. Calls to
`step()` before reset or after completion raise `RuntimeError`.

Both action and buffers have shape `[P]` in the **latest observation's edge
order**. They may use CPU or GPU tensors. Actions must contain binary values,
select at least one edge, and use each worker/job at most once. A vector alone
cannot identify its originating observation; do not reuse actions from older
observations, even if their vector lengths happen to match.

Buffers default to zero. The implemented `FrozenBufferPolicy` already returns
thresholded values; pass them directly:

```python
buffers = buffer_policy.predict(graph)
graph, done, info = env.step(action, buffers=buffers)
```

If using raw legacy predictions, threshold them with `prediction > 0.5` first.
Use the same buffer setting across initialization arms. Shared pretrained
buffers isolate actor transfer; a shared zero-buffer control permits a scratch
system with no pretrained component.

The existing buffer interpretation is preserved:
`start = max(earliest_feasible_start, previous_machine_end + buffer)`.
All selected edges are decoded before any job is added. Assignments are applied
in worker order. Idle workers retain their current machine tails.

The environment checks precedence and machine non-overlap after transitions.
Failed transitions leave the environment unchanged. Observations and
`env.schedule` are independent snapshots; modifying them does not modify the
environment.

Supported inputs have at least two jobs, positive worker count, dense job IDs
matching list positions, a DAG containing every job with sole source `0`,
nonnegative integer nominal durations and discrete supports, and a positive
longest-path feature normalization. Unsupported inputs fail before invoking the
legacy feature builder. Legacy actor feature semantics are preserved.

## Observable actor/critic state snapshots

`env.graph_state(observed, makespan_cap=None)` is implemented. It returns an
owned CPU `GraphState` with the unchanged actor graph, full critic graph (all
jobs/workers, 19 observable features and six edge relations), context, physical
mappings, and prediction-edge alignment. The corresponding method is available
on `HiddenRewardSchedulingEnv` and never reads its execution bank/source.

Earlier states stay independent when the environment advances. The optional
cap adds context only. Completed states retain the full critic graph but have
`actor=None` and no prediction pairs. `batch_graph_states()` batches different
sizes with explicit separate index offsets and reconstructs states exactly.
See `structured_rl_graph_state.md` for tensor conventions and terminal masking.
This adds optional helpers while preserving existing reset/step signatures.

Source, sink, and productive jobs may have duration zero; zero-valued supports
are valid. The v2 instance layer defaults source/sink to `(0,0)` and retains
other supplied endpoint durations. An entirely zero nominal horizon still fails
the legacy feature normalization check; the sampler/storage layer supports it.

## Reward interface and unknown-law extension

`rl.reward_env.RewardSchedulingEnv` is implemented and wraps this environment.
Its `step()` returns `(next_graph, reward, done, info)`, with zero intermediate
rewards and a terminal finite-discrete evaluation. The original three-value API
above remains valid. See `structured_rl_rewards.md` for details.

The sample-based instance adapter is now **implemented** in
`rl/stochastic_instances.py`: construct from `observed.problem`, whose empirical
PMFs use only independent calibration observations. True execution draws belong
to a separate hidden sampler. Baseline feasibility uses nominal durations, not
future realizations. See `structured_rl_instances.md` for the prepared dataset.

The proxy has finite observed extrema, but normal-plus-exponential realizations
can exceed them. `rl.hidden_reward_env.HiddenRewardSchedulingEnv` now accepts
`reset(observed, source, stream="reward", draw_index=...)`, constructing the same
legacy actor graphs while evaluating a separate hidden bank. It returns zero
intermediate rewards and a versioned terminal support-independent reward.
Validation/test default to fixed draw index zero; automatic reward draws advance
per instance. See `structured_rl_rewards.md` for fixed external banks and reset
behavior. The finite-support wrapper remains a regression reference. Keep
calibration fixed throughout construction and retain Right-Shift execution;
`rl/trainer.py` implements training-only collection, replay updates, warmup,
and fixed-bank validation. `rl/training_checkpoint.py` persists continuation
state and best policies. See [training](structured_rl_training.md),
[checkpoints](structured_rl_checkpoints.md), and [the cluster guide](structured_rl_cluster.md)
for the implemented workflow and remaining production checks.

Focused test command for a future check from the project root with the configured
project interpreter; it was not executed for this documentation update:

```powershell
python -B -m unittest tests.test_srl_matching tests.test_srl_environment -v
```
