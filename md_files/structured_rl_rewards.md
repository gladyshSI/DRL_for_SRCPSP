# Scenario evaluation and makespan-first rewards

Updated: 2026-10-26 (documentation only; no checks rerun). [Start here](SRL_READMY.md).

`rl/rewards.py` evaluates a completed baseline schedule under sampled durations.
It preserves the planned starts, precedence constraints, and execution order on
each worker. No existing scheduling or historical metric code is changed.

**Status and research goal:** both finite-support regression evaluation and
independent hidden-execution evaluation/rewards are implemented. The final study compares scratch SRL with SRL
fine-tuning a uniform-COAML-pretrained GNN on unknown non-uniform duration laws,
with unchanged COAML as a zero-shot baseline. Hidden normal-plus-exponential
draws can exceed calibration extrema, and zero durations are valid. Actor/critic
learning, training orchestration, checkpoint/resume, and paired trained-policy
comparison are implemented. Production learning-quality results remain pending.

## Finite-support regression reward

For a completed schedule, use

\[
r_T=-\frac{C_{\max}+\frac12\,\widehat L/(U+1)}{H},
\qquad
\widehat L=\frac1R\sum_{k=1}^{R}\sum_{j=0}^{n-1}(s_j^{(k)}-s_j),
\]

where \(C_{\max}\) is the planned nominal makespan. The fixed problem scales are

\[
D=\sum_j\max(0,d_j^{\max}-p_j),\qquad U=nD,\qquad H=\sum_jp_j+n.
\]

`terminal_reward(evaluation)` implements this formula without clipping. Every
intermediate reward is zero. With integer planned times, a one-unit makespan
improvement dominates all permitted stability changes; equal makespans are
ranked by sampled expected total start delay. The implemented TD learner fixes
discount factor `gamma=1`. The separate makespan-cap objective remains future
work.

This formula requires a valid true finite maximum `d_j^max`. A calibration
maximum or empirical-proxy endpoint is not such a bound for an unbounded law.
Keep the implementation labeled as the finite-support reward rather than reuse
it unchanged for the final target experiment.

## Support-independent terminal reward (implemented)

Use a bounded monotone transform without duration-support maxima:

\[
H=\sum_jp_j+n,\qquad A=nH,\qquad
z(S)=\frac{\widehat L(S)}{A+\widehat L(S)},\qquad
r_T=-\frac{C_{\max}+\tfrac12z(S)}{H},\qquad r_t=0\ (t<T).
\]

The scales depend only on the nominal problem. Transform estimated mean total
delay after averaging scenarios. For finite sampled delay, `0 ≤ z < 1`;
integer makespan priority and equal-makespan stability ordering remain valid.
Do not use calibration/test sample maxima as reward scales.

This stability ordering is for a fixed estimated delay/bank. With fresh finite
banks the expected transformed estimate need not equal the transform of the
true expected delay, so training may introduce finite-sample preference effects.
Report raw paired delay estimates, check sensitivity to scenario count, and
select validation ties using raw normalized delay rather than transformed
reward alone. This is not a guarantee about the true optimal expected-return
policy.

`support_independent_reward(evaluation)` implements this formula. Its version is
`SUPPORT_INDEPENDENT_REWARD_VERSION = "makespan-bounded-mean-delay-v1"`.
Both the hidden reward environment and instance evaluation entry point report
the version. The number of jobs includes source/sink and is obtained from the
per-job delay vector. A true support upper bound is not read or required.

Retain `terminal_reward()` as the finite-support regression reference. Apply
the new reward to every arm/control distribution in the target-law study.
The proposed capped mode uses `-z` for `Cmax ≤ B` and
`-(1+(Cmax-B)/H)` otherwise, sharing the same zero-shot-reference bound across
both SRL arms. The capped mode remains unimplemented. See
`structured_rl_plan.md` for the full protocol. Floating-point arithmetic can
round very large bounded delay terms to one and cannot resolve unit makespan
differences at arbitrarily large times; report raw integer makespan and delay.

## Evaluation

`make_scenarios(problem, n_scenarios=64, seed=..., rng=...)` returns an `int64`
array `[R, n_jobs]`, with columns indexed by job ID. Supply either a seed for a
repeatable bank or a NumPy Generator for successive fresh banks. Global NumPy
random state is not changed. Durations are independent across jobs when sampled;
each job's duration is reused consistently across every path in that scenario.

`evaluate_schedule(schedule, scenarios, chunk_size=256)` reconstructs precedence
and consecutive-worker edges from public schedule data, checks feasibility and
acyclicity, then reuses the legacy Right-Shift recurrence with identity job
indexing and an explicit topological order:

\[
s_j^{(k)}=\max\left(s_j,\max_{i\in\operatorname{Pred}_S(j)}
\{s_i^{(k)}+\xi_i^{(k)}\}\right).
\]

Planned starts already contain the protective buffers; buffers are not added
again during realized execution. Source and sink jobs are included. Joint
scenario evaluation preserves dependence caused by shared ancestors, unlike
combining predecessor marginal distributions as if independent.

The frozen `ScheduleEvaluation` reports planned makespan, mean total and per-job
start delay, each job's expected delay, `max_j E[delay_j]`, `E[max_j delay_j]`,
worst sampled job delay, scenario count, and reward scales. The two maximum
metrics are deliberately distinct. Estimated expectations use equally weighted
scenario rows; exhaustive evaluation is exact only when rows have the intended
scenario weights (for example, equiprobable support combinations).

For this finite-support path, inputs must have dense job IDs, nonnegative integer planned times and durations,
and finite discrete distributions with valid probabilities. Evaluation requires
all jobs scheduled exactly once, valid worker sequences, and scenario durations
inside their declared supports. Durations above 255 and the int32 range are
supported. Inputs that could overflow int64 times are rejected. Chunking limits
temporary evaluation arrays, and neither the schedule nor the scenario bank is
modified.

### Independent execution evaluation (implemented)

`validate_execution_scenarios(problem, scenarios)` returns an owned `int64`
bank, checking nonempty `[R,n_jobs]` shape, dense nominal job indexing,
nonnegative integer values, and int64 representation. Floats (including NaN or
infinity), booleans, negative durations, and oversized unsigned values fail.
It does not check empirical PMF membership or claim that supplied samples come
from a particular law.

`evaluate_execution_schedule(schedule, scenarios, chunk_size=256)` uses the
same joint Right-Shift implementation and baseline feasibility checks as the
finite evaluator. It never reads job distributions or refits observations.
`stability_upper_bound` is `None`; `horizon_scale` remains nominal-only. The
old `terminal_reward()` rejects this result because it lacks a true bound.

Per-column scenario maxima are used only for a conservative int64 time-overflow
guard (`max planned start + sum(max(nominal, scenario maximum))`). This can reject
a bank whose individual paths would fit; it neither truncates durations nor
uses sample maxima for reward scaling. Joint evaluation works for all-zero
schedules; construction still rejects an all-zero nominal normalization.

The working unknown-law contract permits historical/calibration samples but
hides true families, parameters, and future realizations from both models.
`rl/stochastic_instances.py` now builds legacy actor observations from fixed
calibration samples, while `rl/duration_samplers.py` and `HiddenScenarioSource`
provide separate execution streams. The saved instance dataset and its loading
API are described in `structured_rl_instances.md`.

The hidden sampler produces nonnegative rounded normal-plus-exponential draws
without an upper cap. Pass these banks to `evaluate_execution_schedule()`.
`make_scenarios()` and `evaluate_schedule()` retain their finite-PMF behavior
as a regression reference. The law,
nonnegativity/rounding, observation boundary, and next milestones are specified in
`structured_rl_plan.md`.

```python
from rl.rewards import evaluate_execution_schedule, support_independent_reward

# observed and source were returned by load_prepared_instance(...).
# Construct schedule using observed.problem only.
scenarios = source.sample_execution(512, stream="validation", draw_index=0)
evaluation = evaluate_execution_schedule(schedule, scenarios)
reward = support_independent_reward(evaluation)
```

Reuse the same bank for paired comparisons between actor versions. Trainer and
instance-evaluation validation defaults use 512 fixed scenarios; the existing deterministic four-job demo has
zero stochastic delay. Use an uncertain problem to exercise nonzero stability.

## Reward-bearing environment

`rl.hidden_reward_env.HiddenRewardSchedulingEnv` is the unknown-law wrapper:

```python
from rl.hidden_reward_env import HiddenRewardSchedulingEnv

env = HiddenRewardSchedulingEnv(n_scenarios=64, chunk_size=256)
graph = env.reset(observed, source)  # first automatic reward bank for this instance
next_graph, reward, done, info = env.step(action, buffers=buffers)
# For paired comparisons or resume, pass an explicit episode draw index:
graph = env.reset(observed, source, stream="reward", draw_index=instance_visit_index)
# Validation/test reuse index zero unless explicitly changed:
graph = env.reset(observed, source, stream="validation")
```

The observation/source IDs and nominal job columns must agree. Automatic reward
draws advance per instance only on successful resets; explicit indices, fixed
validation/test draws, and supplied banks do not advance that counter. The
counter is local to the environment. The trainer uses and checkpoints its own
explicit per-instance draw indices, starting at zero, for continuation.
`reset(..., scenarios=bank)` copies an external bank and cannot also
specify a draw index. Failed resets preserve the previous episode and counter.
The wrapper's `n_scenarios` applies to every automatically sampled stream;
switching to `validation` or `test` does not itself increase the bank size.

Only `observed.problem` enters graph construction. Hidden seeds, profiles, and
realizations never enter the actor graph. Intermediate rewards are zero;
terminal info includes evaluation, reward version, stream, and draw index. An
external bank is labeled `provided` with index `None`. `env.scenarios` is a
runner-only independent copy, never a model/replay observation. Buffers stay in
planned starts, and the reward uses the full joint scenario bank once complete.

### Existing finite-support wrapper

`rl.reward_env.RewardSchedulingEnv` wraps the existing `SchedulingEnv`. Its
`reset(problem, scenarios=None)` returns the legacy actor graph and its
`step(action, buffers=None)` returns `(next_graph, reward, done, info)`.

```python
from rl.reward_env import RewardSchedulingEnv

env = RewardSchedulingEnv(n_scenarios=64, seed=0)
graph = env.reset(problem)
# Decode matching and frozen buffers in graph.edges_eval_index order.
next_graph, reward, done, info = env.step(action, buffers=buffers)
if done:
    evaluation = info["evaluation"]
```

The wrapper samples a fresh bank on every reset from its own reproducible RNG
stream unless a fixed bank is supplied. A supplied bank is copied, and
`env.scenarios` returns another independent copy. `info['evaluation']` is present
only on completion. The existing construction environment retains its original
three-value return interface.

## Run in PyCharm

Run `srl/evaluate_srl_instance.py` directly for the active v2 dataset. Its `main()`
arguments are `dataset_manifest_path`, `instance_id`, `job_count`, `checkpoint`,
`device`, `n_scenarios`, `stream`, `draw_index`, and `chunk_size`. Defaults select
the first 32-job validation instance (four workers), 512 validation scenarios,
and draw index zero. An explicit instance ID overrides size/split selection;
otherwise the stream selects train/validation/test (`reward` maps to train).

```python
from srl.evaluate_srl_instance import main

evaluation, reward = main(job_count=32, n_scenarios=512,
                          stream="validation", draw_index=0)
```

The entry point prints instance ID/split, workers, metrics, reward version and
execution stream/index, and returns `(evaluation, reward)`. It constructs using
calibration-only features and leaves datasets and weights untouched.

For the finite-support regression reference, run `srl/evaluate_srl_schedule.py`
directly. All options are arguments of
`main(checkpoint, problem, device, n_scenarios, seed, chunk_size)`; no command-line
parsing is used. `problem=None` selects the existing demo. Relative checkpoint
and serialized problem paths resolve from the project root. The function prints
metrics and reward as JSON and returns `(evaluation, reward)` without writing
files.

Focused tests are in `tests/test_srl_rewards.py` and cover hand-calculated cases,
all finite scenarios on a small DAG, shared-ancestor dependence, buffer slack,
large durations, seeded sampling, reward ordering, and the environment wrapper.

## Historical verification and remaining work

At the actor-learning milestone, the recorded focused suite ran 248 methods: 242 passed and six skipped (five CUDA
cases and Windows symlink creation). The 24 `tests/test_srl_hidden_rewards.py` cases cover
out-of-calibration and zero durations, independent/reference Right-Shift,
shared ancestors, buffers and worker edges, validation and overflow, reward
formula/order/scales, counter/reset behavior, and observation isolation. An
actual saved 32-job/four-worker validation instance completed a pretrained
rollout and 512-scenario hidden evaluation matching an independent recurrence.
This is a reward integration check, not evidence of SRL learning.

Controlled scratch/pretrained initialization and paired validation baselines are
implemented; see `structured_rl_baselines.md`. Full observable critic input
state and paired batching are implemented in `structured_rl_graph_state.md`;
the hidden environment's `graph_state(observed)` never includes its scenario
bank. The whole-matching Q architecture is implemented in `structured_rl_critic.md`.
Bounded replay is implemented in `structured_rl_replay.md`, including a complete
saved hidden-reward episode check. Critic-only target/TD updates are implemented
in `structured_rl_critic_learning.md`, including a complete training episode.
Structured actor updates are implemented in `structured_rl_actor_learning.md`.
The training loop and persistence/resume are implemented in
[structured_rl_training.md](structured_rl_training.md) and
[structured_rl_checkpoints.md](structured_rl_checkpoints.md). Cluster orchestration
and the trained-policy comparison runner are also implemented. Remaining work
includes actual cluster verification, the controlled pilot, uniform/lognormal
controls, scenario-count sensitivity, and final multi-seed research results.
The normalized training reward and aggregate validation selection have different
problem weights; see the [review](SRL_READMY.md) for interpretation limits.
Keep further Markdown in `md_files/`.
