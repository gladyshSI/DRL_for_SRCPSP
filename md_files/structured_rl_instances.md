# Stochastic instances: empirical observations and hidden durations

Updated: 2026-10-26 (documentation only; no checks rerun). [Start here](SRL_READMY.md).

The normal-plus-exponential sampler and empirical instance layer are implemented.
They reuse the approved graph manifest and do not modify precedence constraints,
legacy scheduling code, or pretrained weights. Independent hidden-law evaluation
and rewards are implemented separately. SRL learning, training orchestration,
checkpoint/resume, and paired trained-policy comparison are also implemented;
production study results remain pending.

## Prepared dataset and PyCharm entry point

Run `srl/prepare_srl_instances.py` directly, or call:

```python
from srl.prepare_srl_instances import main

manifest = main(
    graph_manifest_path="data/structured_rl/graph_manifest.json",
    output_dir="data/structured_rl/stochastic_instances_v2",
    seed=20261019,
    workers_by_size={32: 4, 62: 5, 122: 8, 202: 12, 402: 15},
    calibration_size=64,
    nominal_range=(5, 10),
    dummy_durations=(0, 0),
    splits=("train", "validation", "test"),
    limit_per_split=None,
)
```

The default run has prepared **1720 target-law instances**, inheriting **1146
train / 230 validation / 344 test** graphs. The worker mapping uses the requested
counts for every size, including four workers for 32 jobs. Job counts
include source and sink. This is an explicit experiment configuration.
Productive nominal durations default to uniform integers 5..10; `nominal_range`
may include zero. Source and sink default to nominal/realized duration zero.
Set `dummy_durations=(source_duration, sink_duration)` to preserve other
nonnegative deterministic endpoint durations. There is no duration-1 requirement.

The current observation/sampler version is v2. The unused positive-only v1
dataset has been deleted. The current loader requires v2, which is retained as
the active dataset and refreshed with four workers for all 480 32-job instances.
The obsolete three-worker instances have been removed; calibration banks and
graph splits are unchanged.

The current cluster pilot reuses the complete active dataset and selects its
small pools through [cluster_pilot.json](../srl/configs/cluster_pilot.json).
For a separate preparation fixture, `limit_per_split` and a different output
directory can limit generated artifacts. This is a cap per whole split, not
per job size, and can omit sizes required by an experiment configuration.
Representatives are selected deterministically by source path.
Graph aliases are not oversampled. Missing worker configurations fail explicitly.
Every duration/worker variant inherits the base graph's split; no repartitioning
or new graphs occur. The graph manifest's file hash is recorded and verified.

The output contains `instance_manifest.json` and, under each instance ID:

- `observable.json`: empirical Problem, observation version, opaque instance ID,
  graph fingerprint, split, and calibration count. No latent family, ratios,
  execution seeds, or future realizations.
- `calibration.npy`: fixed independent `int64` observations shaped `[64, n_jobs]`.
- `hidden.json`: experiment-only sampler parameters, named stream seeds, and
  configuration/source provenance. This is not a model input.

File hashes are saved in the instance index. Existing identical artifacts are
left untouched; differing artifacts/configurations raise `FileExistsError`.
Choose a distinct directory for a different seed or experiment. No files are
written into the original graph folders or outside the project. The dataset
index is written after its artifacts, so interrupted preparation can be rerun
with the same configuration to complete it.

## Hidden execution law

`rl/duration_samplers.py` implements `NormalExponentialSampler`:

\[
Z_j\sim\mathcal N(0,1),\quad E_j\sim\operatorname{Exp}(1),\quad
\sigma_j=a p_j,\quad\beta_j=b p_j,\qquad
\xi_j=\max\{0,\lfloor p_j+\sigma_j Z_j+\beta_j(E_j-1)+1/2\rfloor\}.
\]

Zero-nominal productive jobs remain zero because both scales are zero. Positive
nominal jobs can also realize duration zero after rounding and lower bounding.
Negative durations are rejected as inputs and are never returned.
Normal/exponential draws are independent across jobs and scenarios. No upper
truncation or calibration-based cap is applied. Nonfinite/out-of-int64 draws
are rejected rather than clipped. Lower bounding and rounding alter moments,
so nominal processing time is not claimed to be the transformed mean.

One ratio pair `(a,b)` is selected per instance and scales every productive
job's nominal duration. Training uses the seven grid pairs excluding `(0.2,0.3)`
and `(0.3,0.5)`. Validation uses `(0.2,0.3)`; test uses `(0.3,0.5)`. Requesting a
held-out pair in a training instance raises an error. Uniform controls and the
separate held-out lognormal family have not been added yet.

`sample(n_scenarios, seed=...)` reproduces a bank; `rng=Generator` advances a
local reproducible stream. Do not pass both. Global NumPy random state is never
used. Source/sink columns retain their supplied nominal durations, including zero.

## Policy-safe observations and execution streams

`rl/stochastic_instances.py` exposes:

```python
observed, hidden = build_stochastic_instance(
    graph_record, n_workers=4, seed=20261019, calibration_size=64,
    dummy_durations=(0, 0),
)
```

`observed.problem` is an independent legacy `Problem`; `observed.calibration_samples`
is an independent array snapshot. Each job's empirical PMF is exactly its
calibration counts divided by calibration size. Nominal durations, precedence,
and workers remain separate from these empirical probabilities. The model gets
only this problem's graph, preserving the existing 12+6 actor feature layout.

`hidden` contains the true sampler and provenance and belongs to the experiment,
not the actor/critic. Named SHA-256-derived seeds separate nominal durations,
profile choice, calibration, training reward, validation, and test. Their
derivation excludes worker count so worker variants can share the same duration
law and calibration history while retaining distinct instance IDs.

```python
execution = hidden.sample_execution(64, stream="reward", draw_index=instance_visit_index)
validation_bank = hidden.sample_execution(512, stream="validation", draw_index=0)
test_bank = hidden.sample_execution(4096, stream="test", draw_index=0)
```

Increment the zero-based per-instance `draw_index` for fresh training banks.
The trainer checkpoints these visit counters for resume. Repeating a stream/index/count
reproduces the exact bank, allowing paired comparisons and resume. Calibration
is fixed before construction and never refitted from any execution bank.
Execution durations can exceed observed minima/maxima; this is expected.

## Reload and construct a schedule

```python
import json
from rl.actor import load_pretrained_bundle
from rl.graph_dataset import PROJECT_ROOT
from rl.instance_dataset import load_prepared_instance
from srl.construct_srl_schedule import construct_schedule

index_path = PROJECT_ROOT / "data/structured_rl/stochastic_instances_v2/instance_manifest.json"
index = json.loads(index_path.read_text(encoding="utf-8"))
record = next(row for row in index["records"] if row["split"] == "train" and row["n_jobs"] == 32)
observed, hidden = load_prepared_instance(index_path, record["instance_id"])
actor, buffers = load_pretrained_bundle()
schedule = construct_schedule(observed.problem, actor, buffers)
```

Relative API paths resolve from the project root. Reload verifies artifact
hashes, the authoritative graph manifest/split, unchanged source files, and
seeded reconstruction of hidden parameters, calibration, and empirical PMFs.
NumPy version is recorded in the dataset index. The observable JSON is a wrapper
around a Problem, not the legacy bare Problem JSON expected by older `main()`
functions; use the loader and pass `observed.problem` to scheduling code.

Sampling and storage support entirely zero-duration instances. The legacy
construction features still require a positive longest-path normalization;
`SchedulingEnv` rejects an all-zero nominal horizon explicitly. Individual zero
durations, including source/sink and productive jobs, are supported in schedules.

## Historical verification and remaining work

At the actor-learning milestone, the recorded focused suite ran **248 methods: 242 passed, 6 skipped** (five CUDA
cases and Windows symlink creation). Twenty-four instance tests cover the exact sampling formula, moments,
seeds/global RNG independence, empirical counts, hidden-field separation,
profile holdouts, worker variants, out-of-calibration tails, persistence,
tampering/source changes, zero durations, configurable endpoints, and feasible
empirical schedule construction.

An actual saved 32-job, four-worker instance constructed a complete feasible
schedule using the pretrained model with zero-duration source and sink. Independent execution
draws exceeded its calibration maxima. This is an integration demonstration,
not evidence of SRL learning or comparative quality.

Independent hidden-law evaluation and rewards are now available in
`rl/rewards.py` through `evaluate_execution_schedule()` and
`support_independent_reward()`. The separate `HiddenRewardSchedulingEnv` uses
`observed.problem` for construction and `source.sample_execution()` for reward
banks, with zero intermediate rewards and versioned terminal metrics. The
finite-support API remains a regression reference.

Run `srl/evaluate_srl_instance.py` directly in PyCharm for the saved v2 dataset;
its defaults evaluate a 32-job/four-worker validation instance under 512 fixed
hidden scenarios. The recorded integration demonstration accepted 185 duration values above calibration
maxima, with planned makespan 70 and mean total start delay 89.1640625. Source
graphs, manifests, saved observations/calibration, and checkpoint hashes were
unchanged. See `structured_rl_rewards.md` for the API and sampling contract.

Controlled scratch/pretrained initialization and paired validation comparisons
are implemented in `structured_rl_baselines.md`. They reuse these saved instances
and common execution banks without modifying them. Full observable critic
input states and paired batching now use only the problem/calibration data;
see `structured_rl_graph_state.md`. The fresh whole-matching Q architecture is
implemented in `structured_rl_critic.md`, and bounded observable CPU replay in
`structured_rl_replay.md`. Critic-only TD learning is implemented in
`structured_rl_critic_learning.md`, with optimizer integration checks on training
instances only. Structured actor updates are implemented in
`structured_rl_actor_learning.md`. The trainer and persistence/resume are
implemented in [structured_rl_training.md](structured_rl_training.md) and
[structured_rl_checkpoints.md](structured_rl_checkpoints.md). The cluster
workflow can compare validation-selected trained policies, but actual cluster
verification, the pilot, distribution controls, and final results remain.
Do not clip hidden draws or refit features using execution data.

All further Markdown belongs in `md_files/`.
