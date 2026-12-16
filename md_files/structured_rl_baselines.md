# Reproducible initialization and paired validation baselines

Updated: 2026-10-26 (documentation only; no checks rerun). [Start here](SRL_READMY.md).

The policy factory, pretrained/zero buffer controls, inference persistence, and
paired validation runner are implemented. They establish the starting points
for scratch SRL and COAML-to-SRL. Scratch actors in these reports are untrained;
production training runs remain future work. Bounded observable CPU replay is implemented
in `structured_rl_replay.md` and critic-only TD learning in
`structured_rl_critic_learning.md`, and actor updates in
`structured_rl_actor_learning.md`; these do not change the recorded initialization reports.
The trainer, full resume, and trained-policy comparison runner are implemented.
Use `srl/run_srl_experiment.py` for trained scratch/COAML-to-SRL comparisons;
this guide's initialization runner performs no SRL updates.

## Run directly in PyCharm

Run `srl/compare_srl_baselines.py`, or call:

```python
from srl.compare_srl_baselines import main

report = main(
    job_counts=(32, 62),
    instances_per_size=1,
    seeds=(0,),
    buffer_modes=("pretrained", "zero"),
    n_scenarios=512,
    draw_index=0,
    chunk_size=256,
    device="cpu",
    output_path=None,
    torch_threads=1,
)
```

`dataset_manifest_path` and `checkpoint_path` are also ordinary `main()`
arguments. Relative paths resolve from the project root. Defaults use the
active v2 instance manifest and unchanged uniform-COAML checkpoint. Worker
counts come from saved instances: `{32:4, 62:5, 122:8, 202:12, 402:15}`.

The runner selects only validation instances, sorted by source graph path,
with the requested count per job size. Missing strata/counts fail explicitly.
For several scratch seeds pass `seeds=(0,1,2)`. COAML is evaluated once per
buffer setting, since its weights do not depend on the scratch seed. A fixed
512-scenario validation bank is sampled once per instance and reused across
all policies, seeds, and buffer settings. Neither test data nor tuning is used.

CPU inference defaults to one PyTorch thread; `torch_threads=None` preserves
the caller's setting. The entry point restores the previous setting even on
failure. CUDA construction timing synchronizes before/after the rollout.
Initialization, construction, and evaluation times are reported separately.

## Factory and buffer controls

```python
from rl.policy_factory import build_policy
from srl.construct_srl_schedule import construct_schedule

scratch = build_policy(init_mode="scratch", buffer_mode="pretrained", seed=0)
coaml = build_policy(init_mode="coaml", buffer_mode="pretrained", seed=0)

# observed is loaded from the saved instance dataset.
schedule = construct_schedule(observed.problem, scratch.actor, scratch.buffer_policy)
```

Both modes use the exact architecture recorded in the same checkpoint. The
source is loaded strictly using the restricted legacy loader. Scratch then
constructs a new encoder and full scoring head from the recorded configuration;
no source actor tensors are copied. Layer-default initializers are used,
including zero biases where defined. COAML loads all actor weights and is also
the starting point for the implemented COAML-to-SRL fine-tuning path.

Initialization preserves global Python, NumPy, and PyTorch CPU RNG states and
does not reseed CUDA streams. Scratch seeds are nonnegative integers up to the
int64 maximum. Repeatability is assessed on the same software/device; package
and hardware changes can change floating-point results or tie breaking.

| Buffer mode | Policy used by every actor | Random arm label |
|---|---|---|
| `pretrained` | Independent frozen copies of the same original COAML buffer model, threshold `>0.5`. | Untrained scratch actor with shared pretrained buffers. |
| `zero` | Parameter-free `ZeroBufferPolicy`, binary zeros in prediction-edge order. | Untrained scratch actor with zero buffers. |

Actor and buffer models never share parameter storage. Actors retain gradients;
buffers stay in evaluation mode even if their parent is trained. Metadata is
returned through independent snapshots. The source checkpoint supplies the
architecture even in zero-buffer scratch mode; that policy uses no pretrained
parameters for decisions.

## Inference persistence

```python
from rl.policy_factory import save_policy, load_policy

path = save_policy(
    scratch, "data/structured_rl/baselines/scratch_seed0.pt",
    provenance={"dataset_manifest_sha256": "..."},
)
restored = load_policy(path, device="cpu")
```

`structured-policy-v1` stores actor tensors, frozen-buffer tensors when used,
model configuration, initialization mode/seed, source checkpoint path/hash,
observation/reward versions, implementation hashes, tensor fingerprints, and
caller provenance. `restored.metadata` and `restored.provenance` return copies.
Loading is self-contained and does not require the original checkpoint file.
It uses `weights_only=True`, strict architecture loading, and finite-state/hash
checks; it does not install extra deserialization globals. Loaded actors start
in evaluation mode with gradients enabled, and buffers remain frozen.

Saving never overwrites an existing path. Inference bundles do not contain
optimizer, replay, or RNG continuation state. Full training resume is supplied
separately by `rl/training_checkpoint.py`; see
[structured_rl_checkpoints.md](structured_rl_checkpoints.md).
The runner records initialization metadata and fingerprints rather than saving
redundant model copies by default. Save a bundle explicitly when needed.

## Reports and pairing

The reusable `rl.baselines.compare_initializations()` returns a JSON-compatible
report without writing files. `main()` saves it under
`data/structured_rl/baselines/initialization_<UTC>_<unique-id>.json` by default.
An explicit report path must be a new `.json` in that directory. Existing
files, source graphs, active instance artifacts, and checkpoints are protected.

Each result records instance/split, worker count, observable/calibration hashes,
the common scenario-bank hash, stream/index, full delay metrics, planned
makespan, reward, normalized raw delay `Lhat/(nH)`, and runtime. Policies record
configuration, source/implementation hashes, initial actor/buffer fingerprints,
versions, and seeds. Report-level provenance includes dataset/graph manifest
hashes, software versions, device, and PyTorch thread count. A source checkpoint
or configuration change between policies aborts the comparison.

Summaries retain each scratch seed separately. Paired comparisons rank planned
makespan first, then normalized raw delay, and report scratch-minus-COAML
differences. Mean reward is diagnostic across different problem sizes; it is
not the validation selection criterion. The runner fails on an incomplete or
infeasible rollout instead of silently dropping it.

## Historical verification and remaining work

At the actor-learning milestone, the recorded focused suite ran **248 methods: 242 passed, 6 skipped** (five CUDA
cases and Windows symlink creation). The 23 policy/baseline tests cover seed/RNG isolation, random encoder and
head initialization, matching architectures, independent frozen buffers,
gradient boundaries, zero buffers, complete schedules, restricted inference
save/load and tampering, validation-only pairing, reproducible metrics, report
persistence, checkpoint changes, and thread-setting restoration.

The actual default run completed eight feasible validation rollouts: one
32-job/four-worker and one 62-job/five-worker instance, COAML and scratch seed
zero, under both buffer modes, each with the same 512 scenarios per instance.
The recorded report is
`data/structured_rl/baselines/initialization_20261019T150706576136Z_c924e60e.json`.
Datasets, selected source graphs, calibration/provenance files, and the original
checkpoint retained their hashes. These are initialization checks, not results
of scratch or fine-tuned SRL training.

Observable full critic input states and paired graph batching are implemented;
see `structured_rl_graph_state.md`. The whole-matching Q network is implemented
with fresh weights; see `structured_rl_critic.md`. Bounded replay is implemented
in `structured_rl_replay.md`, and critic-only TD updates in
`structured_rl_critic_learning.md` plus actor updates in
`structured_rl_actor_learning.md`. The trainer, checkpoints, and cluster
orchestration are implemented. `rl/policy_comparison.py` evaluates the selected
best policies from completed training trials against unchanged COAML on paired
validation/test banks. The test stage is explicit; initialization reports do
not substitute for those production results. Next is cluster verification,
the pilot, and the final controlled study. Keep further Markdown in `md_files/`.
