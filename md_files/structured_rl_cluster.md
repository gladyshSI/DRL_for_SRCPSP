# SRL cluster training and comparison

Updated: 2026-10-26 by static source inspection; no checks were rerun.
[Start here](SRL_READMY.md) for the reading guide, transfer inventory, and study
limitations. The workflow is implemented. Actual CUDA, container, Slurm signal
delivery, and production learning checks remain after transfer.

## What is ready

`srl/run_srl_experiment.py` plans, trains one array task, or compares completed
trials. Its `main(...)` arguments also work directly in PyCharm. The default is
a read-only plan; training and comparison require `execute=True` or `--execute`.
CUDA execution raises an error if no GPU is available.

The paired arms are scratch SRL, uniform-COAML-initialized SRL, and unchanged
COAML. They use the same observations and execution banks for comparison. Both
shared frozen pretrained buffers and shared zero buffers are configured. In
the first setting, "scratch" means the matching actor starts from scratch.
Hidden normal-plus-exponential parameters remain outside model inputs.

Precedence still comes only from the three approved graph folders in
[the plan](structured_rl_plan.md). The active v2 dataset retains zero-duration
jobs and the worker mapping `{32:4, 62:5, 122:8, 202:12, 402:15}`.

| Configuration | Pilot | Study template |
|---|---|---|
| Configuration | [cluster_pilot.json](../srl/configs/cluster_pilot.json) | [cluster_study.json](../srl/configs/cluster_study.json) |
| Job counts | 32, 62 | 32, 62, 122, 202, 402 |
| Seeds | 0 | 0, 1, 2 |
| Training array tasks | 4 | 12 |
| Total episodes per task | 200 | 2000 |
| Training instances per size | 4 | All training instances |
| Validation instances per size | 2 | All validation instances |
| Comparison instances per size | 2 | All instances in the requested split |
| Validate every | 50 episodes | 100 episodes |
| Checkpoint interval | 25 episodes | 25 episodes |

Every trial uses all configured sizes. The pilot therefore has eight training
and four validation instances per trial; size does not multiply the array size.
Zero-shot COAML is evaluated during comparison and has no training-array task.

Both use 64 training-reward scenarios, 512 validation scenarios, and 4096
scenarios for explicitly requested test comparison. Training starts actor
updates only after both warmups: 20 completed episodes and 1000 critic updates.
The pilot validates every 50 episodes; the study defaults to every 100.
These budgets are starting configurations; no completed pilot validates them.
The nested `training` object overrides `TrainingConfig` for collection and
checkpoint selection. Top-level `validation_scenarios`, `test_scenarios`, and
`evaluation_draw_index` control the final paired comparison; they are separate
from the learner's validation settings. The supplied configs align their
validation counts and use draw index zero. If editing them, keep any intended
pairing consistent explicitly.

## Prepare and transfer

From PyCharm, inspect the real pilot without creating models or training:

```python
from srl.run_srl_experiment import main

plan = main(config_path="srl/configs/cluster_pilot.json")
print(plan["task_count"], plan["directory"])
```

The project has untracked SRL code and artifacts. A Git-only transfer can omit
them. The transfer helper includes source, configs, scripts, guides, approved
graphs, both manifests, all active instance artifacts, and the original COAML
checkpoint. It excludes the local venv, caches, and previous experiment outputs.
The helper follows the complete manifests even for the small pilot, so the
same transfer contains the data for the later study. Original graph files and
all three per-instance artifacts, including runner-only `hidden.json`, remain
required. CP Optimizer is not used by this SRL training path.

```python
from srl.prepare_cluster_bundle import main

inventory = main()  # Read-only inventory.
# Run later when preparing the actual transfer:
bundle = main(output_path="data/structured_rl/transfers/srl_bundle.zip", dry_run=False)
print(bundle["archive"])
```

An existing archive is never overwritten. Transfer the ZIP and extract it at
`/projects/rcpspst/SRL_models`, preserving the file bytes. Do not regenerate
datasets or convert line endings between training, resume, and comparison:
saved provenance checks include exact code/data hashes. Shell scripts use LF.

The cluster paths used by every job are:

```text
Project:   /projects/rcpspst/SRL_models
Python:    /projects/rcpspst/SRL_models/venv/bin/python
Container: /apps/containerCollections/CUDA12/pytorch-NGC-25-01.sif
Partition: RTX8000Nodes
Resources: 1 task, 4 CPUs, 1 GPU, enforced GPU binding
```

## Create the Linux environment

Use a Linux venv created inside the specified image. The supplied dependency
files pin the SRL runtime and Torch 2.8.0 separately. Existing cluster venvs
should be inspected before changing packages. This fresh-environment example
stops if `venv` already exists:

```bash
cd /projects/rcpspst/SRL_models
singularity exec \
  --bind /projects/rcpspst/SRL_models:/projects/rcpspst/SRL_models \
  /apps/containerCollections/CUDA12/pytorch-NGC-25-01.sif \
  bash -c 'set -euo pipefail
    cd /projects/rcpspst/SRL_models
    if [[ -e venv ]]; then
      echo "venv already exists; inspect its interpreter and packages first" >&2
      exit 1
    fi
    python3 -m venv venv
    venv/bin/python -m pip install --upgrade pip
    venv/bin/python -m pip install -r requirements-srl-torch.txt --index-url https://download.pytorch.org/whl/cu126
    venv/bin/python -m pip install -r requirements-srl.txt -c requirements-srl-torch.txt
    venv/bin/python -m pip check'
```

CUDA 12.6 is a supported Torch 2.8 wheel option; choose the wheel index to match
the cluster GPU/driver. The image filename alone does not establish driver
compatibility. See [PyTorch's versioned installation commands](https://pytorch.org/get-started/previous-versions/).
Use the same installed environment for all paired trials and their resumes.
The recorded laptop reference was Python 3.10.0 with CPU Torch 2.8.0. The
installation commands are instructions for later use; this documentation update
did not install packages or verify a fresh Linux/CUDA environment.

Verify transfer and inspect the plan inside the image:

```bash
singularity exec \
  --bind /projects/rcpspst/SRL_models:/projects/rcpspst/SRL_models \
  /apps/containerCollections/CUDA12/pytorch-NGC-25-01.sif \
  bash -c 'set -euo pipefail
    cd /projects/rcpspst/SRL_models
    venv/bin/python -m srl.prepare_cluster_bundle --verify
    venv/bin/python -m srl.run_srl_experiment --config srl/configs/cluster_pilot.json --stage plan'
```

`--verify` requires the `cluster_transfer_manifest.json` included in the ZIP.
For a manual transfer, copy the same inventory and verify its checksums yourself.

## Submit the pilot

Run on the cluster login node after installing the environment:

```bash
cd /projects/rcpspst/SRL_models
bash srl/cluster/submit_srl.sh
```

The helper creates `report/` before submission, determines the array size from
the config, and submits preflight → training array → validation comparison.
Each stage depends on successful completion of the preceding stage. This uses
Slurm's [afterok dependency behavior](https://slurm.schedmd.com/sbatch.html).
No test comparison is submitted automatically.

The preflight checks package imports, Torch version, GPU availability, one
loaded training/validation instance per requested size, a four-node GNN
forward/backward pass, and the CPU assignment oracle. It runs no training
episodes. All GPU scripts use `singularity exec --nv` with an explicit project
bind; [Singularity documents `--nv` for NVIDIA device/library access](https://docs.sylabs.io/guides/latest/user-guide/gpu.html).

Pilot task indices are:

| Index | Actor initialization | Buffers | Seed |
|---|---|---|---|
| 0 | Scratch | Frozen pretrained | 0 |
| 1 | COAML | Frozen pretrained | 0 |
| 2 | Scratch | Zero | 0 |
| 3 | COAML | Zero | 0 |

First inspect pilot reports for feasible completion, finite updates, actor
updates beyond warmup, candidate diversity, validation quality, and cost. Then
freeze study settings using validation only. Submit the study when ready:

```bash
SRL_CONFIG=srl/configs/cluster_study.json bash srl/cluster/submit_srl.sh
```

The helper overrides the training script's default pilot array to match the
selected config. Site time, memory, and account directives can be added once
the cluster requirements and pilot costs are known.

## Outputs and interruption recovery

Outputs are under
`data/structured_rl/experiments/<name>_<config-hash-prefix>/`:

- `<trial-id>/result.json`: published only for a completed total episode budget
  with at least one actor update; points to the selected policy and final report.
- `<trial-id>/attempts/<attempt-id>/`: periodic/final continuation checkpoints,
  best portable policies, and training reports. Resume uses a new attempt.
- Interrupted attempts also save `trial_result.json` with the last checkpoint.
  A trial that never passes actor warmup saves `incomplete_trial.json` and fails.
- `comparisons/`: unique validation/test JSON reports.
- Logs go to `/projects/rcpspst/SRL_models/report/`, with job/array IDs in names.

Full checkpoints include replay, and previous snapshots are retained. A
2,000-episode study trial has 80 scheduled full-checkpoint boundaries, before
additional attempts and policy/report files. The 512 MiB retained-replay budget
does not bound total process memory or cumulative disk use.

The config's `episodes` is the **total** trial budget. Resume trains only the
remainder; a checkpoint already at the budget receives any missing final
validation and exports without extra training. This differs from
`srl/train_srl.py`, whose `episodes` argument means additional episodes.

The training job requests `USR1` roughly 120 seconds before its time limit.
Python handles USR1/TERM by finishing the current episode, saving, and exiting
with code 75. Slurm sends the advance signal to job steps by default; actual
delivery through this container still needs cluster verification. See
[Slurm's signal option](https://slurm.schedmd.com/sbatch.html).

An episode or checkpoint write can exceed that warning window, especially for
larger graphs. A forced kill loses the unfinished episode; use the most recent
fully saved checkpoint. Recovery is explicit, with no automatic requeue:

```bash
cd /projects/rcpspst/SRL_models
mkdir -p report
export SRL_CONFIG=srl/configs/cluster_pilot.json
sbatch --array=0 srl/cluster/train_srl.sh \
  --resume-from 'data/structured_rl/experiments/<name_hash>/<trial>/attempts/<attempt>/training_episode_00000025.pt'
```

Replace the checkpoint and array index with the interrupted trial's values.
The `<trial-id>.running` lock prevents duplicate writers. After a forced kill,
remove a stale lock only once Slurm confirms the old job is no longer running.
Completed `result.json` files are never overwritten. Submit only unfinished
array indices rather than rerunning the whole helper into a completed study.

Full resume checks training config, data, source checkpoint, code, software,
device and thread settings. Start new cluster trials from scratch or the
original COAML artifact; Windows/CPU full training checkpoints cannot resume
as Linux/CUDA sessions. Best-policy bundles are portable for inference.
See [checkpoint details](structured_rl_checkpoints.md).

If an array task fails, its dependent comparison cannot succeed automatically.
After recovering all unfinished trials, replace the old pending comparison
with a fresh submission:

```bash
sbatch srl/cluster/compare_srl.sh
```

## Comparison reports and final test

Comparison loads each trial's validation-selected best policy and the original
unchanged COAML model. The initial unadapted actor can remain the best policy;
completed training is not proof of improvement. Policies must share the source,
frozen/zero buffer fingerprints, training pools and settings. Policy/report/code
hash mismatches and missing trials cause errors.

Reports contain planned makespan, raw and normalized Right-Shift start delay,
reward, feasibility, construction/evaluation time, per-size summaries, learning
curves, training update/runtime totals, and means/sample deviations over seeds.
A single seed has no estimated sample deviation (`null`). Pairwise wins/ties/
losses use planned makespan first, then normalized delay; negative left-minus-
right deltas favor the left arm. Bootstrap intervals average paired deltas over
seeds/variants within each topology before resampling topology groups. These
intervals are conditional on the trained seed ensemble; report seed variation
and per-size results separately. Equal episodes need not mean equal transitions,
updates, or runtime. The training reward and validation selection also weight
problem scales differently; see [the static review](SRL_READMY.md).

After settings and policy selection are frozen, explicitly evaluate test:

```bash
export SRL_CONFIG=srl/configs/cluster_study.json
sbatch srl/cluster/compare_srl.sh --split test
```

This constructs/evaluates frozen policies without updates or model selection.
The study template currently uses the prepared normal-plus-exponential family.
Uniform and held-out-lognormal data controls, their study runs, and final
research conclusions remain separate work in [the plan](structured_rl_plan.md).

## Recorded local verification

The recorded focused run on 2026-10-26 passed 43 methods: 18 cluster-workflow cases, nine matching
cases, and 16 policy-factory cases. Cluster tests use temporary eight-job CPU
fixtures and a tiny GNN. They cover pairing, completed policies, integrity,
preemption/resume, no-extra-episode resume, safe defaults, locks, insufficient
warmup, tiny preflight, and byte-preserving transfer. The recorded Bash syntax,
real-config read-only planning, and transfer-inventory checks also passed.
The earlier 287-method foundation run was not repeated during cluster preparation.
Neither test run nor those checks were repeated for this documentation update.
No production training, cluster submission, full-project archive creation, or
dependency installation was performed for this update.
