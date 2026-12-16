# Scratch SRL seed-zero diagnostic

This adds one randomly initialized actor/critic run using the unchanged large-scale
Arm D learning algorithm. The buffer predictor remains pretrained and frozen at
`prediction > 0.5`. The checkpoint is read for the actor architecture, buffers and
the separate COAML reference; no source actor tensors initialize the trainable actor.

The source protocol is `coaml_200_dense_balanced_v1_8e721a304a2e`, with selection
SHA256 `83f60a7be56aaf632d34664d1dbc015800f4df360283658bde26bd410fedfdf0`.
Production reads its existing selection and calibration files. It never generates
projects, repartitions data, recalibrates weights, or modifies source experiments.
Missing or mismatched source artifacts are an error.

## Exact production comparison

Only actor initialization, output identity and partition differ from pretrained D
seed0. The critic is fresh in both experiments. The source resolved configuration
is read directly, rather than copying a second set of learning hyperparameters.

- Seed0; 200 projects (100 each of 32/62 jobs); 2,000 episodes, ten shuffled passes.
- Collect the first 200 distinct projects, run 1,000 critic-only steps, then use
  32 critic steps per episode and one actor attempt every two critic steps.
  First actor update is normally episode201 after critic step1002.
- 58,600 critic steps and at most 28,800 actor steps. Preserve flat-Q skips.
- Adam actor3e-6, critic1e-3; shared FY candidates K16, perturbations0.1,
  temperature0.01, clipping1; Polyak0.005 after every critic step.
- Dense rewards `-(G_next-G_before)/100`, gamma1, objective `J=C+D` including
  zero-duration source/sink in the full-project denominator. No extra terminal reward.
- Same TD(3), current-actor continuations, paired banks, bank-age limits and replay.
- Use the existing frozen `d_global=0.01`, lambda approximately
  `0.020113658235405587`, beta1, verified against the source calibration artifact.
- 256 main scenarios, 512 bank scenarios, 1,024 fixed validation scenarios.
  Validate at episode0/every100; export the initial policy at0 and save full
  continuation checkpoints every100, matching the source runner. Reserved tests
  are not opened.

Random initialization is an eligible scratch checkpoint. COAML is a reference,
not a fallback checkpoint masquerading as a scratch-trained result.

## Install additions on the cluster

The archive contains only the new scratch package, configuration, scripts, tests
and this guide. It carries hashes of required existing source files. The installer
checks all destinations before installing and refuses to overwrite different files.
It does not copy or replace datasets, checkpoints, C/D code or existing outputs.

Create the archive locally with the configured project interpreter:

```powershell
& '.\venv\Scripts\python.exe' -m srl.prepare_large_scale_scratch_bundle --create --output data/structured_rl/large_scale_scratch/transfers/scratch200_addon.zip
Get-FileHash data/structured_rl/large_scale_scratch/transfers/scratch200_addon.zip -Algorithm SHA256
scp.exe data/structured_rl/large_scale_scratch/transfers/scratch200_addon.zip data/structured_rl/large_scale_scratch/transfers/scratch200_addon.zip.sha256 YOUR_USER@YOUR_CLUSTER:/projects/rcpspst/SRL_models/
```

From your existing cluster login session, verify the archive against the printed
local SHA256, extract into a new staging directory, and install the additions:

```bash
set -euo pipefail
cd /projects/rcpspst/SRL_models
sha256sum -c scratch200_addon.zip.sha256
stage=$(mktemp -d "$PWD/.scratch200-stage.XXXXXX")
unzip -q scratch200_addon.zip -d "$stage"
singularity exec --bind "$PWD:$PWD" \
  /apps/containerCollections/CUDA12/pytorch-NGC-25-01.sif \
  "$PWD/venv/bin/python" "$stage/srl/install_large_scale_scratch_bundle.py" \
  --root "$PWD" --bundle-root "$stage"
```

If a shared hash differs, stop and investigate the source difference. Do not replace
running C/D files to make this installer pass. The staging folder can remain for review.

## Smoke, then one production submission

```bash
cd /projects/rcpspst/SRL_models
bash srl/cluster/submit_large_scale_scratch.sh --dry-run
bash srl/cluster/submit_large_scale_scratch.sh --smoke
bash srl/cluster/submit_large_scale_scratch.sh --submit
squeue -u "$USER"
```

The smoke command submits a separate allocation on **RTX6000Node**, waits for its
completion, then checks its success artifact. It runs the eight-episode CPU
scratch/resume comparison and a full-production-size CUDA optimizer/memory probe.
The probe performs disposable optimizer steps only. It is not replay warmup for
the production run. A failure or OOM prevents production submission; no batch size,
budget or resource adjustment happens automatically.

The submit command requests exactly **one non-array production job**, one GPU,
four CPUs, on **RTX6000Node**, using the existing container/interpreter. There are
no new account/memory/time overrides. It requires a matching smoke result and
guards against repeated/active submissions. No command cancels or changes C/D jobs.
The job checks its partition and smoke again before training.

The output root is:

```text
/projects/rcpspst/SRL_models/data/structured_rl/large_scale_scratch/
  scratch_D_seed0_v1_4e21017d8ce4/
    smoke/<timestamp>/smoke_result.json
    smoke/<timestamp>/fixed_action_test.json
    slurm/smoke_<jobid>.out, train_<jobid>.out
    trials/D_seed0/
      run_manifest.json
      policies/initial.pt, selected.pt, final.pt
      checkpoints/episode_*.pt
      progress/episode_*.json
      validation/episode_*.json
      attempts/*.json
      result.json
      reports/<hash>/report.md, summary.json, training_curves.html
```

For episode-boundary continuation, use the original checkpoint from this namespace:

```bash
bash srl/cluster/submit_large_scale_scratch.sh --resume \
  /projects/rcpspst/SRL_models/data/structured_rl/large_scale_scratch/scratch_D_seed0_v1_4e21017d8ce4/trials/D_seed0/checkpoints/episode_000100.pt
```

Resume restores both optimizers, target critic, RNGs, project order, replay,
bank-sampling progress, probes and selection. Source/runtime/code identities must
match. SIGUSR1/TERM is handled at episode boundaries, as in the original runner;
the inherited120-second warning is not a guarantee that a long validation will finish.
An interrupted run exits75. Source files must stay byte-identical during training.

## Diagnostics and reports

Mechanical checks verify dense/sparse parity within1e-10, individual increments,
reward signs, remaining-return MC labels, TD termination and gradient isolation.
The fixed-state test checks MC return signs, oracle-Q weighting and the actual
actor-surrogate derivative. Its controlled update uses a disposable actor and
frozen targets; it is not evidence that one actor step lowers true J. A bounded
disposable critic fit reports its action preference separately from pass/fail
mechanical checks. Actual critic ranking is never a learning gate.

Two fixed training prefixes, one per size, are monitored at validation checkpoints.
Their execution banks remain fixed and their continuations/MC labels are refreshed
under the current actor. They never enter optimizer banks. Normal held-out and
in-sample critic diagnostics are retained.

Reports are generated automatically at completion or graceful interruption. To
refresh comparisons after pretrained D seed0 or other contextual runs finish:

```bash
singularity exec --bind /projects/rcpspst/SRL_models:/projects/rcpspst/SRL_models \
  /apps/containerCollections/CUDA12/pytorch-NGC-25-01.sif \
  /projects/rcpspst/SRL_models/venv/bin/python -m srl.large_scale_scratch \
  --stage report --execute
```

This reads durable validation records only. It creates no execution scenarios and
writes only a new scratch report. It verifies project and scenario fingerprints
before paired comparisons. Other completed arms are context; incomplete D seed0
curves are marked partial until completion.

Read `report.md` and download `training_curves.html`. CSVs contain episode/update
logs, validation projects, critic diagnostics, contextual comparisons and paired
summaries. Curves overlay scratch and pretrained D seed0 J/C/D against fixed COAML
and random-initial references. Reports compare selected and final policies, both
job sizes, project-cluster intervals, recent500-episode slopes and deterioration
from the selected checkpoint. Metadata separates simulation and optimizer costs,
fixed-probe/reference overhead, wall time and memory.

This is one-seed validation evidence. Confidence intervals do not remove selection
optimism or estimate training-seed variation. A mean crossing is descriptive;
overlapping intervals do not establish equivalence. Poor progress may reflect
optimization difficulty or insufficient budget. A ranking failure alone does not
prove a code error, and these experiments do not establish COAML optimality.

## Local verification

```powershell
& '.\venv\Scripts\python.exe' -m unittest tests.test_large_scale_scratch -v
& '.\venv\Scripts\python.exe' -m srl.large_scale_scratch --stage smoke --local-fixture --execute
```

The explicit local fixture reads existing32/62-job prepared observations and
writes a tiny selection only under the scratch namespace. It cannot authorize
production. The authoritative cluster200-project manifest is never regenerated.
CPU checks require exact continuation; CUDA checks verify restricted reload and
finite full-size updates. Bitwise agreement between GPU training trajectories is
not assumed for nondeterministic scatter kernels or different GPU hardware.
