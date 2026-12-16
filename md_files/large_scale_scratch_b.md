# Scratch SRL arm B, seed 0, on RTX8000Nodes

One randomly initialized actor and fresh critic learn with dense intermediate
rewards and current-policy three-step TD. The pretrained buffer predictor stays
frozen at `prediction > 0.5`, matching scratch D. There is no balanced critic
objective: no optimizer action banks, anchor loss or action-gap loss.

The new package is `srl.large_scale_scratch_b`; it leaves the existing scratch D,
post-training, CPLEX and combined-report workflows unchanged. Its outputs are
separate under `data/structured_rl/large_scale_scratch_b/`.

## Matched production protocol

The seed 0 specification pins the resolved large-scale COAML configuration SHA256
`8e721a304a2e1ac06a90cf912ddeddc89b367fc092c5012b796e81a4b0d76c1c`
and authoritative selection SHA256
`83f60a7be56aaf632d34664d1dbc015800f4df360283658bde26bd410fedfdf0`.
Missing or different source inputs are errors; do not generate a new selection or
recalibrate constants to bypass them.

- Seed 0; 200 training projects, 100 each with 32/62 jobs; 2,000 episodes,
  ten shuffled passes. Same seed 0 random actor/critic initialization as scratch D.
- Adam actor learning rate `3e-6`, critic `1e-3`; batch size 16;
  16 actor matching candidates, perturbations `0.1`, temperature `0.01`,
  gradient clipping `1`, target-critic Polyak coefficient `0.005`.
- Collect all 200 distinct projects before 1,000 critic-only warmup updates.
  Subsequently, 32 critic updates per episode and one actor attempt every two
  critic updates. First actor attempt: episode 201, critic update 1002.
  Total: 58,600 critic updates; at most 28,800 actor updates, allowing flat-Q skips.
- Dense rewards `-(G_next-G_before)/100`, gamma 1, total return `-J/100`.
  `J=C+D`: C is planned nominal makespan; D is mean right-shift start delay,
  averaged over scenarios and all jobs, including the dummy source and sink.
- Per-project observable duration PMFs come from 64 fixed calibration samples.
  Each training episode uses 256 new joint execution scenarios drawn from the
  hidden duration generator, keyed by seed, project and visit number.
- Validation at episode 0 and every 100 episodes: 64 projects (32 per size),
  1,024 fixed independent scenarios per project. Save continuation checkpoints
  every 100 episodes. Select minimum mean validation J; retain earlier ties and
  allow episode 0. Export initial, selected and final policies.
- Existing scale/gap calibration constants are bound for provenance only; they
  do not contribute to the TD-only loss. The 512-scenario bank setting remains
  available for diagnostic probes. Diagnostic action banks never enter the
  training pool, replay or optimizer. No reserved test scenarios are opened.

## Build and install

Create the transfer archive from the project root using its configured interpreter:

```powershell
& '.\venv\Scripts\python.exe' -m srl.prepare_large_scale_scratch_b_bundle --create --output data/structured_rl/large_scale_scratch_b/transfers/scratch_b_seed0_addon.zip
```

The builder refuses to replace an existing archive. If rebuilding changed code,
use a fresh filename and update the installer archive path accordingly; an
unchanged existing archive can be reused after checksum verification.

Install from laptop PowerShell:

```powershell
Set-Location -LiteralPath 'D:\Сережка\Франция\My Thesis\Projects\DRL_for_SRCPSP'
$clusterTarget = 'YOUR_USERNAME@YOUR_CLUSTER_LOGIN'
& '.\srl\cluster\install_large_scale_scratch_b.ps1' -ClusterTarget $clusterTarget
```

For a custom SSH port add `-Port 2222`. The installer uses SSH keepalives, verifies
the archive checksum and shared prerequisites, and adds only the scratch B files.
All files are checked before installation; conflicting existing files are never
overwritten. It submits no jobs. The existing container and virtual environment
are prerequisites, and no packages are installed.

## Cluster shell: preflight, smoke, training

Run in an existing cluster login shell:

```bash
cd /projects/rcpspst/SRL_models
bash srl/cluster/submit_large_scale_scratch_b.sh --dry-run
bash srl/cluster/submit_large_scale_scratch_b.sh --smoke
```

The smoke command submits one GPU smoke job and returns immediately. Save the
printed job ID. Inspect its queue status, accounting and the printed log paths:

```bash
squeue -u "$USER" -n scratch_B_seed0
sacct -j YOUR_SMOKE_JOB_ID --format=JobID,JobName,Partition,State,ExitCode,Elapsed
```

Only after smoke completes successfully, submit the full 2,000-episode run:

```bash
bash srl/cluster/submit_large_scale_scratch_b.sh --submit
squeue -u "$USER" -n scratch_B_seed0
```

The production helper checks the completed GPU smoke's code/data/spec identity
on the login node. It defers runtime/GPU compatibility checks to the GPU allocation,
where the job refuses training if those checks fail. Login-node Torch build
differences therefore do not invalidate a successful GPU smoke at submission.

Both jobs request one GPU, four CPUs and one task on **RTX8000Nodes**, using
`/apps/containerCollections/CUDA12/pytorch-NGC-25-01.sif` and
`/projects/rcpspst/SRL_models/venv/bin/python`. Memory, wall time and account use
the existing cluster defaults. No array is submitted. Duplicate/active scratch B
submissions are rejected. Other experiment jobs are not queried for cancellation
or modification. Slurm jobs continue if the SSH session disconnects; inspect the
recorded job ID before attempting another submission.

Smoke runs an eight-episode CPU uninterrupted/resumed comparison plus a
production-size CUDA optimizer/memory and checkpoint-reload probe on disposable
models. All critic optimizer calls use TD only. Reward signs, dense/sparse return
parity and the actor-surrogate direction are checked without fitting a balanced
critic. Ranking quality is observational and does not gate learning. A local CPU
fixture can check plumbing but cannot authorize production.

## Outputs and resume

```text
data/structured_rl/large_scale_scratch_b/scratch_B_seed0_v1_<spec-digest>/
  smoke/<timestamp>/smoke_result.json
  slurm/smoke_<jobid>.out, smoke_<jobid>.err
  slurm/train_<jobid>.out, train_<jobid>.err
  submission/jobs/<jobid>.txt
  trials/B_seed0/
    run_manifest.json
    policies/initial.pt, selected.pt, final.pt
    checkpoints/episode_*.pt
    progress/episode_*.json
    validation/episode_*.json
    attempts/*.json
    result.json
    reports/<digest>/report.md, summary.json, training_curves.html, *.csv
```

To print the resolved run root:

```bash
root=/projects/rcpspst/SRL_models
singularity exec --bind "$root:$root" \
  /apps/containerCollections/CUDA12/pytorch-NGC-25-01.sif \
  "$root/venv/bin/python" -m srl.large_scale_scratch_b --print-directory
```

For a partial run, use its own checkpoint in the helper:

```bash
bash srl/cluster/submit_large_scale_scratch_b.sh --resume \
  /projects/rcpspst/SRL_models/data/structured_rl/large_scale_scratch_b/scratch_B_seed0_v1_REPLACE_WITH_DIGEST/trials/B_seed0/checkpoints/episode_000100.pt
```

Resume restores actor/critic/target parameters, both optimizers, all RNG states,
project order and visit counts, replay, diagnostic prefixes and checkpoint
selection. Code, protocol, data and runtime identities must still match. A D
checkpoint or a checkpoint with optimizer banks is rejected. SIGUSR1/TERM asks
for an episode-boundary save; an interrupted run exits 75. The 120-second signal
warning does not guarantee that a long validation can complete before a limit.

## Standalone reporting

Reports are produced on completion or graceful interruption. Refresh after
contextual B post-training or scratch D results finish:

```bash
root=/projects/rcpspst/SRL_models
singularity exec --bind "$root:$root" \
  /apps/containerCollections/CUDA12/pytorch-NGC-25-01.sif \
  "$root/venv/bin/python" -m srl.large_scale_scratch_b --stage report --execute
```

The report reads durable records without new simulations or training. It includes
initial/selected/final J, C and D; changes from random initialization and frozen
COAML; per-size and per-project tables; clipping, gradients, matching diversity,
actor drift, ranking measurements and compute/provenance. CSVs retain individual
updates and validation records; `training_curves.html` contains interactive plots.
Completed post-training B seed 0 and scratch D seed 0 results are optional paired
context. Different project/scenario identities are rejected rather than compared.
The existing combined research report is unchanged and does not require this run.

Project-bootstrap intervals use 10,000 resamples for production. They describe
project variation conditional on one trained seed and do not remove validation
checkpoint-selection optimism. Scratch B/D learning should be compared by episodes
and updates; GPU hardware differs, so elapsed time is reported separately.
