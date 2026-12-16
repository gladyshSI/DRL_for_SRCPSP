# Critic ranking and COAML improvement diagnostic

This is Experiment 1: an inference-only diagnosis of the Aligned Independent,
COAML-initialized, pretrained-buffer, seed-0 run. It loads each full checkpoint's
**online actor and online critic together** at episodes 100 and 200. It does not
load the best actor, target critic, optimizer, replay or training RNG state.
No neural-network training or full 80/10/10 study is launched.

## Additive transfer to the existing cluster checkout

The implementation consists of these new files:

```text
srl/diagnose_critic_ranking.py
srl/critic_ranking_analysis.py
srl/cluster/critic_ranking_srl.sh
tests/test_critic_ranking_diagnostic.py
md_files/critic_ranking_diagnostic.md
```

Upload **only these files** to `/projects/rcpspst/SRL_models`, preserving their
relative paths and bytes. In particular, do not upload or edit `rl/diagnostics.py`,
`rl/rewards.py`, `rl/training_checkpoint.py`, any existing config, dataset or
checkpoint. The runner checks every core implementation hash recorded in the
original training snapshots; it will reject a changed core implementation.
It records its own new implementation hashes separately.

An additive PowerShell archive/transfer example follows. Replace the SSH target
and port. Existing cluster Python packages and data should remain in place.

```powershell
$ErrorActionPreference = 'Stop'
$clusterTarget = 'YOUR_USERNAME@YOUR_CLUSTER_LOGIN'
$sshPort = 22
$remoteRoot = '/projects/rcpspst/SRL_models'
$archiveName = 'critic_ranking_' + (Get-Date -Format 'yyyyMMdd_HHmmss') + '.tar.gz'
$archivePath = Join-Path $env:TEMP $archiveName
$files = @(
  'srl/diagnose_critic_ranking.py',
  'srl/critic_ranking_analysis.py',
  'srl/cluster/critic_ranking_srl.sh',
  'tests/test_critic_ranking_diagnostic.py',
  'md_files/critic_ranking_diagnostic.md'
)
& tar.exe -czf $archivePath @files
if ($LASTEXITCODE -ne 0) { throw 'Archive creation failed.' }
$checksum = (Get-FileHash -LiteralPath $archivePath -Algorithm SHA256).Hash.ToLowerInvariant()
& scp.exe -P $sshPort $archivePath "${clusterTarget}:${remoteRoot}/$archiveName"
if ($LASTEXITCODE -ne 0) { throw 'Upload failed.' }
$remoteCommand = @"
set -eu
cd '$remoteRoot'
printf '%s  %s\n' '$checksum' '$archiveName' | sha256sum -c -
tar -xzf '$archiveName'
mkdir -p report
"@
& ssh.exe -p $sshPort $clusterTarget ($remoteCommand -replace "`r", '')
if ($LASTEXITCODE -ne 0) { throw 'Remote checksum verification/extraction failed.' }
```

Run this example from the local project root. The five archive members are
additive to the pre-existing SRL installation. Preserve an earlier diagnostic
implementation if an older diagnostic is still running: resumption requires
the same diagnostic source hashes. Most tests use isolated synthetic weights and
datasets. An optional infrastructure check uses existing 32/62-job training
instances, unchanged COAML and an untrained critic. No test trains networks or
requires the cluster snapshots.

## Cluster plan and checkpoint selection

Default config:
`srl/configs/weighted_diagnosis/weighted_diagnosis_aligned_independent.json`.
The runner derives the experiment directory from that config's canonical hash.
It searches only its `coaml_pretrained_seed0/attempts/*/` directories for:

```text
training_episode_00000100.pt
training_episode_00000200.pt
```

Byte-identical duplicates are accepted. Different files for the same episode
require an explicit pair of paths. No nearest-episode or best-policy fallback
is allowed. The original COAML checkpoint referenced in the experiment config
must also be present for source-identity validation.

On the cluster, first run the read-only plan in the existing container:

```bash
cd /projects/rcpspst/SRL_models
mkdir -p report
singularity exec \
  --bind /projects/rcpspst/SRL_models:/projects/rcpspst/SRL_models \
  /apps/containerCollections/CUDA12/pytorch-NGC-25-01.sif \
  /projects/rcpspst/SRL_models/venv/bin/python \
  -m srl.diagnose_critic_ranking --stage plan
```

Planning loads and validates the full checkpoints, including their integrity
checksums, so allow memory for one full replay-containing payload at a time.
It writes no files and does not construct schedules or sample execution banks.
Its JSON identifies the selected checkpoints, actual training projects,
implementation versions, dataset hashes and scenario settings. A failed plan
returns exit code 2 with the reason. Missing local snapshots are expected when
the completed runs exist only on the cluster.

For relocated or ambiguous snapshots, add **both** flags to plan, smoke and run:

```bash
--checkpoint-path 'data/structured_rl/experiments/EXPERIMENT/coaml_pretrained_seed0/attempts/ATTEMPT/training_episode_00000100.pt' \
--checkpoint-path 'data/structured_rl/experiments/EXPERIMENT/coaml_pretrained_seed0/attempts/ATTEMPT/training_episode_00000200.pt'
```

Paths must stay inside the checkout. Select the same trial lineage. Saved
absolute historical paths are provenance, not the deployment root. An
implementation mismatch requires the original recorded core source; changing
checkpoint metadata or disabling verification is not a supported workaround.

## Smoke check and main submission

The Slurm wrapper uses the existing `RTX8000Nodes` partition, one task, four
CPUs, one GPU and the established Singularity image/bind/venv paths. Actor and
critic inference remain on CPU for canonical deterministic evaluation. The GPU
request follows the existing cluster partition convention; the experiment does
not perform GPU training. Add site account/time/memory options to `sbatch` as
required, using the smoke job's memory/runtime to choose the main budget.

```bash
cd /projects/rcpspst/SRL_models
mkdir -p report
out="data/structured_rl/diagnostics/critic_ranking_$(date -u +%Y%m%dT%H%M%SZ)"

smoke=$(sbatch --parsable srl/cluster/critic_ranking_srl.sh \
  --stage smoke --output-dir "$out/smoke")

sbatch --dependency="afterok:${smoke%%;*}" \
  srl/cluster/critic_ranking_srl.sh \
  --stage run --output-dir "$out/full"
```

Use `SRL_CONFIG=... sbatch ...` to select a config with the same saved training
settings if the experiment config was stored elsewhere. This diagnostic has no
learning-rate, temperature or dataset-size tuning switches. It requires the
weighted alpha-1 objective and aligned independent sampling in the checkpoints.

The smoke job uses one project per size, one middle state per project and both
checkpoints: four states, 64 scenarios each. It exercises candidate generation,
prefix replay, forced-original equality, repeatable uninterrupted inference,
buffer application and canonical evaluator parity. Failure exits nonzero, so
the dependent main job will not start. Smoke statistics are validation-only.

The main job uses two projects per size and early/middle/late states on each,
for **24 states total**. Selection uses seed `20261102`, distinct topology
fingerprints and only the actual common saved training pool. Progress is
`(scheduled_jobs - 1)/(n_jobs - 1)`. Each third supplies its nearest midpoint
state; an absent progress stratum fails explicitly. No new reserved test set,
validation instances or reserved diagnostic topologies are used.

Every state has the original action plus 16 Gaussian score perturbations at
sigma 0.1. Distinct actions are all evaluated; the estimated eight actions per
state is not a limit. With eight distinct actions, expect about 192
counterfactual completions and 98,304 scenario-schedule evaluations initially.
Workload counts represent distinct schedule/scenario pairs after caching;
recorded evaluation time also includes canonical evaluator parity checks.
If at most three unique actions occur among the 16 perturbations, a separate
16-draw sigma-0.2 probe is included. It never replaces the main candidate bank.

## Scenarios and statistical interpretation

Execution uses the original joint-scenario Right-Shift recurrence. Planned
starts already contain construction buffers, so execution adds none. Delay is
the expected mean start delay over **all** jobs, including source and sink.
The reported objective is `J = C + D`, and the MC reference is `-J / 100`.

Each candidate is forced after replaying the observable prefix. Frozen binary
buffer decisions are selected for that candidate's edges at threshold 0.5.
Remaining actions and buffers use the actor from the **same checkpoint** and
its frozen pretrained buffer policy. The forced-original schedule must exactly
match the uninterrupted schedule, and per-scenario losses must aggregate to
the canonical evaluator's result.

All states/actions/checkpoints of a project share the same fresh execution
blocks. Reward-stream draw indices start at at least 2,000,000 and beyond all
recorded training draws, separate from the existing probe's index 1,000,000.
Actual derived seeds and scenario fingerprints are saved. Scenarios and hidden
law information are never passed to actor/critic features.

The main run evaluates 512 scenarios initially, then 1,024, 2,048 and at most
4,096 if any nonidentical within-state candidate schedules remain unresolved.
Expansion appends new independently seeded 512-row blocks. It never resamples
an old prefix by changing the requested bank size. All schedules for that
project receive the same added blocks, including both checkpoints and the
separate noise probe. Identical completed schedules share evaluation work and
are exact return ties.

Paired Student-t intervals use scenario-wise `J_candidate - J_other`
differences, including the deterministic makespan difference. The approximate
95% simultaneous confidence target is **per state**, Bonferroni-corrected for
all pairs in the main/probe union and all four planned looks. This handles
adaptive stopping at the specified looks; it is not a global confidence claim
over every state. Heavy tails and finite-sample t approximations remain limits.

Only intervals excluding zero yield a resolved ordering. Tied critic
predictions receive half credit on resolved pairs. Exact schedule ties and
unresolved pairs have separate counts and are excluded from ranking accuracy.
Candidate tables are sorted by MC point estimate for readability; their order
does not resolve uncertain pairs.

Improvement and regret bounds use simultaneous paired-interval envelopes,
including the original/chosen action's zero difference. This avoids treating
the empirically best candidate as a known true winner. Positive point-estimate
improvement alone is insufficient evidence. Remaining ambiguity at 4,096 is
reported, not converted into an arbitrary ordering or automatic success claim.

The main softmax diagnostics use exactly the original **16 perturbation draws**
at tau 0.01, retaining multiplicities. Draw ESS can equal 16 even if all draws
are the same matching; matching-level entropy/ESS expose this distinction.
The original action is an evaluation control, not an extra training-like draw.

## Outputs, restart and analysis

Each output directory contains:

- `manifest.json`: checksummed run identity, checkpoint/actor/critic/buffer
  identities, both data-manifest hashes, implementation hashes, environments,
  scenario settings and Slurm identity.
- `states/`: immutable state shards containing observable graphs, edge mappings,
  prefixes, scores, candidates, sampling seeds/multiplicities, buffers and full
  completion traces. `candidate_id=0` is the original actor action.
- `projects/<instance_id>/`: shared `bank_*.npz`, per-schedule scenario-wise
  `losses_*.npz`, checked block metadata and final project analyses. NPZ files
  load with `allow_pickle=False`. The loss arrays are `J_k`, keyed by schedule
  hash, with rows in exactly the saved bank order.
- `candidates.csv`: critic Q, MC Q, C, D, J, candidate-minus-default J, paired
  standard error/interval, matchings, cardinalities and draw multiplicities.
- `paired_comparisons.csv`: all candidate pairs, paired J/Q differences and
  uncertainty, exact-tie/resolved status and critic ordering credit.
- `state_rankings.csv`: separate main/probe metrics, improvement/regret bounds,
  uniqueness, cardinalities, entropy and ESS.
- `summary.csv`: checkpoint × size × progress breakdowns, including denominators,
  pooled accuracy and mean per-state accuracy. Small project counts are visible;
  states within a project are not independent population replicates.
- `analysis.json`, `critic_vs_mc.html`, `report.md`: complete analysis, standalone
  raw/state-centered scatter and a per-state report with interpretation.
- `analysis_index.json`: checksums for exported reports/plots.

JSON artifacts use a `{sha256, payload}` envelope. Existing files are never
overwritten. Work is published atomically at state/project-block boundaries;
an unfinished state shard or scenario block may be recomputed after preemption.

To continue an interrupted main job with exactly the same inputs/code:

```bash
sbatch srl/cluster/critic_ranking_srl.sh \
  --stage run --output-dir "$out/full" --resume
```

Use `--stage smoke --resume` for a smoke run. Checkpoints, configuration,
environment and implementation hashes must match. Existing state shards and
blocks are verified and reused. A `.running` lock prevents concurrent writers;
remove a stale lock only after Slurm confirms the old job is no longer active.
Do not remove completed artifacts to force resumption with different settings;
use a new output directory for a new experiment.

To validate and re-export a completed run without models, data or new scenarios:

```bash
sbatch srl/cluster/critic_ranking_srl.sh \
  --stage analyze --output-dir "$out/full"
```

Analysis verifies stored state/block/loss/report hashes and recomputes the
statistics from paired losses. It cannot analyze a partially completed run.
Completion means the diagnostic executed correctly, not that its critic met
the older study's 60% qualification gate. This report does not authorize or
satisfy that training-study gate.

Useful alternatives with resolved critic reversals or supported top-choice
regret support H1 in the affected states. Low diversity supports an exploration
limitation. Diverse candidates without supported gains provide conditional
evidence about the tested neighborhood; inspect improvement upper bounds before
asserting H2. Accurate rankings with useful alternatives shift attention toward
actor/FY updates. Mixed or unresolved outcomes must remain explicit.

The default is each checkpoint's current actor, not unchanged pretrained COAML.
Episode comparisons pair projects and progress strata but use different states
and continuation policies, so a difference alone does not prove causal critic
deterioration. Review the results before any broader training study.

## Local verification — 2026-11-02

The final focused suite passed **22 tests in 106.0 seconds**, including the
optional real-data 32/62-job check. It covered checkpoint integrity and explicit
selection, online actor/critic extraction, unchanged model/global RNG states,
read-only planning, progress strata, variable matching cardinality, candidate
buffers, evaluator parity, paired intervals, duplicate-aware ESS, separate noise
banks, all four scenario looks, exact-schedule caching, interruption inside a
partially published block, resume and report tamper detection.

Git Bash syntax checks passed for the Slurm wrapper and all five Bash examples;
the PowerShell transfer example passed the PowerShell parser. A real local plan
correctly stopped with the missing full episode-100 checkpoint message. The
production episode-100/200 snapshots are cluster-side; no production ranking
results, Slurm submission, container execution or training are claimed here.
