# Priority 1: frozen-policy TD trajectory audit

The audit uses one 32-job **actual training project**, shared across the
Aligned Independent / COAML-initialized / pretrained-buffer / seed-0 snapshots
at episodes 100 and 200. Each saved actor is frozen with its own online and
saved target critic. This is not the unchanged original COAML trajectory.

The audit first records a complete deterministic trajectory and checks TD
mechanics without changing weights. If these checks pass, it restores the
saved Adam moments and performs **one critic update on disposable copies per
checkpoint**. No actor optimizer, repeated critic fitting, trainer resume or
checkpoint writes occur. The full 80/10/10 study remains deferred.

## Files and prerequisites

This update adds only:

```text
srl/audit_td_trajectory.py
srl/cluster/audit_td_srl.sh
tests/test_td_trajectory_audit.py
md_files/td_trajectory_audit.md
```

It requires the previous critic-ranking update already installed, including
`srl/diagnose_critic_ranking.py`, `srl/critic_ranking_analysis.py` and
`srl/cluster/critic_ranking_srl.sh`. The test suite also reuses that update's
synthetic fixture. Install the earlier ranking bundle first if necessary.
Do not replace existing core files, configs, data or checkpoints. All original
core implementation hashes are verified against the saved full checkpoints;
the ranking and TD audit source hashes are recorded separately.

The existing Aligned Independent config is used by default. Checkpoints are
discovered exactly as in the ranking diagnostic, from the matching experiment's
`coaml_pretrained_seed0/attempts/*/training_episode_00000100.pt` and
`training_episode_00000200.pt` files. Different candidate snapshots for the
same episode require explicit paths. There is no best-policy substitution.

## Windows PowerShell transfer/update

Run this in Windows PowerShell. Set your SSH destination and port. The script
archives only the four new files, verifies the upload, backs up any previous
versions of these files, and installs them. The encoded SSH script preserves
Bash quotes, dollar signs and LF line endings.

```powershell
$ErrorActionPreference = 'Stop'
$projectRoot = 'D:\Сережка\Франция\My Thesis\Projects\DRL_for_SRCPSP'
$clusterTarget = 'YOUR_USERNAME@YOUR_CLUSTER_LOGIN'
$sshPort = 22
$remoteRoot = '/projects/rcpspst/SRL_models'

function Invoke-TDAuditCluster {
    param([Parameter(Mandatory)][string]$Script)
    $scriptText = $Script -replace "`r", ''
    $encoded = [Convert]::ToBase64String([Text.Encoding]::UTF8.GetBytes($scriptText))
    & ssh.exe -p $sshPort $clusterTarget "printf '%s' '$encoded' | base64 -d | bash"
    if ($LASTEXITCODE -ne 0) { throw "Cluster command failed: $LASTEXITCODE" }
}

$files = @(
    'srl/audit_td_trajectory.py',
    'srl/cluster/audit_td_srl.sh',
    'tests/test_td_trajectory_audit.py',
    'md_files/td_trajectory_audit.md'
)
$archiveName = 'td_audit_' + [DateTime]::UtcNow.ToString('yyyyMMddTHHmmssZ') + '.tar.gz'
$archivePath = Join-Path $env:TEMP $archiveName
& tar.exe -czf $archivePath -C $projectRoot @files
if ($LASTEXITCODE -ne 0) { throw 'Archive creation failed.' }
$checksum = (Get-FileHash -LiteralPath $archivePath -Algorithm SHA256).Hash.ToLowerInvariant()
& scp.exe -P $sshPort $archivePath "${clusterTarget}:${remoteRoot}/$archiveName"
if ($LASTEXITCODE -ne 0) { throw 'Upload failed.' }

$update = @'
set -euo pipefail
cd /projects/rcpspst/SRL_models
test -f srl/diagnose_critic_ranking.py
test -f srl/critic_ranking_analysis.py
test -f srl/cluster/critic_ranking_srl.sh
printf '%s  %s\n' '__SHA__' '__ARCHIVE__' | sha256sum -c -
files=(srl/audit_td_trajectory.py srl/cluster/audit_td_srl.sh tests/test_td_trajectory_audit.py md_files/td_trajectory_audit.md)
existing=()
for file in "${files[@]}"; do
    if [[ -f "$file" ]]; then existing+=("$file"); fi
done
if (( ${#existing[@]} > 0 )); then
    tar -czf "td_audit_before_$(date -u +%Y%m%dT%H%M%SZ).tar.gz" "${existing[@]}"
fi
tar -xzf '__ARCHIVE__'
mkdir -p report
bash -n srl/cluster/audit_td_srl.sh
'@
Invoke-TDAuditCluster ($update.Replace('__SHA__', $checksum).Replace('__ARCHIVE__', $archiveName))
```

Transfer after any earlier TD audit job has finished; source changes invalidate
the recorded audit version. The earlier ranking implementation remains intact.

## Cluster plan and submission

The cluster root is `/projects/rcpspst/SRL_models`, the venv interpreter is
`venv/bin/python`, and the container is
`/apps/containerCollections/CUDA12/pytorch-NGC-25-01.sif`.

Read-only checkpoint/target/Adam validation, without trajectories or updates:

```bash
cd /projects/rcpspst/SRL_models
mkdir -p report
singularity exec \
  --bind /projects/rcpspst/SRL_models:/projects/rcpspst/SRL_models \
  /apps/containerCollections/CUDA12/pytorch-NGC-25-01.sif \
  /projects/rcpspst/SRL_models/venv/bin/python \
  -m srl.audit_td_trajectory --stage plan
```

Submit the complete small audit:

```bash
cd /projects/rcpspst/SRL_models
mkdir -p report
export SRL_CONFIG=srl/configs/weighted_diagnosis/weighted_diagnosis_aligned_independent.json
out="data/structured_rl/diagnostics/td_audit_$(date -u +%Y%m%dT%H%M%SZ)"
sbatch srl/cluster/audit_td_srl.sh --stage run --output-dir "$out"
echo "Results: $out"
```

This is one job, not a training array. It uses the existing cluster partition
and resource convention (four CPUs, one GPU on `RTX8000Nodes`), with canonical
CPU computation. Add site-specific memory, time or account options to `sbatch`
if needed. Allow memory for one replay-containing full checkpoint at a time.

For relocated or ambiguous checkpoints, add both flags to plan and run:

```bash
--checkpoint-path 'data/structured_rl/experiments/EXPERIMENT/coaml_pretrained_seed0/attempts/ATTEMPT/training_episode_00000100.pt' \
--checkpoint-path 'data/structured_rl/experiments/EXPERIMENT/coaml_pretrained_seed0/attempts/ATTEMPT/training_episode_00000200.pt'
```

An optional `--instance-id FULL_INSTANCE_ID` must identify a 32-job project in
both saved training pools. Without it, the first 32-job project from the ranking
diagnostic's deterministic seed-20261102 selection is used. No validation or
reserved test instances are loaded for the audit.

Monitor the submitted job:

```bash
squeue -u "$USER"
tail -f report/srl_td_audit_JOB_ID.out
cat report/srl_td_audit_JOB_ID.err
```

Every invocation needs a new output directory. The audit is small and does not
support training resume or repeated updates. An interrupted audit can be rerun
into a new directory with the same explicit inputs; published partial evidence
is retained. A `.running` lock prevents concurrent writers to one output.

## Checks and reference values

The reward bank uses the saved `train_scenarios` count (256 for the production
config). The reference bank has 4,096 scenarios from eight independent fixed
512-row blocks. Both banks are shared across checkpoints for the project.
Their reward-stream draw indices are beyond recorded training draws and the
earlier ranking diagnostic's range, with a floor of 10,000,000. Derived seeds,
bank fingerprints and complete arrays are saved. Hidden execution data are
never included in actor or critic features.

The original `HiddenRewardSchedulingEnv` computes rewards. The final reward
must equal `-(C + D_reward_bank)/100`; all previous rewards must equal exactly
zero. Only the final transition is terminal, with `next_state=None`. Replay's
float32 reward conversion is checked explicitly. The independent MC line uses
`-(C + D_reference_bank)/100` and a 95% mean-return interval. Its difference from
the terminal reward is summarized with an independent-bank Welch-t interval;
sampling variation alone is not a mechanical failure.

The original Right-Shift evaluator and recurrence compute C and mean delay over
all jobs, including source and sink. Buffers are applied only in construction.
No new evaluator, empirical-support clipping or objective normalization is added.

For every step, the audit records online Q, saved-target current Q, saved-target
next Q, raw/packed reward, terminal flag, gamma, TD target and TD residual. It
checks next actions and buffer vectors against the deterministic trajectory.
At the final step, next Q and next controls are `null`, bootstrap contribution
is zero and the target is exactly the packed reward.

The training and diagnostic environment states are compared field by field.
Replay snapshots, batching and unbatching are verified, including physical
job/worker mappings, feature versions, normalization, dtypes and controls. Both
ordered and shuffled batches are checked; the shuffled terminal transition is
deliberately placed away from the last row. Native `compute_td_targets` must
agree with independently assembled gamma-1 arithmetic. Q parity uses absolute
tolerance 1e-6 and relative tolerance 1e-5; discrete controls require equality.

A different matching near a numerical score tie remains a failed next-action
check. The report includes batch/trajectory score vectors and utility-gap
evidence so it can be distinguished from a semantic decoding error. It is not
silently accepted or automatically diagnosed as a TD programming bug.

If pre-update checks pass, one whole-trajectory batch is sent to the existing
`CriticLearner.update()`. The audit observes exactly one Adam step followed by
one Polyak call, verifies restored per-parameter Adam step counters, and checks
`target_after = (1-rho)*target_before + rho*online_after` independently in
float64 with dtype-aware rounding tolerances. Target storage must be independent,
frozen, gradient-free and excluded from the optimizer. Actor/buffer fingerprints
and input checkpoint bytes must remain unchanged. A single Adam step need not
decrease loss. If pre-update checks fail, the copied update is skipped.

## Deliverables and interpretation

Outputs are immutable files; JSON artifacts use `{sha256, payload}` envelopes:

- `manifest.json`: complete checkpoint/model/target/optimizer identities, saved
  settings, both data-manifest hashes, implementation hashes, runtime and Slurm
  identity. This is CPU audit execution, not an exact CUDA training resume.
- `scenario_banks.npz` and `scenario_banks.json`: reward/reference arrays and seeds.
- `episode_100.json`, `episode_200.json`: observable states, trajectory controls,
  pre-update traces, individual checks, reference uncertainty, copied-update
  evidence and per-parameter Polyak residuals.
- `transitions.csv`: combined per-step table, with vector controls encoded as JSON.
- `q_progress.html`: standalone plot of saved Q/target values and the constant MC
  reference/interval, plus TD targets/residuals. Post-update Q is a separate overlay.
- `report.md`, `summary.json`: early/middle/late mean Q, absolute reference error,
  Q/reference ratios, failed checks and interpretation.
- `artifact_index.json`: output checksums. A runtime exception after publication
  begins produces `failure.json` with the reason and retains existing evidence.

Exit code 0 means mechanical checks passed. Exit code 2 means a preflight error
or a completed audit with failed mechanical checks; inspect the JSON/report.
An ordinary nonzero process error also fails the Slurm job. No output authorizes
the older critic qualification gate or the full training study.

If checks pass but early Q stays near zero and late Q approaches the negative
MC return, inadequate propagation of terminal cost is a concrete follow-up
hypothesis. These summaries do not impose an arbitrary learning-quality pass
threshold. One trajectory, two snapshots and one copied update cannot establish
learning convergence or verify every historical Polyak operation. The two actors
can generate different trajectories on the same project. A separate frozen-
trajectory critic-fit study would be the next proposed investigation.

## Local verification

The focused suite passed **16 tests in 23.0 seconds**. It covered saved-target
and Adam-moment restoration, read-only planning, terminal reward/masking,
float32 conversion, next-action/buffer parity, replay/shuffled-batch alignment,
field-level representation mismatches, incorrect discount detection, skipped
updates after failed checks, optimizer/Polyak ordering, output integrity and
unchanged input checkpoints/global RNGs.

The optional real 32-job infrastructure case passed using existing training
data, unchanged original COAML and an untrained critic with one disposable
update. This does not constitute episode-100/200 learning evidence.

The Slurm wrapper, four Bash guide examples and the PowerShell transfer block
passed syntax checks. SHA-256 comparison confirmed all 28 pre-existing Python
training/ranking modules and the ranking wrapper checked at the start remained
unchanged. The real local plan correctly reported absent production snapshots;
the full episode-100/200 audit must run where those checkpoints exist on the
cluster. No Slurm submission or production audit was performed locally.
