# One-step TD versus three-step TD versus full-return MC

This diagnostic reruns **all three critics together** on the exact episode-100
case from a completed Stage A experiment. The Stage A output directory is
required; there is no fallback that selects a new trajectory or MC label.

| Arm | Target |
|---|---|
| TD1 | Existing native gamma-1 one-step target |
| TD3 | R if t+3 >= T; otherwise Q_target(s[t+3], a[t+3]) |
| MC | R for every recorded state/action pair |

All critics start from the original saved online critic weights, with identical
fresh Adam configurations and empty moments. Both TD targets start as exact
independent copies of the online weights. Each arm receives **2,000 whole-
trajectory optimizer updates** with uniform mean-MSE weighting, unchanged
gradient clipping and unchanged Polyak rate. The actor and buffer policy are
frozen. There is no early stopping or automatic budget extension.

Three steps mean **three construction transitions**, not three jobs. One
matching may schedule several jobs. For a four-transition trajectory, the TD3
bootstrap-index map is `[3, null, null, null]`: the first row bootstraps from the
last preterminal state/action, and the last three rows use the terminal return.
No terminal state/action beyond the recorded trajectory is evaluated.

## Prerequisites and new files

Install the earlier critic-ranking, Priority 1 TD-audit and Stage A updates
first. Keep the completed **episode-100 Stage A output directory**, its source
checkpoint and the prepared data in the cluster checkout.

This update adds only:

```text
srl/fit_multistep_trajectory_critics.py
srl/cluster/fit_multistep_critics_srl.sh
tests/test_multistep_trajectory_fitting.py
md_files/multistep_trajectory_critic_fitting.md
```

No earlier source, configuration, dataset or checkpoint is modified. Existing
requirements already provide all dependencies. The runner validates Stage A's
artifact checksums, source/configuration/version identity, project size,
completed budget, source checkpoint and shared float32 return label. It also
checks all source progress files. Incomplete, failed, episode-200 or modified
Stage A cases are rejected.

The source's final trained disposable weights are **not** used for
initialization. The original episode-100 checkpoint supplies the matched
starting weights; its saved Adam moments and lagged target are not restored.

## Windows PowerShell transfer/update

Set the SSH destination and port. This archives only the four new files,
checks the uploaded SHA-256, backs up earlier versions of those same files if
present, and installs the update. Finish any earlier multistep job before
replacing its source files.

```powershell
$ErrorActionPreference = 'Stop'
$projectRoot = 'D:\Сережка\Франция\My Thesis\Projects\DRL_for_SRCPSP'
$clusterTarget = 'YOUR_USERNAME@YOUR_CLUSTER_LOGIN'
$sshPort = 22
$remoteRoot = '/projects/rcpspst/SRL_models'

function Invoke-MultistepCluster {
    param([Parameter(Mandatory)][string]$Script)
    $scriptText = $Script -replace "`r", ''
    $encoded = [Convert]::ToBase64String([Text.Encoding]::UTF8.GetBytes($scriptText))
    & ssh.exe -p $sshPort $clusterTarget "printf '%s' '$encoded' | base64 -d | bash"
    if ($LASTEXITCODE -ne 0) { throw "Cluster command failed: $LASTEXITCODE" }
}

$files = @(
    'srl/fit_multistep_trajectory_critics.py',
    'srl/cluster/fit_multistep_critics_srl.sh',
    'tests/test_multistep_trajectory_fitting.py',
    'md_files/multistep_trajectory_critic_fitting.md'
)
$archiveName = 'multistep_critic_fit_' + [DateTime]::UtcNow.ToString('yyyyMMddTHHmmssZ') + '.tar.gz'
$archivePath = Join-Path $env:TEMP $archiveName
& tar.exe -czf $archivePath -C $projectRoot @files
if ($LASTEXITCODE -ne 0) { throw 'Archive creation failed.' }
$checksum = (Get-FileHash -LiteralPath $archivePath -Algorithm SHA256).Hash.ToLowerInvariant()
& scp.exe -P $sshPort $archivePath "${clusterTarget}:${remoteRoot}/$archiveName"
if ($LASTEXITCODE -ne 0) { throw 'Upload failed.' }

$update = @'
set -euo pipefail
cd /projects/rcpspst/SRL_models
test -f srl/fit_frozen_trajectory_critics.py
test -f srl/audit_td_trajectory.py
test -f srl/cluster/fit_frozen_critics_srl.sh
printf '%s  %s\n' '__SHA__' '__ARCHIVE__' | sha256sum -c -
files=(srl/fit_multistep_trajectory_critics.py srl/cluster/fit_multistep_critics_srl.sh tests/test_multistep_trajectory_fitting.py md_files/multistep_trajectory_critic_fitting.md)
existing=()
for file in "${files[@]}"; do
    if [[ -f "$file" ]]; then existing+=("$file"); fi
done
if (( ${#existing[@]} > 0 )); then
    tar -czf "multistep_before_$(date -u +%Y%m%dT%H%M%SZ).tar.gz" "${existing[@]}"
fi
tar -xzf '__ARCHIVE__'
mkdir -p report
bash -n srl/cluster/fit_multistep_critics_srl.sh
'@
Invoke-MultistepCluster ($update.Replace('__SHA__', $checksum).Replace('__ARCHIVE__', $archiveName))
```

A prepared transfer archive may also be uploaded/extracted directly; it contains
the same four new files. Its `.sha256` sidecar identifies the archive checksum.

## Select the existing Stage A case

Run in the cluster shell:

```bash
cd /projects/rcpspst/SRL_models
ls -d data/structured_rl/diagnostics/critic_fit_ep100_*
```

Choose the completed output that produced your failed TD/successful MC control
result. Set the actual directory, not the placeholder below:

```bash
stage_a='data/structured_rl/diagnostics/critic_fit_ep100_ACTUAL_RUN_ID'
test -f "$stage_a/artifact_index.json"
test -f "$stage_a/summary.json"
```

The configuration is taken from the verified source manifest. This wrapper
does not use `SRL_CONFIG`, so an unrelated value left in your shell cannot
select a different case.

## Read-only plan and submission

The cluster root, existing Linux venv and container are unchanged. Planning
verifies source artifacts and matched initialization without fitting, replaying
the trajectory or drawing execution scenarios:

```bash
cd /projects/rcpspst/SRL_models
mkdir -p report
singularity exec \
  --bind /projects/rcpspst/SRL_models:/projects/rcpspst/SRL_models \
  /apps/containerCollections/CUDA12/pytorch-NGC-25-01.sif \
  /projects/rcpspst/SRL_models/venv/bin/python \
  -m srl.fit_multistep_trajectory_critics \
  --stage plan --stage-a-dir "$stage_a"
```

Submit one job containing all three arms:

```bash
cd /projects/rcpspst/SRL_models
mkdir -p report
out="data/structured_rl/diagnostics/multistep_ep100_$(date -u +%Y%m%dT%H%M%SZ)"
sbatch srl/cluster/fit_multistep_critics_srl.sh \
  --stage run --stage-a-dir "$stage_a" --output-dir "$out"
echo "Results: $out"
```

If the original checkpoint was relocated, append a path to the plan/run command:

```bash
--checkpoint-path 'data/structured_rl/experiments/EXPERIMENT/coaml_pretrained_seed0/attempts/ATTEMPT/training_episode_00000100.pt'
```

It must have exactly the source checkpoint's identity. A different checkpoint,
episode or final Stage A disposable-critic bundle cannot substitute for it.

The wrapper follows the established `RTX8000Nodes` resource convention: one
task, four CPUs, one GPU, canonical CPU computation, the existing Singularity
image and `/projects/rcpspst/SRL_models/venv/bin/python`. Add site account,
memory or wall-time options to `sbatch` if needed. Budget for a full replay-
containing checkpoint during loading and 6,000 optimizer updates in total.
There is no production runtime estimate before the cluster run.

Monitor using the job number printed by `sbatch`:

```bash
squeue -u "$USER"
tail -f report/srl_multistep_JOB_ID.out
cat report/srl_multistep_JOB_ID.err
```

Every invocation requires a new output directory. There is no automatic resume,
requeue, episode-200 job or training-study submission. A small interrupted run can
be rerun into a new directory; completed evaluation artifacts remain available.

## Exact-case reuse and three-step mechanics

The runner copies the verified scenario-bank bytes and uses the saved float32
MC label. It does **not** sample new execution scenarios or reevaluate schedules
under a new bank. It replays the saved construction actions using the existing
scheduling environment, validates each observable state against its saved hash,
checks the frozen actor's matching/buffers and requires the identical completed
schedule. The original 4,096-scenario return/uncertainty are reused.

Priority 1 representation, successor, buffer and TD arithmetic checks are
reproduced before fitting. Discrete mismatches, including near ties, remain
failures; the diagnostic does not silently repair or replace the trajectory.
The original one-step replay transitions retain their original immediate
successors. A separate dependency map indexes the three-step target, avoiding
misuse of replay validation designed for one-step transitions.

For TD3, the frozen target critic evaluates the recorded state/action/buffer
pairs. Rows with `t+3 < T` gather entry `t+3`; other rows receive R exactly.
Targets are detached. The online critic takes one mean-MSE Adam step, followed
by one Polyak update with the same rate as TD1. TD1 continues to use the native
one-step learner, and MC uses the existing Stage A supervised update path.
Checks include horizon-1 parity with native TD and full-horizon equality to MC.

Every arm includes every transition in each update. There is no terminal
oversampling or loss reweighting. Direct-return supervision covers one row for
TD1, `min(3,T)` rows for TD3 and all rows for MC; their aggregate uniform loss
weights are recorded explicitly as `1/T`, `min(3,T)/T` and 1.

## Per-step measurements and interpretation

All-state measurements are written at update 0 and every **50** updates through
2,000. Therefore per-step Q errors are available at every requested 100-update
point, and Stage A's final-three-evaluation criterion is preserved at updates
1,900, 1,950 and 2,000.

Each row records Q, R, signed/absolute MC error, its actual learning target,
squared target residual, mean-loss contribution, terminal status, remaining
construction transitions, direct-return status and bootstrap index. The two TD
arms also record current target-critic Q. Per-update logs include own loss,
pre-clipping gradient norm, clipping status, output-bias gradient and timing.

The unchanged fitting tolerance is `max(0.001, 0.01 * abs(R))`. All-state fit,
terminal fit, last-three-transition fit and early-prefix fit are reported
separately over the final three evaluations. The early prefix consists of the
first `ceil(T/3)` construction transitions. The fitted-suffix curve counts
consecutive fitted transitions backward from termination; it is zero when the
terminal transition is inaccurate and T when all transitions are fitted.

Interpretation is conditional:

- Terminal/tail fitting with persistent early error and a fitted MC control
  supports delayed terminal-value propagation in this controlled case. The
  explicit signature requires terminal fitting and early-prefix errors above
  tolerance at all final three evaluations, rather than a transient crossing.
- Lower early errors or faster backward movement of the fitted suffix under
  TD3 supports an advantage from the shorter bootstrap distance.
- An inaccurate terminal transition calls for inspecting its direct target,
  uniform loss contribution, clipping and optimizer behavior before attributing
  failure solely to delayed propagation.
- Poor TD1/TD3 fitting with successful MC can motivate a **separate** target-
  synchronization diagnostic after those checks. No synchronization variants
  are included here.
- If rerun TD1/MC curves or fit outcomes differ from Stage A, investigate that
  discrepancy before relying on the earlier failed/successful labels.

This remains a single-trajectory overfitting test. It is not generalization,
action-ranking or benchmark evidence. Failure in 2,000 updates does not prove
fitting is impossible, and a constant MC label can be fitted through the output
bias. Faster Polyak rates, hard synchronization and broader training are deferred.

## Output files and completion status

JSON artifacts retain the `{sha256, payload}` envelope:

- `manifest.json`: source Stage A identity, original checkpoint, data/model/
  initialization fingerprints, optimizer settings, source versions and runtime.
- `preflight.json`: reconstructed trajectory, mechanical checks, reference,
  shared label and explicit three-step dependency map.
- `scenario_banks.npz`: a byte-identical copy of the verified source banks.
- `progress/update_*.json`: atomic evaluation snapshots and recent step history.
- `per_step_q_errors.csv`: all arms, steps, Q errors, actual learning targets and
  loss contributions at every evaluation.
- `evaluation_metrics.csv`, `training_steps.csv`, `three_step_dependencies.csv`:
  region errors, suffix lengths, gradient/clipping/timing and horizon indexing.
- `per_step_error_heatmaps.html`: common-scale absolute-error heatmaps at update
  0, 100, ..., 2,000, indexed by remaining construction transitions.
- `q_progress.html`, `learning_curves.html`: progress profiles, MC reference band,
  terminal/prefix errors, suffix evolution, own losses and target lag.
- `final_disposable_critics.pt`: all three online critics and both TD targets,
  readable with `torch.load(..., weights_only=True)`; not a resume/policy bundle.
- `summary.json`, `report.md`, `artifact_index.json`: convergence, comparison to
  the earlier TD1/MC controls, interpretation and checksums.

Exit code 0 means a valid completed experiment even if no arm fits. Failed
mechanics or numerical/runtime failures are invalid/incomplete and retain
`failure.json`, with completed update counts when fitting began. They must not
be interpreted as nonconvergence. No input checkpoint or source output is changed.

## Local verification

`tests/test_multistep_trajectory_fitting.py` passed all **20 tests** in 109.831
seconds. Coverage includes hand-calculated horizon targets, native one-step
parity, matched fresh optimizers, optimizer/Polyak ordering, exact source reuse,
tampering rejection, failure accounting, control reproduction and interpretation.
A short three-update-per-arm check also used a real 32-job project and the
original COAML actor, with a disposable untrained critic; this verifies execution
only and is not the episode-100 scientific result.

The Slurm wrapper, all six Bash guide blocks and the PowerShell transfer block
pass shell/parser checks. All 32 existing core and diagnostic implementation
files checked before and after implementation are unchanged. The production
episode-100 experiment has not been submitted locally; run it on the cluster
against the completed Stage A directory using the commands above.
