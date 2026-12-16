# Stage A: frozen-trajectory TD versus Monte Carlo fitting

This is a single-trajectory overfitting diagnostic. It uses the Aligned
Independent / COAML-initialized / pretrained-buffer / seed-0 checkpoint actor,
held fixed, and one existing 32-job training project. Episode **100** is the
default and does not require an episode-200 file. Episode 200 is a separate,
explicitly submitted second case after reviewing the first case.

Two disposable critics start from identical saved **online critic weights**:

| Arm | Training target | Initialization |
|---|---|---|
| A — Original TD | Zero nonterminal rewards; terminal reward G; native gamma-1 target-critic bootstrap | Saved online weights; fresh Adam; target copied exactly from online |
| B — Direct MC | G at every state/action pair | Same saved online weights; fresh Adam |

`G` is one fixed 4,096-scenario return estimate, converted once to float32. It
is bit-identical as A's packed terminal reward and B's constant supervision.
The originally collected training-sized reward is saved separately. The saved
lagged target and saved Adam moments are deliberately **not restored**.

Both arms receive **2,000 full-trajectory optimizer updates**, including the
terminal transition every time. There is no early stopping, automatic budget
extension, actor update, replay expansion, new schedule generation during
fitting, or scenario resampling. Critic learning rate, Adam settings, gradient
clipping and Polyak rate match the checkpoint. The mean squared error reduction
is the same for both arms; only the targets and TD bootstrap mechanism differ.

## Prerequisites and additive files

The previous critic-ranking and Priority 1 TD-audit updates must already be
installed. This update adds only four files:

```text
srl/fit_frozen_trajectory_critics.py
srl/cluster/fit_frozen_critics_srl.sh
tests/test_frozen_trajectory_fitting.py
md_files/frozen_trajectory_critic_fitting.md
```

Do not replace old training/ranking/audit source, configs, datasets or
checkpoints. Core implementation hashes are checked against the checkpoint;
the earlier diagnostic helpers and the new runner have separate recorded
hashes. Existing requirements already provide Torch, PyG, NumPy, SciPy and
Plotly. No packages or datasets need to be prepared for this update.

## Windows PowerShell transfer/update

Replace the SSH destination and port. Run this in Windows PowerShell. It builds
an archive of only the four new files, checks its uploaded SHA-256, backs up
earlier versions of those four files if present, and installs the update.
Finish any existing Stage A job before replacing its source files.

```powershell
$ErrorActionPreference = 'Stop'
$projectRoot = 'D:\Сережка\Франция\My Thesis\Projects\DRL_for_SRCPSP'
$clusterTarget = 'YOUR_USERNAME@YOUR_CLUSTER_LOGIN'
$sshPort = 22
$remoteRoot = '/projects/rcpspst/SRL_models'

function Invoke-CriticFitCluster {
    param([Parameter(Mandatory)][string]$Script)
    $scriptText = $Script -replace "`r", ''
    $encoded = [Convert]::ToBase64String([Text.Encoding]::UTF8.GetBytes($scriptText))
    & ssh.exe -p $sshPort $clusterTarget "printf '%s' '$encoded' | base64 -d | bash"
    if ($LASTEXITCODE -ne 0) { throw "Cluster command failed: $LASTEXITCODE" }
}

$files = @(
    'srl/fit_frozen_trajectory_critics.py',
    'srl/cluster/fit_frozen_critics_srl.sh',
    'tests/test_frozen_trajectory_fitting.py',
    'md_files/frozen_trajectory_critic_fitting.md'
)
$archiveName = 'critic_fit_stage_a_' + [DateTime]::UtcNow.ToString('yyyyMMddTHHmmssZ') + '.tar.gz'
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
test -f srl/audit_td_trajectory.py
test -f srl/cluster/critic_ranking_srl.sh
test -f srl/cluster/audit_td_srl.sh
printf '%s  %s\n' '__SHA__' '__ARCHIVE__' | sha256sum -c -
files=(srl/fit_frozen_trajectory_critics.py srl/cluster/fit_frozen_critics_srl.sh tests/test_frozen_trajectory_fitting.py md_files/frozen_trajectory_critic_fitting.md)
existing=()
for file in "${files[@]}"; do
    if [[ -f "$file" ]]; then existing+=("$file"); fi
done
if (( ${#existing[@]} > 0 )); then
    tar -czf "critic_fit_before_$(date -u +%Y%m%dT%H%M%SZ).tar.gz" "${existing[@]}"
fi
tar -xzf '__ARCHIVE__'
mkdir -p report
bash -n srl/cluster/fit_frozen_critics_srl.sh
'@
Invoke-CriticFitCluster ($update.Replace('__SHA__', $checksum).Replace('__ARCHIVE__', $archiveName))
```

If using the prepared transfer archive instead, upload/extract that archive;
the contents are the same four files. Preserve and verify its SHA-256 sidecar.

## Cluster plan and episode-100 submission

The project root is `/projects/rcpspst/SRL_models`. Use its existing venv and
`/apps/containerCollections/CUDA12/pytorch-NGC-25-01.sif` container.

Read-only planning validates the selected checkpoint, project selection and
fresh matched initialization. It does not generate trajectories/banks or step
either optimizer. Full trajectory mechanics are checked before fitting in run
mode.

```bash
cd /projects/rcpspst/SRL_models
mkdir -p report
singularity exec \
  --bind /projects/rcpspst/SRL_models:/projects/rcpspst/SRL_models \
  /apps/containerCollections/CUDA12/pytorch-NGC-25-01.sif \
  /projects/rcpspst/SRL_models/venv/bin/python \
  -m srl.fit_frozen_trajectory_critics --stage plan --episode 100
```

Submit the initial Stage A case:

```bash
cd /projects/rcpspst/SRL_models
mkdir -p report
export SRL_CONFIG=srl/configs/weighted_diagnosis/weighted_diagnosis_aligned_independent.json
out="data/structured_rl/diagnostics/critic_fit_ep100_$(date -u +%Y%m%dT%H%M%SZ)"
sbatch srl/cluster/fit_frozen_critics_srl.sh \
  --stage run --episode 100 --output-dir "$out"
echo "Results: $out"
```

The wrapper follows the established `RTX8000Nodes` allocation: one task, four
CPUs and one GPU, while computation remains canonical CPU. Add site-specific
time/memory/account options to `sbatch` if required. Allow memory for a full
replay-containing checkpoint payload during validation. The experiment then
retains only a small trajectory and disposable models, not the saved replay.
There are 4,000 total optimizer steps; timings for TD and MC are reported
separately. No production runtime estimate is claimed before a cluster run.

If snapshots were relocated or different attempts contain different files,
append a single explicit path to the plan/run command:

```bash
--checkpoint-path 'data/structured_rl/experiments/EXPERIMENT/coaml_pretrained_seed0/attempts/ATTEMPT/training_episode_00000100.pt'
```

The saved episode counter must match `--episode`. No best actor, neighboring
episode, original COAML actor or second checkpoint is substituted.

## Reusing a completed Priority 1 audit

Instead of regenerating the default case, append the actual earlier output
directory to your episode-100 submission:

```bash
--audit-dir 'data/structured_rl/diagnostics/td_audit_ACTUAL_RUN_ID'
```

This selects that audit's project and verified 4,096-scenario bank. It verifies
the artifact index, configuration, implementations, original checkpoint/model
identity and the selected episode's passed mechanics. It reconstructs the
deterministic trajectory and requires matching states, actions, buffers,
progress, completed schedule and return estimates. It does not initialize from
the audit's post-update predictions or disposable updated critic.

An optional `--instance-id FULL_ID` must be an actual 32-job training instance.
When combined with `--audit-dir`, it must equal that audit's project. Without an
audit directory, the same seed-20261102 project-selection rule as Priority 1 is
used, and the existing deterministic Priority 1 scenario recipe generates the
training-sized reward bank and fixed 4,096-scenario reference bank. Neither
validation nor reserved test instances are used.

Preflight reproduces Priority 1's zero rewards, full terminal objective,
terminal mask, replay representation, ordered/shuffled successor mapping and
next-action/buffer checks. Numerical near-tie action mismatches remain failures
with score evidence. If preflight fails, neither critic is fitted; inspect
`preflight.json` and `failure.json` before changing the experiment.

## Monitoring and optional second case

```bash
squeue -u "$USER"
tail -f report/srl_critic_fit_JOB_ID.out
cat report/srl_critic_fit_JOB_ID.err
```

After episode 100 is complete, inspect `report.md`, `summary.json`,
`predictions_vs_progress.html` and `learning_curves.html`. Only after reviewing
those results, submit episode 200 explicitly if wanted:

```bash
cd /projects/rcpspst/SRL_models
mkdir -p report
export SRL_CONFIG=srl/configs/weighted_diagnosis/weighted_diagnosis_aligned_independent.json
sbatch srl/cluster/fit_frozen_critics_srl.sh \
  --stage run --episode 200 \
  --output-dir "data/structured_rl/diagnostics/critic_fit_ep200_$(date -u +%Y%m%dT%H%M%SZ)"
```

Every run needs a new output directory. There is no resume or automatic budget
extension: an interrupted small test can be rerun with the same inputs into a
new directory. Per-evaluation progress files retain completed measurements.

## Fitting, measurements and interpretation

The state/action representation, frozen buffers at threshold 0.5, objective
`C + D`, reward scale 100 and original Right-Shift evaluator are retained.
Source and sink are included in mean start delay; buffers are not added again
during execution. No counterfactual action bank or new dataset is prepared.

The terminal fitting reward is explicitly replaced with `float32(G)` and all
other fitting rewards are zero. MC supervision uses precisely the same tensor
scalar. This is a control for isolating bootstrap effects, not exact resumption
of the original noisy training rewards. The original reward remains visible as
`collected_reward`; `fitting_reward`/`reward_raw` identify the controlled label.

A uses the existing `CriticLearner.update`, including deterministic next-action
decoding, terminal masking, gamma 1 and Polyak after each optimizer step. B uses
mean squared error to the constant label and the same Adam groups and clipping.
Fresh Adam states are empty at update zero. The TD target is an exact independent
copy of the matched initial online weights; the saved lagged target is ignored.

Measurements are saved at update 0 and every 50 updates through update 2,000.
Every fitting step records its own pre-update loss, pre-clipping gradient norm,
clipping status, output-bias gradient after clipping and runtime. TD loss and MC
loss are different objectives; the common comparison is error to the MC label.
Evaluation also records MC RMSE/max error, early/middle/late absolute errors,
TD residuals and online-target prediction lag.

A critic fits successfully when **every** trajectory prediction is within
`max(0.001, 0.01 * abs(G))` of the shared label at the final three evaluations
(updates 1,900, 1,950 and 2,000). The first sustained-fit update and initially
fitted status are recorded separately. MC uncertainty is displayed but does not
relax this fixed-label optimization criterion. Both critics always receive the
full budget even if one fits earlier.

| Result | Interpretation |
|---|---|
| MC fits; TD does not | Bootstrap/TD optimization under these settings is the immediate bottleneck hypothesis |
| Both fit | This architecture/optimizer can fit this trajectory; investigate production budget, replay and policy/distribution movement |
| Neither fits | Inspect gradients, clipping, optimizer, features and implementation before expansion |
| TD fits; MC does not | Inspect supervised-target wiring and optimizer parity |
| Already fitted initially | Little evidence about propagation from inaccurate values |

This is deliberate overfitting, not generalization or action-ranking evidence.
The output bias can represent a constant, so successful MC fitting does not
establish informative features or a rich value representation. Failure within
the finite budget is not proof that fitting is impossible. Stage B and the full
80/10/10 study are not authorized or submitted by these results.

## Output inventory and completion status

JSON files use the existing `{sha256, payload}` envelope:

- `manifest.json`: settings, selected checkpoint/project, fingerprints, source
  versions, data-manifest hashes, software/backend information and Slurm ID.
- `preflight.json`: original/controlled rewards, full observable trajectory,
  mechanical checks, scenario identities, MC estimate/interval and float32 label.
- `scenario_banks.npz`: fixed original reward/reference arrays; no pickle data.
- `progress/update_*.json`: evaluation metrics, all-state predictions and recent
  per-step history, written atomically after each evaluation.
- `training_steps.csv`, `evaluation_metrics.csv`, `predictions.csv`,
  `transitions.csv`: flat measurement tables, with vector controls encoded as JSON.
- `predictions_vs_progress.html`: A/B predictions at 0, 100, 500, 1,000 and 2,000
  updates with the shared target line and MC uncertainty band.
- `learning_curves.html`: common MC-target errors, own losses and TD target lag.
- `final_disposable_critics.pt`: restricted-load-compatible A online, A target
  and B online weights; it is not an actor policy or training-resume checkpoint.
- `report.md`, `summary.json`, `artifact_index.json`: interpretation, convergence
  status, final fingerprints and file/progress checksums.

Exit code **0** means a valid completed experiment, including `neither_fit`.
Failed mechanics or numerical/runtime errors are separate invalid/incomplete
outcomes. Their `failure.json` retains the reason and, for interrupted fitting,
completed update counts per arm. Never interpret a partial run as `neither_fit`.
The input checkpoint and all earlier source files remain unchanged.

## Local verification

The focused suite passed **18 tests in 81.6 seconds**. It covered matched weights
and independent storage, fresh Adam and target initialization, episode-100-only
and episode-200-only discovery, read-only planning, identical float32 labels,
native TD/Polyak updates, direct-MC gradients, equal full-trajectory budgets,
immutable inputs, all convergence classifications, initial-fit detection,
failed-preflight/numerical-error handling, output checksums, final disposable
weights and verified Priority 1 scenario/trajectory reuse.

The optional real 32-job infrastructure check passed a short ten-update paired
fit using existing training data, original COAML and an untrained matched
critic. This verifies execution paths; it is not the production episode-100
experiment or evidence that either production critic converges.

The Slurm wrapper, six Bash guide examples and the PowerShell transfer block
passed syntax checks. SHA-256 checks confirmed 30 existing training/ranking/TD
audit source files and wrappers were unchanged. The local production plan
correctly reported the missing episode-100 snapshot; the actual full fitting
experiment must run on the cluster. No production fitting or Slurm submission
was performed locally.
