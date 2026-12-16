# Multi-state MC critic objective comparison

This independent cached-data experiment compares `MC_MSE` with
`CENTERED_GAP_ANCHORED`. It can run after a valid single-state capacity test
that did **not** reach memorization success. It does not change that result or
bypass the old `multi-gap` experiment's gate.

## Inputs and split

Use the complete, non-smoke Stage B run on the cluster, including its source
manifest, indexes, project collections, references and saved per-scenario loss
blocks. The unchanged original COAML checkpoint must match its recorded hash.

`--prior-capacity-dir` identifies the completed single-state run. Only its
indexed `manifest.json`, `summary.json` and `frozen_cases.pt` are needed; its
model checkpoint directory is not required. The run must be valid and complete,
but `memorization_success` may be false.

Production uses every cached Stage B **training** construction state, normally
20 projects and approximately 120 banks. The prior capacity case identifies an
entire graph fingerprint: all states of that project are excluded from primary
held-out evaluation and reported as `inspected`. The remaining primary set is
normally 11 projects and approximately 33 states. The read-only planning stage
prints actual counts and each bank's diversity and scenario count. Missing
project sizes, corrupt inputs or split violations are errors; no replacement
projects, actions or scenarios are generated.

The original Stage B training labels normally use 512 scenarios. Held-out
references retain their recorded adaptive count, up to 4,096. There is no
blanket 4,096-scenario training requirement. MC labels and original
simultaneous/planned-look paired intervals are checked against the saved losses.

Only the forced candidate transition from each selected partial state enters
training. Continuation transitions do not enter this comparison. The default
action and all unique sigma=0.1 candidates are retained, including a possible
17th action. Sampling multiplicities are not loss weights. Constant-return and
single-action banks are retained. Cached sigma=0.2 banks are evaluated
separately and never supply training actions.

Every observation is restored from the original observable GraphState, with
the full matching and its recorded frozen buffers. Buffer controls are checked
against the unchanged pretrained model. Return labels, scenario losses and
duration-law metadata do not enter the critic's observation tensors.

## Matched fitting and objectives

Both fresh whole-matching GNN critics use seed 0 and identical initial weights,
with independent parameter storage and fresh Adam states. All critic components
remain trainable. LR is 0.001, clipping is 1.0, and production runs exactly
10,000 updates per critic. There is no actor optimizer or TD target network.

Each update uses one **complete** main action bank. Both arms receive the same
deterministically shuffled bank order, with uniform exposure over complete
cycles. The raw offline banks are preserved without replay-capacity truncation;
only two constructed graph batches are cached at a time.

For predicted values q and fixed float32 MC labels y:

```text
MC_MSE = mean((q-y)^2)
d = max(std(y), 0.001, median corrected paired MC interval half-width in Q units)
gap = mean((((q-mean(q))-(y-mean(y)))/d)^2)
anchor = (mean(q)-mean(y))^2
CENTERED_GAP_ANCHORED = gap + 1.0 * anchor
```

The scale uses only the current **training** bank's main candidates. It is
fixed before fitting. Only the gap term is normalized; outputs stay in original
`-J/100` units. The centered-value loss is distinct from the historical
unordered-pair loss. A single-action bank has gap loss zero and retains its
mean anchor. Log anchor loss, gap loss and common MC MSE separately: the two
objectives have different numerical scales.

Measurements and complete model/Adam checkpoints are saved at step 0 and every
250 updates. Neither arm stops independently. Production evaluation is fixed
at update 10,000; earlier measurements describe learning dynamics.

## Primary evaluation

The primary comparison is held-out sigma=0.1 action ranking and top-choice
regret, with default-relative achieved improvement also reported. Only
statistically resolved pairs contribute to ranking; predicted exact ties get
half credit. Unresolved and identical-schedule counts remain visible.

Primary selection metrics require at least two candidates. Single-action banks
remain in diversity and absolute-calibration diagnostics. States without
resolved comparisons have no ranking accuracy, rather than an invented score.

Average states within projects, then weight projects equally. Final 95%
intervals and arm contrasts use 10,000 paired project bootstrap replicates,
stratified by job count. Intermediate curves are descriptive point estimates.
Final achieved-improvement intervals use 2,000 additional paired resamples of
the **existing** saved loss arrays and project clusters. This is statistical
resampling, with no execution-scenario generation or evaluator calls.

Reports include accuracy, regret in Q/J units, available and achieved
improvement, raw/centered errors, mean bias, gap calibration, project-size and
phase breakdowns, candidate diversity and initial/final representation probes.
The previously inspected project has a separate secondary role throughout.

Conclusions compare both primary metrics with their paired intervals. Lower
own-objective loss does not select a winner. Scientific claims remain
exploratory, conditional on one training seed and the historical topology and
duration-family coverage. MC references are estimates; actor-learning success
is not evaluated.

## Transfer the additive update from Windows PowerShell

Set your SSH login and the delivered archive path. Its `.sha256` sidecar is
uploaded alongside it. Checkpoints and cached Stage B outputs stay on the cluster.

```powershell
$ErrorActionPreference = 'Stop'
$clusterTarget = 'YOUR_USERNAME@YOUR_CLUSTER_LOGIN'
$sshPort = 22
$remoteRoot = '/projects/rcpspst/SRL_models'
$archive = 'ABSOLUTE_PATH_TO_DELIVERED_mc_objectives_ARCHIVE.tar.gz'
$archiveName = [IO.Path]::GetFileName($archive)
if (-not (Test-Path -LiteralPath $archive)) { throw 'Archive not found.' }
if (-not (Test-Path -LiteralPath "${archive}.sha256")) { throw 'Checksum sidecar not found.' }
& scp.exe -P $sshPort $archive "${archive}.sha256" "${clusterTarget}:${remoteRoot}/"
if ($LASTEXITCODE -ne 0) { throw 'Upload failed.' }
$remoteScript = @'
set -euo pipefail
cd /projects/rcpspst/SRL_models
test -f srl/stage_b_common.py
test -f srl/action_capacity_data.py
sha256sum -c '__ARCHIVE__.sha256'
files=(srl/mc_objective_data.py srl/mc_objective_fitting.py srl/mc_objective_reporting.py srl/compare_mc_objectives.py srl/configs/mc_objectives.json srl/cluster/compare_mc_objectives_srl.sh tests/test_mc_objectives.py md_files/mc_objective_comparison.md)
existing=()
for file in "${files[@]}"; do
    if [[ -f "$file" ]]; then existing+=("$file"); fi
done
if (( ${#existing[@]} > 0 )); then
    tar -czf "mc_objectives_before_$(date -u +%Y%m%dT%H%M%SZ).tar.gz" "${existing[@]}"
fi
tar -xzf '__ARCHIVE__'
mkdir -p report
bash -n srl/cluster/compare_mc_objectives_srl.sh
'@
$remoteScript = $remoteScript.Replace('__ARCHIVE__', $archiveName)
$encoded = [Convert]::ToBase64String([Text.Encoding]::UTF8.GetBytes(($remoteScript -replace "`r", '')))
& ssh.exe -p $sshPort $clusterTarget "printf '%s' '$encoded' | base64 -d | bash"
if ($LASTEXITCODE -ne 0) { throw 'Cluster update failed.' }
```

Do not replace comparison source files while its jobs are running. The update
adds its own files and preserves all historical diagnostic source/manifests.

## Cluster preparation and read-only planning

Run from the cluster shell, using the existing project environment/container:

```bash
cd /projects/rcpspst/SRL_models

# Set these to the original complete cluster outputs, not the copied report.
stage_b_run='data/structured_rl/stage_b/run_ACTUAL_ID'
single_run='data/structured_rl/action_capacity/single_ACTUAL_ID'
wrapper='srl/cluster/compare_mc_objectives_srl.sh'

test -f "$stage_b_run/artifact_index.json"
test -f "$single_run/frozen_cases.pt"
test -f checkpoints/SimpleLinkValuePredictor_Coaml.pth
mkdir -p report
bash -n "$wrapper"

plan_job=$(sbatch --parsable --job-name=mc_objectives_plan "$wrapper" \
  --source-stage-b-dir "$stage_b_run" --prior-capacity-dir "$single_run" \
  --stage plan)
plan_job=${plan_job%%;*}
printf 'Plan job: %s\nLog: report/srl_mc_objectives_%s.out\n' "$plan_job" "$plan_job"
```

The plan validates and reads caches but creates no experiment output directory,
optimizer, schedule or scenario. Review project roles, the excluded fingerprint,
counts and reference sizes in its JSON output.

The new wrapper follows the existing four-CPU/one-GPU `RTX8000Nodes` allocation,
container and virtual-environment conventions. Critic fitting itself runs on
CPU, matching the earlier diagnostic. Add site account/time/memory flags to
`sbatch` if your cluster requires them. No new package installation is needed.

## Smoke, review, then production

Smoke chooses one training and one primary held-out project of each size,
plus the inspected project, and retains their complete cached banks. It trains
20 updates per arm and measures 0/10/20. Smoke output is validation only.

```bash
smoke_dir="data/structured_rl/mc_objectives/smoke_$(date -u +%Y%m%dT%H%M%SZ)"
smoke_job=$(sbatch --parsable --job-name=mc_objectives_smoke "$wrapper" \
  --source-stage-b-dir "$stage_b_run" --prior-capacity-dir "$single_run" \
  --stage smoke --output-dir "$smoke_dir")
smoke_job=${smoke_job%%;*}
printf 'Smoke job: %s\nResults: %s\n' "$smoke_job" "$smoke_dir"

squeue -u "$USER"
# After completion:
cat "report/srl_mc_objectives_${smoke_job}.err"
cat "$smoke_dir/report.md"
```

After reviewing successful smoke execution, explicitly submit production:

```bash
run_dir="data/structured_rl/mc_objectives/run_$(date -u +%Y%m%dT%H%M%SZ)"
main_job=$(sbatch --parsable --job-name=mc_objectives_main "$wrapper" \
  --source-stage-b-dir "$stage_b_run" --prior-capacity-dir "$single_run" \
  --stage run --output-dir "$run_dir")
main_job=${main_job%%;*}
printf 'Main job: %s\nReport: %s/report.md\n' "$main_job" "$run_dir"
```

No wrapper automatically chains or submits the full experiment. A completed
smoke is an execution check, not evidence of useful ranking. No actor training
or full 80/10/10 study is launched by this runner.

## Artifacts and resume

The versioned configuration is `srl/configs/mc_objectives.json`. Optional
`--config` accepts a separately located copy of the same controlled protocol,
including CPU thread and graph-batch cache settings.

Artifacts include:

- `manifest.json`, `frozen_banks.pt`, `bank_inventory.json/csv`: source hashes,
  exclusion evidence, roles, labels, observable states/actions/buffers,
  scenario seeds/hashes, environment and implementation version.
- `fit/normalization.json`, `initialization.json`, `sampling_order.json`,
  `checkpoints/`, `progress/` and `summary.json`: fixed scales, fresh weights,
  exact bank order, both critics, Adam states and completed-update counts.
- Candidate predictions/controls, MC pair references, final pair differences,
  state/project metrics, paired objective contrasts, diversity, gradients,
  component changes and representation CSVs.
- Standalone HTML plots, `report.md`, final improvement uncertainty,
  `summary.json` and checksummed `artifact_index.json`.

After confirming an interrupted job has stopped, repeat its command with the
same stage, source, prior run, config and output directory, adding `--resume`:

```bash
sbatch --job-name=mc_objectives_resume "$wrapper" \
  --source-stage-b-dir "$stage_b_run" --prior-capacity-dir "$single_run" \
  --stage run --output-dir "$run_dir" --resume
```

Resume restores both models/Adam states and the exact sampling position.
Unsaved updates after the latest checkpoint are repeated within the original
budget. Completed resume verifies output checksums without further updates.
Source/configuration/exclusion/implementation/environment changes are rejected.
Report generation can also resume without additional fitting. Immutable
failure records remain in that run's output. Remove a stale `.running` lock
only after verifying that no writer remains.

## Local verification

Use the configured project interpreter to run:

```text
python -m unittest tests.test_mc_objectives tests.test_action_capacity tests.test_stage_b_critic_diagnostic -v
```

The tests use explicitly marked synthetic cached-reference fixtures with real
32/62-job observation shapes and the existing full critic. Production rejects
these fixtures. They test execution/integrity and do not establish scientific
ranking quality. Full physical Stage B caches remain on the cluster.

The additive transfer archive contains only the four new modules, configuration,
cluster wrapper, tests and this guide. It contains no checkpoint, cache,
historical source file or experiment result. Extract it from the cluster project
root after checking its SHA-256 sidecar; keep existing results in place.

Validation completed locally:

- 20 comparison tests and 57 existing capacity/Stage B tests pass. The combined
  77-test run completed in 176.120 seconds; the final comparison suite was also
  rerun successfully after the centered-Q scatter panel was added.
- A persistent fixture smoke completed 20 updates per critic, generated all
  outputs and verified a byte-identical completed resume. Scenario sampling,
  schedule construction/reconstruction and execution evaluation were blocked
  during this check. It is an execution test with synthetic cached labels.
- The cluster wrapper, four Bash guide blocks, embedded remote-update Bash and
  PowerShell transfer block pass syntax checks.
- All 142 protected pre-existing files, including the original COAML checkpoint
  and copied cluster results, retain their original SHA-256 hashes.

Local logs, preservation hashes, CLI help and the persistent smoke report are
under `data/structured_rl/mc_objectives/validation_20261103T130545Z/`. These
validation artifacts are excluded from the transfer archive. No full physical
Stage B cache, production fitting, cluster submission or actor update was run
locally.
