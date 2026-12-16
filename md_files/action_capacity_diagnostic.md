# Fixed-state action-ranking capacity diagnostics

This is an **in-sample critic fitting test**, using saved Stage B inputs and
4,096-scenario reference estimates. It does not generate actions, reconstruct
schedules, sample execution scenarios or modify the actor. A successful fit
does not establish held-out policy improvement.

## Inputs and deterministic selection

Pass the completed non-smoke Stage B run directory, including its manifest,
root/dataset artifact indexes, project `collection.pt` and `reference.json`,
and saved per-scenario loss blocks. The original COAML checkpoint must still
match Stage B's recorded SHA-256 and actor/buffer fingerprints. A copied
Markdown report, the earlier episode-100 diagnostic and a 32-scenario Stage B
smoke run cannot provide production input for this test.

The read-only selector uses existing sigma=0.1 banks. It always includes the
default action and retains up to sixteen unique actions in original candidate
ID order. Thus a seventeen-action bank loses its last alternative before
eligibility or fitting is examined; excluded IDs remain recorded.

An eligible state has 8–16 retained actions, nonconstant float32 targets, at
least six resolved pairs and at least half of non-equivalent schedule pairs
resolved under the original corrected reference intervals. Prefer a mixture
of supported better/worse actions relative to default, then higher resolved
fraction, more resolved pairs and larger return spread. Remaining ties use
smaller project size, fingerprint and state ID. Selection never uses critic
predictions or later fitting performance. Missing cases produce an inventory
and an error, without replacement sampling or weaker requirements.

The selected observable state, original pair ordering, matching vectors,
physical worker/job assignments, binary buffers, float32 fitting labels,
float64 references and paired intervals are saved in `frozen_cases.pt`.
Buffers are verified against the original frozen model with threshold
`prediction > 0.5`. Each target comes from that candidate's completed-schedule
identity, not from a repeated default-return label. Legitimate equal-return
actions remain allowed.

These source held-out states become training data for this new capacity test.
Their original Stage B roles and earlier results are preserved; no global
split or source manifest is rewritten.

## Single-state experiment

Train one fresh whole-matching GNN critic, seed 0, with all components trainable.
Use fresh Adam, LR 0.001, gradient clipping 1.0 and uniform mean MSE over the
complete fixed action bank on every update. Multiplicities are not loss weights.
There are no continuation/prefix training transitions, TD targets, target
network, loss normalization or actor optimizer in this experiment.

Record update 0 and every 100 updates. Always reach update **2,000**, then
continue until three consecutive fitting checks pass or update **10,000**.
Do not reset Adam or change labels/settings at update 2,000.

For fitting targets y, define the population standard deviation s and the
smallest absolute label gap g among statistically resolved pairs. The maximum
per-candidate error tolerance is `min(0.05*s, g/4)`. Reject cases whose required
tolerance is below `10 * float32_epsilon * max(1, max(abs(y)))`, rather than
silently loosening the criterion.

A measurement passes only when every action is within that tolerance, every
resolved pair has the correct order and the through-origin gap-calibration
slope is in [0.95, 1.05]. Stable success requires three consecutive passing
measurements. The old tolerance based on the overall return magnitude is not
used: a constant mean predictor must not count as fitting action differences.

Diagnostics include raw RMSE/bias, maximum candidate error, centered RMSE and
its ratio to target standard deviation, mean-only baseline MSE, resolved-pair
accuracy/ties, Q-gap errors, spread ratio, gap slope and top-choice regret with
the retained paired uncertainty. Unresolved pairs are not forced into ranking
accuracy. Exact predicted ties receive half credit on resolved pairs.

Internal probes record worker tokens, action-MLP embeddings and pooled features
entering the Q head, with exact/near collisions and Q gaps. Encoder, action MLP
and Q-head gradient norms and parameter changes are logged separately. The
original feature tensors and controls are checked throughout fitting.

Success demonstrates learnability of this fixed bank under these settings.
Failure at 10,000 updates is evidence of a fitting problem under the tested
architecture and optimizer; it is not proof that the architecture fundamentally
cannot represent those values. Symmetries or collisions at particular weights
also do not establish such impossibility. MC labels are estimates, not exact Q.

## Gated four-state comparison

The `multi-gap` experiment requires a verified, successful, non-smoke
single-state run from the same source/configuration/implementation. The gate
checks its immutable artifacts and recomputes fitting criteria from the last
three saved prediction tables. A fabricated success flag or mean-only fit is
insufficient.

Keep the primary case and select three further eligible banks from distinct
projects, resulting in two projects per size. If the pool cannot provide this,
report the shortage. Do not generate more data.

Train two independent critics from identical fresh weights and Adam states:

- `MC_MSE`: ordinary candidate-specific MC MSE.
- `GAP_ANCHORED`: mean-return anchor plus mean squared normalized within-state
  pairwise Q-difference error.

For each selected training state, freeze
`d = max(std(y), 0.001, median paired MC interval half-width in Q units)`.
Only those four training banks determine normalization. Apply it only inside
the loss; model outputs and targets remain in original `-J/100` units.

The loss is `(mean(Q)-mean(y))**2 + mean(((delta_Q-delta_y)/d)**2)` over unordered
pairs within the current state. Both critics visit the same complete state
bank each update, round-robin, for exactly 10,000 updates each: 2,500 visits
per state. Neither arm stops independently. Architecture, data, initialization,
LR, clipping and exposure are matched; only the loss differs. Own loss values
use different objectives, so compare common value/ranking/gap metrics instead.

This remains a memorization comparison, not an evaluation on unseen projects.
The `memorization_success` flag is reserved for the single-state gate; four-state
results are reported separately through each arm's `stable_fit` and per-state
measurements.

## Install/update from Windows PowerShell

The additive archive contains eight new files: four capacity modules, its
configuration, Slurm wrapper, tests and this guide. It contains no old source,
checkpoint, dataset, simulation bank or experiment output. Stage B and the
existing SRL environment must already be installed.

Replace the destination and use the archive filename delivered with this update:

```powershell
$ErrorActionPreference = 'Stop'
$clusterTarget = 'YOUR_USERNAME@YOUR_CLUSTER_LOGIN'
$sshPort = 22
$remoteRoot = '/projects/rcpspst/SRL_models'
$archive = 'D:\Сережка\Франция\My Thesis\Projects\DRL_for_SRCPSP\data\structured_rl\transfers\action_capacity_diagnostic_20261103T115712Z.tar.gz'
$archiveName = [IO.Path]::GetFileName($archive)
$checksum = (Get-FileHash -LiteralPath $archive -Algorithm SHA256).Hash.ToLowerInvariant()
& scp.exe -P $sshPort $archive "${clusterTarget}:${remoteRoot}/$archiveName"
if ($LASTEXITCODE -ne 0) { throw 'Upload failed.' }
$remoteScript = @'
set -euo pipefail
cd /projects/rcpspst/SRL_models
test -f srl/stage_b_common.py
test -f srl/stage_b_reporting.py
printf '%s  %s\n' '__SHA__' '__ARCHIVE__' | sha256sum -c -
files=(srl/action_capacity_data.py srl/action_capacity_analysis.py srl/action_capacity_fitting.py srl/fit_action_capacity.py srl/configs/action_capacity.json srl/cluster/fit_action_capacity_srl.sh tests/test_action_capacity.py md_files/action_capacity_diagnostic.md)
existing=()
for file in "${files[@]}"; do
    if [[ -f "$file" ]]; then existing+=("$file"); fi
done
if (( ${#existing[@]} > 0 )); then
    tar -czf "action_capacity_before_$(date -u +%Y%m%dT%H%M%SZ).tar.gz" "${existing[@]}"
fi
tar -xzf '__ARCHIVE__'
mkdir -p report
bash -n srl/cluster/fit_action_capacity_srl.sh
'@
$remoteScript = $remoteScript.Replace('__SHA__', $checksum).Replace('__ARCHIVE__', $archiveName)
$encoded = [Convert]::ToBase64String([Text.Encoding]::UTF8.GetBytes(($remoteScript -replace "`r", '')))
& ssh.exe -p $sshPort $clusterTarget "printf '%s' '$encoded' | base64 -d | bash"
if ($LASTEXITCODE -ne 0) { throw 'Cluster update failed.' }
```

Do not replace source files while their capacity job is running. Neither Stage B
nor its recorded implementation hashes need to be modified for this update.

## Cluster plan and smoke

Select the completed production Stage B directory explicitly:

```bash
cd /projects/rcpspst/SRL_models
ls -d data/structured_rl/stage_b/run_*
stage_b_run='data/structured_rl/stage_b/run_ACTUAL_ID'
test -f "$stage_b_run/artifact_index.json"
test -f "$stage_b_run/summary.json"
mkdir -p report
wrapper=srl/cluster/fit_action_capacity_srl.sh
```

The new wrapper uses the existing container and venv, CPU computation with four
threads, and the established one-GPU `RTX8000Nodes` Slurm allocation convention.
It accepts this diagnostic's arguments directly and does not use `SRL_CONFIG`.
Add site account/memory/time flags to `sbatch` if required.

```bash
plan_job=$(sbatch --parsable --job-name=action_capacity_plan "$wrapper" \
  --source-stage-b-dir "$stage_b_run" --stage plan)
plan_job=${plan_job%%;*}
echo "Read-only plan job: $plan_job"
```

The plan prints all eligibility reasons and the selected fixed candidate IDs,
without creating an optimizer, output directory, schedule or new scenario.
After inspecting the plan output, run a short smoke on the same real bank:

```bash
smoke="data/structured_rl/action_capacity/smoke_$(date -u +%Y%m%dT%H%M%SZ)"
smoke_job=$(sbatch --parsable "$wrapper" \
  --source-stage-b-dir "$stage_b_run" --stage smoke --output-dir "$smoke")
smoke_job=${smoke_job%%;*}
printf 'Smoke job: %s\nReport after completion: %s/report.md\n' "$smoke_job" "$smoke"
```

Smoke performs twenty critic updates, measuring 0/10/20. It never qualifies as
primary memorization success, even if its short fitting checks happen to pass.
It reuses the full reference bank; it does not resimulate 4,096 scenarios.

## Primary run and conditional follow-up

After reviewing a successful smoke execution:

```bash
single="data/structured_rl/action_capacity/single_$(date -u +%Y%m%dT%H%M%SZ)"
single_job=$(sbatch --parsable "$wrapper" \
  --source-stage-b-dir "$stage_b_run" --stage run --experiment single \
  --output-dir "$single")
single_job=${single_job%%;*}
printf 'Single-state job: %s\nResults: %s\n' "$single_job" "$single"
```

Monitor using the printed job ID, and read the report after completion:

```bash
squeue -u "$USER"
tail -n 50 "report/srl_action_capacity_${single_job}.out"
cat "report/srl_action_capacity_${single_job}.err"
# After the job finishes:
cat "$single/report.md"
```

Exit 0 means a valid completed capacity test, including a valid non-fit at the
budget limit. Therefore `afterok` alone does not establish memorization success.
Inspect the single-state result before submitting the follow-up; the runner
also enforces the successful-primary gate before creating follow-up optimizers:

```bash
multi="data/structured_rl/action_capacity/multi_gap_$(date -u +%Y%m%dT%H%M%SZ)"
sbatch "$wrapper" --source-stage-b-dir "$stage_b_run" \
  --stage run --experiment multi-gap --single-run-dir "$single" \
  --output-dir "$multi"
```

An optional `--case-id ID_FROM_PLAN` pins an eligible single-state case. It
does not bypass eligibility. The follow-up always retains the actual successful
primary case and verifies its identity, rather than selecting a new primary.

## Outputs and continuation

Outputs must use a new directory under `data/structured_rl/action_capacity`:

- `manifest.json`, `case_inventory.json/csv`, `frozen_cases.pt`: source root/index
  hashes, configuration, implementation/environment, original roles, fixed
  state/actions/buffers, float32/float64 labels, paired bounds and scenario seeds.
- `fit/initialization.json`, `fit/normalization.json`: fresh weights/Adam settings
  and frozen training-only loss scales (empty scales for ordinary single MSE).
- `fit/progress/`, `fit/checkpoints/`: candidate/pair/representation measurements,
  component changes, complete model/Adam state and exact update counts.
- Candidate/pair/value/representation CSVs, `optimizer_steps.csv`, component
  gradient/change logs, fitting/scatter/representation HTML plots and `report.md`.
- `summary.json` and `artifact_index.json`: completion, stable-fit results,
  counts/cost and artifact checksums. MC reference values remain estimates.

JSON uses the existing `{sha256, payload}` envelope. Capacity tensor files use
their own versioned primitive/tensor envelope, readable with
`torch.load(..., weights_only=True)`. No source artifact is overwritten.

For an interrupted run, confirm the old job has stopped, then repeat exactly
the same command with `--resume`. Saved model/Adam state, bank order, normalization
and update position are restored. Unsaved updates since the latest checkpoint
are repeated; the original maximum budget is retained. Completed runs are
verified without further optimizer steps. Input/source/configuration changes
are rejected. A stale `.running` lock may be removed only after verifying that
no writer remains. Immutable failure records preserve completed update counts.

The full 4,096-scenario Stage B artifacts are available only on the cluster in
this workspace. Local end-to-end checks therefore use explicitly marked
synthetic reference fixtures and the existing full critic architecture.
Production fitting rejects these fixtures. No scientific capacity result is
inferred from local smoke execution, and no cluster job or actor training is
submitted automatically.

## Local verification

All **26 focused tests passed** in 42.200 seconds. Coverage includes source and
label alignment, fixed buffers, sixteen-action capping, constant-predictor and
wrong-gap rejection, float32 resolution, uncertainty/absolute normalization
floors, training-only scales, matched fresh critics, gradient/representation
probes, interrupted Adam continuation and the successful-primary gate.
The 2,000-update stopping test simulates updates to verify control flow; it is
not a scientific fitting run. The four-state loss/exposure/report path is also
exercised with short validation updates.

The public single-state smoke completed twenty actual critic updates, generated
tables/plots and verified a completed resume with every artifact byte-identical.
Its report is at
`data/structured_rl/action_capacity/validation_20261103T114801Z/data/structured_rl/action_capacity/smoke_final_20261103T115221Z/report.md`.
The inputs are explicitly marked synthetic 4,096-row reference stand-ins,
using real 32/62-job observation shapes and the existing critic implementation;
they are not the cluster's physical Monte Carlo estimates. Production fitting
rejects that fixture marker. No new scenarios or rollouts occur during fitting.

The wrapper, six Bash guide blocks, embedded remote-update Bash and PowerShell
transfer block pass syntax checks. All **61 pre-existing implementation/input
files** hashed before and after this update are unchanged, including the
original COAML checkpoint, Stage B source and both source manifests. No real
2,000–10,000-update capacity experiment or remote job was launched locally.
