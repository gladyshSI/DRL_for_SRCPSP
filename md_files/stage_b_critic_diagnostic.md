# Stage B: TD3 versus MC for improving COAML matching decisions

This experiment trains **critics only**. It asks whether choosing a critic's
preferred matching improves the expected objective over unchanged COAML on a
small project holdout. It does not update the actor, choose a new buffer policy,
change the objective, or launch the 80/10/10 study.

## Protocol and existing inputs

The actor and independent buffer model both come from the original
`checkpoints/SimpleLinkValuePredictor_Coaml.pth`. They run on CPU in evaluation
mode without gradients, with binary buffers obtained by `prediction > 0.5`.
Only observable nominal/empirical-calibration and partial-schedule features
reach the models. Execution scenarios and hidden law parameters stay in the
runner/evaluator. Intermediate rewards are zero, terminal return is
`-(C_planned + mean_start_delay) / 100`, gamma is 1, and execution uses the
existing Right-Shift recurrence including source/sink jobs. Planned buffers
are not added again during execution.

The source pool is the **32 existing training topologies**, 16 of each size,
selected by the unchanged weighted Aligned Independent configuration. Within
each size, Stage B sorts by
`derive_seed(20261102, "stage-b-split", graph_fingerprint)` and instance ID,
then takes ten training and six held-out projects. This split is separate from
the existing dataset splits; both Stage B roles retain their original `train`
provenance. No reserved test topology or new duration family is used. These
projects are not claimed to be unseen during historical COAML pretraining.

The local availability probe verified 32 distinct source fingerprints and
sufficient progress coverage for **120 training states** (two per phase per
project) and **36 held-out states** (one per phase per project). Phases are
thirds of `(scheduled_jobs - 1) / (n_jobs - 1)`. State selection minimizes
distance to evenly spaced positions within each phase before any return is
examined. Missing coverage/pools are errors, not reasons to substitute projects.

Each state receives its default action plus sixteen Gaussian perturbations at
sigma 0.1. At most three distinct perturbations triggers sixteen separate
sigma 0.2 probes. Matching multiplicities/cardinalities are preserved. Only
default/main-bank trajectories enter the optimizers; probe-only alternatives
are diagnostic. An action appearing in both banks remains eligible through
its main-bank membership.

Counterfactual construction replays and verifies the exact prefix, forces one
matching with its applicable per-edge buffers, then follows frozen COAML.
The prefix is provenance only: training starts with the forced transition and
includes its entire continuation. Assigning the later counterfactual return
to earlier prefix actions would change their continuation policy.

Training schedules use 512 shared joint scenarios per project. Held-out
references use independent named streams, shared across candidates/states,
and planned looks at 512, 1,024, 2,048 and 4,096 scenarios. Refinement depends on
unresolved reference comparisons, never on critic predictions. Equivalent
completed schedules share cached execution results. These fixed references
are reused across every critic checkpoint.

## Matched fitting and interpretation

Both whole-matching GNN critics start from identical freshly initialized
seed-0 weights and independent fresh Adam states. Neither uses an episode-100
or episode-200 critic. Each receives 2,000 updates, learning rate 0.001,
mean MSE, clipping at 1.0 and minibatches of 16:

- Four forced and four continuation examples from 32-job projects.
- Four forced and four continuation examples from 62-job projects.

Phases rotate evenly across batches; eligible projects are sampled uniformly
within strata. Identical suffix examples are deduplicated for sampling,
retaining their raw multiplicities; multiplicities are not sampling weights.
Both critics consume the same recorded minibatch sequence. Empty strata fail
before fitting. No replay capacity truncates the offline dataset. The bounded
project cache can retain all 20 training projects and avoids reloading them
for every random minibatch.

TD3 gathers the recorded state/action/buffer at trajectory-local `t+3`, or the
terminal reward when the horizon reaches termination. Minibatch positions do
not define temporal successors. Its independent target starts as an exact
online copy, is evaluated without gradients, and receives **Polyak updates
at rate 0.005 after every online optimizer update**. MC regresses the trajectory
return at every transition and has no target network.

Weights and diagnostics are saved at update 0 and every 100 updates. The
prespecified update-2,000 checkpoint is primary; held-out curves do not select
weights, tune hyperparameters or extend training.

Report resolved-pair accuracy, unresolved/exact ties, top-choice regret,
available improvement `I`, achieved improvement `I_Q`, raw Q error and
within-state mean-centered error. Exact critic ties receive half ranking
credit and prefer the default action for selection. Near ties are reported
using the existing `1e-6 + 1e-5 * Q_scale` tolerance, without altering selection.

Paired-t bounds are simultaneous over all main/probe candidate pairs within
a project, corrected for the four planned looks. State results are aggregated
within projects. The report uses 10,000 project-bootstrap resamples stratified
by size and paired across critics; accuracy intervals condition on resolved
reference pairs. Final achieved-improvement uncertainty additionally uses
2,000 nested project/shared-scenario resamples. The small-project analysis is
exploratory. An arm is marked useful only when its final ranking interval is
above chance and its final nested achieved-improvement interval is positive.
Lower MC regression error alone cannot establish a ranking advantage.

Initial/final representation audits compare physical action/buffer mappings,
worker tokens, pooled features, Q gaps and paired MC effects. Symmetric actions
can legitimately produce identical features or values. No architecture changes
are introduced to repair collisions during this controlled comparison.

## Windows PowerShell transfer

The prepared archive contains only nine new source/config/test/documentation
files. It contains no checkpoints, datasets or experiment outputs. Earlier
SRL/ranking infrastructure must already be installed on the cluster.

Set the destination, port and archive filename printed with this update:

```powershell
$ErrorActionPreference = 'Stop'
$clusterTarget = 'YOUR_USERNAME@YOUR_CLUSTER_LOGIN'
$sshPort = 22
$remoteRoot = '/projects/rcpspst/SRL_models'
$archive = 'D:\Сережка\Франция\My Thesis\Projects\DRL_for_SRCPSP\data\structured_rl\transfers\stage_b_critic_diagnostic_20261102T182539Z.tar.gz'
$archiveName = [IO.Path]::GetFileName($archive)
$checksum = (Get-FileHash -LiteralPath $archive -Algorithm SHA256).Hash.ToLowerInvariant()

& scp.exe -P $sshPort $archive "${clusterTarget}:${remoteRoot}/$archiveName"
if ($LASTEXITCODE -ne 0) { throw 'Upload failed.' }

$remoteScript = @'
set -euo pipefail
cd /projects/rcpspst/SRL_models
test -f srl/diagnose_critic_ranking.py
test -f srl/configs/weighted_diagnosis/weighted_diagnosis_aligned_independent.json
printf '%s  %s\n' '__SHA__' '__ARCHIVE__' | sha256sum -c -
files=(srl/stage_b_common.py srl/stage_b_data.py srl/stage_b_fitting.py srl/stage_b_reporting.py srl/stage_b_critic_diagnostic.py srl/configs/stage_b/td3_vs_mc.json srl/cluster/stage_b_critics_srl.sh tests/test_stage_b_critic_diagnostic.py md_files/stage_b_critic_diagnostic.md)
existing=()
for file in "${files[@]}"; do
    if [[ -f "$file" ]]; then existing+=("$file"); fi
done
if (( ${#existing[@]} > 0 )); then
    tar -czf "stage_b_before_$(date -u +%Y%m%dT%H%M%SZ).tar.gz" "${existing[@]}"
fi
tar -xzf '__ARCHIVE__'
mkdir -p report
bash -n srl/cluster/stage_b_critics_srl.sh
echo 'Stage B update installed.'
'@
$remoteScript = $remoteScript.Replace('__SHA__', $checksum).Replace('__ARCHIVE__', $archiveName)
$encoded = [Convert]::ToBase64String([Text.Encoding]::UTF8.GetBytes(($remoteScript -replace "`r", '')))
& ssh.exe -p $sshPort $clusterTarget "printf '%s' '$encoded' | base64 -d | bash"
if ($LASTEXITCODE -ne 0) { throw 'Cluster update failed.' }
```

Finish any running Stage B job before updating its source. Existing run
identities include implementation hashes and reject changes on resume.

## Cluster planning, preflight and smoke

The new wrapper uses the existing Singularity image, venv, four CPUs and
`RTX8000Nodes` one-GPU allocation convention. Computation is canonical CPU.
It accepts Stage B configuration directly and ignores `SRL_CONFIG`. Do not use
the old `submit_srl.sh`, which submits actor-training arrays.

Read-only planning verifies source/configuration/checkpoint provenance and
prints the split and state counts without rollout, sampling or optimization:

```bash
cd /projects/rcpspst/SRL_models
mkdir -p report
singularity exec \
  --bind /projects/rcpspst/SRL_models:/projects/rcpspst/SRL_models \
  /apps/containerCollections/CUDA12/pytorch-NGC-25-01.sif \
  /projects/rcpspst/SRL_models/venv/bin/python \
  -m srl.stage_b_critic_diagnostic --stage plan
```

Submit the small preflight and smoke first:

```bash
cd /projects/rcpspst/SRL_models
mkdir -p report
cfg=srl/configs/stage_b/td3_vs_mc.json
wrapper=srl/cluster/stage_b_critics_srl.sh
smoke="data/structured_rl/stage_b/smoke_$(date -u +%Y%m%dT%H%M%SZ)"

preflight=$(sbatch --parsable --job-name=srl_b_preflight "$wrapper" \
  --config "$cfg" --stage preflight)
preflight=${preflight%%;*}
smoke_job=$(sbatch --parsable --dependency="afterok:$preflight" "$wrapper" \
  --config "$cfg" --stage smoke --run-dir "$smoke")
smoke_job=${smoke_job%%;*}
printf 'Preflight: %s\nSmoke: %s\nSmoke results: %s\n' "$preflight" "$smoke_job" "$smoke"
```

Preflight checks all source artifacts and one initial critic input per project
without execution scenarios or optimizer steps. Smoke runs the full pipeline
on four projects (one per size and role), one middle state per project, four
perturbations, 32 scenarios, 20 optimizer updates per arm and measurements at
0/10/20. Smoke output is explicitly validation-only and cannot be used as
production training input or claimed as scientific evidence.

Monitor and inspect the smoke report:

```bash
squeue -u "$USER"
tail -F "report/srl_stage_b_${smoke_job}.out" "report/srl_stage_b_${smoke_job}.err"
# After completion (Ctrl+C stops log watching only):
cat "$smoke/report.md"
```

## Full Stage B submission after smoke review

The following commands submit the full critic diagnostic. They are supplied
for explicit execution after reviewing the smoke; implementation/local tests
do not submit these jobs automatically.

```bash
set -euo pipefail
cd /projects/rcpspst/SRL_models
mkdir -p report
cfg=srl/configs/stage_b/td3_vs_mc.json
wrapper=srl/cluster/stage_b_critics_srl.sh
run="data/structured_rl/stage_b/run_$(date -u +%Y%m%dT%H%M%SZ)"

prepare=$(sbatch --parsable "$wrapper" \
  --config "$cfg" --stage prepare --run-dir "$run")
prepare=${prepare%%;*}
train=$(sbatch --parsable --dependency="afterok:$prepare" "$wrapper" \
  --config "$cfg" --stage train --run-dir "$run")
train=${train%%;*}
evaluate=$(sbatch --parsable --dependency="afterok:$train" "$wrapper" \
  --config "$cfg" --stage evaluate --run-dir "$run")
evaluate=${evaluate%%;*}
printf 'Prepare: %s\nTrain: %s\nEvaluate: %s\nResults: %s\n' \
  "$prepare" "$train" "$evaluate" "$run"
```

Add your site's account, wall-time or memory options to each `sbatch` if needed.
The command does not run actor learning or the full dataset study.
The primary banks have at most 2,040 training and 612 held-out counterfactual
completions before schedule deduplication. At 512 training scenarios and the
4,096 held-out cap, that is at most 3,551,232 logical scenario–schedule pairs;
diagnostic probes can add work. Canonical evaluator parity checks execute the
Right-Shift kernel twice, which is reported separately from logical reference
sample counts. No production runtime promise is inferred from smoke timings.

## Resume and outputs

Keep the same config, source bytes, environment and run directory. After
confirming the previous job has stopped, resubmit the interrupted stage with
`--resume`. Preparation verifies/reuses immutable completed project shards and
scenario blocks. Training resumes both critics, Adam states, TD3 target and
the next saved minibatch position; it never exceeds the original 2,000 updates.
Unsaved updates since the last checkpoint are recomputed. Completed stages
are verified without rerunning them. An active `.running` lock prevents
concurrent writers; remove a stale lock only after verifying no writer remains.

```bash
sbatch srl/cluster/stage_b_critics_srl.sh \
  --config srl/configs/stage_b/td3_vs_mc.json \
  --stage train --run-dir "$run" --resume
```

Each run contains:

- `manifest.json`: exact Stage B roles, configuration, original source pool,
  checkpoint fingerprints, implementation hashes and environment.
- `dataset/projects/<instance>/`: content-addressed observable states, saved
  prefixes/partial schedules, complete counterfactual suffixes, transition
  CSV/index, joint scenario banks, per-scenario losses and MC labels.
- `training/`: recorded shared minibatches, exposure counts, update-0 and
  periodic critic/target/Adam checkpoints, losses, gradients, clipping and
  fixed training-audit errors.
- `evaluation/`: per-state/project metrics, clustered intervals, paired critic
  comparisons, raw/centered candidate predictions, diversity/cardinalities,
  representation audits and four standalone HTML plots.
- `report.md`, `summary.json`, `artifact_index.json`: interpretation, validity,
  cost accounting and checksums. JSON metadata uses the existing
  `{sha256, payload}` envelope; tensor artifacts use restricted primitive/tensor
  envelopes readable with `torch.load(..., weights_only=True)`.

Exit 0 means valid completed execution, even if neither critic provides useful
ranking information. Runtime/mechanical failures exit 2 and retain immutable
failure records, including actual optimizer counts when fitting began.
Historical failures may remain after a successful explicit resume; the final
summary and artifact index identify completion. No existing input/result is
overwritten. Main/probe results and in-sample/held-out results remain separate.

## Local verification

All **31 Stage B tests passed** in 5.475 seconds, covering trajectory-local TD3
indexing, terminal boundaries, detached targets, optimizer/Polyak ordering,
matched fresh weights, shared balanced sampling, label/objective parity,
counterfactual replay, buffer alignment, observation isolation, disjoint roles,
partial preparation recovery, checkpoint continuation and overwrite rejection.

The final public end-to-end smoke completed at
`data/structured_rl/stage_b/smoke_local_20261102T182334Z`: four real source
projects with both sizes/roles, 20 updates per critic, 640 logical scenario–
schedule evaluations, all report/plot artifacts, and zero actor updates.
Its evaluation drew no new scenarios. A completed-run resume check explicitly
blocked optimizer steps, scenario draws and recollection; it passed with every
existing artifact byte-identical. These are execution checks, not scientific
evidence for either critic.

The Slurm wrapper, all five Bash guide blocks, embedded remote-update Bash and
the PowerShell transfer block pass syntax/parser checks. All 55 pre-existing
implementation/input files hashed before and after this work are unchanged,
including the original checkpoint and both source manifests. No remote job,
full Stage B fitting run, actor fine-tuning or full dataset study was launched.
