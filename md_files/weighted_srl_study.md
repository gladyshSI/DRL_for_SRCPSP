# Weighted makespan–stability study

This iteration implements `J_alpha = planned_makespan + alpha * mean_start_delay`.
The default alpha is 1. Mean start delay is the expected average over all jobs,
including source/sink, in original time units. It is not the sum over jobs or
the horizon-normalized delay. Right-Shift deviations are nonnegative.

New weighted runs use terminal reward `-J_alpha / 100`. The constant 100 applies
to every size and instance. Validation selects the lowest arithmetic mean J;
exact ties retain the earlier policy. Pairwise outcomes use J as well.

The original `cluster_pilot.json`, dataset, and downloaded results are preserved.
Old configurations retain their legacy reward and selection rule. New full
checkpoints use format v2; start these experiments fresh. Original portable
policy bundles remain readable. Avoid changing source code between training,
resume, diagnostics, and comparison: code hashes are checked.

## Cluster location (authoritative)

The SRL cluster checkout is **`/projects/rcpspst/SRL_models`**. Use this root for
all SRL uploads, working directories, Singularity binds, Python interpreter paths,
and Slurm log paths. This is the user-confirmed deployment location; use it when
writing future cluster commands rather than inferring a root from other projects
or archived experiment metadata.

| Resource | Cluster path |
|---|---|
| Project root | `/projects/rcpspst/SRL_models` |
| Python interpreter | `/projects/rcpspst/SRL_models/venv/bin/python` |
| Slurm logs | `/projects/rcpspst/SRL_models/report/` |
| Container | `/apps/containerCollections/CUDA12/pytorch-NGC-25-01.sif` |

### Windows PowerShell update transfer

Replace `YOUR_USERNAME@YOUR_CLUSTER_LOGIN` and adjust the port if needed. Run
after current SRL jobs finish. The archive contains code, configurations, tests
and documentation; existing datasets, checkpoints and experiment outputs stay in
place. The remote project and its Linux venv must already exist. The script
verifies the upload, backs up the current `rl` and `srl` directories, installs
the update, and runs a read-only configuration plan.

```powershell
$ErrorActionPreference = 'Stop'

$projectRoot = 'D:\Сережка\Франция\My Thesis\Projects\DRL_for_SRCPSP'
$clusterTarget = 'YOUR_USERNAME@YOUR_CLUSTER_LOGIN'
$sshPort = 22
$remoteRoot = '/projects/rcpspst/SRL_models'
$container = '/apps/containerCollections/CUDA12/pytorch-NGC-25-01.sif'

$stamp = Get-Date -Format 'yyyyMMdd_HHmmss'
$archiveName = "srl_updates_$stamp.tar.gz"
$archivePath = Join-Path $env:TEMP $archiveName

& tar.exe --exclude=__pycache__ --exclude='*.pyc' -czf $archivePath -C $projectRoot rl srl tests md_files
if ($LASTEXITCODE -ne 0) { throw 'Creating the archive failed.' }

$sha256 = (Get-FileHash -LiteralPath $archivePath -Algorithm SHA256).Hash.ToLowerInvariant()
& scp.exe -P $sshPort $archivePath "${clusterTarget}:${remoteRoot}/$archiveName"
if ($LASTEXITCODE -ne 0) { throw 'Uploading the archive failed.' }

$remoteCommand = @"
set -eu
cd '$remoteRoot'
printf '%s  %s\n' '$sha256' '$archiveName' | sha256sum -c -
tar -czf 'srl_code_before_$stamp.tar.gz' rl srl
tar -xzf '$archiveName'
mkdir -p report
singularity exec \
  --bind '${remoteRoot}:${remoteRoot}' \
  '$container' \
  '$remoteRoot/venv/bin/python' -m srl.run_srl_experiment \
  --config srl/configs/weighted_pilot.json --stage plan
"@
$remoteCommand = $remoteCommand -replace "\r", ""

& ssh.exe -p $sshPort $clusterTarget $remoteCommand
if ($LASTEXITCODE -ne 0) { throw 'Remote update or verification failed; check the output above.' }

Write-Host 'Update transferred and plan check passed.'
```

Keep archived result/checkpoint metadata unchanged: its recorded paths describe
the original run and are not the deployment location for new SRL commands.

## What changed

- `objective` config: `kind`, nonnegative finite `alpha`, positive fixed
  `reward_scale`. Raw makespan/deviation and weighted cost are always reported.
- `evaluation_device: "cpu"`: validation uses an independent inference copy;
  the live CUDA actor, optimizer, modes and RNGs are not moved or changed.
- `training.actor_target_estimator`: `independent` or `shared_samples`.
  Shared sampling requires identical backward/FY noise; FY uses the unweighted
  mean of the same candidates used by the critic-weighted target. Candidate
  duplicates retain their multiplicities. The independent FY RNG stays intact.
- `training.skip_flat_actor_updates`: a wholly flat-Q minibatch skips Adam,
  including its momentum update. Actual and skipped update counts are separate.
- Per-update diagnostics include Q spread, spread/temperature, entropy,
  candidate diversity, score scale, noise/score scale and greedy-candidate fraction.
- `buffer_threshold` defaults to 0.5. Alternative thresholds are saved in policy
  metadata and restored on load. Binary-buffer scheduling semantics are unchanged.
- `training_overrides` permits separate actor learning rate/temperature for
  scratch and COAML under equal tuning budgets. Sampling settings remain common.
- `diagnostic_instances_per_size: 4` reserves four additional training topologies
  per size outside the selected training/replay pool. Diagnostics use their
  hidden banks only in the runner; model features never receive scenarios.

## Evaluation and diagnostics

Transfer source/config changes with the existing bundle helper. On the cluster,
use the configured container and Linux venv as in `structured_rl_cluster.md`.
Create `report/` before submitting diagnostic jobs.

```bash
cd /projects/rcpspst/SRL_models
mkdir -p report
export SRL_CONFIG=srl/configs/weighted_pilot.json
sbatch srl/cluster/diagnose_srl.sh --diagnostic repeatability
sbatch srl/cluster/diagnose_srl.sh --diagnostic baselines
```

Wait for the canonical repeatability job to complete and check `passed: true`
in its JSON report before launching the training stages below.

Repeatability evaluates two validation cases per requested size, four initial
policies, and any additional `--policy-path <best_policy.pt>` arguments. Each
case is repeated 20 times, alternating the in-memory and saved/reloaded bundle.
Pass all four old best-policy paths from the old `result.json` files when those
artifacts are available on the cluster; the downloaded JSONs alone do not contain
weights. Reports contain schedule/evaluation hashes and the first divergent
graph, score vector, action or buffer decision. A failed diagnostic exits with
code 2 so an `afterok` dependency will not start its successor.

Investigate CUDA independently:

```bash
sbatch srl/cluster/diagnose_srl.sh --diagnostic repeatability \
  --evaluation-device cuda:0 --strict-cuda
```

Strict CUDA diagnostics may raise an error for unsupported deterministic
operations. They never silently fall back. CPU remains the canonical backend;
CPU and GPU schedules are not required to coincide. Source:
[PyTorch 2.8 reproducibility](https://docs.pytorch.org/docs/2.8/notes/randomness.html).

Baseline diagnostics sweep unchanged COAML with zero buffers and pretrained
thresholds 0.25, 0.5, 0.75, 1.0. These are a separate stronger baseline; the main
initialization comparison still uses matched 0.5/zero buffer controls.

## Staged training

Use `submit_srl.sh` for each configuration: it calculates the array size and
submits preflight, training and validation comparison. Do not reuse a hardcoded
`--array=0-3` for the later multi-seed stages. Stage preparation is read-only
unless `--write` is supplied and never submits jobs itself. Existing files are
never overwritten.

1. **Sampling diagnosis:** three included configurations in
   `srl/configs/weighted_diagnosis/`, covering mismatched independent, aligned
   independent and aligned shared sampling. All use the new objective, seeds
   0/1, both initializations, and pretrained buffers. The mismatch is a sampling
   control; it is not a replay of the old reward experiment.

   ```bash
   for config in srl/configs/weighted_diagnosis/*.json; do
     SRL_CONFIG="$config" bash srl/cluster/submit_srl.sh
   done
   ```

2. **Learning settings:** supply the aligned independent and shared comparison
   reports. The helper selects the lower mean J across paired runs, preferring
   shared sampling on an exact tie. It writes nine learning-rate/temperature
   combinations: `{1e-6,3e-6,1e-5}` × `{0.003,0.01,0.03}`.

   ```bash
   venv/bin/python -m srl.prepare_weighted_study --stage screen --write \
     --report '<aligned-independent validation comparison.json>' \
     --report '<shared-samples validation comparison.json>'
   for config in srl/configs/weighted_screen/*.json; do
     SRL_CONFIG="$config" bash srl/cluster/submit_srl.sh
   done
   ```

   Both stages use 200 episodes, 16 training/16 validation instances per size,
   256 training/1,024 validation scenarios, validation every 10 episodes and full
   checkpoints every 50. Initial warmup remains 20 episodes and 1,000 critic steps.

3. **Critic qualification:** select exactly one comparison report per screen
   configuration. Alpha selection and hyperparameter tuning reject test reports
   and mismatched instance/bank/source cohorts.

   ```bash
   screen_reports=(data/structured_rl/experiments/weighted_screen_*/comparisons/validation_*.json)
   report_args=()
   for report in "${screen_reports[@]}"; do report_args+=(--report "$report"); done
   venv/bin/python -m srl.prepare_weighted_study --stage select --write "${report_args[@]}"
   ```

   This writes `srl/configs/weighted_selected/selection.json` and
   `diagnostic_config.json`, choosing each initialization's learning settings by
   its mean validation J across the two seeds. Exact ties prefer lower learning
   rate, then higher temperature. The selection lists final training checkpoints
   for both initializations/seeds. Pass these to the critic diagnostic:

   ```bash
   mapfile -t checkpoints < <(venv/bin/python -c \
     'import json; print("\n".join(json.load(open("srl/configs/weighted_selected/selection.json"))["checkpoint_paths"]))')
   checkpoint_args=()
   for checkpoint in "${checkpoints[@]}"; do checkpoint_args+=(--checkpoint-path "$checkpoint"); done
   SRL_CONFIG=srl/configs/weighted_selected/diagnostic_config.json \
     sbatch srl/cluster/diagnose_srl.sh --diagnostic critic "${checkpoint_args[@]}"
   ```

   Each checkpoint is inspected without optimizer loading or updates. The probe
   takes four construction-progress states on each of eight reserved training
   topologies, evaluates eight candidate actions per state, replays the same
   prefix and uses one frozen greedy continuation policy and a shared 1,024-
   scenario training bank. Higher Q should predict higher negative-cost return.
   True ties are excluded; tied Q predictions receive half credit.

   Qualification requires at least 32 probe states and 60% pairwise accuracy for
   every supplied checkpoint, both initializations, and matching core code.
   The report is evidence about the screened method, not a guarantee for every
   future critic or alpha. If it fails, keep the JSON diagnosis and stop expansion.

4. **Alpha sweep:** after a passing critic report, prepare seven alphas
   `0,0.5,1,2,4,8,16`, with both buffer modes and seeds 0/1/2:

   ```bash
   venv/bin/python -m srl.prepare_weighted_study --stage alpha --write \
     --gate '<passing critic diagnostic.json>' "${report_args[@]}"
   for config in srl/configs/weighted_alpha/*.json; do
     SRL_CONFIG="$config" bash srl/cluster/submit_srl.sh
   done
   ```

   Learning settings selected for each initialization remain fixed across alpha.
   Each training task rechecks the gate's code/data/objective-family/sampling
   context and records the gate file checksum. Alpha changes the score; 0–5%
   makespan growth is not a hard constraint or a claim of near-optimal makespan.

5. **Confirmation:** supply all seven alpha validation reports to
   `--stage confirm --write --gate ... --report ...`. The helper includes alpha 1
   and the nondominated learned points with lowest mean deviation within 3% and
   5% mean makespan growth versus zero-buffer unchanged COAML, removing duplicate
   alphas. Confirmation uses seeds 0–4, 500 episodes, 64 training instances per
   size, and all validation instances. Freeze these settings/checkpoints before
   explicitly running the test split:

   ```bash
   SRL_CONFIG='<confirmation config.json>' sbatch srl/cluster/compare_srl.sh --split test
   ```

   Test uses every prepared test instance of the requested sizes, 4,096 scenarios
   per instance, and no policy updates or selection. Retain the full observed
   curve; choosing an alpha after seeing test scores would be additional tuning.

## Analysis and acceptance

```bash
venv/bin/python -m srl.analyze_weighted_results \
  '<baseline diagnostic.json>' '<validation comparison.json>'
```

The tool exports immutable JSON and standalone Plotly HTML tradeoff/learning
figures under a new `data/structured_rl/analyses/` directory. Its Markdown report
is saved under `md_files/`. Different instance sets or execution banks form
separate cohorts. Points report raw C, raw D, J, seed deviations and paired
topology bootstrap intervals. Learning is plotted against episodes, actual actor
updates and training time. Old trained policies are explicitly marked as
retrospectively rescored; identical weights with different evaluations trigger
warnings. Zero-update selections are labelled unadapted.

Success requires feasible schedules, repeatable canonical evaluation and an
updated policy improving the weighted objective against unchanged references.
Inspect the stronger threshold-tuned baseline too. The practical target is
10–20% lower mean start deviation for around 2–3% more planned makespan; report
the actual tradeoff even if this target is not reached. Five seeds support an
estimate of seed variability; topology intervals remain conditional on those
trained seeds. A weighted-sum sweep yields observed nondominated points, not a
proof that the full Pareto frontier was recovered.

Larger job sizes, learned buffer policies and additional duration families are
subsequent experiments after these reliability and improvement checks pass.

## Local verification — 2026-10-27

The final focused regression run completed 180 tests in 136.1 seconds with two
skips and no failures. It covered matching, actor inference, policy persistence,
rewards, hidden rewards, actor learning, training, checkpoints, cluster workflows,
and the 17 new weighted-objective/study tests. Weighted tests include exact CPU
continuation, unchanged Adam momentum on flat-Q batches, raw-score/reward
agreement, reserved-topology isolation, cohort separation, seed aggregation,
learning-setting selection, and validation-only alpha selection.

A real-data CPU check used four original validation cases (32/62 jobs), both
initializations and both buffer modes: 16 policy/case combinations and two
save/reload-alternating repetitions each. All 32 traces, schedule hashes and
evaluation hashes agreed. This is a local two-repetition smoke check; the cluster
diagnostic still requires the configured 20 repetitions and the archived trained
bundles when available. The saved local report is
`data/structured_rl/experiments/weighted_shared_pilot_9fdedce50198/diagnostics/repeatability_7ac084f40a984b7f9d5f652cd617c6ee.json`.

Git Bash syntax checks passed for the new diagnostic wrapper and all Bash
examples in this guide. Three diagnosis configurations were generated and their
real dataset plan confirmed 32 training instances, 32 validation instances and
eight reserved probe instances. The original pilot configuration hash remains
`43d49813624e17cb3b4599e96e1bc875f5f7db20b4b7a0b80fcf079e94565ab6`.

The downloaded pilot has been rescored without changing its files. Its
[weighted analysis](weighted_analysis_20261027T125625Z_db36b36f.md),
[tradeoff figure](../data/structured_rl/analyses/weighted_pilot_review/tradeoff_c13014c0b4bf.html)
and [learning figure](../data/structured_rl/analyses/weighted_pilot_review/learning_c13014c0b4bf.html)
are available locally. They retain the evaluation-repeatability warnings and
identify both COAML selections as unadapted.

Production training, CUDA determinism, Slurm execution and the production critic
ranking gate have not been run locally. Their commands and stopping conditions
are specified above; new learning-quality claims require those results.
