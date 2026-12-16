# Frozen COAML versus CP-LEX: duration-law experiment

This isolated study selects 30 projects of each size (32/62 jobs) from the prior
64-project CP comparison's validation cohort. Every project gets uniform and
Bernoulli duration laws and is solved by frozen COAML and CP-LEX: **120 cases,
240 method-result rows**. No model is trained, no reserved test scenarios are
opened, and previous experiments and datasets are never overwritten.

## Fixed first experiment

The configuration is `srl/configs/duration_law_comparison/main.json`.

| Setting | Value |
|---|---|
| Selection/generation seed | 20261117 |
| Nominal productive-job durations | Independent uniform choices from `{6,8,10}`, shared between laws |
| Source/sink durations | Deterministically zero; included in 32/62 job counts |
| Scheduling workers | 4/5 for 32/62 jobs |
| Uniform law | Independently draw integer `a_i` from `{1,2,3,4}`; equal mass on every integer in `[p_i-a_i,p_i+a_i]` |
| Bernoulli law | Independently draw `q_i` uniformly from `[0.1,0.5]`; durations `p_i` / `1.5*p_i` with probabilities `1-q_i` / `q_i` |
| COAML observations | 64 independent calibration samples per job, converted to empirical PMFs |
| CP optimization bank | One nominal row plus 29 random joint scenarios from the true PMFs |
| Final evaluation bank | 4096 independent joint scenarios from the true PMFs, shared between methods |
| CP search | At most 7200 elapsed seconds, 2 CP Optimizer workers, random seed 0 |
| Allocation per case | 2 CPUs, 24G, `24CPUNodes`, no GPU, 02:20:00 wall limit |

Uniform widths may repeat across jobs. Each job's parameter is drawn separately.
All default nominal durations are even, so the Bernoulli disrupted duration is
exactly `1.5*p_i`. The configurable `ceil` rounding rule also supports odd `p_i`;
choose `exact` to reject fractional outcomes instead.

Selection ranks the previous validation IDs by a stable SHA256-derived seed and
then sorts the chosen projects by `(n_jobs, instance_id)`. Array indices enumerate
each project, then laws in configuration order (uniform, Bernoulli by default).
The old selection's SHA256 must match its existing CP comparison protocol. If
that cluster selection is missing, preparation fails rather than inventing one.

The original checkpoint is `checkpoints/SimpleLinkValuePredictor_Coaml.pth`.
Both the actor and buffer predictor are frozen, with the original features,
deterministic matching and `prediction > 0.5` buffer rule. Inference explicitly
uses CPU even on a machine with CUDA. The exact law and future evaluation samples
never enter COAML's construction input; only its empirical Problem does.

CP-LEX preserves the previous formulation: minimize padded sink end followed by
summed sampled sink-start delay, lexicographically; buffer modes `{0,1}`; exact
total buffer equality `5*workers`; original source/sink and recourse constraints.
It is not changed to minimize the final all-job deviation metric. CP's native
recourse dates can have slack; final metrics use earliest right-shift execution.

The search ceiling is 240 solver-hours / 480 allocated CPU-core-hours, excluding
setup, inference, evaluation and reporting. There is no extra array concurrency
throttle; cluster capacity and licenses determine actual concurrency.

## Change or add a duration law

Edit the configuration to change parameter ranges, nominal values, law list or
sample counts. This creates a different hashed experiment directory. Keep the
same master seed and source protocol to keep the same cohort and paired nominal
durations. Reordering or adding laws does not change an existing law's inputs.

To add a finite integer-support law, register a factory in
`srl/duration_law_comparison/laws.py`:

```python
@register("my_law")
def my_law(p, settings, rng):
    # Use this local Generator for per-job parameters.
    return DiscreteDistribution(values, probabilities), {"my_parameter": value}
```

Add its named settings object to `laws` in the configuration. Factories must
return a normalized nonnegative integer PMF and JSON parameter metadata. Dummy
jobs are handled centrally. Sampling, the actor, CP model and evaluation need
no changes. Extend `job_parameters.csv` columns if a new factory's parameters
should also be flattened there; complete parameters always remain in case JSON.

Nominal, parameter, calibration, optimization and evaluation streams use stable
named seeds, independent of execution order or other cases. Distributions and
banks are persisted once with file and numeric hashes. Changing pinned code,
checkpoint or inputs after preparation stops execution; use a new configuration
name/version for a revised experiment. Never replace prepared inputs to resume.

## Local verification and transfer

Use PyCharm's configured interpreter (the existing project venv). From PowerShell:

```powershell
& '.\venv\Scripts\python.exe' -m unittest tests.test_duration_law_comparison -v
& '.\venv\Scripts\python.exe' -m srl.duration_law_comparison --stage plan
# Optional native integration smoke on local fixture projects, never production:
& '.\venv\Scripts\python.exe' -m srl.duration_law_comparison --stage smoke --local-fixture --smoke-seconds 60 --execute
& '.\venv\Scripts\python.exe' -m srl.prepare_duration_law_comparison_bundle --create --output data/structured_rl/duration_law_comparison/transfers/duration_law_addon.zip
scp.exe data/structured_rl/duration_law_comparison/transfers/duration_law_addon.zip data/structured_rl/duration_law_comparison/transfers/duration_law_addon.zip.sha256 user@host:/projects/rcpspst/SRL_models/
```

The archive contains only new experiment files. Existing code, the checkpoint
and authoritative manifests are checksum requirements, not replacement payloads.
The previous CP comparison implementation must already be installed on cluster.

From the cluster login session:

```bash
set -euo pipefail
cd /projects/rcpspst/SRL_models
sha256sum -c duration_law_addon.zip.sha256
stage=$(mktemp -d "$PWD/.duration-law-stage.XXXXXX")
unzip -q duration_law_addon.zip -d "$stage"
singularity exec --bind "$PWD:$PWD" \
  /apps/containerCollections/CUDA12/pytorch-NGC-25-01.sif \
  "$PWD/venv/bin/python" "$stage/srl/install_duration_law_comparison_bundle.py" \
  --root "$PWD" --bundle-root "$stage"
```

The installer validates the full manifest before writing, skips identical files,
and refuses conflicting destinations or changed shared files. Inspect a mismatch;
do not overwrite previous code or datasets to make the installer pass.

## Cluster preparation, smoke, submission and resume

```bash
cd /projects/rcpspst/SRL_models
bash srl/cluster/submit_duration_law_comparison.sh --dry-run
bash srl/cluster/submit_duration_law_comparison.sh --prepare
bash srl/cluster/submit_duration_law_comparison.sh --smoke
bash srl/cluster/submit_duration_law_comparison.sh --submit
squeue -u "$USER"
```

Preparation, smoke, production inference, CP solving and aggregation all run on
`24CPUNodes`, each with two CPUs. The login helper performs only read-only
readiness/identity checks and Slurm orchestration. The existing container is used
without `--nv`, with an empty CUDA-visible device list and controlled CPU threads.
CP Optimizer is `/apps/CPLEX_Studio2211/cpoptimizer/bin/x86-64_linux/cpoptimizer`;
the existing license configuration must be visible in the container.

Smoke covers both sizes and both laws with real frozen inference and up to 60
CP search seconds per case. It checks constraint equivalence, feasible exports,
two effective CP workers, right-shift evaluation and CSV generation. Smoke
artifacts stay separate; local fixtures cannot authorize production submission.

Each production array task saves COAML's schedule and evaluated result before
starting CP. CP runs in an owned subprocess group with native incumbent exports
and a watchdog. A graceful interruption can resume with its remaining original
budget; an unaccounted hard kill conservatively exhausts that budget. No resume
grants another two hours or uses another method's schedule as a warm start.

```bash
bash srl/cluster/submit_duration_law_comparison.sh --resume 17
bash srl/cluster/submit_duration_law_comparison.sh --report
sacct -j ARRAY_ID --format=JobID,State,Elapsed,TotalCPU,MaxRSS,AllocCPUS,ReqMem
```

The helper guards duplicate submissions, records job IDs, and submits aggregation
with `afterany` so failed cases remain visible. Completed solves are skipped.
It never cancels another job. Environment overrides are `DURATION_LAW_ROOT`,
`DURATION_LAW_CONFIG`, `DURATION_LAW_CONTAINER`, `DURATION_LAW_PYTHON` and
`DURATION_LAW_CP_HOME`. Changing the CP executable requires a matching experiment
configuration. No shared environment is installed or changed automatically.

## Outputs and metric interpretation

The default directory is
`data/structured_rl/duration_law_comparison/uniform_bernoulli_60_v1_5eb68239e1cc/`.

```text
protocol.json, cohort.json, matrix.json    # pinned identities and task mapping
cases/<case_id>/case.json                 # true/empirical Problems, per-job parameters and seeds
cases/<case_id>/{calibration,optimization,evaluation}.npy
tasks/<index>/coaml_schedule.json, frozen_COAML.json, CP-LEX.json
tasks/<index>/cp/attempts/<timestamp>/    # request, CPO model, native log, incumbents and accounting
smoke/, slurm/, submission/
results.csv, summary.csv, job_parameters.csv, coverage.json
```

`results.csv` always has one row per case/method, including pending or failed
results: **240 rows** for the default study. Group by `n_jobs`, `distribution`,
`method`; pair methods with `case_id`, and pair laws with `base_instance_id`.

- `planned_makespan = max_i(s_i+p_i)`: nominal planned completion time, excluding
  extra execution padding. CP's padded sink-end objective is a separate column.
- `mean_start_deviation = mean_r mean_i(S_ri-s_i)`: average right-shift start
  deviation including source and sink, matching the previous experiment.
- `productive_mean_start_deviation`: the same average over the 30/60 productive
  jobs only.
- `realized_makespan_mean = mean_r max_i(S_ri+d_ri)`: actual scenario completion
  time, averaged across the 4096 evaluation scenarios.
- `realized_makespan_sd`: sample variability across execution scenarios.
  `start_deviation_mc_se` estimates Monte Carlo uncertainty in mean deviation.

`summary.csv` has eight size/law/method groups. Its `*_std` columns are sample
standard deviations **across instances** (`ddof=1`), distinct from scenario
variability or Monte Carlo error. `n_expected`, `n_valid`, `n_paired`, `n_complete`
and `coverage_complete` expose incomplete coverage. All independently evaluated
feasible schedules contribute; a feasible interrupted incumbent retains its
interruption status. Missing values are empty, never zero. `coverage.json` records
whether all method results completed. Native CP optimality certifies its finite
sampled formulation, not the exact expected all-job stability metric.

## Follow-up with three-group Bernoulli durations

Use `srl/configs/duration_law_comparison/three_group_bernoulli.json` to compare
the original uniform cases with the new law. The configured `uniform_reference`
points to the original production directory. Set it to the project-relative
path to the archived run if the artifacts were moved. Preparation needs its
`protocol.json`, `cohort.json`, `matrix.json`, and uniform case directories.
It validates and copies the uniform case files and banks byte for byte. Include
the original task results and their schedules or incumbents to reuse completed
solves. Deploy the follow-up code in a separate project workspace if the
original run still needs to use its pinned code.

Each project keeps its original nominal durations. A seeded shuffle allocates
6/15/9 of the 30 productive jobs or 12/30/18 of the 60 productive jobs to stable,
medium, and uncertain groups. Their `(q, k)` values are `(0.1, 1.2)`,
`(0.2, 1.5)`, and `(0.4, 1.6)`. The ideal durations are
`a = p / ((1 - q) + qk)` and `ka` with probabilities `1 - q` and `q`.
Stochastic rounding to adjacent 0.1-unit ticks preserves the theoretical mean.
The rounded PMF and its exact rational probabilities are saved with each case.

```bash
export DURATION_LAW_CONFIG=srl/configs/duration_law_comparison/three_group_bernoulli.json
bash srl/cluster/submit_duration_law_comparison.sh --dry-run
bash srl/cluster/submit_duration_law_comparison.sh --prepare
bash srl/cluster/submit_duration_law_comparison.sh --smoke
bash srl/cluster/submit_duration_law_comparison.sh --submit
```

Preparation records reusable methods independently. The submission schedules
new-law cases and uniform cases with a missing or unusable method. Results
include `paired_differences.csv` by project and `paired_summary.csv` by size
and method. Deltas are Bernoulli minus uniform, with each schedule evaluated on
its own law's saved bank. Reported times use the original units. Raw Bernoulli
snapshots store integer ticks with `ticks_per_unit=10`. In native CP output,
the first objective uses original units and the second uses ticks.
