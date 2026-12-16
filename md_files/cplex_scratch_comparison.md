# Scratch SRL versus two CP Optimizer objectives

This isolated experiment evaluates the final2000-episode scratch SRL actor against
two oracle-informed CP Optimizer baselines. It uses all64 existing validation
projects,32 each of32/62 jobs. The validation-selected scratch actor and frozen
COAML are secondary references. No reserved test scenarios are opened.

## Exact models and budgets

The supplied file is preserved byte-for-byte as
`srl/cplex_scratch_comparison/reference_model.txt`, SHA256
`e3dd44e24306251db5cf28a2439866636603085e49188e904bb8ed091a029c7a`.
The adapter changes repository API access, explicit scenario input, runtime
parameters and persistence. Its explicit constraints match the attachment.
Both objectives use the same variables and constraints; only the objective changes.

- `LEX`: minimize the attached lexicographic pair of padded sink end and summed
  stochastic sink start delays (`avg_rm`).
- `J`: minimize nominal planned makespan plus mean per-job start delay. The
  equivalent integer expression is `29*n*C_nominal + sum_s,j(T_sj-t_j)`.
- Keep padded nominal durations `p+b`, modes `{0,1}`, the **exact** buffer-total
  equality `sum(b)=5*workers`, and the attachment's source/sink treatment.
  There are2 modes, because zero counts as a mode. Budgets are20/25 for4/5
  scheduling workers. No source anchors, buffer caps, dummy fixes, horizons or
  earliest-start equalities are added.
- Keep30 scenario slots: one nominal schedule plus29 random joint scenarios,
  exactly as in the attachment. Both objectives use identical project-specific
  draws from the hidden true duration generator. This is a more-informed baseline
  than SRL; the actor receives no new information or updates.
- Give each project/objective at most7200 search seconds in elapsed-time mode.
  Set CP Optimizer `Workers=2`, independently of the project's scheduling workers.
  Stop early on a solver optimality certificate.

There are128 task indices. Sort projects by `(n_jobs, instance_id)` and use
`index=2*project_index+objective_index`, with0=LEX and1=J. Each task requests:

```bash
#SBATCH --cpus-per-task=2
#SBATCH --mem=24G
#SBATCH --partition=24CPUNodes
```

The array has **no added concurrency throttle**. Slurm capacity, memory, user/QOS
limits and available licenses determine how many tasks can run. The maximum
search budget is256 solver-hours or512 allocated CPU-core-hours, excluding
preparation/reporting. Each job has a02:20:00 wall limit for search plus overhead.

## Transfer and install only the new files

Use the configured local interpreter to create the additions-only archive:

```powershell
& '.\venv\Scripts\python.exe' -m srl.prepare_cplex_scratch_comparison_bundle --create --output data/structured_rl/cplex_scratch_comparison/transfers/cp_comparison_addon.zip
scp.exe data/structured_rl/cplex_scratch_comparison/transfers/cp_comparison_addon.zip data/structured_rl/cplex_scratch_comparison/transfers/cp_comparison_addon.zip.sha256 YOUR_USER@YOUR_CLUSTER:/projects/rcpspst/SRL_models/
```

The cluster must already contain the preceding COAML/scratch implementation and
authoritative dataset. The installer verifies required shared hashes and refuses
conflicting destinations. It never replaces previous experiments or datasets.

From your existing cluster login session:

```bash
set -euo pipefail
cd /projects/rcpspst/SRL_models
sha256sum -c cp_comparison_addon.zip.sha256
stage=$(mktemp -d "$PWD/.cp-comparison-stage.XXXXXX")
unzip -q cp_comparison_addon.zip -d "$stage"
singularity exec --bind "$PWD:$PWD" \
  /apps/containerCollections/CUDA12/pytorch-NGC-25-01.sif \
  "$PWD/venv/bin/python" "$stage/srl/install_cplex_scratch_comparison_bundle.py" \
  --root "$PWD" --bundle-root "$stage"
```

Do not overwrite old code to resolve a shared-hash failure. Inspect the difference
first. The installer and all experiment writes use the new comparison namespace.

## Prepare, smoke, submit

```bash
cd /projects/rcpspst/SRL_models
bash srl/cluster/submit_cplex_scratch_comparison.sh --dry-run
bash srl/cluster/submit_cplex_scratch_comparison.sh --smoke
bash srl/cluster/submit_cplex_scratch_comparison.sh --submit
squeue -u "$USER"
```

The helper checks the partition,128-entry array support, authoritative selection,
and executable. Preparation creates the fixed matrix and paired optimization
banks, without modifying the shared source data. The smoke runs both objectives
on one project per size for60 search seconds each and verifies exact explicit
constraint equivalence, two CP workers, feasible exports, right-shift evaluation
and Gantt generation. Production submission requires a matching successful
cluster smoke. Local fixture smokes cannot authorize production.

The executable is
`/apps/CPLEX_Studio2211/cpoptimizer/bin/x86-64_linux/cpoptimizer`.
The job uses the existing container and venv, binds the CP Optimizer installation,
and requests no GPU. Existing license configuration must be visible inside that
container. A missing executable, license restriction or runtime incompatibility
stops smoke/submission; no shared environment is installed or changed automatically.

Production is an explicit, unthrottled submission:

```bash
sbatch --array=0-127 srl/cluster/cplex_scratch_comparison.sh --stage solve --execute
```

Prefer the helper because it checks readiness, stores the array ID and guards
against duplicate submissions. Neither script modifies or cancels any training job.
Solver jobs can proceed while scratch training finishes; only the final policy
comparison requires completed scratch training.

## Outputs and interrupted tasks

Find the namespace without changing files:

```bash
singularity exec --bind /projects/rcpspst/SRL_models:/projects/rcpspst/SRL_models \
  /apps/containerCollections/CUDA12/pytorch-NGC-25-01.sif \
  /projects/rcpspst/SRL_models/venv/bin/python -m srl.cplex_scratch_comparison --print-directory
```

The default directory is
`data/structured_rl/cplex_scratch_comparison/cp_scratch_64_lex_J_v1_e999b41aa5bb/`:

```text
protocol.json, matrix.json        # frozen inputs and task mapping
banks/<instance_id>.json          # common true-generator optimization draws
slurm/                           # smoke/array/compare stdout and stderr
tasks/000_LEX/, tasks/001_J/, ...
  identity.json, result.json
  attempts/<timestamp>/
    launch.json, request.json, search_start.json, accounting.json
    model.cpo, native.log, worker_result.json
    worker_stdout.log, worker_stderr.log
    events/*.json, incumbents/*.json, extraction_errors/*.json
policies/                        # immutable comparison copies; source policies untouched
solver_reports/<hash>/           # coverage, incumbent curves, resource records
comparisons/<hash>/              # final paired metrics and schedule figures
```

Incumbents include planned starts, assigned workers, buffer modes, raw worker
sequences, scenario start dates and replay audits. Bounds/gaps are recorded in
their native objective units; CP-J also reports its bound divided by `29*n`.
Lexicographic component bounds are never presented as a J optimality gap.

The parent owns an isolated subprocess tree and enforces the elapsed search
deadline. It terminates only that tree on timeout/signals. OS locks prevent
concurrent execution of the same task and release after a hard kill.

To resume one gracefully interrupted task within its original remaining budget:

```bash
bash srl/cluster/submit_cplex_scratch_comparison.sh --resume 17
```

Completed tasks are skipped. A restart uses only that task's own previous CP
incumbent as a starting point; it is not a full search-tree continuation and does
not receive another7200 seconds. Unknown time after a hard-killed parent consumes
the remaining budget conservatively and is reported as uncertain. No automatic
retry renews a two-hour budget. Solver/extraction failures are explicit results.

Inspect allocated and actual resources with the recorded array ID:

```bash
sacct -j ARRAY_ID --format=JobID,State,Elapsed,TotalCPU,MaxRSS,AllocCPUS,ReqMem
bash srl/cluster/submit_cplex_scratch_comparison.sh --report
```

Per-attempt accounting records wall time, charged search time and process-tree
peak RSS when available. Native CP solver statistics also retain peak solver
memory and search effort. Slurm accounting provides the final allocation/CPU data.

## Compare completed schedules

After the array finishes and scratch D seed0 has completed2000 episodes:

```bash
bash srl/cluster/submit_cplex_scratch_comparison.sh --compare
```

This submits a separate2-CPU,24G comparison job on24CPUNodes. It verifies the
scratch final/selected policy hashes, initialization, frozen buffers, episode
count and dataset identity. Eight-episode smoke policies and partial runs are
rejected. It loads policies on CPU for inference only.

Both CP schedules and the SRL schedules are evaluated on the same existing1024
validation scenarios per project, independently of the29 optimization draws.
No test scenarios are generated. CP planned starts/assignments remain unchanged;
zero-duration tie ordering is resolved for repository-compatible schedule import.
Nominal processing durations define C. Padding is not counted again at execution.

Read `comparisons/<hash>/report.md` and `summary.json`. Outputs include:

- `per_project.csv`: J, C, D, sink delay, solver status, buffer totals, sample
  objectives, bounds/gaps and scenario identities.
- `paired_differences.csv`: final/selected scratch minus each CP method.
  Positive differences favor CP; negative differences favor SRL.
- `comparison.png` and `comparison.pdf`: paired J scatter plots by project size.
- `schedules/*.html`: side-by-side final-SRL, CP-LEX and CP-J planned Gantt charts.
- Project-stratified10000-resample paired confidence intervals, mean/median J,
  size strata and win/tie/loss counts. Missing/failed solves are explicit and
  excluded from primary paired intervals, with coverage reported.

The final episode2000 actor is primary. The validation-selected checkpoint is
secondary and has checkpoint-selection optimism. No CP incumbent is chosen by
validation J, and the better CP model is not selected per project after evaluation.

CP recourse inequalities can admit slack start dates. Raw CP objectives and
earliest right-shift replay are reported separately; the model is not changed to
force equality. The buffer family also differs from SRL's frozen before-job rule.
The solver has privileged distribution information. Consequently, a solver
certificate concerns its finite sampled formulation within its solver tolerances,
not the global optimum of the true expected scheduling objective. This is a
one-seed validation comparison, not an independent reserved-test claim.

## Local checks

```powershell
& '.\venv\Scripts\python.exe' -m unittest tests.test_cplex_scratch_comparison -v
& '.\venv\Scripts\python.exe' -m srl.cplex_scratch_comparison --stage smoke --local-fixture --smoke-seconds 60 --execute
```

Local fixtures read existing prepared32/62-job observations and write only under
the new namespace. They use the installed local CP Optimizer executable, never
modify training datasets, and are marked ineligible for production submission.
