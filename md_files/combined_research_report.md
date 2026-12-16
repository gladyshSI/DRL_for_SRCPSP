# Create the combined research evidence dossier on the cluster

The generator combines the four-arm COAML post-training study (A/B/C/D, seeds
0/1/2), scratch D/seed 0 on RTX6000Node, and both CP Optimizer objectives over the
64 validation projects. It runs on the cluster, where the authoritative outputs
are located. The deliverable is **one standalone English Markdown file** for
another AI chat to interpret without repository access or linked charts.

The report is evidence-only: methods, numerical data, definitions, coverage,
provenance, and limitations. It does not diagnose a training bug or invent causal
explanations. Raw per-update traces, model weights, and scenario matrices are
summarized rather than embedded.

## Install only the new reporting files

The provided archive is:

```text
data/structured_rl/combined_research_report/transfers/combined_research_report_addon.zip
data/structured_rl/combined_research_report/transfers/combined_research_report_addon.zip.sha256
```

To build it again, use the project's configured interpreter from the local root:

```powershell
& '.\venv\Scripts\python.exe' -m srl.prepare_combined_research_report_bundle --create
```

Existing archive names are not overwritten. Use `--output` with a new name inside
the same transfers directory if preserving several versions. The installation
PowerShell script uses the default archive name.

Upload and install from Windows PowerShell:

```powershell
Set-Location -LiteralPath 'D:\Сережка\Франция\My Thesis\Projects\DRL_for_SRCPSP'
& '.\srl\cluster\install_combined_research_report.ps1' `
    -ClusterTarget 'YOUR_USERNAME@YOUR_CLUSTER_LOGIN' -Port 22
```

This verifies the local archive, uploads it into a unique remote staging folder,
checks the uploaded SHA256, then invokes a standalone additions-only installer in
the existing container/venv. All destinations and required shared hashes are
verified before any file is installed. Identical files are accepted; conflicting
files stop installation. Do not overwrite running experiments' code to force an
installation through. The installer does not submit jobs or copy datasets,
weights, previous experiment outputs, or local virtual environments.

## Check readiness before final generation

In the cluster shell:

```bash
cd /projects/rcpspst/SRL_models
singularity exec --bind "$PWD:$PWD" \
  /apps/containerCollections/CUDA12/pytorch-NGC-25-01.sif \
  "$PWD/venv/bin/python" -m srl.combined_research_report --stage plan
```

Readiness is stdlib-only: it does not import Torch/docplex or sample scenarios.
It reads the pinned configs and exact output namespaces, not whichever report
directory has the latest timestamp. It lists missing or inconsistent inputs and
returns exit code 2 while incomplete. That is expected before all experiments
finish. No report, model, optimizer, or solver is created by a readiness check.

Final generation requires:

- Twelve completed post-training runs and scratch D/seed 0, all at episode 2000.
- Complete manifests for 2000 episode progress files and 21 validation rounds per
  run, plus the selected/final inference policies and scratch initial export.
- The authoritative 200/64/64 selection, source manifests, checkpoint, and matching
  frozen calibration; smoke/pilot/training-monitor substitutes are rejected.
- All 128 CP task results, including terminal error/no-incumbent outcomes. A
  missing/interrupted task is not silently declared complete. Inspect its logs and
  use the existing solver resume workflow where appropriate; this report never
  grants a new solver search budget or changes solver results.

The report accepts recorded terminal CP failures and explicitly reports their
coverage. It does not require all CP tasks to prove optimality or find incumbents.
Missing optional diagnostics remain unavailable, not zero. Corrupt required
records, actor/scenario mismatches, and changed input identities stop generation.

## Submit the final CPU reporting job

After readiness prints `"ready": true`:

```bash
cd /projects/rcpspst/SRL_models
mkdir -p report
sbatch srl/cluster/combined_research_report.sh --stage report --execute
```

The job requests one task, two CPUs, 24 GB RAM, and 02:20:00 on 24CPUNodes. It
requires no GPU and no CP Optimizer executable/license: CP incumbents are read,
not solved again. Supply site account/time overrides to `sbatch` if required.
Slurm owns the submitted job after SSH disconnects. Do not submit duplicate
report jobs while one is already working; caches are intended for sequential
restart/reuse after an interruption.

The wrapper's default without `--stage report --execute` is a readiness check.
It does not automatically start training, solver search, the existing `--compare`
job, or reserved-test evaluation. No pre-existing Markdown/CSV/HTML comparison
report is required: this generator reads native durable experiment artifacts.

Monitor using the printed job ID:

```bash
squeue -j REPORT_JOB_ID
tail -n 80 report/combined_coaml_report_REPORT_JOB_ID.out
tail -n 80 report/combined_coaml_report_REPORT_JOB_ID.err
sacct -j REPORT_JOB_ID --format=JobID,State,ExitCode,Elapsed,MaxRSS
```

The final stdout JSON prints the exact Markdown path, byte count, input identity,
and result counts. The output is:

```text
data/structured_rl/combined_research_report/<input_digest>/combined_report.md
```

Download that one file for the other AI chat. Internal `input_manifest.json` and
`evaluation_cache/*.json` remain cluster audit/restart aids, not prerequisites for
interpreting the Markdown. Input artifacts are hashed and rechecked before atomic
publication. Changed input versions produce a new identity; existing different
content is never silently overwritten.

## What is evaluated and what remains historical

The final comparison re-evaluates frozen initial COAML, random initial scratch,
selected/final policies from every run, and saved CP incumbents together. Every
method uses the **same 64 validation projects, same fixed 1024-duration bank per
project, nominal durations, full-project delay denominator, and identical
`evaluate_execution_schedule` right-shift implementation**. Hash checks guard
pairing. Buffers are not added twice. CP import preserves planned starts and
positive-duration ordering; allowed zero-duration tie canonicalization is exposed.

Historical training validation is retained separately for trajectories and
selection provenance. Checkpoints are not reselected by fresh evaluation. Any
fresh-versus-historical evaluation differences are tabulated. Cached evaluations
are reusable only when policy/incumbent, project data, scenario bank, evaluator
source, generator, model configuration, and reporting runtime identities match.

Only validation execution banks are reconstructed. There is no `test` evaluation
option, no regeneration of the selected dataset, and no recalibration. Source
training runtime fingerprints are recorded, not enforced as CPU reporting runtime
requirements. In particular the login/GPU `torch_build` mismatch is not a reporting
gate. Portable policy export integrity is still enforced.

## Research dossier contents

- Problem, information available to each method, empirical observations, exact new
  duration law/profile split, architecture, seeds, initialization, frozen buffers,
  full learning settings, TD/reward/bank/actor definitions, calibration and budgets.
- Every initial/selected/final method's paired J/C/D, per-project results, overall
  and size summaries, seed variability, common-coverage CP comparisons,
  win/tie/loss counts and 10000-resample stratified paired bootstrap intervals.
- All validation checkpoints, matched D/seed-0 scratch/post-training trajectories,
  changes relative to each initialization, selected episode, final deterioration
  relative to selection, recent slope, and normalized validation-curve area.
- Optimizer/gradient/clipping/TD/candidate/replay/bank/drift/reward diagnostics in
  100-episode windows. Critic summaries separate role and size, weight ranking by
  resolved-pair counts, and keep fixed-state probes separate.
- All 128 solver statuses, objectives, bounds, gaps, budget uncertainty, effective
  workers where recorded, resource data, buffer/recourse differences, and the
  independence of the 29 optimization draws from the 1024 evaluation scenarios.
- Recorded training costs/environments, explicit input and policy/scenario hashes,
  data dictionaries, missing-data meanings and numerical CSV appendices with
  round-trip float precision. Repetitive raw progress hashes are grouped by trial;
  the complete ledger is retained internally.

Final policies are primary; selected policies have validation-selection optimism.
Post-training arm-level intervals average seeds within each project before project
resampling; three seeds are not 192 independent validation projects. Scratch has
one seed and only Arm D, so it cannot establish equivalence or general scratch
behavior for all arms. The report does not infer an unavailable original COAML
pretraining distribution from filenames. Native CP certificates concern the finite
sampled formulation and its different buffer/information constraints, not global
optimality of true expected J. Those boundaries are included inside the report.

## Local verification

```powershell
& '.\venv\Scripts\python.exe' -m unittest tests.test_combined_research_report -v
```

Tests cover common evaluation, paired signatures, seed clustering, cache integrity,
readiness without Torch/docplex, missing/smoke/wrong-identity outputs, explicit CP
failure coverage, deterministic standalone generation with full-size synthetic
manifests, source-file immutability, atomic publication and safe additive install.
Real completed cluster inputs are required for the final scientific dossier;
synthetic tests are implementation evidence, not research outcomes.
