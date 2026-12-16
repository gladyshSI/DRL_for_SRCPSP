# Repair the scratch smoke report

Job 3075904 completed the first eight-episode scratch run, then failed while
reporting. The smoke validates two projects with 32 scenarios each; production
COAML trials validate 64 projects with 1,024 scenarios each. The smoke inherited
the production comparison directory and incorrectly tried to pair these records.

`training_report(directory, include_context=False)` excludes production trial
context only for smoke reports. Frozen COAML and random-initial references still
use the smoke's own paired validation projects/scenarios. Production reports keep
their strict selection, project, and scenario checks. The report summary records
`include_context`; disabled context is also explained in the Markdown report.

## Apply the patch from Windows PowerShell

From the local project root, run:

```powershell
& '.\srl\cluster\patch_scratch_smoke_report.ps1' -ClusterTarget 'YOUR_USERNAME@YOUR_CLUSTER_LOGIN' -Port 22 -Smoke
```

Omit `-Smoke` to install and preflight only. The script uploads a checksum-verified
patch into a fresh staging directory and replaces only these runtime files:

- `srl/large_scale_scratch/reporting.py`
- `srl/large_scale_scratch/__main__.py`

The standalone installer verifies both destinations before writing anything,
accepts only the original known hashes or the new payload hashes, backs up changed
files under `data/structured_rl/large_scale_scratch/transfers/patch_backups/`, and
rolls back replacements if a file update fails. Repeating the same patch is safe.
Unexpected cluster versions stop installation. Default-named pending/running
scratch jobs block installation; if you renamed a scratch job, wait for it to end
before applying the patch. The running four-arm COAML jobs, shared code, datasets,
calibration, environment, and historical smoke outputs are untouched.

With `-Smoke`, a fresh smoke helper runs under `nohup`; SSH returns immediately.
The printed helper log contains its Slurm job ID and final smoke-verification
output. In a cluster SSH session, inspect it with:

```bash
tail -n 80 /projects/rcpspst/SRL_models/.scratch-smoke-report-fix-PRINTED_ID/scratch_smoke.log
squeue -u "$USER"
```

If a job fails, use its actual ID in `sacct -j JOB_ID` and inspect the corresponding
`smoke_JOB_ID.out` and `.err` files under the scratch namespace's `slurm/` folder.
Check that the helper finishes successfully, including the matching-smoke
verification. Local CPU fixtures cannot authorize production. The new cluster
smoke must pass both uninterrupted/resumed equivalence and the production-size
CUDA probe. No production job is submitted by this patch script.

After success, submit production explicitly:

```bash
cd /projects/rcpspst/SRL_models
bash srl/cluster/submit_large_scale_scratch.sh --submit
```

The CPLEX smoke/submission commands are separate. If your previous combined SSH
command stopped during the scratch smoke, check the queue before starting CPLEX;
the later command may never have run.

## Rebuilt bundles

Both original bundle paths and `.sha256` sidecars are rebuilt. Previous versions
are retained in timestamped `before_smoke_report_fix_*` transfer directories.
The CPLEX bundle is rebuilt because its prerequisite manifest pins scratch code.
The bundles are for fresh installations; use the narrow patch above for the
already-installed cluster files. The additions-only installers still reject
conflicting files, including older test files.

## Verification

```powershell
& '.\venv\Scripts\python.exe' -m unittest tests.test_large_scale_scratch tests.test_scratch_smoke_report_patch -v
& '.\venv\Scripts\python.exe' -m srl.large_scale_scratch --stage smoke --local-fixture --execute
```

Regression tests cover smoke reporting with production artifacts present,
matching production context, rejected project/scenario mismatches, report identity
separation, patch backup/idempotence, corrupt/unknown files, and rollback after a
replacement failure. The full local smoke exercises continuation but has no CUDA
probe and does not establish cluster readiness.
