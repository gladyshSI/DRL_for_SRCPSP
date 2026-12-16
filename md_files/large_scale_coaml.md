# Large-scale COAML fine-tuning

This isolated experiment optimizes completed proactive schedules using
`J = planned nominal makespan + expected mean per-job right-shift start delay`.
The denominator includes the zero-duration source and sink. Rewards use `-J/100`.
Critic accuracy is explanatory; held-out schedule quality is primary.

The original eight-layer COAML actor and independent frozen buffer predictor
come from `checkpoints/SimpleLinkValuePredictor_Coaml.pth`. The buffer rule is
strictly `prediction > 0.5`. Matching, graph features, observed calibration,
nominal durations, and stochastic execution semantics are reused unchanged.

## Commands

Use the project's configured Python interpreter (the existing Windows venv
locally; the existing Linux venv inside the cluster container). From the root:

```bash
python -m unittest tests.test_large_scale_coaml -v
python -m srl.large_scale_coaml --stage data --execute
python -m srl.large_scale_coaml --stage smoke --execute
python -m srl.large_scale_coaml --stage calibrate --execute
python -m srl.large_scale_coaml --stage pilot --execute
python -m srl.large_scale_coaml --stage plan
```

Each configuration has its own hashed directory under
`data/structured_rl/large_scale_coaml/`. Data preparation reuses the original
prepared instances and authoritative splits. It creates an exclusion ledger
for earlier inspected projects, chooses exactly 200/64/64 projects, and rejects
duplicate identities and isomorphic selected topologies. It never invents
missing PSPLib generation seeds: these are recorded as unavailable, alongside
source file hashes. The existing dataset seed is 20261019; selection seed is
20261103. Seven training uncertainty profiles, validation `(0.2,0.3)`, test
`(0.3,0.5)`, nominal durations 5–10, 64 calibration observations, zero dummy
durations, and worker counts 4/5 for 32/62 jobs are preserved.

Smoke constants are provisional and cannot authorize production training. The
smoke uses real checkpoint weights and compares uninterrupted eight-episode
training against a reload/resume after episode six, including optimizers,
critic target, sampling states, and portable inference reload. Reserved test
execution scenarios stay unopened. The pilot monitors only other training
projects; it does not use the validation or test set to select constants.

Calibration freezes a single global scale and common gap weight for C/D and
all seeds. The scale is the median positive bank return standard deviation,
floored at 0.01 in Q units (one J unit). The weight is calibrated from shared
encoder/action-MLP gradients after disposable TD-only warmups under both reward
conventions. Ratios between 1/3 and 3 are the goal; a median group ratio outside
0.1–10 blocks production readiness. Q outputs and TD labels remain in original
`-remaining J/100` units; the scale appears only inside the gap loss.

The completed local calibration fixed `d_global=0.01`,
`lambda=0.020113658235405587`, and `beta=1`. Median weighted-gap/anchor gradient
ratios were 0.494/2.104 for the dense encoder/action MLP and 1.277/1.286 for the
sparse encoder/action MLP. All are within the preferred 1/3–3 interval.

## Matched experimental matrix

| Array index | Arm | Seeds | Rewards | Critic |
|---|---|---|---|---|
| 0–2 | A | 0,1,2 | Sparse | Three-step TD |
| 3–5 | B | 0,1,2 | Dense | Three-step TD |
| 6–8 | C | 0,1,2 | Sparse | Three-step TD plus balanced banks |
| 9–11 | D | 0,1,2 | Dense | Three-step TD plus balanced banks |

All arms initialize from original COAML weights and matched fresh critic seeds.
One shuffled pass through all 200 projects precedes learning. After 1,000
critic-only updates, episodes 201–2000 each receive 32 critic steps and up to
16 actor steps: 58,600 critic updates and at most 28,800 actor updates per run.
Fully flat-Q actor updates are skipped and counted. Actor learning rate is
3e-6; the separate `sensitivity_lr1e5.json` configuration documents 1e-5.

The actor is fixed during episode construction. Dense rewards are reconstructed
after completion from per-job delays and exact planned prefix makespans. There
is no extra terminal reward. Three-step bootstrap actions are decoded from the
current deterministic actor, not copied from replay. Replay protects the latest
trajectory of each exposed project, samples projects in shuffled size-balanced
queues, and evicts whole older episodes within 10,000 transitions/1 GiB.

Balanced arms collect one bank every two episodes, rotate construction phases,
and evaluate up to eight deduplicated actions. Gaussian perturbations use 0.1;
up to two actions explicitly change worker assignment while retaining the
selected jobs and meaningful worker-history differences. Continuations use a
snapshot of the current actor. Labels expire after 32 actual actor optimizer
steps. The 512 scenarios are paired within each bank. Dense labels subtract
prefix cost on those same 512 scenarios; sparse labels retain the full return.
Fresh source parameters and sampled durations never enter model graphs.

Loss is `TD3 + beta*(anchor + lambda*centered_gap/d_global**2)`, with beta=1.
Polyak updates at rate 0.005 follow every critic optimizer step. Encoder,
action-MLP and Q-head norms are logged; per-objective norms/cosines are sampled
every 100 critic steps. Mean anchor, raw and weighted gap, clipping, Q bias,
centered errors, ranking, worker sensitivity, and candidate regret are separate.
Resolved-pair intervals use paired scenario differences and a within-bank
Bonferroni correction; unresolved comparisons are excluded from ranking scores.

## Cluster preparation and resume

Inventory or create a byte-preserving bundle after calibration:

```bash
python -m srl.prepare_large_scale_coaml_bundle
python -m srl.prepare_large_scale_coaml_bundle --create --output data/structured_rl/large_scale_coaml/<protocol>/transfers/coaml200_bundle_final.zip
```

Transfer the archive to `/projects/rcpspst/SRL_models`. Do not change file bytes
between training and resume. Existing resources are retained: RTX8000Nodes,
one GPU, four CPUs, and the existing CUDA container. No account, time, memory,
or GPU allocation changes are introduced. Inspect costs and commands first:

```bash
python -m srl.large_scale_coaml --stage plan
bash srl/cluster/submit_large_scale_coaml.sh --dry-run
# Explicit production submission, when desired:
bash srl/cluster/submit_large_scale_coaml.sh --submit
```

No workflow stage submits jobs automatically. The helper prints the 12-run
matrix and requires `--submit`. The job defaults to no execution unless given
an explicit stage and `--execute`. SIGUSR1/TERM saves at a completed episode
boundary and exits 75; actual scheduler/container signal propagation still
needs verification on the cluster. Resume one task with its original index:

```bash
python -m srl.prepare_large_scale_coaml_bundle --verify
sbatch --array=9 srl/cluster/large_scale_coaml.sh --stage train --execute --resume-from data/structured_rl/large_scale_coaml/<protocol>/trials/D_seed0/checkpoints/episode_000100.pt
```

Resume restores optimizers, online/target critics, RNGs, project-pass position,
replay and bank-sampling progress, constant identities, best selection, and
compute counters. Immutable shards are checked by hash. Old experiment paths
are never written. Local CPU full checkpoints are not portable training resumes
for Linux/CUDA; inference policy exports are portable.

## Evaluation and interpretation

Validation is deterministic, at episode zero and every 100 episodes, with
1,024 fixed scenarios per project. Lowest mean J selects the checkpoint; exact
ties retain the earlier policy, including original COAML. Final training weights
are also exported. Ranking never gates actor learning. No automatic rollback
or stopping changes matched optimizer budgets.

After completed runs, compare validation, seal the selection protocol, then
explicitly open the reserved tests:

```bash
python -m srl.large_scale_coaml --stage report --execute
python -m srl.large_scale_coaml --stage evaluate --split validation --execute
python -m srl.large_scale_coaml --stage seal --execute
python -m srl.large_scale_coaml --stage evaluate --split test --execute
```

Test evaluation requires the same policy, configuration, data and calibration
identities as the seal. It uses 4,096 independent scenarios and never selects a
checkpoint. `--allow-partial` explicitly permits reports of completed arms only;
such reports do not establish the full factorial research claims.

Reports contain per-project and per-seed CSVs, mean/median J, C, D, absolute and
percentage improvements, size strata, paired differences and 10,000 stratified
project-cluster bootstrap intervals. Seeds are averaged within each project
before cluster resampling; report seed variability separately. These intervals
are conditional on trained seeds, and validation intervals do not correct
checkpoint-selection optimism. Improvement requires a favorable independent
test interval. Report whether all three seed mean differences agree.

Factorial contrasts B−A, D−C, C−A, D−B and D−C−B+A separate interventions and
their interaction. Critic-choice regret and optimistic MC-best bank schedules
are explanatory diagnostics, not independently validated actor improvement.
Standalone Plotly learning curves and flat CSVs accompany each completed run.
Counts distinguish main, branch, diagnostic and evaluation constructions and
scenario evaluations, optimizer steps, elapsed time and peak memory. A bank
currently performs an additional full right-shift prefix-invariance check; both
physical simulation passes are counted rather than reporting only logical MC
labels. Cluster wall time and memory must be estimated from the pilot before
requesting any different allocation.

Generate the local implementation/pilot summary without new scenarios:

```bash
python -m srl.report_large_scale_coaml_local
```

The initial 60-episode D pilot completed 448 critic and 160 actor updates.
Training-monitor J moved from 90.712866 to 90.702880, with unchanged mean C=86.
This small training-only result does not establish held-out improvement.
The final source corrects generation accounting and seed provenance for
diagnostic banks that reuse supplied monitor/validation scenarios. Calibration
was rerun after this metadata correction; the local report records that lineage.
