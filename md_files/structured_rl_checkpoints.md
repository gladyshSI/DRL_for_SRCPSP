# SRL checkpoints and episode-boundary resume

Updated: 2026-10-26 (documentation only; no checks rerun). [Start here](SRL_READMY.md).

`rl/training_checkpoint.py` implements atomic training checkpoints and portable
best-policy exports. Format: `structured-training-checkpoint-v1`.

For Slurm arrays and paired trial recovery, see
[structured_rl_cluster.md](structured_rl_cluster.md). The experiment launcher
uses a total episode budget and a new attempt directory on resume. The
single-session `srl/train_srl.py` examples below use additional episodes.

## Run from PyCharm

`srl/train_srl.py` saves by default. Every setting remains an ordinary argument
of `main(...)`; no command-line parser is needed.

```python
from srl.train_srl import main

session = main(
    init_mode="scratch",                 # or "coaml"
    buffer_mode="pretrained",            # or "zero"
    episodes=100,
    job_counts=(32,),
    checkpoint_every=100,
    output_dir="data/structured_rl/runs/scratch_seed0_part1",
    final_validation=False,
)

continued = main(
    resume_from=session.last_checkpoint_path,
    episodes=100,                        # additional episodes
    output_dir="data/structured_rl/runs/scratch_seed0_part2",
)
```

With `output_dir=None`, a unique UTC/UUID run directory is created under
`data/structured_rl/runs/`. Explicit output directories must be new. A resumed
run writes to a new directory and preserves its input checkpoint.

`resume_from` restores the saved training configuration, actor/buffer modes,
seed, dataset manifest and pool selection. Fresh-run initialization, dataset and
learning arguments are then unused. The caller controls additional `episodes`,
`progress`, `project_root`, matching `device`/`torch_threads`, `final_validation`,
and output/checkpoint settings. Device defaults to CPU for fresh training and
the saved device for resume. Saved thread/backend/software settings must match.

The single-session default `checkpoint_every=100` uses the global completed-episode count.
Both supplied cluster configurations override this to 25 episodes. A final
checkpoint/report is saved even when the run ends between those intervals.
Checkpoint callbacks run after that episode's periodic/final validation, so the
saved best snapshot and histories include its completed selection work.

Returned paths are `session.saved_run_directory`, `last_checkpoint_path`,
`best_policy_path`, and `report_path`. `save_checkpoints=False` retains the
earlier in-memory behavior and sets those path attributes to None. Direct
`SRLTrainer.run()` performs no writes unless a caller supplies a writer callback.

## Saved files

Each run directory can contain:

- `training_episode_00000100.pt`: complete continuation state.
- `best_episode_00000000.pt`: an initial unadapted or later improved best actor,
  using the existing portable `load_policy()` inference format.
- `report_episode_00000100.json`: configuration, provenance, counters, diagnostics
  and episode/validation histories at the same boundary.

New best exports retain the earlier exports. They contain the selected best
actor, the frozen buffer model or zero-buffer specification, architecture,
source checkpoint hash, dataset/config/version provenance and validation metrics.
The current online actor continues independently. Best selection still minimizes
total validation planned makespan, then mean raw normalized delay `L/(nH)`.

The continuation checkpoint includes:

- Online actor, frozen/zero buffers, online critic and frozen target critic.
- Both Adam optimizers and their moments, parameter gradients and module modes.
- Replay transitions in FIFO order, retained-byte accounting, entry/byte limits,
  and the uniform sampler's exact RNG position.
- Episode/transition/critic/actor counters, explicit per-instance reward draw
  indices, episode and validation histories, initial fingerprints, and best actor.
- Instance-selection RNG, separate forward/backward/FY matching RNGs, and global
  Python/NumPy/Torch CPU plus initialized CUDA RNG states.
- Selected dataset IDs/settings and manifest hashes, learner/feature/reward
  versions, relevant implementation hashes, and software/backend/thread settings.
- Fixed validation-bank hashes. Banks are regenerated from verified hidden
  sources at the saved stream/draw index and must reproduce those hashes.

No live model, optimizer, PyG Data, GraphState, Transition, Schedule or hidden
sampler object is pickled. Replay is converted to explicit observable tensor
schemas; execution scenario banks and true law/profile parameters are absent.
Global NumPy RNG state is encoded as tensors and primitives. Loading always uses
`torch.load(..., weights_only=True)` without installing custom deserialization
globals. The whole primitive/tensor payload has an integrity checksum.

The model states are self-contained: deleting/moving the original COAML file
does not prevent loading. Prepared dataset artifacts and approved source graphs
are still required for continuation. Manifest/pool/source integrity checks remain
active; instance artifacts are verified through the existing loader on cache
misses. Test artifacts are never loaded for training resume.

This source independence describes the direct checkpoint loader. The paired
experiment runner still requires the configured original checkpoint to verify
trial provenance, and comparison needs it for the unchanged zero-shot arm.
Keep the original COAML artifact in the cluster transfer.

## Direct API and validation

```python
from rl.training_checkpoint import (
    save_training_checkpoint, load_training_checkpoint, save_best_policy,
)
from rl.policy_factory import load_policy

save_training_checkpoint(session, "data/structured_rl/my_training.pt")
save_best_policy(session, "data/structured_rl/my_best.pt")
restored = load_training_checkpoint("data/structured_rl/my_training.pt")
inference = load_policy("data/structured_rl/my_best.pt", device="cpu")
```

The load caller must use the saved thread settings; `main()` applies its
`torch_threads` argument before loading and restores the caller's thread count
on exit. `expected_config=TrainingConfig(...)` can request an explicit exact
configuration check in `load_training_checkpoint()`.

Full resume requires matching code, software, device, backend and thread
configuration; incompatible settings are rejected. Current training model
weights are float32. Best inference bundles retain portable device loading.
CPU continuation is tested for exact equality. CUDA RNG capture/restore is
implemented, but exact CPU equality is a recorded test result and GPU numerical
equality remains unestablished. No continuation check was rerun for this update.

Loading builds a new independent trainer. It validates model names/shapes/dtypes,
Adam groups/moments, observable replay transitions and training-only membership,
byte limits, counters/draw histories, best selection, and validation banks.
Global RNGs are restored only after all checks succeed; malformed loads leave
the caller's RNG state unchanged. Frozen buffers and target remain frozen.

Only completed episode boundaries can be saved. A failed/incomplete episode
cannot be checkpointed or reentered; reload a previous completed checkpoint.
Each file is fully staged and flushed in its destination filesystem before
atomic publication. Existing files are never replaced, including the original
uniform-COAML checkpoint. Staging failures leave no published partial file.
Checkpoint files include the retained replay and can be correspondingly large;
the replay byte limit does not bound temporary snapshot/process memory.
Earlier checkpoints, reports, and best exports are retained automatically.
At the study configuration's 25-episode interval, one uninterrupted 2,000-episode
trial has 80 scheduled full-checkpoint boundaries. Allow storage for these
snapshots and additional attempts; there is no automatic retention pruning.

## Exact continuation and validation cadence

For an exact comparison of an uninterrupted `N+M` run with a split run, stop
the first chunk using `final_validation=False`, save, load, and run the remaining
M episodes with the same final-validation choice as the uninterrupted run.
This preserves the common initial/periodic/final validation schedule, including
best-selection history. If N already lies on a scheduled validation boundary,
the default final-validation behavior does not add another validation.

Without that setting, ending a chunk between scheduled validations adds a
legitimate extra final validation. It consumes no training RNG and does not
change learning, but adds a best-selection candidate and history entry.

`RunCheckpoints(session, output_dir=None, every=100)` can be used directly:
pass `writer.after_episode` as `run(..., on_episode_end=...)`, then call
`writer.finish(session)` for the final checkpoint/report. Its files are separate
atomic publications. Reports remain available from `session.report()`.

## Historical verification and remaining work

The earlier foundation suite ran **287 methods: 281 passed, 6 skipped** (five CUDA
cases and Windows symlink creation). Twenty checkpoint cases verify exact CPU continuation for scratch/pretrained-buffer
and COAML/zero-buffer sessions, a fresh Python process, source-independent
loading, best/online separation, replay FIFO/RNG/byte preservation, empty replay,
optimizer/mode/gradient restoration, global RNG restoration and failed-load
isolation, strict provenance/schema/counter/bank checks, restricted loading,
atomic failure/no-overwrite behavior, periodic/final reports, and PyCharm resume.
The actual saved 32-job GNN also completes a training episode and round-trips its
learned training state under reduced integration-test budgets. Temporary learned
artifacts are removed by the tests; no production research run is claimed.

Cluster preparation added 18 tiny CPU workflow cases, checked with matching and
policy-factory cases in a 43-method passing run on 2026-10-26. These include
interrupted/total-budget resume and final validation without extra episodes.
The earlier foundation suite was not repeated during cluster preparation;
neither run was repeated for this documentation update.

The paired experiment/comparison runner and supplied Slurm/Singularity workflow
are implemented. Next: transfer, cluster preflight and the controlled target-law
pilot, then the final study and remaining duration controls. Full Windows/CPU
training state is incompatible with Linux/CUDA resume; initialize new cluster
trials there and preserve that runtime for continuation. Save all new Markdown
only in `md_files/`.
