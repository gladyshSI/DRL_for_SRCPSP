# SRL training loop

Updated: 2026-10-26 (documentation only; no checks rerun). [Start here](SRL_READMY.md).

`rl/trainer.py` joins the implemented environment, matching sampler, replay,
critic learner and actor learner. `srl/train_srl.py` runs a scratch or
COAML-initialized session through ordinary `main(...)` arguments in PyCharm.
Version: `structured-training-loop-v1`.

For paired cluster trials, use `srl/run_srl_experiment.py` and
[the cluster guide](structured_rl_cluster.md). Its default is read-only planning;
JSON configs, Slurm arrays, comparison and total-budget resume are implemented.
This guide describes the lower-level single-session API, whose `episodes`
argument means additional episodes.

## Running and inspecting a session

```python
from srl.train_srl import main

session = main(
    init_mode="scratch",             # "coaml" fine-tunes the source actor
    buffer_mode="pretrained",        # "zero" is the separate control
    seed=0,
    episodes=25,
    job_counts=(32,),
    train_instances_per_size=4,
    validation_instances_per_size=2,
)
report = session.report()
online_actor = session.policy.actor
best_state = session.best_actor_state
```

This 25-episode example illustrates session orchestration and saving. It may
not reach the 1,000-critic-update warmup, so inspect `actor_updates` before
describing it as actor adaptation. Production pilot settings live in the
cluster configuration rather than this example.

The module's bottom `training_session = main()` can also run directly in
PyCharm. All run settings are function arguments; no command-line parser is
required. Defaults use the active v2 instance manifest, all five job sizes,
all training instances, one validation instance per size, and 2000 episodes.
Pass `validation_instances_per_size=None` for the full validation pool. These
are configurable starting settings; no completed pilot validates them yet.

The entry points have different defaults:

| Setting | `train_srl.py` | Cluster pilot | Cluster study template |
|---|---|---|---|
| Episodes | 2000 additional | 200 total per trial | 2000 total per trial |
| Sizes | All five | 32, 62 | All five |
| Training instances | Full pool | Four per size | Full pool |
| Validation instances | One per size | Two per size | Full pool |
| Device / Torch threads | CPU / 1 | `cuda:0` / 4 | `cuda:0` / 4 |
| Validate every / checkpoint every | 100 / 100 episodes | 50 / 25 episodes | 100 / 25 episodes |

See [cluster_pilot.json](../srl/configs/cluster_pilot.json) and
[cluster_study.json](../srl/configs/cluster_study.json). Each cluster trial trains
one policy over its selected sizes; size is not a separate array dimension.

`main()` returns the live `SRLTrainer` and now saves periodic/final training
checkpoints, best inference bundles and JSON reports by default in a unique
`data/structured_rl/runs/` directory. Use `resume_from=session.last_checkpoint_path`
to reconstruct the saved session and run additional episodes. Saved training
configuration/pools take precedence on resume. See `structured_rl_checkpoints.md`
for exact continuation and compatibility rules. `save_checkpoints=False` selects
in-memory operation. Direct `session.run(10)` continues the same live session;
it writes only when given an explicit checkpoint callback.

The best validation snapshot is an owned CPU state dictionary, separate from
the online actor. It is not silently restored into the continuing learner.
Mutating a returned report or best-state copy does not change the session.
`main()` temporarily sets Torch's CPU thread count (default one), restores it
after success/failure, and returns after the final validation. A caller that
continues training can choose its own thread count.

## Data selection and information boundary

`TrainingDataset` validates the instance manifest against the authoritative
approved-source graph manifest, checking versions, hashes, source allowlisting,
graph metadata and inherited splits. It selects deterministic per-size pools
ordered by source graph path and instance ID. Both per-size limits accept
`None` for all available instances. Missing requested sizes/counts raise errors.

The instance index is read to establish splits; **test artifacts are never
loaded**. `load(id, split=...)` rejects test, unselected and mismatched IDs.
A bounded LRU cache (default eight instances) retains loader-verified observed
instances and hidden reward sources. Dataset/graph manifest changes are rejected
between episodes and validations. Artifact and source checks run through
`load_prepared_instance()` on cache misses.

Training selects IDs uniformly using a private seeded Python RNG. The saved
calibration remains fixed. Hidden reward sources belong only to the runner:
neither actor/critic input tensors nor replay records receive true law parameters
or realized scenario banks. Optimizer steps use only training-split transitions.
The worker mapping remains `{32:4, 62:5, 122:8, 202:12, 402:15}`, including
zero-duration source/sink jobs from the active dataset.

For every visit to a training instance, the runner supplies the next explicit
per-instance `reward` draw index to `HiddenRewardSchedulingEnv`. There are
64 fresh hidden scenarios per episode by default. The counter survives
successive `run()` calls and checkpoint reload. It is separate from the
environment's automatic draw counter and is saved explicitly.

Instance selection and replay sampling have separate derived seeds. The actor
sampler retains its independent forward, backward-candidate and FY streams.
Saved-source scenario seeds determine banks, so paired arms visiting the same
instance/draw index share reward draws. Validation consumes none of these
training streams. Uniform instance selection is not uniform job-size selection
when sizes have different pool counts. Matching cardinality also changes the
number of transitions and optimizer updates per episode; compare those budgets
and wall time alongside episode counts.

## Collection, updates and warmup

For each construction transition:

1. Build an owned observable `GraphState`.
2. Call `ActorLearner.sample_forward()` for an exploratory progress matching
   and aligned frozen/zero buffers; no weights change during action sampling.
3. Step the hidden-reward environment and store a CPU replay transition.
   Intermediate rewards are zero; completion stores the terminal reward and
   `next_state=None`.
4. Once replay holds a full minibatch, sample it once and perform one critic
   TD/Adam step, including target Polyak averaging.
5. If both warmup thresholds and the actor cadence permit it, update the actor
   on that **same minibatch's current states**, using the just-updated critic.

Starting defaults are batch 16, bounded FIFO replay of 5000 entries and 512 MiB
of retained transition estimates, actor/critic learning rates `1e-5/1e-3`,
gradient norm limit 1, Polyak rate 0.005, temperature 0.01, 16 backward candidates,
16 FY samples, forward/backward/FY noise `0.1/0.2/0.1`, and critic scoring chunks
of 16 candidate graphs. Byte accounting is not a process-RSS limit; see
`structured_rl_replay.md`.

The actor starts only when **both 20 episodes have completed and 1000 critic
updates have completed**. Afterwards it updates on every second global critic
step. Count the just-completed episode before evaluating its terminal update
gate, and the just-finished critic step before evaluating its update count.
Thus the 20th episode's terminal transition can unlock the actor if that critic
step also meets the threshold/cadence. There is no critic update before a full
minibatch, and no actor update without a critic step.

`TrainingConfig` validates positive batch/budget/count/cadence settings, finite
learning settings, nonnegative noise/warmup values, and a replay entry limit
large enough for a batch. Frozen buffers remain unchanged. Learning primitives
retain their existing gradient, alignment and target-network guarantees.

## Validation and diagnostics

Validation runs before training, every 100 completed episodes by default, and
after the final episode unless that episode was already validated. Repeated
`run()` calls retain the initial result and all histories. Validation uses
deterministic unperturbed construction and 512 independent `validation` scenarios
per instance, with fixed draw index zero. Each cached bank has a recorded hash
and is reused unchanged at every validation.

Validation leaves weights, gradients, optimizer states, module modes, replay,
training RNG streams and reward counters unchanged. All returned schedules must
pass the existing complete feasibility checks; failures propagate rather than
being silently omitted. Selection minimizes this lexicographic pair:

\[
\left(\sum_{i\in V} C_{\max,i},\quad
       \frac1{|V|}\sum_{i\in V}\frac{\widehat L_i}{n_i H_i}\right).
\]

The initial unadapted actor is eligible for the best snapshot. Equal keys retain
the earlier snapshot. The reward and FY/TD training losses are diagnostics,
not checkpoint-selection criteria.

Training reward normalizes makespan by each instance's `H`; the primary
selection key sums unnormalized makespans. These weight mixed-size problems
differently. The bounded nonlinear delay reward also introduces finite-bank
estimation effects. See [the review](SRL_READMY.md) for these study limitations.

`run()` returns an owned JSON-ready report; `report()` can be called separately.
It includes configuration/versions, selected IDs and manifest/source hashes,
initial/current actor and buffer fingerprints, learner settings, derived seeds,
reward draw counters, episode and global update/transition counts, replay
entries/bytes/evictions, update diagnostics, bank fingerprints, validation
metrics and best-selection metadata. Episode `seconds` covers loading/reset,
construction, reward evaluation and updates together; validation `seconds`
covers its construction/evaluation. Cluster comparison reports separately time
construction and evaluation; finer profiling within a training episode remains
future work. An optional `progress(event)` callback receives
episode/validation events; `main(progress=True)` prints them as JSON.

## Historical verification and remaining work

`tests/test_srl_trainer.py` covers exact warmup/cadence boundaries, split/source
checks, LRU and full-pool selection, replay gating/eviction, same-batch update
order, terminal transitions, fresh indexed reward banks, fixed read-only
validation, best-state ownership, deterministic independent sessions, continued
live runs, both actor initializations and buffer controls, and PyCharm arguments
with thread restoration.

Saved train/validation instances at all five sizes are checked against the worker
mapping. The recorded complete **32-job training-split** episode with the actual GNN and
saved v2 observations passed finite critic and actor updates and initial/final
validation. It deliberately uses eight scenarios, two candidates/FY samples,
and shortened warmup for integration testing. No production learning-quality
claim or persisted learned checkpoint follows from that check.

Episode-boundary inference/training persistence and exact CPU resume are now
implemented in `structured_rl_checkpoints.md`, including a fresh-process check.
Cluster configs/launchers, transfer/preflight helpers and the trained-policy
comparison runner are implemented. The recorded focused run on 2026-10-26 passed
43 small CPU methods, including 18 cluster-workflow cases; no production training
was run for cluster preparation. No checks were rerun for this documentation
update. Next: transfer, GPU preflight and the controlled pilot
on the cluster, then final study runs and remaining duration controls in
`structured_rl_plan.md`. Save all new Markdown under `md_files/`.
