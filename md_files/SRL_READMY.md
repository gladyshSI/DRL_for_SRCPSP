# SRL: start here

Reviewed: 2026-10-26. This guide answers what the project studies, how to read it, which logical issues deserve attention, how its structure could be simplified, and what to transfer to the cluster. It is based on static inspection of `md_files/`, `rl/`, `srl/`, their relevant dependencies, and saved manifests. No project programs, training, or tests were run for this review. Test results quoted in older documents are historical results.

Quick links: [research protocol](structured_rl_plan.md) · [pilot configuration](../srl/configs/cluster_pilot.json) · [training](structured_rl_training.md) · [checkpoints](structured_rl_checkpoints.md) · [cluster workflow](structured_rl_cluster.md).

## 1. What is this project about?

The project constructs schedules for jobs with precedence constraints, identical parallel workers, and uncertain processing durations. Each job is assigned to one worker. The scheduler constructs a complete baseline before production; it does not observe future execution durations while choosing that baseline.

Execution follows fixed **Right-Shift**: worker sequences stay unchanged, and a job starts once its planned start and all required predecessor completions permit it. Early completion does not move a job before its planned start. The primary objective is planned nominal makespan; the secondary objective is expected deviation from planned job start times.

The repository has two connected parts:

- **Earlier supervised/COAML work:** CP or heuristic schedules supply graph examples for GNN training. The resulting model predicts worker-job assignment scores and buffer values.
- **Current structured reinforcement learning (SRL):** an actor scores possible assignments, a matching solver produces a valid whole action, and a critic learns the value of that matching from scheduling rewards. SRL adaptation does not require supervised optimal-schedule labels.

The research question is whether pretraining helps final schedule quality, adaptation sample efficiency, or runtime under different duration laws:

| Comparison arm | Matching actor initialization | Subsequent learning |
|---|---|---|
| COAML zero-shot | Original COAML checkpoint | None |
| Scratch SRL | Fresh encoder and scoring head, with the same architecture | Target-distribution SRL |
| COAML to SRL | Original COAML actor weights | Target-distribution SRL |

Every comparison is repeated with shared frozen pretrained buffers and with shared zero buffers. In the first setting, **scratch means a scratch matching actor with pretrained buffers**. Only the zero-buffer scratch setting uses no pretrained parameters for its scheduling decisions.

### What does "unknown duration distribution" mean here?

Each instance supplies 64 independent historical calibration observations per job. These form an empirical duration distribution and the observable graph features. The true sampler parameters and future execution draws remain with the experiment runner.

The current hidden family is a nonnegative, rounded sum of normal and centered exponential terms, scaled by nominal duration. Durations have no imposed upper cap. Source and sink default to deterministic zero durations. Calibration, training rewards, validation, and test use separate random streams.

This studies learning with finite historical information. It does not study scheduling with no duration information. See [stochastic instances](structured_rl_instances.md) for the sampling formula and observable/hidden boundary.

### Data and actual research status

The saved manifests contain the following topology/instance split:

| Jobs, including source/sink | Workers | Train | Validation | Test |
|---:|---:|---:|---:|---:|
| 32 | 4 | 320 | 64 | 96 |
| 62 | 5 | 320 | 64 | 96 |
| 122 | 8 | 400 | 80 | 120 |
| 202 | 12 | 53 | 11 | 16 |
| 402 | 15 | 53 | 11 | 16 |
| **Total** | | **1,146** | **230** | **344** |

These reuse approved graph topologies with new nominal durations, uncertainty profiles, and configured worker counts. They are not unchanged original PSPLib benchmark problems with all original resource data.

The code implements construction, actor/critic learning, replay, validation selection, persistence, paired comparison, and cluster orchestration. The inspected local study artifacts and current status documents contain initialization checks, not a completed production SRL comparison. In particular, [compare_srl_baselines.py](../srl/compare_srl_baselines.py) compares COAML with **untrained scratch actors**; the trained-policy comparison is a different workflow.

## 2. How to read and understand the project

Start with one deterministic construction episode, then follow one training episode. Root `main.py` is an experimental file, not the SRL entry point. The older `env/` package is also separate from the active SRL environment.

### Recommended reading order

| Step | Read | Main question |
|---|---|---|
| 1 | [Research plan](structured_rl_plan.md), especially sections 1, 3, 4, and 5; [repository map](<project structure.md>) | What is the intended experiment and what information may the models see? |
| 2 | [Construction loop](../srl/construct_srl_schedule.py), [environment](../rl/scheduling_env.py), [actor](../rl/actor.py), [matching adapter](../rl/matching_adapter.py) | How do edge scores become a complete feasible schedule? |
| 3 | [Duration samplers](../rl/duration_samplers.py), [observable/hidden instances](../rl/stochastic_instances.py), [instance loader](../rl/instance_dataset.py), [graph manifest](../rl/graph_dataset.py) | Where do data, splits, calibration, and hidden execution laws come from? |
| 4 | [Rewards](../rl/rewards.py), [hidden reward environment](../rl/hidden_reward_env.py); [reward guide](structured_rl_rewards.md) | How are joint execution delays evaluated and converted to reward? |
| 5 | [Trainer](../rl/trainer.py): `run_episode()`, then `validate()` and `run()` | What happens during collection, learning, warmup, and model selection? |
| 6 | [Actor learning](../rl/actor_learning.py), [critic learning](../rl/critic_learning.py), [critic](../rl/critic.py), [replay](../rl/replay_buffer.py) | What is being optimized, and which parameters change? |
| 7 | [Graph state](../rl/graph_state.py), [batching](../rl/state_batching.py); [state guide](structured_rl_graph_state.md) | How are actor/critic graphs and physical job/worker IDs aligned? |
| 8 | [Policy factory](../rl/policy_factory.py), [training checkpoints](../rl/training_checkpoint.py); [checkpoint guide](structured_rl_checkpoints.md) | What is initialized, frozen, selected, saved, and restored? |
| 9 | [Pilot JSON](../srl/configs/cluster_pilot.json), [experiment configuration](../rl/experiment_config.py), [experiment runner](../srl/run_srl_experiment.py), [trained-policy comparison](../rl/policy_comparison.py) | Which trials run, and how are their selected policies compared? |
| 10 | [Cluster guide](structured_rl_cluster.md), [bundle helper](../srl/prepare_cluster_bundle.py), [preflight](../srl/cluster_preflight.py), [Slurm scripts](../srl/cluster/) | How is the same study transferred, launched, and recovered? |

The active construction path still imports the legacy feature builder and scheduling helper from [use_coaml_model_for_sch.py](../experiments/use_coaml_model_for_sch.py), the assignment oracle from [link_value_train_coaml.py](../engines/link_value_train_coaml.py), and the GNN from [link_value_prediction.py](../gnn_models/link_value_prediction.py). Read those functions when tracing construction rather than treating the legacy folders as unrelated.

### One training episode in plain language

1. Select a training instance and its next independent hidden reward bank. Calibration stays fixed.
2. Build an observable state. The actor retains its legacy 12 node features and six edge attributes; the critic uses a separate full graph with 19 node features.
3. Perturb actor scores and decode a nonempty worker-job matching. Predict frozen or zero binary buffers.
4. Apply the matching to the planned schedule. Store an owned CPU transition in replay.
5. Once replay holds a minibatch, update the critic with a TD target. Nonterminal targets use the deterministic current actor and a frozen target critic; terminal targets use reward only. Discount is fixed at one.
6. After both warmups and the cadence condition, update the actor on the same minibatch's states. Candidate matchings are weighted by critic values; independent Fenchel-Young (FY) samples supply the structured gradient surrogate. Gradients do not pass through the matching solver or critic during this actor step.
7. On completion, evaluate joint Right-Shift execution and return the terminal reward. Intermediate rewards are zero.

Validation constructs schedules deterministically on fixed independent banks. It selects the best actor by total validation planned makespan, then mean normalized delay. The initial unadapted actor is eligible and can remain best after training.

### Other entry points and detailed guides

- [train_srl.py](../srl/train_srl.py): one PyCharm-friendly training session; `episodes` means **additional episodes**, including after resume.
- [run_srl_experiment.py](../srl/run_srl_experiment.py): paired config-driven trials; `episodes` in the configuration means the **total trial budget**. Default operation is planning; training/comparison require explicit execution.
- [prepare_srl_graph_dataset.py](../srl/prepare_srl_graph_dataset.py) and [prepare_srl_instances.py](../srl/prepare_srl_instances.py): create manifests and instance artifacts. These are preparation operations, not necessary reading-time actions.
- [evaluate_srl_instance.py](../srl/evaluate_srl_instance.py): one pretrained construction evaluated against a hidden source.
- [evaluate_srl_schedule.py](../srl/evaluate_srl_schedule.py) and [reward_env.py](../rl/reward_env.py): finite-support reference workflow. The active unknown-law workflow uses the hidden wrapper and support-independent reward.
- [Initialization baselines](structured_rl_baselines.md), [actor](structured_rl_actor.md), [critic](structured_rl_critic.md), [actor learning](structured_rl_actor_learning.md), [critic learning](structured_rl_critic_learning.md), [replay](structured_rl_replay.md), [graph preparation](structured_rl_graph_dataset.md), and [construction](scheduling_env.md): component references.

The component guides are synchronized with the implemented trainer, persistence,
comparison runner, and cluster workflow. Their verification sections retain
historical results; the documentation update did not rerun those checks. Use
the research plan for the remaining controls and experiments, and this guide
for unresolved interpretation questions and the proposed future simplification.

## 3. What the linked pilot configuration runs

The settings below come from [cluster_pilot.json](../srl/configs/cluster_pilot.json) and the configuration defaults it inherits.

| Setting | Pilot behavior |
|---|---|
| Training tasks | Four: two initializations times two buffer controls, seed 0 |
| Sizes | Both 32 and 62 jobs in every task; no separate task per size |
| Budget | 200 total episodes per task, 800 across the complete training array |
| Training pool | Four instances per size: eight per task |
| Validation pool | Two instances per size: four per task |
| Comparison pool | Two instances per size in the requested validation/test split |
| Scenarios | 64 fresh training-reward scenarios; 512 fixed validation; 4,096 for explicit test comparison |
| Learning | Batch 16; both 20 completed episodes and 1,000 critic updates before actor learning; actor update every second critic step |
| Validation/checkpoints | Validate initially, every 50 episodes, and finally; checkpoint every 25 episodes |
| Execution | `cuda:0`, four Torch threads, one interop thread |

Task order is scratch/pretrained buffers, COAML/pretrained buffers, scratch/zero buffers, COAML/zero buffers. Zero-shot COAML is added by comparison and receives no training task. Checkpoint selection can return an episode-zero policy even if later actor updates occurred.

The [study template](../srl/configs/cluster_study.json) expands to all five sizes, all available training/validation/evaluation instances, three seeds, and twelve 2,000-episode training tasks. It still uses the currently prepared duration family. Neither configuration automatically supplies the missing distribution controls or establishes that its budget is sufficient.

## 4. Possible logical errors and limits on conclusions

These findings separate observable code behavior from hypotheses about its effects. Static inspection does not establish that training succeeds or fails.

### A. Different sampling noise can move the actor without a critic preference

**Potential algorithmic issue; high priority.** In [actor_learning.py](../rl/actor_learning.py), backward candidates use noise standard deviation 0.2, while the independent FY response uses 0.1. The score gradient is the FY action mean minus the critic-weighted candidate mean.

If every candidate has the same Q value, the weighted target becomes the candidate mean. The two means still come from different distributions, so their expectations need not agree. The actor can therefore drift systematically even with a flat critic. This may be intended regularization; the current study needs to explain that interpretation or investigate the effect. With equal noise scales, finite independent samples can still produce a nonzero update, so a sanity check must examine expected behavior rather than require every sampled gradient to vanish.

### B. Training and selection use different aggregate objectives

**Confirmed objective mismatch; not proof of incorrect learning.** Let `H = sum(nominal durations) + n_jobs`. [Training reward](../rl/rewards.py) is:

```text
reward = -(planned_makespan + 0.5 * L_hat / (n_jobs * H + L_hat)) / H
```

[Validation selection](../rl/trainer.py) first minimizes the sum of unnormalized makespans, then mean `L_hat / (n_jobs * H)`. Thus training gives different weight to one time unit on instances with different H, whereas primary selection counts those units equally. Improved average reward need not imply an improved selection key. Keep the declared primary study criterion explicit and report both. Per-schedule integer makespan priority also does not guarantee lexicographic optimality of a learned stochastic policy.

### C. Finite-bank reward is not exactly true expected-delay optimization

**Known estimator limitation.** The nonlinear transform is applied after estimating mean delay, but in general `E[f(L_hat)]` differs from `f(E[L_hat])`. With fresh 64-scenario reward banks, expected reward can rank schedules differently from true expected delay at equal makespan. The bounded secondary signal may also be weak. Report raw paired delays, inspect scenario-count sensitivity, and retain raw normalized delay for validation ties. The research plan already acknowledges this limitation.

### D. Frozen buffer predictions do not reproduce the supervised offset target

**Confirmed legacy compatibility limitation.** The [supervised feature builder](../dataset_generators/solution_to_data.py) defines the relevant regression target as an offset from earliest feasible start. [Frozen inference](../rl/actor.py) thresholds it to 0/1, and [construction](../experiments/use_coaml_model_for_sch.py) applies:

```text
start = max(earliest_feasible_start, previous_worker_end + binary_buffer)
```

For earliest feasible start 10 and previous worker end 2, a predicted offset of 1 produces start 10 rather than 11. Larger predictions also collapse to one. Keeping this legacy behavior gives all arms a consistent control, but it is not faithful execution of arbitrary learned timing offsets. Interpret results as actor adaptation with fixed binary buffer policies; buffer learning is a separate study.

### E. Pretraining isolation and distribution generalization are limited

**Research evidence limitation.** The historical COAML split manifest is unavailable. An SRL-held-out graph is not certified as unseen during pretraining. The current graph fingerprint groups identical normalized edge lists but does not canonicalize arbitrary productive-job permutations or all equivalent precedence representations.

The current family is also deliberately narrow: seven ratio pairs are eligible for training, validation uses `(0.2, 0.3)`, and test uses `(0.3, 0.5)`. Uniform controls and a separately held-out lognormal family are pending. This supports a target-family adaptation study, not a claim about every unknown law. Rounding, lower bounding, and changing uncertainty ratios alter moments; pure distribution-shape claims would require additional severity/moment controls.

### F. Equal episodes are not equal learning or compute budgets

**Comparison-design limitation.** Matching size affects transitions per episode and therefore critic/actor updates and runtime. Fixed absolute perturbation scales can also produce different exploration diversity for scratch and pretrained score scales. Report episodes, transitions, updates, sampled duration counts, candidate diversity, and wall time together.

The full trainer samples uniformly over instances, not uniformly over job sizes. Sizes with more graphs receive more episodes. A 2,000-episode budget averages only about 1.7 visits per training instance. Its adequacy is an experimental question. Comparisons under equal adaptation budgets also do not account for the historical cost of COAML pretraining.

### G. Bootstrap intervals do not cover every source of uncertainty

**Statistical interpretation limitation.** [paired_statistics()](../rl/policy_comparison.py) averages seed/variant differences within a topology, then resamples topology groups. Its intervals describe topology variation conditional on the trained seed ensemble. They do not fully capture uncertainty from training a fresh set of models. Report seed variability separately and retain per-size results because size groups have unequal counts. The one-seed pilot cannot estimate training-seed variation.

### H. Runtime, storage, and cluster behavior remain to be measured

**Operational concerns inferred from source.** State construction recomputes legacy features; validation and snapshots repeatedly copy tensors; actor target construction repeats critic graph encoding across candidate actions. These are plausible bottlenecks, not measured performance results. Profile before changing correctness checks or claiming GPU speedup.

The 512 MiB replay budget bounds retained estimates, not total process memory. Full checkpoints include replay and are retained at every interval. The study has 80 scheduled checkpoint boundaries per trial, plus best policies, reports, and possible resumed attempts. Storage can grow substantially. GPU numerical reproducibility, dependency installation, Slurm signal forwarding, and checkpoint completion within the warning window remain cluster checks.

### Behaviors worth preserving

The inspected active path keeps hidden parameters and execution banks out of model/replay inputs, uses empirical calibration features, evaluates shared-ancestor dependence with joint scenarios, reconstructs worker-order constraints, and avoids adding planned buffers twice during execution. Terminal replay uses `next_state=None`; TD targets mask bootstrapping. Scratch/pretrained actors and frozen buffers own independent parameter storage. These are important invariants for any later changes.

## 5. Could this be simpler and use fewer files?

Yes. `rl/` and `srl/` currently contain 34 Python files including package markers. A future consolidation could reasonably target about twelve core modules and three entry points, while retaining the existing domain library.

| Proposed responsibility | Consolidation |
|---|---|
| Graphs | Approved-source parsing, fingerprints, splits, manifest persistence |
| Instances | Hidden samplers, observable instances, artifact persistence/loading |
| Features | Actor/full-critic state and batching |
| Environment | Construction, reward wrappers, deterministic rollout |
| Policy | Actor, buffer policies, initialization, inference bundles |
| Matching | Standalone oracle, progress constraint, matching sampling |
| Critic | Whole-matching Q network |
| Learning | Actor and critic update logic |
| Replay | Observable transitions, sampling, retained-byte accounting |
| Trainer | Collection, warmup/cadence, validation and selection |
| Checkpoints | Continuation state and best-policy export |
| Experiments | Shared configuration, paired trials, comparisons and reports |

Three entry points could cover **prepare** (graphs, instances, transfer bundle), **run** (plan, train, construct, evaluate, compare), and **preflight**. These are proposed responsibilities, not existing replacement modules.

The most useful simplifications are extracting reusable functions from legacy experiment/engine scripts, moving `construct_schedule()` into the library so `rl/` does not import an entry-point module, centralizing repeated configuration/reporting utilities, and reducing overlapping wrappers. Keep this guide as the entry point and use component documents for detail.

Preserve the actor checkpoint architecture, legacy feature semantics, prediction-edge order, separate critic representation, hidden-data boundary, reward versions, and persistence guarantees. Fewer files do not automatically mean simpler behavior. Any rewrite should be a new version: current resume/comparison checks hash source files, so editing code during an existing study breaks compatibility. This review does not implement a rewrite.

## 6. What files should be transferred to the cluster?

The practical default is the inventory implemented by [prepare_cluster_bundle.py](../srl/prepare_cluster_bundle.py). It packages required files independently of Git. The inspected tracked-file listing did not include the reviewed SRL files, and `data/` is ignored; a Git-only transfer can omit essential code and artifacts.

### Recommended source bundle

The helper includes `.py`, `.json`, `.sh`, and `.md` files from these directories, excluding `__pycache__`, plus root `requirements*.txt`:

```text
rl/
srl/                    # Includes both configs and all cluster scripts
lib/
gnn_models/
engines/
dataset_generators/
experiments/
cp_models/
tests/
md_files/
requirements*.txt
```

This is a conservative source bundle. The main legacy runtime dependencies are `lib/`, `gnn_models/link_value_prediction.py`, `engines/link_value_train_coaml.py`, `experiments/use_coaml_model_for_sch.py`, and `dataset_generators/occidata_to_schedule.py`. Their import-time dependencies explain packages such as scikit-learn, TensorBoard, pandas, and Plotly in the SRL requirements. CP model sources and tests are useful context; CP Optimizer itself is not used by the current SRL training path.

### Required model and data artifacts

```text
checkpoints/SimpleLinkValuePredictor_Coaml.pth

data/structured_rl/graph_manifest.json
data/structured_rl/stochastic_instances_v2/
    instance_manifest.json
    instances/<instance-id>/
        observable.json
        calibration.npy
        hidden.json

data/occidata/graphs/parsedPSPLib/
data/occidata/graphs/FasterGeneratedGraphs/200_notDummyVertices-80/
data/occidata/graphs/FasterGeneratedGraphs/400_notDummyVertices-80/
```

Copy the complete active instance dataset for the pilot and later study. The helper follows both manifests and includes all referenced artifacts and accepted/duplicate graph files. Keep `hidden.json`: the runner needs its sampler and stream seeds even though the models must not receive them. Separate saved execution banks are unnecessary because the runner regenerates them.

The original graph files are required for provenance verification during loading. Checkpoints and observable JSON alone are insufficient. Preserve all relative paths and exact bytes, including source and graph line endings. An archive produced by the helper also contains `cluster_transfer_manifest.json` for transfer verification.

### Files that need not be copied for a fresh SRL study

- Windows `venv/`, `.idea/`, `.git/`, Python caches, and local logs.
- Historical supervised graph datasets, raw OCCI task/solution collections, and unrelated experiment outputs.
- Previous baseline reports or run directories, unless retaining history or recovering a specific run.

Create the Linux environment using [requirements-srl-torch.txt](../requirements-srl-torch.txt) and [requirements-srl.txt](../requirements-srl.txt), following the [cluster guide](structured_rl_cluster.md). The supplied scripts assume project `/projects/rcpspst/SRL_models`, its `venv/bin/python`, container `/apps/containerCollections/CUDA12/pytorch-NGC-25-01.sif`, partition `RTX8000Nodes`, four CPUs, and one GPU. These are repository settings; this review did not verify the cluster installation.

The intended later sequence is transfer verification, environment/preflight checks, the controlled pilot, validation review and frozen settings, the study, and explicit final test comparison. The submission helper schedules validation comparison, not automatic test evaluation. Full Windows/CPU training checkpoints cannot continue as Linux/CUDA sessions under the current strict loader; start fresh cluster trials and resume in their saved runtime. Best-policy inference bundles support portable device loading.

## 7. Checks to resolve before research conclusions

These are future checks, not work executed for this document:

- Establish the intended constant-critic actor behavior under equal and different candidate/FY noise scales.
- Demonstrate the declared aggregate objective on mixed-size cases and measure sensitivity to reward scenario counts.
- Check buffer-offset interpretation and retain paired joint Right-Shift examples with forks, joins, worker edges, and zero durations.
- Audit recoverable pretraining overlap and add the pending distribution controls before broader generalization claims.
- Inspect feasible completion, actual actor updates, candidate diversity, validation-selected episode, per-size/seed metrics, runtime, and storage in the pilot.
- Exercise GPU preflight and episode-boundary interruption/resume in the intended cluster environment.

This guide and the other documents in `md_files/` were synchronized by static
inspection. Source files, configuration, datasets, and checkpoints were left
unchanged; no project programs, training, tests, or cluster jobs were run.
