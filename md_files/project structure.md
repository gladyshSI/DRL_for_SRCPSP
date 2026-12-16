# Project structure — DRL_for_SRCPSP

Updated: 2026-10-26 (documentation only; no checks rerun).

This document maps the implemented code and pending research work. Start with
[SRL_READMY.md](SRL_READMY.md) for the reading order, study review, and transfer
inventory. Training, resume, paired comparison, and cluster orchestration are
implemented; production pilot and final study results remain pending.

**Markdown location policy:** Save all new Markdown (`.md`) files only in the project-root `md_files/` folder. This includes documentation, plans, usage guides, and experiment reports. Do not create a `docs/` folder or save Markdown reports inside run directories. Existing root Markdown files may remain in place.

## Purpose

Research code for constructing baseline schedules with precedence constraints, identical parallel workers/machines, and uncertain processing durations. A complete baseline is constructed before production; realized execution follows a predetermined Right-Shift policy.

The final research goal is to compare SRL trained from scratch with SRL fine-tuning a GNN pretrained by COAML on uniform duration distributions, for unknown non-uniform laws such as sums of normal and exponential variables. The unchanged pretrained COAML model is the zero-shot baseline. See `structured_rl_plan.md` for the current protocol and explicit assumptions.

The repository includes supervised GNN/COAML engines and constraint programming (IBM CP Optimizer through `docplex`). The SRL foundation includes hidden durations, calibration observations, independent rewards, controlled initialization, paired baselines, critic graphs/batching/Q, bounded replay, actor/critic learning, trainer warmup/validation and episode-boundary checkpoints with exact CPU resume. Cluster preparation and a paired trained-policy comparison runner are implemented and locally checked. The production pilot and comparative learned-policy results remain pending.

## Repository layout

```text
DRL_for_SRCPSP/
├── main.py
├── README.md
├── TODO.md
├── requirements.txt
├── requirements-srl.txt
├── requirements-srl-torch.txt
├── lib/
│   ├── distribution.py
│   ├── graph.py
│   ├── job.py
│   ├── problem.py
│   ├── schedule.py
│   └── test/
│       ├── test_distribution.py
│       ├── test_graph.py
│       ├── test_problem.py
│       ├── test_schedule.py
│       └── lib_usage_example.py
├── cp_models/
│   ├── cp_simple.py
│   ├── cp_stochastic_avg_d_makespan_bound.py
│   ├── cp_stochastic_bounded_buffer_num.py
│   └── cp_test_model.py
├── dataset_generators/
│   ├── random_problems_generator.py
│   ├── cp_problem_solving.py
│   ├── occidata_to_schedule.py
│   ├── solution_to_data.py
│   ├── solution_to_heterogeneous_data.py
│   ├── data_loader.py
│   └── data_loader_hetero.py
├── gnn_models/
│   ├── link_prediction.py
│   ├── link_value_prediction.py
│   └── hetero_gnn_link_predictor.py
├── engines/
│   ├── link_train.py
│   ├── link_value_train.py
│   ├── link_value_train_coaml.py
│   └── hetero_link_train.py
├── experiments/
│   ├── exp_predict_links.py
│   ├── exp_predict_links_values.py
│   ├── exp_predict_links_values_coaml.py
│   ├── exp_hetero_predict_links.py
│   ├── use_model_for_sch.py
│   ├── use_coaml_model_for_sch.py
│   ├── use_hetero_model_for_sch.py
│   └── postprocessing.py
├── srl/
│   ├── construct_srl_schedule.py
│   ├── evaluate_srl_schedule.py
│   ├── evaluate_srl_instance.py
│   ├── compare_srl_baselines.py
│   ├── train_srl.py
│   ├── run_srl_experiment.py
│   ├── cluster_preflight.py
│   ├── prepare_cluster_bundle.py
│   ├── configs/
│   │   ├── cluster_pilot.json
│   │   └── cluster_study.json
│   ├── cluster/
│   │   ├── preflight_srl.sh
│   │   ├── train_srl.sh
│   │   ├── compare_srl.sh
│   │   └── submit_srl.sh
│   ├── prepare_srl_graph_dataset.py
│   └── prepare_srl_instances.py
├── env/
│   ├── environment.py
│   └── state.py
├── rl/
│   ├── actor.py
│   ├── policy_factory.py
│   ├── baselines.py
│   ├── graph_state.py
│   ├── state_batching.py
│   ├── critic.py
│   ├── replay_buffer.py
│   ├── critic_learning.py
│   ├── actor_learning.py
│   ├── trainer.py
│   ├── training_checkpoint.py
│   ├── experiment_config.py
│   ├── policy_comparison.py
│   ├── graph_dataset.py
│   ├── duration_samplers.py
│   ├── stochastic_instances.py
│   ├── instance_dataset.py
│   ├── matching_adapter.py
│   ├── scheduling_env.py
│   ├── rewards.py
│   ├── hidden_reward_env.py
│   └── reward_env.py
├── tests/
│   ├── test_srl_matching.py
│   ├── test_srl_environment.py
│   ├── test_srl_actor.py
│   ├── test_srl_policy_factory.py
│   ├── test_srl_baselines.py
│   ├── test_srl_graph_state.py
│   ├── test_srl_state_batching.py
│   ├── test_srl_critic.py
│   ├── test_srl_replay_buffer.py
│   ├── test_srl_critic_learning.py
│   ├── test_srl_actor_learning.py
│   ├── test_srl_trainer.py
│   ├── test_srl_training_checkpoint.py
│   ├── test_srl_cluster.py
│   ├── test_srl_rewards.py
│   ├── test_srl_hidden_rewards.py
│   ├── test_srl_graph_dataset.py
│   └── test_srl_stochastic_instances.py
├── data/
│   ├── problems/
│   ├── solutions/
│   ├── datasets/
│   ├── datasets_with_length/
│   ├── toy_problems/
│   ├── toy_solutions/
│   ├── toy_datasets/
│   ├── experiments/
│   ├── structured_rl/
│   │   ├── graph_manifest.json
│   │   ├── baselines/
│   │   ├── runs/                        # Created by single-session training
│   │   ├── experiments/                 # Created by executed cluster trials
│   │   ├── transfers/                   # Created by explicit archive packaging
│   │   └── stochastic_instances_v2/
│   └── occidata/
│       ├── graphs/
│       ├── tasks/
│       ├── solutions/
│       ├── datasets/
│       ├── datasets_cropped/
│       ├── datasets_cropped_com_node/
│       ├── datasets_hetero/
│       ├── datasets_hetero_new/
│       ├── outputs/
│       ├── outputs_200_400/
│       ├── outputs_200_400-80/
│       ├── outputs_from400/
│       ├── sol_best_gnn_model/
│       └── sol_best_gnn_model_pproc/
├── checkpoints/
├── run_scalars/
├── md_files/
│   ├── SRL_READMY.md                    # Reading guide, study review, transfer inventory
│   ├── project structure.md
│   ├── structured_rl_plan.md
│   ├── scheduling_env.md
│   ├── structured_rl_actor.md
│   ├── structured_rl_rewards.md
│   ├── structured_rl_graph_dataset.md
│   ├── structured_rl_instances.md
│   ├── structured_rl_baselines.md
│   ├── structured_rl_graph_state.md
│   ├── structured_rl_critic.md
│   ├── structured_rl_replay.md
│   ├── structured_rl_critic_learning.md
│   ├── structured_rl_actor_learning.md
│   ├── structured_rl_training.md
│   ├── structured_rl_checkpoints.md
│   └── structured_rl_cluster.md
├── .idea/
└── venv/
```

Package marker files, Git metadata, caches, and individual data/checkpoint files are omitted.

## Domain library

| File | Main responsibilities |
|---|---|
| `lib/distribution.py` | `Distribution`, `DiscreteDistribution`; finite duration distributions, moments, sampling, convolution, shifts, and maxima. |
| `lib/graph.py` | `PrecedenceGraph`; dependency edges, predecessors/successors, traversal, topological sorting, and serialization. |
| `lib/job.py` | `Job`; job ID, nominal duration, and duration distribution. |
| `lib/problem.py` | `Problem(n_workers, n_jobs, graph, jobs)`; problem serialization and `get_longest_paths()`. |
| `lib/schedule.py` | `Schedule`; ready jobs, worker sequences, planned starts, feasibility, makespan, stochastic metrics, serialization, and plotting. |

Important `Schedule` APIs include `schedule_job()`, `get_candidates()`, `get_scheduled()`, `get_execution_orders()`, `get_first_possible_st_t()`, `get_makespan()`, `calculate_exact_overlap_distributions()`, `calculate_exact_end_time_distributions()`, and `calculate_new_starting_times_after_right_shift()`.

## Data, models, and experiments

- `cp_models/` contains deterministic and scenario-based CP scheduling formulations, including buffer modes and makespan constraints.
- `dataset_generators/` creates random problems, obtains CP/heuristic solutions, imports external OCCI data, converts solutions into graph samples, and constructs train/validation/test loaders.
- `gnn_models/link_prediction.py` defines `SimpleLinkPredictor` for candidate-edge prediction.
- `gnn_models/link_value_prediction.py` defines `SimpleLinkValuePredictor`; its encoder returns node embeddings, and `score_and_value()` returns raw edge utilities and buffer predictions.
- `gnn_models/hetero_gnn_link_predictor.py` defines heterogeneous GNN variants.
- `engines/` contains training losses, optimizers, evaluation metrics, and diagnostics. `link_value_train_coaml.py` implements Hungarian assignment and perturbed Fenchel–Young gradient surrogates.
- `experiments/exp_*.py` are model-training entry points.
- `experiments/use_*_for_sch.py` build schedules using trained models and compare downstream quality.
- `experiments/postprocessing.py` improves existing schedules with CP models and supports solver checkpoints.
- `env/environment.py` contains an early Gymnasium environment with individual worker/job actions. `env/state.py` remains a skeleton with empty methods.
- `rl/matching_adapter.py` wraps the COAML oracle with a nonempty-matching guarantee. `rl/scheduling_env.py` constructs schedules from matchings with optional binary buffers, action validation, and independent feasibility checks. Its construction-only API omits rewards; the finite and hidden reward wrappers supply them.
- `rl/actor.py` supplies a strictly loaded COAML actor and independent frozen buffers. `rl/policy_factory.py` adds seeded fresh scratch actors with the same architecture, a parameter-free zero-buffer control, metadata/state fingerprints, and strict self-contained inference save/load. `construct_srl_schedule.py` accepts either buffer policy through `predict()` and preserves the existing pretrained `main()`.
- `rl/rewards.py` supplies finite-discrete regression functions and independent hidden-scenario validation/evaluation plus `support_independent_reward()`, version `makespan-bounded-mean-delay-v1`. Both paths share joint Right-Shift. `rl/reward_env.py` retains finite-support rewards; `rl/hidden_reward_env.py` rewards hidden draws while constructing from calibration only. Both expose a four-value step interface. `srl/evaluate_srl_schedule.py` runs the finite reference; `srl/evaluate_srl_instance.py` evaluates saved v2 instances through ordinary `main(...)` arguments, defaulting to 32 jobs/four workers and 512 fixed validation scenarios.
- `rl/graph_dataset.py` loads only the three approved precedence collections, validates/normalizes graphs, groups identical normalized edge fingerprints, and assigns deterministic source/size splits. `srl/prepare_srl_graph_dataset.py` creates the provenance manifest through PyCharm-friendly `main(seed, output_path)`.
- `rl/duration_samplers.py` implements hidden nonnegative rounded normal-plus-exponential durations, including zero nominal/realized times. Source/sink retain supplied deterministic durations. `rl/stochastic_instances.py` builds independent empirical observations and hidden sources; `rl/instance_dataset.py` persists/verifies them, and `srl/prepare_srl_instances.py` exposes preparation through ordinary `main(...)` arguments, with `dummy_durations=(0,0)` by default.
- `rl/baselines.py` compares COAML zero-shot and untrained scratch seeds on common validation instances and hidden banks. `srl/compare_srl_baselines.py` runs directly in PyCharm and saves provenance-rich JSON reports under `data/structured_rl/baselines/`; defaults use one 32-job and one 62-job instance, both buffer controls, seed zero, and 512 scenarios.
- `rl/graph_state.py` builds owned legacy-actor/full-critic snapshots with 19 critic features, six edge relations, context, physical mappings, and prediction-edge alignment. `rl/state_batching.py` handles separate index offsets, graph labels, controls, terminal slices, exact unbatching, and score slices retaining gradients. Scheduling and hidden-reward environments expose `graph_state(observed)` without changing reset/step returns. No hidden execution enters these tensors.
- `rl/critic.py` implements a fresh seeded whole-matching Q network with three GATv2 layers, per-worker selected-job/buffer/assignment tokens, pooled state/action representations, context/coverage fractions, one value per graph, and terminal zero. `build_critic()` preserves global RNG streams and loads no pretrained weights. See `structured_rl_critic.md`; TD updates use the separate learner.
- `rl/replay_buffer.py` owns observable CPU transitions, validates controls/successors, enforces FIFO entry/byte limits, samples uniformly and prepares compact successor batches. Version v2 has reload-stable metadata byte estimates. `training_checkpoint.py` persists order, budgets and RNG. See `structured_rl_replay.md` for accounting and terminal semantics.
- `rl/critic_learning.py` adds CriticLearner with independent frozen targets, deterministic next-action/buffer inference, gamma=1 TD targets, Adam/MSE, clipping, Polyak updates and diagnostics. Actor/buffer weights and gradients remain unchanged during critic steps. Orchestration and resume live in separate SRL modules; see `structured_rl_critic_learning.md`.
- `rl/actor_learning.py` adds ActorLearner with separately seeded forward rollout/backward candidate/FY streams, duplicate-preserving matching samples, bounded whole-matching critic scoring, stable softmax targets, independent FY response, graph-mean surrogate/Adam clipping and detached diagnostics. Actor steps preserve critic/buffer weights and existing critic gradients. See `structured_rl_actor_learning.md` for stream roles and RNG rollback; `trainer.py` applies warmup/cadence.
- `rl/trainer.py` supplies verified pools/cache, indexed hidden rewards, exploratory replay/TD/actor training, dual warmup/cadence, fixed validation, best snapshots and diagnostics. `srl/train_srl.py` runs in PyCharm with ordinary `main(...)` arguments, defaulting to 2000 episodes and all five sizes. It now saves/resumes by default; `save_checkpoints=False` keeps in-memory operation. See `structured_rl_training.md`.
- `rl/training_checkpoint.py` writes atomic no-overwrite best/full/report files. Full state includes self-contained models, optimizer moments/gradients/modes, observable replay/order/budgets, counters/history/best state and every RNG stream. Restricted loading checks code/config/software/data provenance and regenerated validation banks before restoring global RNGs. `main(resume_from=...,episodes=M)` runs M additional episodes; outputs default to a new directory under `data/structured_rl/runs/`. See `structured_rl_checkpoints.md`.
- `rl/experiment_config.py` and `srl/run_srl_experiment.py` define paired JSON configurations and task grids, read-only planning, explicit CUDA execution, trial locks, completed-trial records and total-budget checkpoint resume. `rl/policy_comparison.py` evaluates selected trained policies and unchanged COAML with common observations/banks, checked provenance, per-size summaries, seed statistics, topology bootstrap comparisons and runtimes. Test comparison is explicit.
- `srl/cluster_preflight.py`, `srl/prepare_cluster_bundle.py`, `requirements-srl*.txt`, and `srl/cluster/*.sh` provide tiny environment/device checks, byte-preserving transfer including untracked files, pinned dependencies, and the supplied Slurm/Singularity setup at `/projects/rcpspst/SRL_models`. See `structured_rl_cluster.md` for installation, submission and interrupted-task recovery.
- Eighteen `tests/test_srl_*.py` modules contain 305 test-method definitions, counted from source without test discovery or execution. The recorded focused run on 2026-10-26 passed 43 small CPU methods: 18 cluster, nine matching, and 16 policy-factory checks. Recorded Bash syntax, real-config read-only planning, and transfer-inventory checks also passed. The earlier foundation run had 281 passes and six skips (five CUDA cases and Windows symlink creation); it was not repeated during cluster preparation. None of those checks was rerun for this documentation update. Earlier checks cover exact CPU/fresh-process continuation and a reduced 32-job GNN training/state round trip; no production pilot or GPU/Slurm result is claimed.
- `checkpoints/` stores trained model artifacts. The requested SRL initialization is `checkpoints/SimpleLinkValuePredictor_Coaml.pth`.
- `run_scalars/` contains training logs; `data/experiments/` contains experiment outputs.
- `main.py` is a scratch/experimental file, not the main training entry point.
- `README.md` is minimal; `TODO.md` records earlier development tasks.

## Existing workflow

```text
Problem generation / external data
    → CP or heuristic schedules
    → partial-schedule graph examples
    → supervised GNN / COAML training
    → neural schedule construction
    → optional CP postprocessing
    → makespan and stability evaluation
```

The current SRL workflow uses those existing model/domain components:

```text
Approved graphs + calibration → observable scheduling instances
    → scratch or COAML actor + shared frozen/zero buffers
    → matching rollout + independent hidden execution reward
    → replay + critic/actor updates + fixed validation selection
    → saved best policies + paired validation/test comparison
```

`cluster_pilot.json` selects four 200-episode training tasks over sizes 32/62;
each task has eight training and four validation instances. The study template
selects twelve 2,000-episode tasks over all five sizes and full pools. Every
task mixes its configured sizes. Zero-shot COAML is evaluated during comparison,
not trained as another array task. See [the cluster guide](structured_rl_cluster.md).

## Context to preserve in Codex work

- Current COAML actor graphs have 12 node features and six encoder edge attributes. Prediction edges form a complete machine × ready-job graph.
- The supervised graph builder uses `edge_predict_index`; COAML inference uses `edges_eval_index`. Edge order must remain aligned with action and buffer tensors.
- Existing feature builders use truthiness checks for job IDs, giving ID `0` default feature values. Preserve pretrained feature semantics unless a separately validated migration is requested.
- Current COAML inference thresholds buffer predictions at `0.5`, producing binary buffers after machine tails. Supervised buffer targets use offsets from the earliest feasible start; these semantics differ.
- The optional-IDLE assignment oracle can select no real edges. Existing constructive COAML inference forces the highest-scoring singleton in that case.
- The CP bounded-buffer formulation uses a lexicographic makespan/stability objective. Do not assume an arbitrary weighted sum is equivalent.
- Historical overlap-distribution metrics are not established as exact joint scenario-based Right-Shift metrics when predecessor completion times are dependent.
- Historical COAML split membership and pretraining provenance are not available in a discovered manifest. Current SRL graph/instance splits are persisted and verified; they do not establish isolation from historical pretraining. Avoid treating legacy file-level slice splits as independently held-out problem splits.
- Several scripts use `../data/...` and `../checkpoints/...`, typically assuming execution from a script directory. Resolve paths deliberately when adding entry points.
- Legacy schedule tests include Monte Carlo workloads with `10**7` samples. Select checks deliberately.
- Before running any Python toolchain command, consult the available `python-tools` skill and obtain PyCharm's configured interpreter.
- New experiment entry points should run directly in PyCharm, with all settings passed as arguments to `main(...)`.
- SRL entry points live in the top-level `srl/` package, while reusable components remain in `rl/`. Legacy experiment scripts remain in `experiments/`.
- Current graph features inspect declared distribution extrema, moments, and propagated completion estimates. Unknown-law experiments need an actor-visible empirical proxy and a separate hidden execution sampler; passing the true law through `Problem.jobs` would change the research problem.
- Empirical endpoints are observed extrema, not true bounds. Use `evaluate_execution_schedule()` and `support_independent_reward()` for hidden laws. The existing finite `evaluate_schedule()`/`terminal_reward()` still require true declared bounds. Scenario maxima in the independent path are used only for conservative overflow validation, never as reward scales.

## Completed foundation and remaining research work

Matching, construction, actor/frozen-buffer integration, finite and hidden-execution evaluation/rewards, approved graph splits, hidden normal-plus-exponential sampling, empirical observations, instance persistence, and regression tests are implemented. The graph manifest and current stochastic instance index each contain 1720 entries split 1146/230/344. The latter is `data/structured_rl/stochastic_instances_v2/instance_manifest.json`, using zero-duration source/sink and workers `{32:4, 62:5, 122:8, 202:12, 402:15}`. The unused v1 dataset has been deleted; v2 is the active dataset, with obsolete three-worker 32-job instances removed. The current loader requires v2. A saved validation instance has passed pretrained construction and 512-scenario hidden evaluation beyond calibration extrema. This is a tested foundation, not evidence of SRL learning or comparative generalization.

Controlled initialization, buffer controls, inference persistence, paired baselines, critic state/batching/Q, replay, actor/critic learning, trainer, episode-boundary persistence/resume, cluster workflow and trained-policy comparisons are implemented. See `structured_rl_training.md`, `structured_rl_checkpoints.md`, and `structured_rl_cluster.md` alongside the component guides. Next is transfer and cluster preflight/pilot, then the final study with remaining duration controls. No large laptop experiments are needed for transfer preparation. Graph fingerprints compare normalized edge lists, not arbitrary graph isomorphisms.

The working observation assumption is historical samples with family/parameters hidden from both models. The main buffer setting shares a frozen pretrained model; “scratch” therefore refers to the matching actor. A shared zero-buffer control enables a fully unpretrained scratch system. These are explicit assumptions pending clarification, not experiment results.

See [SRL_READMY.md](SRL_READMY.md) for orientation and unresolved review findings,
and [structured_rl_plan.md](structured_rl_plan.md) for the detailed protocol,
implemented interfaces, milestones, and remaining controls. Save further
Markdown only in `md_files/`. Root `README.md` and `TODO.md` are minimal/historical,
not the current SRL tracker.

## CPAIOR Step 01 — Repeated-project protocol

The [CPAIOR project guide](CPAIOR_PROJECT_GUIDE.md) defines the handoff. The
[protocol records](../srl/cpaior/protocol.py) keep public constraints and the
observed prefix distinct from [generator-private data](../srl/cpaior/private.py).
An immutable plan owns its starts, original nominal durations, assignments,
worker queues in execution order, and binary buffers. Its saved planned length
uses the original nominal durations. A release links the current prefix and
the prefix used to build the plan, so the same snapshot can be carried forward.

| Component | Existing interface |
|---|---|
| Graph generation | [`generate_random_problems()`](../dataset_generators/random_problems_generator.py) wraps [`PrecedenceGraph.random_network()`](../lib/graph.py). Step 02 uses the graph method with local RNGs and exports graph-only public records. |
| COAML heads | [`load_pretrained_bundle()`](../rl/actor.py) loads separate assignment and buffer models from [the pretrained checkpoint](../checkpoints/SimpleLinkValuePredictor_Coaml.pth). |
| Features and construction | [`partial_sch_to_cropped_data_with_com_node()`](../experiments/use_coaml_model_for_sch.py) builds the model input. [`construct_schedule()`](../srl/construct_srl_schedule.py) uses [`SchedulingEnv`](../rl/scheduling_env.py) to apply the matching and buffers to a mutable schedule. |
| Structured learning | [`SRLTrainer`](../rl/trainer.py) handles historical episode training. [`ActorLearner`](../rl/actor_learning.py) contains the structured actor update. |
| CP baselines | [`build_model(..., objective="LEX")`](../srl/cplex_scratch_comparison/model.py) accepts a nominal-first scenario bank and minimizes padded sink end, then sampled sink-start delay. [`cplex_simple()`](../cp_models/cp_simple.py) minimizes deterministic sink end. |
| Right-Shift | [`evaluate_execution_schedule()`](../rl/rewards.py) evaluates a complete schedule on supplied duration vectors. The Step 01 tests build the legacy schedule from saved nominal durations, then compare it to the hand-computed fixture. |
| Experiment execution | [`srl.run_srl_experiment`](../srl/run_srl_experiment.py) and [`submit_srl.sh`](../srl/cluster/submit_srl.sh) are existing runner and launcher references for Step 10. |

The [cohort manifest](../srl/configs/cpaior/main.json) expands to one 400-job
graph and four graph–law cases. The graph defaults of 15 workers and start and
end ranges of 3–5 are provisional inputs for Step 02. The manifest emits ten
checkpoints through history 1,023 and specifies 1,000 joint empirical scenarios
per training bank and 1,000,000 true-law scenarios per held-out bank. The final
offline pass uses the held-out banks after all committed plans are locked.
The [manifest API](../srl/cpaior/manifest.py) derives
IDs and seeds from each graph, case, or stream. Expand the cohort by adding
size keys with settings or increasing the count for an existing size.

The [fixture factories](../srl/cpaior/fixtures.py) expose example records via
`to_dict()`. This example shows the public planner inputs, a saved release
before observation 2, and a held-out score record.

```python
import json

from srl.cpaior.fixtures import diamond_fixture, two_worker_fixture

two = two_worker_fixture()
diamond = diamond_fixture()
score = diamond.score(diamond.project, diamond.plan, diamond.bank)
print(json.dumps({
    "project": two.project.to_dict(),
    "prefix": two.prefix.to_dict(),
    "plan": two.base.to_dict(),
    "reference": two.reference.to_dict(),
    "deployment": two.deployment.to_dict(),
    "held_out_bank": diamond.bank.to_dict(),
    "held_out_score": score.to_dict(),
}, indent=2))
```

The two-worker deployment starts with one observation and zero completed
training episodes. Its single buffer can move from before D to before C,
with expected starts given by the two saved plans. The diamond uses two
equally likely scenarios with mean start delays 0 and 2. Its planned length
is 4, giving an expected cost of 5. Scenario counts, observed history, and
synthetic episode counts are independent records. For later `.npy` banks,
store the bank file hash and artifact reference in the metadata. Bank IDs
also cover the purpose and source identity. CP's nominal first row is a
solver input and should be tracked separately from the sampled scenario count.

Run from the project root with the configured Python interpreter.

```text
python -m unittest tests.test_cpaior_protocol -v
```

Verification passed for all eight protocol tests and 18 existing reward tests.
Planning, learning, and scoring in the fixture factories use deterministic
stubs. Score records report complete-plan cost in the original time units.
Step 04 implements dense rewards as the negative change in partial-plan
cost divided by 100. Graph and law generation, production scoring, and commit/reveal
orchestration are later steps. The cluster execution rules in the guide apply
when those steps run experiments.

## CPAIOR Step 02 — Project cohort and workforce

The [cohort exporter](../srl/cpaior/cohort.py) consumes the Step 01 manifest.
It writes public graph records under `public/`, and target means, diagnostics,
and case indexes under `private/`. Generate the default cohort or expand it
from the repository root.

```text
python -m srl.cpaior.cohort --manifest srl/configs/cpaior/main.json --output data/structured_rl/cpaior/cohort
python -m srl.cpaior.cohort --manifest srl/configs/cpaior/expanded.json --output data/structured_rl/cpaior/cohort
python -m unittest tests.test_cpaior_protocol tests.test_cpaior_cohort -v
```

- The default index is `data/structured_rl/cpaior/cohort/private/cohort-268db505743eea0c.json`.
  It links four law cases to `graph-3a5506b84c7c1a02`, with 400 productive jobs,
  zero-duration dummy jobs 0 and 401, 596 precedence edges, and 15 identical workers.
- The expanded index is `data/structured_rl/cpaior/cohort/private/cohort-d100becc4182880e.json`.
  It contains 15 graphs and 60 cases. It reuses the default project's public
  and private files.
- The exporter checked exact normalized topology hashes against the 1,720
  entries in the existing SRL graph manifest. Historical COAML pretraining
  membership is incomplete. For additional development cohorts, pass their
  index paths with repeatable `--development-cohort` arguments.
- The private diagnostics report workload 3,206, critical path 132, maximum
  topological-layer width 61, and workload per worker 213.73 in project units.
  The workload-to-critical-path ratio per worker is 1.62. Layer width is the
  largest group at one topological depth. The pilot should use independent
  development data or small fixtures to freeze workforce, eligibility,
  generation ranges, and target-mean support before final evaluation.

Verification passed for the 12 protocol and cohort tests. Including the SRL
graph-dataset suite gave 25 passes and one Windows symlink skip. The older
`lib.test.test_graph` module still imports the absent `get_subgraph` symbol.
The cohort exports were deterministic data preparation. Pilot and final
experiment jobs follow the guide's cluster rules.

## CPAIOR Step 03 — Hidden duration laws and execution streams

Generate the default four cases with the configured interpreter.

```text
python -m srl.cpaior.streams --manifest srl/configs/cpaior/main.json --cohort data/structured_rl/cpaior/cohort/private/cohort-268db505743eea0c.json --output data/structured_rl/cpaior/streams/private
python -m unittest tests.test_cpaior_protocol tests.test_cpaior_cohort tests.test_cpaior_streams -v
```

The [stream exporter](../srl/cpaior/streams.py) accepts repeatable `--case`
filters and a `--replicate` index. Each private case directory contains
`case.json`, a shared `held-out.json` recipe, and a series manifest and
`.npy` payload for each replicate. The four default physical streams each
contain 1,023 rows including observation 1. The runner reads observation 1
through `PhysicalStream.initial_prefix()` and obtains individual rows
through `observation(index)`. The offline scorer opens `HeldOutBank` and
uses `iter_rows(start, stop, chunk_size)` with zero-based row offsets and
an exclusive stop. Its bank reference hashes the recipe bytes, which bind
the ordered PMFs, seed, sampler version, NumPy version and bank dimensions.
Each default recipe addresses 1,000,000 full rows.

The [law cache](../srl/cpaior/laws.py) contains 40 referenced PMFs, including
18 continuous-law histograms constructed using one million draws each.
The three nonuniform laws share the 80 stable, 200 medium, and 120 uncertain
job labels. All cases report moment diagnostics by those same job groups.
The table gives the means of implemented job means and variances in each
group. Values are in project units and squared project units, respectively.

| Law | Stable mean / variance | Medium mean / variance | Uncertain mean / variance |
|---|---:|---:|---:|
| Uniform | 7.9000 / 2.8917 | 8.0400 / 3.5567 | 8.0500 / 3.1778 |
| Two-point | 8.0338 / 0.1811 | 7.8440 / 2.6944 | 8.0100 / 4.0620 |
| Lognormal | 7.9048 / 0.2856 | 8.0394 / 2.3072 | 8.0497 / 3.8893 |
| Gamma | 7.9032 / 0.2851 | 8.0388 / 2.3103 | 8.0507 / 3.8887 |

The default two-point case has no merged outcomes. Rounding shifts the
average job mean by +0.13375, −0.196, and −0.04 in the stable, medium, and
uncertain groups. The focused tests exercise a separate merged example.

The legacy COAML training entry point reads saved OCCI solutions. An audit
of 960 archived 32- and 62-job uniform task files found centered discrete
uniform half-widths 1, 2, and 3 and unit dummy durations. CPAIOR uses the
later duration-law benchmark's half-widths 1 through 4 and zero dummies.
The exact files used to train the saved checkpoint remain unverified.

All 16 focused tests passed. The four default recipes passed first- and
last-chunk checks at multiple chunk sizes, and the eight physical and
held-out seeds were distinct from the 18 histogram construction seeds.
The export was data preparation. The final offline scorer will consume the
banks under the guide's cluster rules.

## CPAIOR Step 04 — Empirical history, Right-Shift, and dense reward

Initialize [`EmpiricalHistory`](../srl/cpaior/history.py) with the public
project and the revealed prefix. Call `advance(observation)` at each reveal,
including between checkpoints. Its marginals contain sorted support and exact
counts. Only nominal durations are rounded half up. `to_problem()` builds a
fresh legacy problem with the unsmoothed empirical distributions, including
point masses for constant histories. Use the existing COAML feature builder
on that problem. Worker eligibility remains part of the public constraints.

Draw banks with `history.sample_bank(seed=..., scenario_count=..., purpose=...)`.
Each scenario draws an independent history index for every productive job.
Read the scenario count from the manifest for study runs. The bank records
its prefix, PMF hash, seed, purpose, and logical row count. A repeated row
at history 1 is stored once with its full multiplicity.

Use [`score_empirical`, `score_held_out`, and `score_realized`](../srl/cpaior/scoring.py)
with a committed snapshot. They use the original nominal durations and
starts, precedence and worker-order edges, and both dummies in the delay
denominator. The held-out entry point accepts the Step 03 chunk iterator.
Optional callbacks receive scenario costs in bank order and expected delays
by job. Final scoring runs after the chronological runner locks the plans.

Create one `DenseEpisodeReward(project, history, bank)` per training episode.
Call `step(starts_by_job, worker_orders)` after each partial construction
decision and `finish(plan)` on the completed snapshot. The object holds the
same empirical bank and nominal vector for the episode, updates affected
Right-Shift starts after plan edits, and returns the negative change in
cost divided by 100. The rewards sum to the negative complete-plan cost
divided by 100. The score record remains in the original project units.

```text
python -m unittest tests.test_cpaior_protocol tests.test_cpaior_cohort tests.test_cpaior_streams tests.test_cpaior_scoring tests.test_srl_rewards
```

All 41 tests passed. The chain regression costs 4, the diamond costs 5,
and the dense reward test includes a worker-queue edit and the sink's
delay. The streamed scorer matched explicit rows on a small Step 03
recipe. The million-row comparison belongs to the locked final pass.

## CPAIOR Step 05 — Frozen COAML and CP baselines

Use [`FrozenCOAML.build(project, history)` and `build_cp_baseline(...)`](../srl/cpaior/baselines.py)
with the current empirical prefix. Both require the all-eligible identical-worker
contract from Step 02. Frozen COAML refreshes the legacy feature inputs on every
call, uses raw COAML assignment scores, and captures the selected buffer bits
after the strict `> 0.5` decision. Its trace stores checkpoint and weight hashes.
Save the history-1 result as the Frozen reference and attach the score by its
snapshot hash during the locked final pass.

CP-DET calls the [deterministic model builder](../cp_models/cp_simple.py) on
rounded empirical means, minimizes nominal sink end, and exports zero buffers.
CP-LEX calls the [existing teacher](../srl/cplex_scratch_comparison/model.py)
with nominal model slot 0 and 29 sampled empirical-product rows in the
provisional configuration. Its priorities are padded nominal sink end, then
summed sampled sink-start delay. It exports the native queue order and exact
binary modes, with a buffer equality of five times the workforce. A native
queue that fails the common execution validation is recorded as an export
failure. On a failed refresh retain the previous valid snapshot and saved
nominal durations, or use the labelled zero-buffer serial fallback if this
is the first available plan.

The provisional manifest refreshes CP at histories 1, 33, 65, and so on, plus
the horizon. Native solves share a two-thread, 7,200-second elapsed budget
and solver seed 0. Step 09 can reuse `optimization_bank(history, settings,
seed=...)` and its recorded identity. A satisfactory timeout incumbent is
kept, with native status and gap distinct from the common evaluation score.
Step 10 will freeze these settings on development data.

The development traces are in `data/structured_rl/cpaior/baseline_fixture/`.
They include each snapshot, the observed prefix, and the two explicit
development rows. Replay reproduced all three scores. The CP-DET fixture
returned native objective 4 with zero buffers. CP-LEX returned native
objectives (5, 0) with the fixture's one-buffer override. These are fixture
checks. CPU experiment jobs use `24CPUNodes` under the guide.

```text
python -m srl.cpaior.baseline_fixture --output <new-output-directory> --execfile <cpoptimizer>
python -m unittest tests.test_cpaior_baselines tests.test_cpaior_protocol tests.test_cpaior_cohort tests.test_cpaior_streams tests.test_cpaior_scoring -v
```

All 26 tests passed with the configured interpreter and local CP Optimizer.
The final held-out banks remain available for the locked comparison.

## CPAIOR Step 06 — Assignment-only structured RL

Create one [`AssignmentSRL`](../srl/cpaior/assignment_srl.py) per independent
series. Use `train_checkpoint(project, history, episodes, output=...)` at the
manifest checkpoints and `build(project, history)` for greedy release plans.
The learner starts from the pretrained assignment weights and owns a separate
frozen buffer model. It retains both optimizers and the target critic in
memory across the series. Durable resume belongs to the chronological runner.

Every completed synthetic episode uses a prefix-derived empirical reward bank
held fixed during construction. Each transition uses the shared dense scorer
with scale 100. Replay contains only the current trained prefix and is cleared
at the start of the next checkpoint. The critic sums up to five rewards,
bootstraps from the current greedy actor only when the fifth successor exists,
and updates its target by Polyak averaging. The actor samples feasible
matchings with separate rollout, candidate, and Fenchel–Young perturbation
streams and weights candidates by critic value. The manifest caps each
checkpoint at 500 episodes. The provisional warmup requires 20 completed
episodes and 64 critic updates, with four critic updates per episode once
replay has a batch of 16 transitions.

Session reports include prefix and bank IDs, plan hashes, dense returns,
unscaled cost components, and cumulative and local episode counts. The
monitoring bank is fixed within a prefix and shared across methods via
`monitoring_bank(history, manifest)`. It feeds the plot only. The optional
development ranking check compares two greedy completions on the same
reward bank. Actor metrics include candidate Q spread and top preference
weight, plus changes to greedy matchings on the same replay states.

```text
python -m srl.cpaior.assignment_fixture --output <new-output-directory>
python -m unittest tests.test_cpaior_assignment_srl tests.test_cpaior_baselines tests.test_cpaior_scoring tests.test_srl_critic_learning tests.test_srl_actor_learning
```

The fixture export in `data/structured_rl/cpaior/assignment_fixture/` has
two episodes each at histories 1 and 3, their JSON traces, and a monitoring
plot. The combined suite recorded 56 passes and two CUDA skips. The fixture
uses 12 empirical scenarios per bank and reduced warmup. Production training
and pilot timing follow the guide's cluster rules.

## CPAIOR Step 07 — Buffer-only PPO

Create one [`BufferPPO`](../srl/cpaior/buffer_ppo.py) per independent series.
Call `train_checkpoint(project, history, episodes, output=...)` at the manifest
checkpoints and `build(project, history)` for a greedy release. The assignment
model stays frozen and runs on each new construction state. Greedy buffers
use the legacy strict `raw > 0.5` decision. For training, a Bernoulli logit of
`raw - 0.5` is used on each selected matching edge, including the sink when
selected. The trajectory retains the matching mask, executed buffer vector,
joint log probability, conditional value, reward, and terminal flag.

Each checkpoint collects one fresh batch before any optimizer step.
The buffer scorer and a value head over pooled selected-pair embeddings are
updated with gamma-one GAE, a terminal bootstrap of zero, and a clipped ratio
for each joint buffer action. Each synthetic episode uses one fixed empirical
reward bank and the shared dense scorer. The checkpoint report includes
initial ratio error, optimizer and decision counts, approximate KL, clip
fraction, entropy, value loss, phase provenance, and the frozen assignment
fingerprint. Episode and plot costs remain in the original project units.
The empirical monitoring bank is shared with Assignment SRL and used for plots.

```text
python -m srl.cpaior.buffer_fixture --output <new-output-directory>
python -m unittest tests.test_cpaior_buffer_ppo tests.test_cpaior_assignment_srl tests.test_cpaior_scoring tests.test_cpaior_baselines tests.test_srl_actor
```

The fixture under `data/structured_rl/cpaior/buffer_fixture/` exported two
history-1 episodes, ten decisions, six PPO updates, and a monitoring plot.
All initial importance ratios were exactly one. The combined suite recorded
31 passes and one CUDA skip. The fixture used 12 empirical scenarios and two
PPO epochs. Full-scale training and timing follow the guide's cluster rules.

## CPAIOR Step 08 — Joint assignment SRL and buffer PPO

Create one [`JointSRLPPO`](../srl/cpaior/joint_srl_ppo.py) per independent
series. Call `train_checkpoint(project, history, episodes, output=...)` at
the manifest checkpoints and `build(project, history)` for greedy releases.
One episode produces one schedule and one dense reward sequence. At each
decision the assignment sampler selects a matching, PPO samples buffers for
its selected edges, and the environment advances the schedule.

Both behavior policies stay fixed during collection. SRL then runs five-step
TD and actor updates using a frozen copy of the buffer scorer. PPO follows
using the saved states and matchings. Its initial ratios still equal one
because the buffer scorer has stayed fixed and likelihoods are conditional
on the original matchings. SRL replay is cleared at the session boundary.
The `assignment_only` and `buffer_only` modes reproduce the standalone
schedule, seeds, and optimizer updates when the partner is disabled.

The output directory receives a checksummed `history-N.pt` file, a JSON
session trace, and an updated monitoring plot. Restore into a fresh adapter
with `restore_checkpoint(path)`. The checkpoint records both policies,
critic and target, three optimizers, model and RNG state, series provenance,
and the observed prefix at the last completed session. Continue with an
extended public prefix. The trace reports shared episode and decision counts,
per-head updates, extra SRL candidate evaluations, and separate timing for
collection, SRL, PPO, and monitoring.

```text
python -m srl.cpaior.joint_fixture --output <new-output-directory>
python -m unittest tests.test_cpaior_joint tests.test_cpaior_assignment_srl tests.test_cpaior_buffer_ppo tests.test_cpaior_scoring -v
```

The fixture in `data/structured_rl/cpaior/joint_fixture/` saves at history 1,
restores into a fresh learner, and trains again at history 3. Each session
collected two shared episodes and ran two assignment and six PPO updates.
All 16 tests passed. The resumed CPU run matched uninterrupted execution in
sampled actions, plan hashes, counters, weights, optimizer states, and RNGs.
Full-scale resource use and CUDA reproducibility remain for the cluster pilot.

## CPAIOR Step 09 — Fixed-order CP-LEX buffer placement

Use [`build_fixed_order_baseline()`](../srl/cpaior/fixed_order_cp.py) with the
current empirical history and the current greedy Frozen COAML parent on
each CP refresh. It uses the same optimization bank as full CP-LEX.
Reconstruction pins the exact parent buffer bits. Relocation pins only their
sum. Both inherit the teacher's native objectives, recourse, and per-solve
limits and fix each assignment and the full nominal and scenario worker
orders. Each solve reports its own status, incumbent, bounds, gaps, and time.

The padding audit reports precedence or worker-order edges where the original
parent starts cannot accommodate its bits as CP interval padding. The original
snapshot stays available for paired scoring. Deployment prefers an exportable
relocation incumbent, then reconstruction, then the original parent.
Between refreshes pass the previous result to carry its deployed snapshot,
original nominal vector, and parent linkage. `score_variants()` scores
available variants on one supplied development or locked offline bank.

```text
python -m srl.cpaior.fixed_order_fixture --output <new-output-file.json> --execfile <cpoptimizer>
python -m unittest tests.test_cpaior_fixed_order tests.test_cpaior_baselines tests.test_cpaior_scoring tests.test_cplex_scratch_comparison -v
```

The saved trace is `data/structured_rl/cpaior/fixed_order_fixture.json`.
Both CP solves were optimal at native objective pair (4, 2). The relocation
pair matched exhaustive enumeration. Replay reproduced all three paired
development scores, including 4.4167 for the original and 4.5 for both CP
variants. The fixture uses seven empirical optimization rows and one buffer.
All 34 tests passed, including zero and full buffer counts and the existing
native model tests. CPU study experiments use `24CPUNodes`.

## CPAIOR Step 10 — Chronological runner and cluster pilot preparation

The [chronological runner](../srl/cpaior/runner.py) records the pre-training
Frozen reference, checkpoint state and traces, content-addressed plan
snapshots, seven-method commitments, physical observations, and realized
scores. An OS-released lock protects each series. A session publishes its
checkpoint and trace together. A resume restores the last published session
and reuses any saved commitments and observations. At the horizon the runner
saves prospective plans for the separate final offline pass.

```text
python -m srl.cpaior.runner_fixture --output <output-directory> --execfile <cpoptimizer>
python -m srl.cpaior.runner inventory --manifest srl/configs/cpaior/expanded.json
python -m unittest discover -s tests -p "test_cpaior*.py" -v
```

The saved fixture under `data/structured_rl/cpaior/runner_fixture/` completed
eight observations, nine adaptive sessions across histories 1, 3, and 7,
seven paired deployments across seven methods, and one prospective release.
The CP-LEX fallback carried forward between solves. The fixture also passed
a second invocation into the same output directory. All 41 tests passed,
including interruption recovery before training, after session publication,
after plan commitment, and after observation persistence. The expanded
inventory dry run produced 60 cases, seven methods, and ten checkpoints.

The [pilot module](../srl/cpaior/pilot.py) prepares diagnostic G, fixed-prefix
one-plan search, and separate 400-job CPU and CUDA timings on a seeded
development graph. Its forecast covers training, monitoring, inference,
each CP variant, and final bank scoring. The fixed-prefix search includes
the original plan and scores only completed candidates within the time
budget. It reports any overrun and measures selection-bank scoring separately.

```bash
for stage in diagnostic-g one-plan timing-cpu timing-cuda; do
  bash srl/cluster/submit_cpaior.sh --dry-run "$stage" --output "data/structured_rl/cpaior/pilot/$stage.json"
done
```

The launcher dry runs routed the first three stages to `24CPUNodes` and
CUDA timing to `RTX6000Node` with `--gres=gpu:1`. Use `--submit` on the
cluster login node for live jobs. Live submissions and the final lock remain
pending as agreed. After all four reports exist, select the common episode
budget using the measured resource requirements and produce the lock from
those files. The default practical margin is one project time unit.

```bash
python -m srl.cpaior.pilot lock --episodes "$EPISODE_BUDGET" --margin 1 \
  --pilot-file data/structured_rl/cpaior/pilot/diagnostic-g.json \
  --pilot-file data/structured_rl/cpaior/pilot/one-plan.json \
  --pilot-file data/structured_rl/cpaior/pilot/timing-cpu.json \
  --pilot-file data/structured_rl/cpaior/pilot/timing-cuda.json \
  --output data/structured_rl/cpaior/protocol-lock.json
```

The lock records the manifest and checkpoint fingerprints, paired Buffer PPO
versus Frozen contrast, seeds, practical margin, and full case matrix. The
test-split CLI verifies the lock and pilot hashes before opening its physical
stream. Final evaluation bank access belongs to the locked offline pass.

## CPAIOR Step 11 — Final-run reconciliation and offline scoring

The [final-run tool](../srl/cpaior/final_runs.py) derives series from the
protocol lock and reconciles runner journals with Slurm accounting. Before
live submissions, export allocation accounting covering the study attempts.
The command generator skips active and complete series, marks invalid
journals for review, and emits commands for missing or resumable series.
The Slurm comment includes a stable series tag to match jobs that stop
before the runner writes an attempt record.

```bash
python -m srl.cpaior.final_runs commands --runs data/structured_rl/cpaior/final --device cuda
python -m srl.cpaior.final_runs commands --manifest srl/configs/cpaior/expanded.json --runs data/structured_rl/cpaior/final --device cpu
sacct -n -P -X -S "$START_DATE" -o JobIDRaw,JobName,Partition,State,ExitCode,ElapsedRaw,Comment%128 > "$ACCOUNTING"
python -m srl.cpaior.final_runs commands --emit-submit --runs "$RUNS" --device cuda --cohort "$COHORT" --streams "$STREAMS" --protocol-lock "$PROTOCOL_LOCK" --accounting "$ACCOUNTING"
python -m srl.cpaior.final_runs reconcile --runs "$RUNS" --cohort "$COHORT" --protocol-lock "$PROTOCOL_LOCK" --accounting "$ACCOUNTING" --output "$COVERAGE"
python -m srl.cpaior.final_runs freeze --runs "$RUNS" --cohort "$COHORT" --protocol-lock "$PROTOCOL_LOCK" --output "$DEPLOYMENT_LOCK"
```

The default inventory has four series per replicate and learner seed.
Each expects 1,023 observations, 1,022 seven-method deployments, ten
training sessions per adaptive arm, one Frozen pre-training reference,
and one prospective release. Reconciliation verifies observation and
checkpoint indices, learner versions, original nominal vectors, realized
score replay, CP carry-forward, and the exact Frozen parent for fixed-order
results. It retains fallback and timeout flags alongside valid deployments.
The deployment lock binds the scoring-relevant journal and snapshot files.

The [offline scorer](../srl/cpaior/offline.py) verifies the deployment lock
before opening the case bank. It scores each unique plan once per case and
bank, preserving scenario order across plans. Each atomic cache entry
contains a checksummed score and a losslessly compressed cost vector.
The case index links release, reference, and CP control rows to the cached
artifacts. The prospective release has an offline score only. Use
`--max-plans` for bounded scoring attempts. Later attempts verify existing
entries and score the remaining plans.

```bash
CPAIOR_JOB_TAG="cpaior-offline-$CASE" bash srl/cluster/submit_cpaior.sh --submit offline --case "$CASE" --deployment-lock "$DEPLOYMENT_LOCK" --protocol-lock "$PROTOCOL_LOCK" --streams "$STREAMS" --output "$OFFLINE"
python -m srl.cpaior.offline --status --deployment-lock "$DEPLOYMENT_LOCK" --protocol-lock "$PROTOCOL_LOCK" --output "$OFFLINE" --accounting "$ACCOUNTING"
python -m unittest discover -s tests -p "test_cpaior*.py" -v
```

The dry runs emitted four default and 60 expanded series commands. CPU
series and offline scoring routed to `24CPUNodes`, and CUDA series routed to
`RTX6000Node` with one GPU. The saved development journal passed audit with
49 method deployments and seven prospective plans. The local tests covered
partial coverage, timeout and fallback flags, journal and snapshot
tampering, scenario order, and cache resume. Live pilot, protocol lock,
final submissions, and million-row true-law scores remain pending.

## CPAIOR Step 12 — Archive analysis and manuscript

The analysis reads the protocol and deployment locks, journal files,
offline score indexes and pilot reports. It checks the score and plan
hashes, the saved construction nominal vector, the case bank and scenario
order, the next observation index, and the paired keys. It computes
external contrasts from the archived cost vectors. For the empirical
comparison it regenerates the independent monitoring bank from each
archived observation prefix and uses the exact committed plan. A carried
solver plan retains its original starts and nominal durations.

```bash
python -m srl.cpaior.analysis --manifest "$MANIFEST" \
  --protocol-lock "$PROTOCOL_LOCK" --deployment-lock "$DEPLOYMENT_LOCK" \
  --offline "$OFFLINE" --output "$REPORT"
```

Supply `--runs "$RUNS"` to use a copied journal tree and
`--pilot-root "$PILOTS"` to use another directory for the archived pilot
reports. Keep the protocol and deployment lock files byte-for-byte intact.
The command with no arguments reads the default test manifest and standard
archive paths and writes `data/structured_rl/cpaior/analysis`.

`case_statistics.csv` and `cohort_statistics.csv` report the primary
Buffer PPO gain with equal checkpoint and case weights. Stream and learner
replications are averaged inside cases. The primary includes the final
prospective checkpoint. `payoff.csv` uses the actual releases only and
`endpoints.csv` includes censored payback and sustained checkpoint gains.
`fixed_order.csv` preserves each solver variant, its exact parent, and
unavailable attempts. `buffer_ranking.csv` and `one_plan_search.csv`
contain the separate development diagnostics. `summary.json` records
coverage and uncertainty. The episode CSV and PDF inventory retain
their checkpoint-specific monitoring bank IDs and original trace paths.

Figures include checkpoint quality and gains, law-specific trajectories,
empirical and external costs, deployment payoff, harm, payback, solver
coverage and buffer placement. The PDF episode plots use one stable
colour per checkpoint. The paired Monte Carlo error combines contrasts
on each case bank before estimating precision. The size-level graph
bootstrap resamples independent graphs with their laws and paired
comparisons attached. Single-graph summaries omit between-project intervals.

Build and render the two small archive fixtures through the same analysis
command.

```bash
base=data/structured_rl/cpaior/analysis_fixture
python -m srl.cpaior.analysis_fixture --output "$base/single_graph"
python -m srl.cpaior.analysis_fixture --output "$base/multiple_sizes" --expanded
for archive in "$base/single_graph" "$base/multiple_sizes"; do
  python -m srl.cpaior.analysis --manifest "$archive/manifest.json" \
    --protocol-lock "$archive/protocol-lock.json" --deployment-lock "$archive/deployment-lock.json" \
    --offline "$archive/offline" --output "$archive/report"
done
python -m unittest discover -s tests -p "test_cpaior*.py" -v
```

The fixture archives use small scripted plans and explicit duration
rows. The law labels exercise case grouping. Their results are development
data for verifying the report. The single-graph fixture verified all four
cases. The expanded fixture verified 12 cases across two sizes and three
graphs, with two independent streams per case. The 49 CPAIOR tests passed.

The English manuscript targets eight pages of main text plus references.
Build from the analysis output directory so it finds the generated figures
and `results.tex`. `claims.json` links numerical statements to CSV row IDs,
source locks, and archived inputs. [LaTeX source](cpaior_manuscript.tex)

```bash
repo=$(pwd)
report="$repo/data/structured_rl/cpaior/analysis"
cd "$report"
latexmk -pdf -interaction=nonstopmode -halt-on-error "$repo/md_files/cpaior_manuscript.tex"
pdfinfo cpaior_manuscript.pdf
```

The test-cohort report currently marks all four archives pending. The
manuscript records the design and pending evidence. A cluster pilot,
the final locks, and the held-out case archives are needed for study
results. The local environment has no LaTeX engine, so the compiled
manuscript and its page count are unverified.

### Duration distribution error and held-out objective

Pass `--streams` with the prepared private streams archive to add the
distribution diagnostic. The analysis replays locked physical observations
in arrival order. At history \(h\) it finds each productive job's maximum
absolute difference between empirical and cached true probabilities, then
averages those maxima across productive jobs. An outcome absent from either
distribution has probability zero there. The dummy jobs are excluded.

```bash
python -m srl.cpaior.analysis --manifest "$MANIFEST" \
  --protocol-lock "$PROTOCOL_LOCK" --deployment-lock "$DEPLOYMENT_LOCK" \
  --offline "$OFFLINE" --streams "$STREAMS" --output "$REPORT"
```

| Output | Contents |
| --- | --- |
| `distribution_distance.csv` | One row per case, physical stream and `history`. `distance` records the mean job gap with the `prefix_id`, `pmf_hash`, recipe path and observation path. |
| `objective_vs_distance.csv` | One row per paired objective score. Adds the method, learner seed, release kind, phase, saved plan hash, construction prefix, committed length, `external_cost`, bank ID and offline index path. |
| `distribution_distance.pdf` | Distance against observation count, with one trajectory per physical stream. |
| `objective_vs_distance.pdf` | Held-out objective against observation count and distance on the same page. Points follow observation order, and markers identify the pre-training reference, checkpoints and prospective plan. |

The objective uses the archived held-out score of the exact committed plan.
At a carried release its distance comes from the current observation prefix.
Distances can be exported from the locked journals and matching true PMFs
while held-out scoring is pending. At that stage the production diagnostic
verifies the physical stream descriptors against the locked runs.
The `distribution_distance` section of `summary.json` records the coverage
and any recipe or score mismatch independently for each case.

The small development fixture can be built with cached PMFs and rendered via
the same analysis command.

```bash
archive=data/structured_rl/cpaior/distribution_distance_fixture
python -m srl.cpaior.analysis_fixture --with-distributions --output "$archive"
python -m srl.cpaior.analysis --manifest "$archive/manifest.json" \
  --protocol-lock "$archive/protocol-lock.json" --deployment-lock "$archive/deployment-lock.json" \
  --offline "$archive/offline" --streams "$archive/streams" --output "$archive/report"
```
