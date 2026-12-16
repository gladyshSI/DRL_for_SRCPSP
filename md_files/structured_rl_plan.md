# Structured RL under unknown duration distributions

**Updated:** 2026-10-26. This is the current research and implementation plan. It supersedes the earlier uniform-only experiment plan.

Start with [SRL_READMY.md](SRL_READMY.md) for the reading order, static study
review, and transfer inventory. This documentation synchronization used source
and manifest inspection only; no programs, tests, or cluster jobs were run.
Verification results below are recorded history, not new results from this update.

**Markdown location policy:** Save every new Markdown plan, guide, and experiment report only in the project-root md_files/ folder. Checkpoints, manifests, logs, and non-Markdown results belong in their configured data/run directories. Do not create docs/.

## 1. Final research goal

Compare SRL performance and learning efficiency on unknown, non-uniform duration laws, particularly sums of normal and exponential random variables:

1. **COAML zero-shot:** the existing GNN pretrained with COAML on uniform distributions, without SRL adaptation.
2. **SRL from scratch:** randomly initialize the matching actor's entire encoder and scoring head, then learn using target-distribution scenarios and rewards.
3. **COAML → SRL:** initialize the same architecture from the uniform-COAML checkpoint, then fine-tune it using the same target-distribution SRL protocol.

The question is whether uniform-distribution pretraining improves final schedule quality, sample efficiency, or runtime under different duration laws. SRL target training does not require supervised COAML labels.

Construct the complete baseline before production. Realized execution uses fixed Right-Shift, preserving precedence and worker sequences. Keep planned makespan lexicographically ahead of expected start-time stability. Retain stability optimization under a common makespan cap as a separate secondary study.

**Required precedence sources:** for every training, validation, and test instance, load precedence constraints exclusively from graph files in these project-relative folders:

- `data/occidata/graphs/parsedPSPLib`
- `data/occidata/graphs/FasterGeneratedGraphs/200_notDummyVertices-80`
- `data/occidata/graphs/FasterGeneratedGraphs/400_notDummyVertices-80`

Do not generate new precedence DAGs or take them from other locations. New duration laws, calibration observations, execution scenarios, and worker-count variants may be attached to these existing graphs without changing their precedence constraints. This user-specified restriction overrides the earlier synthetic-graph proposal.

### Explicit working assumptions

These defaults are assumptions pending user clarification:

- **Unknown law:** finite historical/calibration samples are available, but neither actor nor critic receives the true family, parameters, density/PMF, true support, or future execution scenarios. This is sample-based uncertainty, not zero duration information.
- **Main buffer control:** every arm uses the same independent frozen pretrained binary-buffer model. This isolates matching-actor initialization. Label the random arm **scratch actor with shared pretrained buffers**, not an entirely unpretrained system.
- **Fully scratch control:** repeat the comparison with zero buffers for every arm. This permits a scratch system without pretrained components and measures dependence on transferred buffers. Learning buffers is a separate future study.
- Initially sample independent durations across jobs. Right-Shift still creates dependent downstream starts; preserve these dependencies within each scenario.

If the scheduler should receive only nominal durations, revise the empirical-feature design below. If analytic distributions are available to it, describe that as distribution shift rather than sample-only unknown-law learning.

## 2. Implemented foundation and actual status

| Component | Implemented behavior | Remaining limitation |
|---|---|---|
| rl/graph_dataset.py and srl/prepare_srl_graph_dataset.py | Approved-source graph parsing, reversible ID normalization, provenance hashes, duplicate groups, reproducible stratified splits, and manifest generation/reloading. | Graph-only index; duration/calibration attachment lives in the instance layer. Fingerprints are not arbitrary graph-isomorphism canonicalization. |
| rl/duration_samplers.py, rl/stochastic_instances.py, rl/instance_dataset.py, srl/prepare_srl_instances.py | Nonnegative hidden normal-plus-exponential sampling, zero/configurable source/sink durations, independent empirical calibration, user-configured workers, inherited graph splits, and verified separate observable/hidden artifacts. | Uniform/lognormal controls and production SRL training runs are absent. |
| rl/matching_adapter.py | Progress-constrained maximum-score matching, reusing the COAML oracle; output preserves edge order. | Per-graph decoding/sampling orchestration lives in the learning modules. |
| rl/scheduling_env.py | Source initialization, legacy actor graphs, validated matching transitions, binary buffers, feasibility and full-job completion checks; accepts observed.problem and individual zero durations. | All-zero nominal horizons fail legacy feature normalization. Hidden execution/rewards use a separate wrapper. |
| rl/actor.py and rl/policy_factory.py | Strict COAML loading, differentiable actor scores, reproducible fresh scratch initialization from the same config, independent frozen/zero buffers, and restricted self-contained inference save/load with provenance. | Actor learning and full training checkpoints live in separate SRL modules. |
| rl/graph_state.py and rl/state_batching.py | Owned observable actor/full-critic snapshots, 19 critic features, six relation types, physical mappings, aligned pairs, explicit independent batch offsets, controls, terminal handling, and exact unbatching. Environment graph_state() helpers retain existing reset/step APIs. | Actor consistency validation recomputes legacy features. |
| rl/critic.py | Fresh seeded whole-matching Q network: three GATv2 layers, worker/job/buffer/assignment tokens, state/action pooling, six context features and two assignment-coverage fractions. One Q per graph, detached controls, terminal zero, no pretrained weights. | Full batch validation reconstructs states on each forward pass. Critic learning uses the separate critic_learning.py module. |
| rl/replay_buffer.py | Owned observable CPU transitions, validated controls/successors, terminal next_state=None, FIFO entry/byte limits, isolated uniform sampling and compact successor batches. Version v2 makes metadata byte estimates reproducible across reconstruction. | Persistence is supplied by training_checkpoint.py. Byte budget covers retained estimates, not process RSS or temporary copies/batches. |
| rl/critic_learning.py | Independent frozen target, RNG-preserving copy, graph-local deterministic next-action decoding with frozen/zero buffers, gamma=1 terminal-safe targets, Adam/MSE critic-only steps, finite-gradient clipping, Polyak updates, and detached scalar diagnostics. | Orchestration/checkpointing live in separate modules; comparative learning results remain pending. |
| rl/actor_learning.py | Three isolated Gaussian matching streams; forward rollout sampling; graph-local backward candidates with duplicate multiplicities; chunked read-only whole-action Q scores; stable softmax targets; independent FY response; actor-only Adam surrogate updates, clipping, diagnostics and pre-step failure RNG rollback. | Warmup/cadence and checkpointing live in separate modules; comparative learning results remain pending. |
| rl/trainer.py and srl/train_srl.py | Verified pools/cache, indexed hidden rewards, exploratory replay/TD/actor training, dual warmup/cadence, fixed validation and best actor selection. PyCharm main() now saves periodic/final checkpoints, best bundles and JSON reports, and supports resume_from. | No production pilot or comparative learning result yet. Exact continuation requires matching saved execution settings. |
| rl/training_checkpoint.py | Restricted primitive/tensor serialization, atomic no-overwrite writes, self-contained models, optimizers/gradients/modes, replay order/budgets/RNG, counters/history/best state and all RNG streams; verified dataset/code/config provenance and regenerated validation banks; RunCheckpoints integration. | CPU equality is verified, including a fresh Python process. GPU numerical equality and cross-version migrations are not established. |
| srl/construct_srl_schedule.py | Complete rollout with a trainable actor and pretrained or zero buffer policy; PyCharm-friendly main(checkpoint, problem, device) retains its pretrained demo. | No learning in construction. |
| rl/rewards.py | Finite-support regression functions plus validate_execution_scenarios(), evaluate_execution_schedule(), and versioned support_independent_reward(); shared chunked joint Right-Shift and zero-duration support. | Conservative int64 overflow guard; Monte Carlo estimates and nonlinear reward bias remain. |
| rl/reward_env.py and rl/hidden_reward_env.py | Finite-support wrapper retained; HiddenRewardSchedulingEnv constructs from calibration only and rewards independent hidden banks, with fresh automatic reward draws, fixed validation/test defaults, and explicit indices for pairing/resume. | Automatic counters are local to the environment; trainer checkpoints persist their separate explicit reward draw indices. |
| srl/evaluate_srl_schedule.py | PyCharm-friendly main() prints and returns metrics/reward; settings are function arguments. | Single pretrained finite-discrete problem evaluation. |
| srl/evaluate_srl_instance.py | PyCharm-friendly hidden evaluation of saved v2 instances; defaults to a 32-job/four-worker validation instance with 512 fixed scenarios; reports reward version and stream/index. | Single pretrained evaluation; paired initialization comparisons use compare_srl_baselines.py. |
| rl/baselines.py and srl/compare_srl_baselines.py | Paired validation runner for COAML zero-shot and untrained scratch seeds, both buffer controls, common observations/banks, separate runtimes, provenance, JSON reports and paired metrics. | Initialization checks only; no trained scratch/fine-tuned SRL or tuning/test comparison. |
| rl/experiment_config.py and srl/run_srl_experiment.py | Versioned pilot/study configs, matched scratch/COAML task grids, read-only default, explicit CUDA execution, total-budget resume, duplicate-task locks, boundary interruption handling and completed-trial records. | Actual GPU/Slurm/container behavior and pilot budgets need cluster verification. |
| rl/policy_comparison.py | Evaluates validation-selected trained scratch/COAML-to-SRL policies and unchanged COAML on paired banks; verifies data/settings/policy/report/core-code provenance and shared buffers; records per-size metrics, learning curves, runtime, seed summaries and topology-grouped bootstrap comparisons. | No production comparative result yet. Test evaluation is explicit and follows frozen settings. |
| srl/cluster_preflight.py, srl/prepare_cluster_bundle.py and srl/cluster/*.sh | Tiny device/import/oracle check, byte-preserving transfer independent of Git, pinned SRL dependencies, and Slurm/Singularity preflight → array → validation comparison using the supplied cluster paths/resources. | Transfer, fresh Linux dependency installation and real cluster submission are deferred to the user. See structured_rl_cluster.md. |
| Focused tests | Matching: 9; environment: 12; actor: 15; finite rewards: 18; graph datasets: 14; stochastic instances: 24; hidden rewards: 24; policy factory: 16; baselines: 7; graph state: 13; state batching: 10; critic: 17; replay: 24; critic learning: 21; actor learning: 24; trainer: 19; checkpoints: 20; cluster workflow: 18. | Production pilot and final research comparisons remain pending. |

**Last recorded focused verification (2026-10-26):** 43 CPU methods passed: 18 cluster-workflow cases, nine matching cases and 16 policy-factory cases. Those checks used temporary eight-job fixtures and a tiny GNN, covering interrupted/total-budget resume, final validation without extra episodes, paired best-policy comparison, provenance rejection, safe defaults, transfer bytes and tiny preflight. Recorded Bash syntax, real pilot/study read-only planning, and transfer-inventory checks also passed. They were not rerun for this documentation update. No production training, GPU experiment, dependency installation or cluster submission was performed for this update.

**Earlier foundation verification:** 287 tests discovered, 281 passed, six skipped (five CUDA cases and Windows symlink creation); this larger suite was not repeated during cluster preparation. Twenty checkpoint cases cover exact CPU continuation for scratch/pretrained-buffer and COAML/zero-buffer sessions, fresh-process resume, model/optimizer/gradient/mode and replay/RNG restoration, source-independent best/full loading, strict config/data/code/counter/bank checks, failed-load RNG isolation, primitive-only restricted serialization, atomic/no-overwrite behavior, and PyCharm periodic/final saving/resume. Replay v2 removes Python object identity/allocation effects from metadata byte estimates, preserving byte totals and eviction decisions on reload. An earlier real 32-job GNN check completes a training episode and round-trips its full learned state under reduced integration budgets. Learned artifacts used by tests are temporary; no production SRL pilot or comparative adaptation result is claimed.

The artifact is checkpoints/SimpleLinkValuePredictor_Coaml.pth. Previous loading verified GATv2Conv with in_dim=12, edge_dim=6, hid_dim=240, out_dim=120, num_layers=8, heads=6. It remains unchanged. The user identifies pretraining as COAML on uniform distributions; historical training split membership and feature provenance have not been reconstructed from a manifest.

**Still absent:** an executed controlled pilot, uniform/held-out-family data controls, and final trained-model research results. The trained-policy comparison runner and cluster workflow are implemented and checked with tiny CPU fixtures. Test-only training does not establish comparative learning performance. Historical initialization reports remain untrained-scratch/zero-shot results; original dataset/checkpoint files are unchanged.

**Current source inventory:** the eighteen SRL test modules contain 305
test-method definitions. This is a static count, not a fresh test discovery or
execution result; the 287-method foundation run predates the 18 cluster cases.

### Open interpretation questions from the static review

- Backward/FY noise defaults are 0.2/0.1, so a constant critic need not give a
  zero actor direction in expectation. Clarify the intended regularization and
  assess it in the pilot; defaults have not been changed.
- Normalized sampled training reward and unnormalized aggregate makespan
  selection weight problems differently. The nonlinear delay transform also
  has finite-bank effects; preserve raw metric and budget reporting.
- Frozen binary machine-tail buffers retain legacy semantics rather than the
  supervised earliest-feasible-start offset target. Buffer learning is not part
  of the implemented adaptation.
- Topology bootstrap intervals are conditional on the trained seed ensemble.
  Pretraining split isolation, broader family generalization, and actual GPU
  behavior remain unestablished.

See [the review](SRL_READMY.md) for evidence and possible simplification. These
are unresolved study questions and a proposed future refactor, not implemented
algorithm changes or new experimental findings.

## 3. Implemented boundary: observables versus hidden execution law

The legacy actor builder reads minima, maxima, means, and propagated completion distributions from Problem.jobs. Passing the true target law there leaks information. A finite normal/exponential approximation also does not establish support for an unbounded execution law.

The implemented scheduling-instance layer provides:

- Precedence loaded only from the three approved graph folders, plus workers and fixed nominal durations for baseline feasibility/makespan.
- A calibration bank, initially **64 historical observations per productive job**.
- An **actor-visible empirical Problem** with probabilities equal to observed frequencies, retaining the nominal durations. Observed extrema are not true support bounds.
- A separate **hidden execution sampler** and scenario streams owned by the experiment/evaluator. No latent family/profile parameters enter actor graphs, critic inputs, or replay observations.

Use the empirical problem for legacy actor features and frozen buffers. Preserve 12 node features, six edge attributes, current job-0 feature behavior, and exact prediction-edge alignment. Legacy marginal propagation remains a feature approximation; rewards and stochastic reports use joint scenarios.

Calibration, training-reward, validation, and test realizations are independent draws. Every comparison arm receives the same calibration observations and paired evaluation banks. Calibration is fixed before baseline construction; no test realization is revealed during construction.

True durations may exceed empirical maxima. evaluate_execution_schedule() now accepts them without support-membership rejection, histogram clipping, or reconstructing features from evaluation samples. It validates shape, job indexing, nonnegative integer durations, feasibility, and arithmetic overflow without reading marginal distributions. The existing bounded evaluator remains a regression reference. Scenario maxima are used only for a conservative overflow check, never as reward scales or true support bounds.

### Target-law sampler

Use local RNG samplers returning integer arrays shaped [R, n_jobs]. Do not force the hidden law into the legacy finite distribution helpers.

For the initial normal-plus-exponential family:

\[
Z_j\sim\mathcal N(0,1),\quad E_j\sim\operatorname{Exp}(1),\quad
X_j=p_j+\sigma_jZ_j+\beta_j(E_j-1),\qquad
\xi_j=\max\{0,\lfloor X_j+\tfrac12\rfloor\}.
\]

Draw independently across jobs/scenarios. The latent variable is a shifted sum of normal and exponential terms. Lower bounding at zero and integer rounding make productive processing times valid; **there is no upper truncation**. Source and sink retain their supplied deterministic nominal durations, defaulting to zero via dummy_durations=(0,0). Productive jobs may also have nominal or realized duration zero. Zero-nominal jobs have zero scales and remain zero. The transform can change the mean; nominal p_j is not claimed to equal the transformed expectation.

Initial scale coefficients: sigma_j=a*p_j with a in {0.1, 0.2, 0.3}, beta_j=b*p_j with b in {0.1, 0.3, 0.5}. These formulas also apply at p_j=0 without division. Store profiles/seeds for reproducibility but hide them from learned observations. Report realized means, variances, and tail quantiles. Explicitly reject nonfinite/out-of-int64 draws rather than silently capping tails.

This normal-plus-exponential sampler and empirical observation builder are implemented. One ratio pair scales all productive jobs of an instance. The current dataset is data/structured_rl/stochastic_instances_v2/instance_manifest.json, with observable.json, calibration.npy, and experiment-only hidden.json stored separately per instance. Reload verifies hashes, graph provenance/split, and exact seeded reconstruction. The current loader requires v2; the unused positive-only v1 dataset has been deleted. See structured_rl_instances.md for APIs and the policy/runner boundary.

Keep finite nonnegative uniform laws as an in-distribution control. Use nonnegative rounded lognormal durations as an initial separately held-out family, retaining zero-nominal jobs and endpoint durations. A finite benchmark of families does not establish generalization to every unknown law.

## 4. Reward and stochastic metrics

With planned starts s_j, scenario durations xi_j, and precedence plus consecutive-worker predecessors:

\[
s_j^{(k)}=\max\left(s_j,\max_{i\in\operatorname{Pred}_S(j)}
\{s_i^{(k)}+\xi_i^{(k)}\}\right),\qquad
\widehat L(S)=\frac1R\sum_{k=1}^{R}\sum_{j=0}^{n-1}(s_j^{(k)}-s_j).
\]

Reuse each duration draw on every path in that scenario. Include source/sink, prohibit left shifts, and do not add buffers again: they are already in planned starts. Planned Cmax=max_j(s_j+p_j) remains primary.

### Implemented finite-support reward

The current code computes

\[
D=\sum_j\max(0,d_j^{\max}-p_j),\quad U=nD,\quad H=\sum_jp_j+n,\qquad
r_T=-\frac{C_{\max}+\tfrac12\widehat L/(U+1)}{H}.
\]

This is implemented/tested only when the declared finite supports contain execution durations. A calibration maximum, histogram endpoint, or largest test draw is **not** a true upper bound for an unknown unbounded law.

### Implemented unknown/unbounded-law reward

Preserve makespan priority without a duration maximum:

\[
H=\sum_jp_j+n,\qquad A=nH>0,\qquad
z(S)=\frac{\widehat L(S)}{A+\widehat L(S)},\qquad
r_t=\begin{cases}
0,&t<T,\\[2pt]
-\dfrac{C_{\max}(S)+\tfrac12z(S)}{H},&t=T.
\end{cases}
\]

A and H depend only on the nominal problem and stay fixed. Transform **after** averaging total delay, not separately in each scenario. For finite sampled delay, 0≤z<1: a one-unit integer planned-makespan reduction dominates stability changes; equal makespans rank by the same mean total delay. This schedule-level ordering does not guarantee lexicographic optimality of a learned expected-return policy.

The stability ordering applies to a fixed estimated delay/bank. With fresh finite banks, in general E[Lhat/(A+Lhat)] differs from E[Lhat]/(A+E[Lhat]); maximizing expected sampled reward can therefore introduce a finite-sample preference that differs from minimizing true expected delay even at equal makespan. Report raw paired mean delays and sensitivity to scenario count, and use raw normalized delay for validation tie-breaking.

support_independent_reward() implements this formula, with SUPPORT_INDEPENDENT_REWARD_VERSION="makespan-bounded-mean-delay-v1". HiddenRewardSchedulingEnv returns zero intermediate rewards and a terminal evaluation/version/stream/index. It accepts observed/source pairs, validates instance IDs and nominal columns, owns the bank, and never includes hidden fields in actor graphs. Automatic reward draws advance per instance; validation/test reuse draw index zero by default. The trainer uses explicit per-instance draw indices for pairing and persists them for resume; failed resets preserve episode/counter state. See structured_rl_rewards.md for APIs and the external-bank option.

The trainer, policy bundles, and full checkpoints record this reward version. Use the same reward for every arm in the target-law study, including future finite controls, to avoid a reward-definition confound. Retain gamma=1, no clipping, and no adaptive per-batch normalization. Report raw delays because the bounded secondary signal can be weak. Floating-point rounding limits exact unit makespan comparisons at extremely large times.

### Secondary makespan-cap experiment — not implemented

Fix B to zero-shot COAML planned makespan under the same observed features and buffer setting, shared by both SRL arms:

\[
r_T=\begin{cases}
-z(S),&C_{\max}(S)\le B,\\
-\left(1+\dfrac{C_{\max}(S)-B}{H}\right),&C_{\max}(S)>B.
\end{cases}
\]

The local decoder does not enforce this global cap. Report raw violations. If reference fallback is used, report raw actor and fallback schedules separately. Do not give each arm a different cap.

Report planned makespan, mean total/per-job start delay, max_j E[delay_j], E[max_j delay_j], worst sampled delay, feasible fraction, runtime, and raw reward. Historical marginal-overlap metrics remain labeled diagnostics.

## 5. Datasets and fair comparison

### Separate two questions

- **Main target-family adaptation:** both SRL arms train on normal-plus-exponential instances, then evaluate on unseen topologies and held-out profiles in that family. COAML zero-shot receives no SRL updates.
- **Secondary held-out-family generalization:** freeze learned weights and evaluate a family never used for training or model selection. Allowed independent calibration observations still apply. Adapting on the test family is not zero-shot family generalization.

### Source-backed precedence inventory and split manifest

Import existing precedence files exclusively from the three approved folders above. The inventory inspected on 2026-10-19 contains 1560 files in parsedPSPLib and 80 files in each FasterGeneratedGraphs folder, before parsing/validation/deduplication. Example filenames are graph_122_0.txt, graph_202_0.txt, and graph_402_0.txt; determine actual job counts by parsing rather than assuming folder numbers include dummy jobs.

This replaces the earlier proposal for 900 newly generated DAGs, artificial density families, and fixed small-instance strata. Stratify eligible graphs by source folder and parsed job count, including the 202- and 402-job inputs. Use reproducible split proportions 600:120:180 (two-thirds training, two-fifteenths validation, one-fifth test), with integer rounding recorded in the manifest. Final counts depend on the validated, deduplicated inventory; do not manufacture extra graphs to meet a quota. Record worker-count configurations consistently for every comparison arm. Productive nominal durations default to 5..10 but may include zero through nominal_range; source/sink default to zero and are configurable through dummy_durations.

Preserve all file-provided precedence constraints. Do not synthesize, rewire, densify, or add source/sink connections to repair an input. Validate parsing, job IDs, acyclicity, and compatibility with the source/sink scheduling convention; explicitly exclude unsupported files with a recorded reason. Any node-ID normalization must preserve the original graph through a recorded one-to-one mapping.

Split by precedence-graph fingerprint before attaching duration-law, worker-count, calibration, or scenario variants. Duplicate graphs from different filenames/folders and every variant of the same graph must remain in the same split. Use local RNGs only for split assignment and stochastic data, not for precedence generation. Persist each original relative path, source folder, file content hash, parsed graph fingerprint/job count, normalization map if any, split, and exclusion reason. Reject graph sources outside the allowlist; never silently fall back to random generation or another dataset.

This graph-only step is implemented. The default seed is 20261019 and rounding uses largest remainders per representative source-folder/job-count stratum. The saved manifest has 1720 unique groups split 1146/230/344, with sizes 32, 62, 122, 202, and 402 (including source/sink). Current fingerprints hash sorted normalized directed edges, not a general graph-isomorphism canonicalization under arbitrary productive-job permutations. See structured_rl_graph_dataset.md for APIs and no-overwrite behavior. The v2 dataset uses the user-specified workers {32:4, 62:5, 122:8, 202:12, 402:15}. Apply this mapping consistently to training, validation, test, and all comparison arms.

Target normal-plus-exponential attachment is implemented: ratio pair (0.2,0.3) is reserved for validation, (0.3,0.5) for test, and training selects only from the other seven pairs. Uniform controls and the extra held-out lognormal family remain pending. Keep those test-family variants inaccessible during tuning. Uniform widths will start in 1..4. Report nominal/observed/realized moments; do not claim pure shape effects or exact moment matching without controlling severity.

Persist the approved graph provenance together with nominal durations, worker counts, hidden law/profile metadata, calibration/scenario seeds, and split membership. Keep latent metadata outside learned observations. Check known legacy duplicates where possible; these approved graph collections may overlap COAML pretraining, and the absent historical manifest limits any claim that an SRL-held-out graph was also unseen during pretraining. Distinguish SRL split isolation from historical pretraining overlap in reports.

Scenarios: 64 fresh per training episode, 512 fixed validation, 4096 fixed test; process chunks of 256. These Monte Carlo budgets do not establish exact expectations. Separate streams cover instances, profiles, calibration, reward sampling, replay, forward noise, backward candidates, and FY samples.

### Initialization, budgets, and selection

- Same actor architecture/configuration in all arms. Scratch randomizes every encoder/scoring parameter; fine-tuning loads all actor weights. Both critics initialize fresh with paired seeds. Never transfer a fine-tuned critic or replay to the scratch arm.
- Same calibration data, shared frozen buffers or shared zero-buffer control, decoder, target laws, problem order, scenario budgets, validation protocol, and compute accounting.
- Start with 2000 training episodes per SRL run. Plot learning against episodes, transitions, sampled duration counts, and wall time. Report update counts because matching cardinality changes episode lengths.
- Train seeds 0,1,2. Start with common defaults below; allow equal-budget validation tuning of actor LR over {1e-5,1e-4,1e-3} for each arm. Do not tune on test results.
- Require complete feasible validation schedules; minimize total validation planned makespan, then mean normalized delay L/(nH). Capped selection requires no raw validation cap violations, then lower stability; retain zero-shot reference initially.
- Freeze settings before paired test. Report wins/ties/losses, seed variation, confidence intervals over topology groups, learning curves, and construction/evaluation/training time separately. Do not select on AUC/AP, TD loss alone, or the FY surrogate.

## 6. SRL architecture and remaining work

### State and initialization interfaces

Factories/config are implemented in rl/policy_factory.py. build_policy() accepts init_mode="scratch" or "coaml", buffer_mode="pretrained" or "zero", seed, checkpoint_path, and device. Both modes use the source checkpoint architecture. Scratch creates all encoder/head layers fresh using default initializers; no source actor weights are transferred. Global Python/NumPy/CPU RNG states are preserved and CUDA is not reseeded. Actors/buffers have independent storage. Frozen buffer copies share original weights across all arms; zero buffers have no model parameters. Metadata, versions, source hashes and seeds are recorded.

save_policy()/load_policy() provide strict self-contained inference persistence (structured-policy-v1), including frozen-buffer state, tensor fingerprints, and caller provenance; the original checkpoint is not required on reload. Existing files are never overwritten. This is not optimizer/replay training resume. rl/baselines.py and srl/compare_srl_baselines.py implement paired validation checks with reproducible scratch seeds, common observed instances and execution banks, raw metrics and runtimes, and JSON reports. Scratch actors remain untrained; see structured_rl_baselines.md.

Retain existing interfaces: SchedulingEnv.reset(problem) returns a legacy actor graph; its step(action,buffers=None) returns (next_graph,done,info). RewardSchedulingEnv and HiddenRewardSchedulingEnv return (next_graph,reward,done,info). The implemented hidden wrapper accepts an observable instance plus a hidden scenario source, with no source access by learned models. Preserve old examples/tests through adapters when evolving APIs.

SRL experiment entry points live in the top-level srl/ package; reusable components remain in rl/. Entry points should run directly in PyCharm with ordinary main(...) parameters, not require command-line parsing.

GraphState and paired batching are implemented in rl/graph_state.py and rl/state_batching.py. SchedulingEnv and HiddenRewardSchedulingEnv expose graph_state(observed, makespan_cap=None). Snapshots own detached CPU actor/full-critic tensors and scalar metadata; no live Schedule/Problem, calibration bank, hidden source, or execution scenarios are retained. The actor keeps its legacy 12+6 features and supplied edge order. A machine actor node maps to its physical worker, with worker_tail_jobs recording its last job separately; the communication node maps to -1. Pair job/worker IDs and critic_pairs preserve action/buffer alignment. The builder checks that the schedule and calibration-derived observation agree.

batch_graph_states() provides separate actor/critic node, encoder-edge, prediction-pair, job, and worker pointers, graph membership labels, and optional validated binary controls. Node mappings are offset while -1 sentinels and local physical IDs are preserved. unbatch() reconstructs from merged tensors; split_pair_values() preserves score gradients. snapshot()/to(device) clone/detach rather than mutate the original state. Terminal snapshots have a full critic graph but no actor/pairs; terminal batch slices stay empty. Replay stores next_state=None at completion, and the TD learner masks terminal targets. See structured_rl_graph_state.md for exact schemas, conventions, and validation.

### Whole-matching critic — implemented

Give the critic all jobs/machines, precedence/reverse edges, consecutive-worker/reverse edges, and job-machine membership/reverse edges. Never provide latent family parameters.

The input builder implements 14 base features: job/machine flags, scheduled/candidate flags, nominal duration, observed minimum/maximum/mean/variance, planned start/end, machine availability, source/sink flags. Appended observed q10,q50,q90,q99 and log1p(calibration_count) give **19 features**, version critic-calibration-state-v1. Quantiles use the empirical inverse CDF; variance uses ddof=0. Worker rows contain their worker flag and availability, with missing job summaries zero. Normalize times by H and variance by H². Full graph nodes are all jobs followed by workers; edge types encode precedence/reverse, consecutive worker/reverse, and job-worker membership/reverse.

Context: scheduled/candidate fractions, log1p(n_jobs), log1p(n_workers), capped flag, and B/H (zero when uncapped). rl/critic.py implements three GATv2 layers, width 64, two heads, concat=False, ReLU, no dropout. Added self-loops have zero edge attributes; the six imported relation types remain unchanged.

Each worker contributes [machine_embedding,selected_job_embedding,buffer/H,assigned_flag], with zero job embedding, buffer and assignment flag for IDLE. Ignore buffers on unselected prediction edges. A shared 130→64→64 ReLU MLP encodes tokens. Mean/max state pooling over all jobs/workers and sum/mean action pooling over all workers plus six context features and two cardinality fractions feed 264→128→64→1 to score the complete matching. The fractions are matching_size/max(ready_candidate_count,1) and matching_size/n_workers.

WholeMatchingCritic(batch) requires aligned batch.actions and batch.buffers and returns [num_graphs]. The batch must be on the model device; floating observations/controls are detached from input autograd. Terminal values and their parameter gradients are zero. The TD learner separately masks terminal bootstrapping and skips terminal actor decoding. Nonterminal values have no clipping/output activation.

build_critic(seed=0,device="cpu") creates fresh trainable weights without reading the actor/checkpoint, preserves global CPU/Python/NumPy RNG state, and does not reseed CUDA. Both actor initialization arms use this same critic architecture and matched critic seeds while owning independent parameter storage. Full checkpoints record model version whole-matching-gatv2-v1, feature version, config, and the training seed used for critic initialization. See structured_rl_critic.md for the API, pooling definitions, and historical architecture checks; those checks alone are not a trained-policy result.

The legacy actor retains an observation bottleneck. Richer critic summaries do not prove its policy can distinguish arbitrary laws. Wider actor features are a separate architecture/pretraining experiment.

### Bounded CPU replay — implemented

rl/replay_buffer.py provides Transition(state,action,buffers,reward,next_state_or_none,done), ReplayBuffer, ReplayBatch, and batch_transitions(). Insertion owns detached CPU copies, preserves prediction-edge ordering, canonicalizes binary controls to long, and validates instance/schema/static features, scheduled-job progress, worker tails, and precedence/worker relation extensions. Replay graph attributes must match the declared observable tensor schemas. No live Schedule objects, hidden samplers, calibration/execution banks, or GPU/autograd graphs are retained.

Defaults are max_entries=5000 and max_bytes=512*1024**2 (512 MiB), with oldest-first eviction until both limits hold. size_bytes sums unique tensor storage and recursively estimated Python objects. Version v2 counts immutable metadata per reference and measures canonical dictionaries, avoiding Python interning/shared-key allocation effects during reload. This is not a process-RSS limit: deque/RNG overhead, allocator caches, temporary insertion/sample/checkpoint copies and training batches are outside it. Oversized or invalid records raise before eviction. Sampling is uniform without replacement using an isolated seeded Python RNG and returns new copies; callers cannot mutate retained records. clear() releases entries/accounting without resetting that RNG.

batch_transitions() packs current states with their actions/buffers, float32 rewards and transition done flags. next_states contains only nonterminal successors, with no controls yet; next_indices maps those graph rows to sampled transition rows. An all-terminal batch has next_states=None and empty indices. Current batch.states.done remains false even for transitions that finish the episode: TD logic must use ReplayBatch.done. snapshot()/to(device) own copies, and sample_batch() combines sampling with preparation. See structured_rl_replay.md. Format version is observable-cpu-replay-v2. training_checkpoint.py persists/restores observable transitions, FIFO order, limits, byte totals and sampler RNG.

### Critic TD learning — implemented

rl/critic_learning.py implements make_target_critic(), decode_next_actions(), compute_td_targets(), polyak_update(), and CriticLearner. The independent target starts as an exact frozen eval copy of the online critic. PyG temporarily initializes layers during deepcopy; copying is isolated from the global CPU RNG. Actor/buffer parameters and existing gradients/modes are preserved.

Targets are y_i = reward_i + target_Q(next_state_i,decoded_next_action_i,next_buffers_i) for nonterminal transitions and y_i = reward_i for terminal transitions (gamma is fixed at 1). Decode the current actor's unperturbed matching separately for each compact successor graph with solve_progress_matching(), and obtain aligned frozen/zero buffers. This evaluates the deterministic current policy; it does not maximize target Q over candidates. Next-action inference and target evaluation have no gradients. Use ReplayBatch.done and scatter bootstraps through next_indices; an all-terminal batch makes no actor, buffer, or target forward calls.

CriticLearner(critic,actor,buffer_policy,learning_rate=1e-3,polyak_rate=0.005,max_grad_norm=1.0) owns Adam and the target while updating the supplied online critic in place. update(batch) validates/moves owned replay copies, computes detached targets, minimizes mean squared error, rejects nonfinite losses/gradients before the optimizer step, clips critic gradient norm, takes one Adam step, then applies target <- (1-rate)*target + rate*updated_critic. It returns plain scalar diagnostics and an update counter. Target and policy weights do not share critic storage; target parameters remain frozen and gradient-free. See structured_rl_critic_learning.md. Training collection and scheduling now live in rl/trainer.py; checkpoint/resume is implemented in rl/training_checkpoint.py, and comparative learning results remain pending.

### Structured actor learning — implemented

For each graph independently, sample noisy matching candidates and score the whole action:

\[
\alpha_k=\operatorname{softmax}_k(Q(s,a^{(k)})/\tau),\qquad
\bar a=\sum_k\alpha_ka^{(k)}.
\]

With independent FY samples estimating y_epsilon, the actor surrogate is

\[
L_{\rm actor}=\frac1{N_{\rm graphs}}\sum_e
\theta_e\,\operatorname{stopgrad}(y_{\varepsilon,e}-\bar a_e).
\]

Keep duplicate candidate multiplicity, stable positive-temperature softmax, and independent forward/backward/FY streams. Use the same progress decoder everywhere. No gradients through SciPy, target construction, frozen buffers, or critic in an actor update. The surrogate can be negative and is not a model-selection loss.

rl/actor_learning.py implements MatchingSampler, softmax_matching_target(), build_actor_targets(), actor_surrogate(), and ActorLearner. The stream roles are now explicit: forward Gaussian noise (std 0.1) generates exploratory rollout actions through sample_forward(); backward Gaussian noise (std 0.2) generates the K critic-weighted candidates; independent FY noise (std 0.1) estimates y_epsilon. Each stream owns a separately hashed CPU torch.Generator. Draw Gaussian noise in float64 on CPU, decode each graph separately, and retain every duplicate. Even zero-noise sampling consumes its named stream. get_rng_state()/set_rng_state() own CPU byte copies and support transactional stream restoration; these are RNG hooks, not full checkpoint/resume.

For each current state, predict frozen/zero buffers once in prediction-column order and reuse those same predictions for every candidate. Ignore old replay actions/buffers when constructing the new actor target. Critic evaluation is read-only under no_grad, with bounded candidate chunks (default 16 graphs per critic call), preserving global graph-major candidate order. Stable per-graph softmax uses float64 after subtracting max Q. ActorTargets contains detached CPU weighted/FY action means, candidate matrices, Q values, weights and aligned buffers.

ActorLearner(actor,critic,buffer_policy,seed=0,learning_rate=1e-5,temperature=0.01,n_candidates=16,n_fy_samples=16,...) updates the supplied actor in place through mean-over-graphs, sum-over-edges FY surrogate gradients. Only the actor's Adam optimizer/gradients change; the online critic, any separate target critic, and frozen buffers remain unchanged. Model modes are restored after inference. Diagnostics are plain scalars (surrogate, pre-clip norm, mean Q, entropy, unique-candidate count and direction norm). Failed target/loss/backward/clipping work before an optimizer step restores sampler streams and clears actor gradients. Zero directions are valid and are reported. See structured_rl_actor_learning.md.

The learner exposes update primitives without enforcing episode/critic warmup counts. The implemented trainer applies the gate/cadence below and uses only training instances for optimizer steps. No production schedule-quality improvement, long-run training result, or learned checkpoint is claimed by these tests.

Starting defaults: actor LR 1e-5, critic LR 1e-3, temperature 0.01, forward/backward/FY noise 0.1/0.2/0.1, 16 candidates, 16 FY samples, batch 16, one critic update per construction transition, actor update every second critic update, gradient norm limit 1, Polyak rate 0.005. Delay actor updates until both 20 episodes and 1000 critic updates; validate every 100 episodes. These are unvalidated defaults.

### Training orchestration — implemented

rl/trainer.py supplies TrainingConfig, TrainingDataset, actor_update_due() and SRLTrainer. srl/train_srl.py exposes ordinary main(...) arguments for initialization/buffer modes, seed, episodes, dataset pools, replay and scenario budgets, warmup/cadence, learning settings, device and CPU threads. Default episodes are 2000, job sizes include all five approved sizes, training uses the full pool, and validation starts with one instance per size. Either per-size limit can be None to select its full split; use the full fixed validation pool for the final study.

TrainingDataset checks the instance index against authoritative approved-source graph metadata/splits and manifest hashes, and keeps a bounded verified LRU cache. Never load test artifacts. Select training IDs uniformly using a private seeded RNG; each visit advances an explicit per-instance reward draw index with 64 fresh hidden scenarios by default. The source/calibration remains independent of learned observations and replay. Replay sampling and the three matching streams keep separate seeds/state.

For every construction transition, sample forward exploration, step HiddenRewardSchedulingEnv, and store a detached CPU transition with next_state=None at completion. Once a full minibatch exists, perform one critic update, then an actor update on that same minibatch's current states only when both warmups and cadence pass. Count the just-completed episode and just-finished critic step when checking the gate. Thus the 20th episode's terminal update may unlock actor learning; actor cadence uses the global critic update count.

Validate before training, every 100 completed episodes, and finally unless the final episode was already validated. Deterministic construction uses fixed independent 512-scenario validation banks and no training RNG consumption. Select best by total planned makespan, then mean raw normalized delay L/(nH), retaining an initial unadapted candidate. Keep a separate owned CPU best-actor snapshot without replacing the online actor. Reports include provenance, pools, bank hashes, counters, replay accounting, update diagnostics, runtimes and validation metrics. Episode runtime combines loading/construction/evaluation/updates; final-study phase profiling remains pending.

main() returns the live trainer and now writes periodic/final checkpoints, best inference bundles and JSON reports by default. Repeated run() calls continue the live session; direct run() writes only through an explicit checkpoint callback. main(resume_from=...,episodes=M) reconstructs saved state and runs M additional episodes. See structured_rl_training.md and structured_rl_checkpoints.md for arguments, exact gate/resume semantics and tests.

### Persistence and resume — implemented

rl/training_checkpoint.py implements save_training_checkpoint(), load_training_checkpoint(), save_best_policy() and RunCheckpoints. Each file is staged/flushed and atomically published without replacing existing files. Default run folders are unique under data/structured_rl/runs/; explicit folders must be new. Save every 100 global completed episodes and at the final boundary. The original uniform-COAML artifact is preserved.

Best exports use the existing portable inference format and contain the selected actor, frozen/zero buffers, architecture, training config, source/dataset/version provenance and validation metrics. Full checkpoints additionally include online/target critics, both Adam states, gradients/modes, replay FIFO order and byte accounting, counters, histories/best state, instance/replay/forward/backward/FY RNGs, and global Python/NumPy/Torch CPU/initialized CUDA RNGs. Only primitives and CPU tensors are serialized; load uses weights_only=True with no extra deserialization globals. Validation banks are regenerated and hash-checked. Direct model/checkpoint loading is independent of the original COAML file; the experiment runner still requires it for trial-provenance checks, and comparison uses it for zero-shot COAML. Prepared data/source graphs remain required for continuation.

Resume constructs an independent trainer and checks versions, relevant code hashes, model/optimizer/replay schemas, dataset selection/manifests, counters and validation metadata before restoring global RNGs. Saved software/backend/thread/device settings must match; current weights are float32. CPU equality is tested, including a fresh Python process and the real 32-job GNN. GPU numerical equality and cross-version migration are not established. For an exact uninterrupted N+M versus N/save/load/M comparison, use final_validation=False on an intermediate chunk that would otherwise add a nonscheduled final validation. Checkpoints otherwise preserve that extra validation candidate/history as requested. No mid-episode resume is supported.

### Cluster experiment workflow — implemented; execution pending

rl/experiment_config.py defines versioned JSON settings and a deterministic task grid over buffer modes, seeds and scratch/COAML initialization. srl/run_srl_experiment.py defaults to a read-only plan, requires explicit execution and refuses silent CUDA fallback. The pilot selects sizes 32/62, four training and two validation instances per size, seed zero and both buffer controls: four 200-episode tasks. The study template selects all five sizes, full training/validation pools and three seeds: twelve 2000-episode tasks. Budgets are unvalidated starting settings.

Each trial uses all configured sizes; size is not an array dimension. The pilot
has eight training and four validation instances per trial, plus two comparison
instances per size. Both configs save every 25 episodes; the pilot validates
every 50, the study every 100. All previous full checkpoints are retained, so
the 2,000-episode study has 80 scheduled full-checkpoint boundaries per trial.
The nested `training` object controls learner/selection settings; top-level
scenario counts control the final paired comparison.

The experiment launcher treats episodes as a total budget, unlike srl/train_srl.py's additional-episode API. Resume saves to a new attempt, never overwrites completed trials, and checks config/data/source compatibility. A checkpoint at the total budget receives missing final validation without extra training. USR1/TERM requests a stop/save at a completed episode boundary; long episodes can exceed the warning window, so periodic checkpoints remain the recovery fallback. No automatic requeue is implemented.

rl/policy_comparison.py loads each completed trial's validation-selected best actor and unchanged COAML. It verifies policy/report/core implementation hashes, shared pools/configs and buffer fingerprints; all arms use the same observable calibration and paired scenario banks. Reports include planned makespan, raw/normalized start delays, reward, feasibility, construction/evaluation runtime, training totals/curves, per-size summaries and statistics across seeds. Pairwise intervals bootstrap topology groups after averaging seed/variant deltas. Test is an explicit evaluation stage with no policy updates or selection.

srl/cluster/ scripts use /projects/rcpspst/SRL_models, RTX8000Nodes, four CPUs and one GPU, the supplied CUDA12 image and venv interpreter, with --nv GPU access. The helper creates report/ and submits preflight, the correctly sized training array, then validation comparison with successful-job dependencies. requirements-srl.txt and requirements-srl-torch.txt pin the intended runtime. The transfer helper includes untracked SRL code and required source/data/checkpoint bytes and can verify the extracted ZIP. Full Windows/CPU training checkpoints cannot resume on Linux/CUDA; start new cluster trials there, then resume in the same cluster environment. Portable inference bundles remain device-independent. See [structured_rl_cluster.md](structured_rl_cluster.md) for concrete transfer, environment, submission and recovery commands.

## 7. Ordered milestones and acceptance

| Milestone | Status / acceptance |
|---|---|
| Matching, construction, pretrained loading | **Implemented.** Preserve optimality, ordering, feasibility, gradient, frozen-buffer tests. |
| Finite-discrete reward foundation | **Implemented.** Preserve joint/reference, buffer slack, large-duration, and reward-ordering coverage. |
| Approved precedence inventory and splits | **Implemented.** All 1720 source files accepted; provenance, normalization, group-safe splits, reload checks, deterministic manifest; no source edits or synthetic production graphs. |
| Hidden sampler and observations | **Implemented for the target family.** 1720 split-inherited normal-plus-exponential instances, explicit workers/nominals, independent calibration, empirical proxies, separate latent provenance, and verified persistence. Uniform/lognormal controls are still pending. |
| Unbounded-law evaluator/reward | **Implemented.** Support-independent validation/evaluation/reward, hidden-source wrapper, versioned bounded mean-delay transform, preserved finite reference, and saved-v2 integration checks. No tail truncation, empirical support rejection, or sample-maximum reward scaling. |
| Scratch factory and baselines | **Implemented.** Seeded fresh versus strict COAML initialization, identical architecture, isolated RNG/storage, shared frozen-buffer and zero-buffer controls, inference serialization, paired validation runner and reports. The recorded initialization reports use untrained scratch actors. |
| Critic state and paired batching | **Implemented.** Full observable snapshots/features, physical mappings, edge/control alignment, independent offsets, terminal states, exact unbatching, CPU snapshots, and gradient-preserving score slices. |
| Whole-matching critic | **Implemented.** Full observable graph encoder, aligned worker/job/buffer/assignment tokens including IDLE, pooled Q per graph, explicit coverage fractions, seeded fresh initialization, critic-only gradients, terminal zero, and tests including every saved job size. |
| Bounded replay | **Implemented.** Owned observable CPU transitions, controls/successor checks, terminal next_state=None, isolated uniform sampling, FIFO entry/byte limits, compact successor batches and reload-stable metadata estimates. Persisted through training checkpoints. |
| Target critic and TD learning | **Implemented.** Independent frozen/RNG-isolated target copy, graph-local next-action/buffer decoding only for nonterminal successors, detached gamma=1 targets, Adam/MSE critic updates, gradient clipping, and post-step Polyak averaging. Actor/buffer weights and gradients remain unchanged. Test-only fits/integration; no policy training pilot. |
| SRL actor updates | **Implemented.** Named forward/backward/FY streams, exploratory rollout matchings, per-graph whole-action Q targets, duplicates, independent FY means, graph-mean surrogate/Adam clipping, read-only critic/buffers, bounded scoring chunks, failure RNG rollback, and tests on real training sizes. No production pilot yet. |
| Trainer | **Implemented.** Training-only exploratory collection, bounded replay, critic-before-actor updates, dual warmup/cadence, fixed-bank validation, best snapshot and diagnostics. PyCharm main() returns a live session and integrates saving/resume. Test held out; no production pilot. |
| Persistence and resume | **Implemented.** Atomic no-overwrite best/full/report outputs, restricted primitive/tensor schemas, self-contained models, optimizers/gradients/modes, replay/budget/counters/history and every RNG stream; strict provenance checks and exact CPU/fresh-process continuation. |
| Cluster preparation and trained-policy runner | **Implemented and locally checked.** Pinned runtime, safe configs/launcher, tiny preflight, source/data transfer, supplied Slurm/Singularity scripts, total-budget resume and paired trained-policy comparison. CUDA/container/signal delivery still require the first cluster preflight. |
| Pilot | **Ready to run on the cluster.** Small target-law pool, both SRL arms plus zero-shot, actual learning beyond warmup, finite updates, feasible schedules, diversity/runtime diagnostics, saved checkpoints and paired validation comparisons. A forward-pass demo is not a training pilot. |
| Final study | **Pending.** Fixed splits, matched budgets/tuning, three seeds, main target-family test, uniform and zero-buffer controls, separate held-out-family results, optional capped study. |

The existing SRL tests cover the implemented component boundaries listed above.
Additional study validation should address constant-critic noise behavior,
cross-size objective weighting, scenario-count sensitivity, pretraining-overlap
evidence, and actual GPU/Slurm interruption/resume. The missing duration controls
and comparative experiments remain research work, not passed tests.

Retain the eighteen current SRL test modules. Avoid blindly running the full legacy suite: some Monte Carlo tests use 10**7 samples. Before future Python commands, consult python-tools and use PyCharm's configured interpreter. On the laptop, keep further checks small and CPU-only; production training and large experiments belong on the cluster.

## 8. Documentation and change boundaries

- Implementations added SRL loader/sampler/instance/policy/baseline/state/batching/critic/replay/critic-learning/actor-learning/trainer/runner/test modules, manifests, calibration/provenance artifacts, and baseline JSON reports. The SRL environments expose optional graph_state() helpers without changing reset/step interfaces. Legacy scheduling code, actor feature semantics, source graphs, original splits, active dataset artifacts, and pretrained checkpoints remain unchanged. Test-only training is not a full SRL research result.
- Preserve legacy supervised engines, actor feature semantics, scheduling functions, and artifacts. Extend via SRL modules/adapters when implementation is requested.
- Component guides describe implemented APIs, with historical verification separated from current status. Uniform/lognormal controls, the capped objective, production cluster verification, and learned-policy results remain pending. [SRL_READMY.md](SRL_READMY.md) is the documentation entry point; its simplification proposal is not an implemented rewrite.
- All future Markdown belongs in md_files/, including run-specific comparison reports. Mark examples as proposed until their modules exist.

**Immediate next work:** transfer the completed local preparation, install/check the Linux runtime inside the supplied image, and run cluster preflight followed by the controlled normal-plus-exponential pilot. Follow structured_rl_cluster.md; no large laptop experiment is required. Verify actual actor updates beyond both warmups, finite diagnostics, feasible completion, candidate diversity, validation quality, runtime and interruption recovery before freezing larger study budgets. Keep test data held out until settings are frozen. Two research milestones remain: the controlled pilot and the final study, including uniform/held-out-family controls and final trained-model results.
