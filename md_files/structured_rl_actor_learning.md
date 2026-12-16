# Structured actor learning

Updated: 2026-10-26 (documentation only; no checks rerun). [Start here](SRL_READMY.md).

Implemented in `rl/actor_learning.py`. This adds actor-only structured updates
using complete-match Q targets and independent Fenchel–Young (FY) samples.
`critic_learning.py` supplies critic TD steps. Trainer warmup/cadence and fixed
validation are implemented in `structured_rl_training.md`, checkpoint/resume in
`structured_rl_checkpoints.md`. The paired trained-policy comparison runner and
cluster launchers are implemented; production pilot/comparison results remain pending.

## Sampling and update

Let `O` be the progress-constrained matching decoder and let `theta_g` contain
actor utilities in graph `g`'s prediction-column order. Stream roles are explicit:

| Stream | Default Gaussian std | Use |
|---|---|---|
| `forward` | 0.1 | One exploratory rollout action per graph. |
| `backward` | 0.2 | K candidates for the critic-weighted actor target. |
| `fy` | 0.1 | L independent samples for the FY response. |

All streams use independent standard-normal draws. For an actor update:

\[
a_g^{(k)}=O(\theta_g+\sigma_b z_g^{(k)}),\quad
\alpha_{gk}=\operatorname{softmax}_k(Q_\phi(s_g,a_g^{(k)},b_g)/\tau),
\quad \bar a_g=\sum_{k=1}^K\alpha_{gk}a_g^{(k)},
\]
\[
\hat y_g=\frac1L\sum_{\ell=1}^L O(\theta_g+\sigma_{\rm FY}\tilde z_g^{(\ell)}),
\qquad
L_{\rm actor}=\frac1G\sum_g\theta_g^\top
\operatorname{stopgrad}(\hat y_g-\bar a_g).
\]

Use fresh independent FY draws; neither their noise nor their samples are reused
from the candidate bank. Preserve duplicate candidate multiplicity. For example,
two copies of one action and one copy of another with equal Q values have target
weights `2/3` and `1/3` after aggregation, rather than `1/2` each.

The loss sums edges within a graph and averages graphs, so variable candidate
counts do not introduce per-edge normalization. The exact edge-score gradient
is `(FY_mean-weighted_action)/G`. This is a gradient surrogate, can be negative,
and is not a validation or model-selection objective. Zero directions are valid;
candidate-diversity/direction diagnostics expose them without claiming progress.

The default backward and FY noise scales differ. With a constant critic, the
weighted target is the backward candidate mean, which need not equal the FY
response in expectation. These settings can induce actor drift without a Q
preference. This is a study question about the implemented surrogate, not a
resolved defect or a change to its defaults; see [the review](SRL_READMY.md).
Independent finite samples can produce nonzero directions even at equal scales.

## Public API

`MatchingSampler(seed=0,forward_noise=0.1,backward_noise=0.2,fy_noise=0.1)` owns
three CPU `torch.Generator` objects, seeded by a SHA-256 derivation of seed and
stream name. It does not reseed or advance global Python/NumPy/PyTorch RNGs.
Gaussian draws use float64 on CPU even when models use CUDA. Given identical
utilities and stream history, decoding is reproducible.

`sample(states,scores,stream=...,n_samples=...)` returns one CPU long matrix
`[n_samples,P_g]` per graph. Every row is a nonempty valid job/worker matching in
that graph's original pair order. Even zero-scale draws advance their named
stream. `get_rng_state()` returns independent CPU byte vectors; `set_rng_state()`
validates/stages all three before replacing generators. These are RNG hooks,
captured by the separate full-checkpoint implementation. Constructor config
is exposed as a fresh dict.

`softmax_matching_target(actions,q_values,temperature=0.01)` forms one graph's
weighted matching mean and candidate weights. It validates finite inputs and
positive temperature, computes float64 logits after subtracting maximum Q, and
retains duplicates. There is no reward clipping, batch normalization or Q shift
that changes the intended per-graph weights.

`build_actor_targets(states,scores,critic,buffer_policy,sampler,...)` returns
`ActorTargets` containing detached CPU weighted actions, FY means, candidate
matrices, `[G,K]` Q values/weights and aligned binary buffers. It predicts buffers
once per current-state batch and reuses them across its candidates. Stored replay
controls are ignored for this new target. Source graph features/mappings and pair
order remain unchanged. No hidden sampler/calibration/execution bank enters it.

Critic scoring flattens candidates in graph-major order and builds bounded
chunks, default **16 candidate graphs per critic call**. It scores each complete
matching with that state's frozen buffer predictions. Changing chunk size does
not change candidate order or random draws. Model evaluation is read-only under
`no_grad`, with original modes and existing gradients preserved.

`actor_surrogate(scores,targets,num_graphs)` retains actor score gradients and
explicitly detaches the target direction. Terminal states are rejected before
sampling or inference; replay current states are nonterminal even when their
outgoing transitions complete the episode.

## Learner and use

```python
from rl.actor_learning import ActorLearner
from rl.critic_learning import CriticLearner

# policy is scratch or COAML-initialized; critic is the current online Q model.
critic_step = CriticLearner(critic, policy.actor, policy.buffer_policy)
actor_step = ActorLearner(policy.actor, critic, policy.buffer_policy, seed=0)
batch = replay.sample_batch(16)
critic_stats = critic_step.update(batch)

# The trainer calls this only after its warmup/cadence gate passes.
actor_stats = actor_step.update(batch.states)
print(actor_stats.grad_norm, actor_stats.mean_unique_candidates)
```

`ActorLearner` exposes ordinary constructor arguments: learning rate `1e-5`,
temperature `0.01`, `n_candidates=16`, `n_fy_samples=16`, the three noise scales,
gradient norm limit `1`, seed, and `critic_chunk_size=16`. It references the actor
and critic; only actor parameters belong to its Adam optimizer. They must be
trainable and have storage independent of critic/frozen buffer weights.

`sample_forward(states)` returns an owned batch with one exploratory matching
and aligned buffer predictions per graph. It uses only the forward stream and
changes no weights. This supplies controls for the trainer's collection.
Evaluation/validation should retain deterministic construction instead.

`update(states)` performs actor inference with gradients in eval mode, restoring
all original module flags. It builds detached targets, clears only actor
gradients, backpropagates the surrogate, rejects nonfinite loss/gradients, clips
and takes one Adam step. Critic parameters, their existing gradients, the separate
TD target network and frozen buffers remain unchanged. Failed pre-step target,
loss, backward or clipping work restores all sampler streams and clears actor
gradients without optimizer mutation. Input batches are not mutated.

The returned frozen `ActorUpdate` has plain numeric fields: surrogate `loss`,
pre-clipping `grad_norm`, `mean_candidate_q`, `mean_weight_entropy`,
`mean_unique_candidates`, `direction_norm`, one-based `update_index` and
`num_graphs`. No autograd graph is retained in diagnostics. Public `optimizer`,
`sampler` and `update_count` expose state for inspection and full checkpointing.
Version is `actor-critic-weighted-fy-v1`.

Warmup and cadence belong to `rl/trainer.py`: require both 20 completed
episodes and 1000 critic updates before actor learning, then update the actor
every second critic step. These defaults remain unvalidated research settings.
The learner itself does not collect episodes, validate models or write files.

## Historical verification and remaining work

At the actor-learning milestone the focused suite ran **248 methods: 242 passed, 6 skipped** (five CUDA
cases and Windows symlink creation). The 24 new cases cover local matching and
progress, duplicates, independent/global-isolated RNGs and transactional restore,
stable and hand-calculated softmax targets, chunking/buffer/Q order, exact FY
gradients and graph averaging, controlled update direction, real GNN gradients,
unchanged critic/buffers/existing critic gradients, mode restoration, reproducible
updates, pre-step failure/RNG rollback, both initialization/buffer controls,
terminal rejection and zero directions.

A sampled feasible rollout passed replay and alternating critic/actor steps.
The actual pretrained GNN passed finite actor updates on partial states from
saved **training-split** graphs at **32/62/122/202/402 jobs**. Critic and frozen
buffer weights stayed unchanged. The test used three candidates/four FY samples
and chunks of three for this CPU integration check; unit fixtures also check
sampler defaults and larger sample banks. CUDA cases were skipped in the recorded
CPU verification. No production learned checkpoint or dataset artifact was written
by those integration checks.

The in-memory trainer now connects collection/replay, warmup/update scheduling
and fixed-bank validation; see `structured_rl_training.md`. The recorded foundation
suite ran **287 methods: 281 passed, 6 skipped**, including a complete saved
32-job training episode with the actual GNN under reduced integration budgets.
These are integration checks, not a completed SRL pilot or evidence of comparative
schedule improvement. Persistence and exact CPU/fresh-process resume are now
implemented in `structured_rl_checkpoints.md`. Cluster orchestration and paired
trained-policy evaluation are implemented in [the cluster guide](structured_rl_cluster.md).
Next is actual cluster verification, the controlled pilot, and the final study
with the remaining distribution controls. Keep new Markdown in `md_files/`.
