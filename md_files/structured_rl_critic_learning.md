# Critic-only TD learning

Updated: 2026-10-26 (documentation only; no checks rerun). [Start here](SRL_READMY.md).

Implemented in `rl/critic_learning.py`. This adds actual online critic optimizer
steps from replay, with a frozen target network and deterministic current-policy
next actions. Structured actor updates are now implemented separately in
`structured_rl_actor_learning.md`. Training orchestration is implemented in
`structured_rl_training.md`, persistence/resume in `structured_rl_checkpoints.md`.
The cluster launchers and trained-policy comparison runner are implemented;
production pilot and final comparative results remain pending.

## Update and target

For a sampled construction transition, let `d_i` indicate episode completion.
The matching `a'_i` is the current actor's deterministic progress-constrained
matching, and `b'_i` is the independent frozen buffer policy's binary prediction
(or the shared zero-buffer control). Gamma is fixed at one:

\[
y_i = \begin{cases}
r_i,&d_i=1,\\
r_i + Q_{\bar\phi}(s'_i,a'_i,b'_i),&d_i=0,
\end{cases}
\qquad
L(\phi)=\frac1B\sum_i\big(Q_\phi(s_i,a_i,b_i)-y_i\big)^2.
\]

This evaluates the current deterministic policy rather than choosing a matching
by maximizing Q. It introduces no candidate noise or actor learning. Next-action
decoding reuses `solve_progress_matching()` separately for every graph, retaining
prediction-column alignment and progress even for all-negative actor scores.

`ReplayBatch.next_states` contains only nonterminal successors. Decode that
compact batch, evaluate the target, and add its values to reward rows selected by
`next_indices`. Terminal rows equal their rewards exactly. An all-terminal batch
makes no actor, buffer, or target forward calls. Use `ReplayBatch.done` for this
logic; current `batch.states.done` is false for every stored construction state.

## Public API

- `make_target_critic(critic)`: exact independent eval copy, all parameters frozen
  and gradients cleared. PyG's temporary layer initialization during deepcopy is
  enclosed in a CPU RNG context, preserving global experiment randomness. The
  source's weights, gradients and mode are unchanged.
- `decode_next_actions(states,actor,buffer_policy)`: accept an undecoded,
  nonterminal `GraphStateBatch`; return an owned copy with binary long actions
  and buffers. Perform batched model inference, then graph-local oracle calls.
- `compute_td_targets(batch,target,actor,buffer_policy)`: validate/move owned
  replay copies to the target device and return detached `[B]` targets.
- `polyak_update(critic,target,rate=0.005)`: validate independent compatible
  models and apply target averaging under `no_grad`. Rates zero and one retain
  or fully copy floating weights. Nonfloating buffers, if present, are copied.
- `CriticLearner(critic,actor,buffer_policy,learning_rate=1e-3,
  polyak_rate=0.005,max_grad_norm=1.0)`: own Adam and the frozen target; reference
  the supplied online critic and policies. All online critic parameters must be
  trainable. Module buffer-policy parameters must be frozen.

The online and target critic must have matching config, device, dtype and state
schemas, independent storage and finite tensors. Target parameters must remain
frozen, gradient-free and in eval mode. The learner rejects policy/critic storage
aliasing at construction. Actor and buffer policy also own independent storage.

```python
from rl.critic import build_critic
from rl.critic_learning import CriticLearner

# policy comes from build_policy(...); replay contains training transitions.
critic = build_critic(seed=0, device="cpu")
learner = CriticLearner(critic, policy.actor, policy.buffer_policy)
batch = replay.sample_batch(batch_size=16)
stats = learner.update(batch)
print(stats.loss, stats.grad_norm, stats.update_index)
```

All learner configuration is supplied as ordinary constructor/function arguments.
Use `srl/train_srl.py` for one session or `srl/run_srl_experiment.py` for paired
config-driven trials; this learner itself has no command-line entry point. Reuse one
learner across steps so its Adam moments, target and update counter persist.
Both actor initialization arms should use matched fresh critic seeds and their
own independent learner/replay. Learning rates and scheduling defaults in the
main plan remain unvalidated research defaults.

## Gradient boundaries and diagnostics

An update performs these steps:

1. Validate current controls and successor layouts, then make owned replay
   copies on the online critic device.
2. Build detached targets. Actor/buffer inference temporarily uses eval mode,
   restoring every submodule's original training flag even on errors.
3. Compute mean squared error and clear only online critic gradients.
4. Backpropagate and clip critic gradient norm, rejecting nonfinite gradients
   before an optimizer step. On backward/clipping failure, clear critic gradients
   and leave optimizer/target counters untouched.
5. Take one Adam step, then average the target toward the **updated** online
   weights:
   \(\bar\phi\leftarrow0.995\bar\phi+0.005\phi\) by default.

Targets, SciPy decoding, buffer inference, input rewards and replay tensors carry
no gradients. Existing actor gradients are preserved rather than cleared.
The actor and buffer weights do not change. The online critic retains its
post-clipping gradients; the target remains gradient-free. The helper does not
change the online critic's mode. Batches are not mutated.

`update()` returns a frozen `CriticUpdate` record with plain numeric fields:
`loss`, `q_mean`, `target_mean`, `mean_abs_td_error`, pre-clipping `grad_norm`,
one-based `update_index`, `batch_size`, and `bootstrap_count`. No autograd graph
or model object is retained in those diagnostics. `learner.update_count` tracks
successful updates, and `learner.config` returns independent metadata, including
version `critic-td-policy-gamma1-v1` and the fixed gamma.

Public `learner.critic`, `target` and `optimizer` expose current training state
for inspection and checkpointing. Dedicated persistence/RNG restoration
and resume are implemented in `structured_rl_checkpoints.md`. Critic steps remain separate from environment
collection, validation/model selection and actor update cadence, which are
orchestrated by `rl/trainer.py`.

## Historical verification and remaining work

At the critic-learning milestone the complete focused suite ran **224 methods:
219 passed, 5 skipped** (four CUDA cases and Windows symlink creation). The 21 critic-learning cases cover:

- Exact mixed/terminal targets, terminal-only inference skipping, MSE, clipping,
  post-step Polyak averaging and its endpoints.
- Target storage/freeze/mode/RNG isolation; graph-local decoding, negative-score
  progress, buffer/edge order, independent batch copies, model-mode restoration
  after success/failure, and invalid outputs/layouts/settings.
- Actor/buffer weight and existing-gradient preservation; finite critic-only
  updates for both actor initializations and buffer controls; rejected nonfinite
  gradients before optimizer mutation.
- A 30-update fixed terminal fit with reduced MSE, which checks optimization
  mechanics rather than scheduling-policy improvement.

Real integration uses the **training split** for every optimizer step. One saved
graph at each size **32/62/122/202/402**, with **4/5/8/12/15 workers**, passed a
finite TD update under each buffer control with the actual pretrained actor.
A complete saved 32-job training episode under eight hidden reward draws passed
three replay updates. Policy fingerprints stayed unchanged and no learned
checkpoint/data artifact was written by those checks. CUDA cases were skipped in
the recorded CPU verification. These tests are not a full SRL pilot or comparative result.

Recorded structured actor update checks are described in `structured_rl_actor_learning.md`.
The trainer now connects collection, warmup/cadence and fixed validation; see
`structured_rl_training.md`. The recorded foundation suite ran **287 methods: 281 passed,
6 skipped** (five CUDA cases and Windows symlink creation), including a real
32-job training episode with finite actor/critic updates under reduced integration
budgets. Exact CPU/fresh-process resume is implemented in
`structured_rl_checkpoints.md`. Cluster orchestration and trained-policy comparison
are implemented; actual cluster verification, the controlled pilot, and final
study results remain. Keep all
new Markdown under `md_files/`.
