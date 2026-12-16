# Whole-matching Q critic

Updated: 2026-10-26 (documentation only; no checks rerun). [Start here](SRL_READMY.md).

Implemented in `rl/critic.py`. This is a fresh trainable network estimating
`Q(state, matching, buffers)`, with one scalar per graph. The factory returns
fresh weights; critic-only TD optimization is implemented and tested separately.
Bounded CPU replay is now implemented separately; see `structured_rl_replay.md`.
Target networks, TD targets and Adam updates are implemented in
`structured_rl_critic_learning.md`. Structured actor updates are also implemented
in `structured_rl_actor_learning.md`. The trainer connects these components;
full checkpoints and paired trained-policy comparison are implemented. The
production pilot and comparative results remain pending.

## Input and API

`WholeMatchingCritic(batch)` accepts a `GraphStateBatch` with validated binary
`actions` and `buffers`, both aligned to prediction columns. It returns a tensor
of shape `[num_graphs]`, including singleton batches. Use `batch.to(device)` and
`critic.to(device)` to put them on the same device. Input batches are not mutated.

The full observable critic graph has 19 calibration-derived node features and
six edge relations; its six context fields and physical mappings come from
`graph_state.py`. See `structured_rl_graph_state.md`. Hidden distributions,
parameters, execution banks, actor weights, and buffer-policy weights are not
model inputs. Forward validation reconstructs and validates each state, which
adds overhead; candidate-scoring/caching optimization is future work.

```python
import torch

from rl.critic import build_critic
from rl.matching_adapter import solve_progress_matching
from rl.state_batching import batch_graph_states

# env has been reset with observed.problem; this state must be nonterminal.
state = env.graph_state(observed)
src, dst = state.actor.edges_eval_index
action = solve_progress_matching(src, dst, torch.ones(src.numel()))
buffers = torch.zeros_like(action)  # Or aligned predictions from frozen buffers.
batch = batch_graph_states([state], actions=[action], buffers=[buffers])
critic = build_critic(seed=0, device="cpu")
q = critic(batch)  # Shape [1], differentiable with respect to critic parameters.
```

`build_critic(seed,device)` initializes on CPU inside an isolated PyTorch RNG
context and then moves the model. Seeds are integers in `[0,2**63)`. It preserves
CPU, Python and NumPy RNG states and does not reseed CUDA. Each call owns fresh
parameters; it never loads the COAML checkpoint. Use matched critic seeds for
both actor arms. Calling `WholeMatchingCritic()` directly uses normal global
PyTorch initialization. Both constructors leave parameters trainable and the
module in training mode. There is no dropout, so train/eval predictions agree.

`critic.config` returns independent plain architecture/feature metadata. The
model version is `whole-matching-gatv2-v1`; input version is
`critic-calibration-state-v1`. Full training checkpoints record the training
seed, reward version, dataset provenance and optimizer/target state.
Existing inference policy bundles are unchanged and do not contain a critic.

## Architecture

1. Three GATv2 layers, `19→64→64→64`, two heads, `concat=False`, ReLU after
   each layer, no attention dropout. Added self-loops use six zero edge
   attributes, rather than borrowing a relation label.
2. For every worker, concatenate its 64-dimensional embedding, the selected
   job's embedding, the selected binary buffer divided by nominal scale `H`,
   and an assignment flag: 130 fields. For IDLE, the last 66 fields are zero.
   Buffers on unselected edges have no effect. A shared `130→64→64` MLP with
   ReLU after each layer transforms these tokens.
3. Mean and max pooling over all job/worker node embeddings give 128 fields.
   Sum and mean pooling over all worker tokens, including IDLE workers, give
   128 more. Append the six context fields and two coverage fractions:
   `matching_size / max(ready_candidate_count,1)` and
   `matching_size / n_workers`. The resulting 264 fields feed
   `264→128→64→1`, with ReLU after the hidden layers and no output activation.

This scores the complete matching. Its final nonlinear head can represent
interactions across assignments; Q is not constrained to be a sum of edge
utilities. Physical worker mappings and `critic_pairs` select embeddings;
prediction edge order and local IDs are not learned features.

## Gradient and terminal behavior

Observations/context and discrete actions/buffers are detached. Backpropagation
reaches the graph encoder, token MLP and scalar head. No actor, decoder, frozen
buffer policy, or input control receives gradients from a critic evaluation.
Actor target construction evaluates the critic under `no_grad`.

Completed graphs retain their full critic state and have empty controls. Q is
explicitly zero for terminal graphs, and a terminal-only loss produces zero
parameter gradients. Mixed and all-terminal batches work without actor
inference. Replay stores `next_state=None` for completion, and the TD learner
masks bootstrapping and skips terminal decoding. The terminal forward value
and terminal TD masking are separate implemented behaviors. Nonfinite network
output is rejected.

## Historical verification and remaining work

At the critic milestone the complete focused suite ran **179 methods: 176
passed, 3 skipped** (two CUDA cases and Windows symlink creation). The 17 critic cases cover architecture,
seed/RNG/storage isolation, exact token fields and offsets, IDLE and terminal
behavior, buffer normalization, coverage fractions, complete-action and buffer
sensitivity, ignored unselected buffers, input ownership, prediction-edge
permutation, job/worker relabeling before/after scheduling, finite critic-only
gradients, deterministic evaluation, and invalid/nonfinite inputs.

Saved validation instances at all five sizes, **32/62/122/202/402 jobs** with
**4/5/8/12/15 workers**, passed batched-versus-separate Q comparisons and finite
backward passes on CPU. CUDA equivalence/backward coverage is present but was
skipped because CUDA is unavailable. These are architecture checks, not
learning results. No dataset or pretrained checkpoint is written by the critic.

At the actor-learning milestone the recorded suite ran **248 methods: 242 passed,
6 skipped** (five CUDA cases and Windows symlink creation).
Training orchestration, replay persistence, and resume are implemented in
[structured_rl_training.md](structured_rl_training.md) and
[structured_rl_checkpoints.md](structured_rl_checkpoints.md). The cluster
workflow and comparison runner are also implemented; actual cluster checks,
the controlled pilot, and the final study remain. Test-only actor/critic
steps do not establish scheduling-policy improvement.
Keep all further Markdown under `md_files/`.
