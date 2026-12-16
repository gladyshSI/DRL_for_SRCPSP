# Bounded observable CPU replay

Updated: 2026-10-26 (documentation only; no checks rerun). [Start here](SRL_READMY.md).

Implemented in `rl/replay_buffer.py`. Replay retains scheduling construction
transitions for critic learning. Target networks, TD targets and Adam updates
are implemented separately in `structured_rl_critic_learning.md`. Training is
orchestrated by `structured_rl_training.md`, persistence/resume by
`structured_rl_checkpoints.md`, and actor updates by `structured_rl_actor_learning.md`.

## Records and ownership

`Transition(state, action, buffers, reward, next_state, done)` describes one
construction step. The constructor holds supplied references; `snapshot()`
validates and makes independent detached CPU copies. `ReplayBuffer.add()`,
`sample()`, and `batch_transitions()` always snapshot. Mutating the environment,
original controls, or returned samples/batches cannot alter retained entries.

Current `state` must be a nonterminal `GraphState`. Actions and buffers are
binary vectors aligned with its prediction columns; stored controls use
`torch.long`. The matching must make progress without assigning a job/worker
twice. Unselected buffer values are retained for exact alignment, although the
critic ignores their effect. Rewards become finite Python floats representable
as float32. Batched rewards use float32; no normalization or clipping is applied.

`done=True` requires `next_state=None` and a matching that completes all jobs.
`done=False` requires a nonterminal successor from the same instance/schema.
Validation checks dimensions, nominal/calibration features, cap context, newly
scheduled jobs, worker tails, and precedence/worker relation extensions against
the recorded matching. This checks observable structural consistency; it does
not rerun the schedule engine or recompute all timing features.

Graphs must contain exactly the declared observable tensor fields. Extra graph
attributes are rejected; copies reconstruct canonical `Data`/`GraphState`
objects, discarding arbitrary private attributes. All copied tensors are compact
and detached on CPU, including input tensor views and GPU/autograd inputs.
No `Problem`, live `Schedule`, hidden source, sampler parameters, calibration
bank or execution bank is stored. Empirical summaries already in graph features
remain observable. See `structured_rl_graph_state.md` for their schema.

## Buffer API and limits

`ReplayBuffer(max_entries=5000, max_bytes=512*1024**2, seed=0)` has:

- `add(transition)`: copy/validate, evict oldest entries until both limits hold,
  insert the record, and return the number evicted.
- `sample(batch_size)`: uniform sampling **without replacement**, returning a
  tuple of independent records. Sizes must be positive integers up to the
  current entry count. Sampling does not remove records.
- `sample_batch(batch_size,device="cpu")`: sample and prepare model batches.
- `len(replay)`, `size_bytes`, `max_entries`, and `max_bytes`: read-only counts
  and configured limits.
- `clear()`: release records and reset byte accounting, retaining the current
  local sampling RNG stream.

The seed is an integer in `[0,2**63)`. A private `random.Random` isolates sampling
from global Python/NumPy/PyTorch RNGs. Equal seeds, insertion histories and sample
requests produce equal sample orders. Invalid sample sizes do not advance it.

`Transition.nbytes` estimates retained size using unique tensor storage and
recursive Python object sizes. Version v2 counts immutable metadata per reference,
measures canonical dictionaries, and avoids temporary class dictionary proxies.
This removes Python interning/allocation effects across serialization. Other
object/tensor references are deduplicated within a record. `size_bytes` sums
insertion-time estimates; eviction uses those stored sizes.

The default **512 MiB budget applies to those retained transition estimates**.
It does not bound process RSS: replay deque/RNG overhead, allocator caches,
temporary insertion/sample copies and prepared training batches are outside it.
Oversized or invalid insertions raise before evicting anything or changing byte
accounting/sampling state. No existing file is created or overwritten.

## Collecting a step

```python
from rl.replay_buffer import ReplayBuffer, Transition

replay = ReplayBuffer(seed=0)

# hidden_env is already reset; action/buffers follow state.actor prediction order.
state = hidden_env.graph_state(observed)
_, reward, done, info = hidden_env.step(action, buffers)
successor = None if done else hidden_env.graph_state(observed)
replay.add(Transition(state, action, buffers, reward, successor, done))
batch = replay.sample_batch(1)
q = critic(batch.states)  # Current matching and buffers are already packed.
```

Call `graph_state()` before `step()`. Preserve that same prediction-edge order
when obtaining controls. Reward environments remain unchanged and independently
own their execution banks. No reward-definition conversion happens in replay;
the trainer records the reward version per run and full checkpoints verify it
when restoring continuation state.

## Training batch and terminal handling

`batch_transitions(records,device="cpu")` returns an owned `ReplayBatch`:

| Field | Meaning |
|---|---|
| `states` | Current `GraphStateBatch`, with packed actions/buffers. |
| `rewards` | Float32 `[B]`, preserving sampled record order. |
| `done` | Bool `[B]`, terminal flags for the transitions. |
| `next_states` | Compact batch of nonterminal successors, without controls; `None` if all transitions finish. |
| `next_indices` | Long `[K]`, mapping compact successor rows back to the sampled transition rows. |

For transition terminal flags `[False,True,False]`, `next_indices=[0,2]`. There
are two successor graphs to decode, not three. The `next_states` batch has
`actions=None` and `buffers=None`; the TD helper supplies decoded next controls
before target-Q evaluation. For an all-terminal batch there are no successor
graphs, no placeholder actor graph, and no next-action decoding.

Every **current** state is nonterminal, so `batch.states.done` is all false.
Use **`batch.done`** when constructing TD targets. Next values must be scattered
to their original rows using `next_indices`, leaving terminal rows at zero.
This module prepares that layout; `critic_learning.py` computes targets.

`ReplayBatch.to(device)` and `.snapshot()` return independent detached copies,
including on the same device. The class exposes `num_transitions`. Existing
state batching handles separate actor/critic offsets and action/buffer alignment.
Model weights and gradients are never stored in replay.

## Historical verification and remaining work

At the replay milestone, the full focused suite ran **203 methods: 199 passed,
4 skipped** (three CUDA cases and Windows symlink creation). The 24 replay cases cover ownership at all
boundaries, CPU/autograd handling, compact storage, schema isolation, invalid
controls/rewards/successors, exact byte boundaries, FIFO eviction, rejected
insertion rollback, seeded RNG isolation, no replacement and uniformity,
mixed/all-terminal batches, device copies, and critic integration.

Saved validation transitions at **32/62/122/202/402 jobs** with **4/5/8/12/15
workers** passed replay preparation and finite critic backward checks. A complete
saved 32-job episode under eight independent hidden validation scenarios retained
zero intermediate rewards, one negative terminal reward, and no terminal
successor. This small episode checks integration, not evaluation precision or
learning. GPU cases were skipped in the recorded CPU verification.

Format version is `observable-cpu-replay-v2`. Training checkpoints restore explicit
observable records, FIFO order, limits, byte totals and RNG position without
pickling live GraphState/PyG objects. Critic-only TD learning is implemented
in `structured_rl_critic_learning.md` and actor updates in
`structured_rl_actor_learning.md`. The in-memory collection/training loop is
implemented in `structured_rl_training.md`, persistence in
`structured_rl_checkpoints.md`; the recorded foundation suite ran **287 methods:
281 passed, 6 skipped** (five CUDA cases and Windows symlink creation).
The paired experiment/comparison runner and cluster launchers are also implemented.
Next is actual cluster verification and the controlled pilot, then the final study.
Keep all new
Markdown in `md_files/`.
