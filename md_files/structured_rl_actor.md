# Pretrained actor and frozen buffers

Updated: 2026-10-26 (documentation only; no checks rerun). [Start here](SRL_READMY.md).

**Research role:** this implemented bundle is the zero-shot COAML baseline and
the initialization for COAML-to-SRL fine-tuning under target duration laws.
`rl.policy_factory.build_policy()` also supplies a randomly initialized actor
with the same architecture for scratch SRL.
The source GNN was pretrained with COAML on uniform distributions, as specified
by the user; its historical training split manifest is unavailable. The trainer
and paired comparison runner are implemented; production adaptation and
generalization results remain pending.

`rl.actor.load_pretrained_bundle()` loads two independent model instances from
`checkpoints/SimpleLinkValuePredictor_Coaml.pth`, using the checkpoint's saved
configuration and strictly matching its weights. Relative checkpoint paths
resolve from the project root, regardless of the working directory. The
checkpoint is never overwritten.

The actor uses the existing `SimpleLinkValuePredictor` and legacy graphs with
12 node features and 6 encoder edge attributes. Unsupported model names,
convolutions, feature dimensions, or weight/configuration mismatches fail
clearly rather than substituting another configuration.

The existing checkpoint contains a NumPy float64 metric. Loading uses PyTorch's
restricted `weights_only=True` deserializer with a scoped allowlist for that
known scalar metadata. Other unsupported metadata is rejected; the loader does
not fall back to unrestricted pickle loading or change the default allowlist.

```python
import torch

from rl.actor import load_pretrained_bundle
from rl.matching_adapter import solve_progress_matching
from rl.scheduling_env import SchedulingEnv

actor, buffer_policy = load_pretrained_bundle(device="cpu")
env = SchedulingEnv()
graph = env.reset(problem)  # Existing lib.problem.Problem instance.
done = False

while not done:
    with torch.no_grad():
        theta = actor.edge_scores(graph)
        buffers = buffer_policy.predict(graph)
        src, dst = graph.edges_eval_index
        action = solve_progress_matching(src, dst, theta)
    graph, done, info = env.step(action, buffers=buffers)

schedule = env.schedule
```

`StructuredActor.edge_scores(graph)` returns raw utilities `[P]` aligned with
`graph.edges_eval_index`. It retains the computation graph when called outside
`torch.no_grad()`, allowing gradients to reach the encoder and utility head.
Both loaded models start in evaluation mode; evaluation mode does not disable
actor gradients. `ActorLearner` temporarily uses evaluation mode with autograd
enabled for actor updates and restores the previous module flags.

`FrozenBufferPolicy.predict(graph)` returns binary `torch.long` buffers `[P]`
using the legacy strict threshold `prediction > 0.5`. Its parameters are frozen,
its prediction runs without gradients, and `train()` keeps it in evaluation
mode. Actor and buffer parameters occupy independent storage. Only this model
supplies buffers in the pretrained bundle; `build_policy(buffer_mode="zero")`
uses a parameter-free zero-buffer policy instead. The binary machine-tail
buffer interpretation is retained from legacy inference and differs from the
supervised earliest-feasible-start offset target; see the [review](SRL_READMY.md).

The wrappers transfer graph tensors to their model's device without mutating
the input observation. Outputs remain on the corresponding model's device.
The matching adapter and environment accept those outputs directly.

For a reusable deterministic rollout, call
`srl.construct_srl_schedule.construct_schedule(problem, actor, buffer_policy)`.
It returns a complete `Schedule`, validates transitions through `SchedulingEnv`,
and restores the actor's previous training/evaluation mode.

Run `srl/construct_srl_schedule.py` directly in PyCharm. Its final
`main(...)` call exposes the checkpoint, problem path, and device as ordinary
Python arguments. The defaults run the built-in four-job demonstration.

```python
from srl.construct_srl_schedule import main

schedule = main()  # Default checkpoint, demo problem, CPU.

# For a serialized Problem and another compatible checkpoint:
schedule = main(
    checkpoint="checkpoints/SimpleLinkValuePredictor_Coaml.pth",
    problem="data/problems/example.json",
    device="cpu",
)
```

Set `problem=None` to use the demo, and `device="cuda"` when CUDA is available.
Relative checkpoint and problem paths resolve from the project root. `main()`
prints model configuration, makespan, worker sequences, and starting times as
JSON, and returns the constructed `Schedule` for inspection. It writes no files
and does not parse command-line arguments.

Focused test command for a future check with the configured project interpreter:

```powershell
python -B -m unittest tests.test_srl_matching tests.test_srl_environment tests.test_srl_actor -v
```

Tests cover strict loading, the legacy NumPy metadata, raw scores and edge
ordering, gradients, buffer thresholding, frozen-policy independence after an
actor update, and complete schedule construction. The actual checkpoint test
runs when the pretrained file exists; the CUDA test runs only when CUDA is
available. Synthetic checkpoints keep the remaining tests independent of the
pretrained artifact. Finite-discrete rewards and their environment wrapper are
implemented; actor and critic updates, training orchestration, and full resume
are implemented in the corresponding component guides. At the actor-learning
milestone, the recorded focused run had 242 passes and six skips (five CUDA
cases and Windows symlink creation). This is historical integration evidence;
see [the plan](structured_rl_plan.md) for the later recorded checks.

## Controlled initialization and baseline comparison

- `rl.policy_factory.build_policy()` now supports seeded scratch initialization
  of all encoder/head layers and strict COAML loading using the same recorded
  architecture. It preserves global RNG state. `load_pretrained_bundle()` retains
  its original pretrained-only behavior.
- `buffer_mode="pretrained"` supplies independent frozen copies of the original
  buffer model; `"zero"` supplies a parameter-free zero policy. Actors retain
  gradients, and inference bundles preserve configuration, weights, provenance,
  and observation/reward versions through restricted strict loading.
- `srl/compare_srl_baselines.py` pairs COAML and untrained scratch seeds on the
  same validation observations and execution banks. Reports include raw metrics,
  state/data hashes, runtimes, and seed/config provenance. See
  `structured_rl_baselines.md` for factory, persistence, and runner APIs.
- Compare zero-shot COAML, scratch SRL, and COAML-to-SRL under identical data,
  observable features, decoder, reward versions, budgets, and validation rules.
  Critics and replay start fresh for each SRL run.
- The working main setting shares the same frozen pretrained buffer model.
  Label the random arm “scratch actor with shared pretrained buffers.” Repeat
  with zero buffers for every arm to study a fully unpretrained scratch system.
  Learned buffers are a separate study. This buffer choice is an explicit
  assumption pending user clarification.

## Empirical observations for unknown execution laws

The working contract permits historical/calibration samples but hides true
families, parameters, support bounds, and future realizations from both models.
The new `rl/stochastic_instances.py` adapter supplies an empirical `Problem`
built only from fixed independent calibration observations. Persisted instances
and hidden sources are prepared by `srl/prepare_srl_instances.py`; pass only
`observed.problem` to graph construction or the model rollout helper.

The actor and frozen buffers receive the same proxy graph and edge order. True
normal-plus-exponential draws belong to a separate hidden sampler and may exceed
observed extrema. Never fit actor features from reward/test banks or pass hidden
analytic laws into the graph builder.

Preserve the 12-node-feature / six-edge-feature contract for the primary
comparison. Its limited summaries may restrict discrimination between laws;
expansion is a separate architecture experiment. A saved 32-job empirical
instance was constructed successfully with the actual pretrained checkpoint.
See `structured_rl_instances.md` for loading and `structured_rl_rewards.md` for
the implemented independent hidden-execution evaluator and reward environment.
Those interfaces retain calibration-only actor graphs, accept out-of-calibration
durations, and leave the pretrained checkpoint unchanged. Scratch initialization
and shared-buffer/zero-buffer baselines are implemented. Full observable critic
input state and paired batching are also implemented in `structured_rl_graph_state.md`.
Actor features and supplied edge order are preserved, including across
different-size batches; score slicing retains actor gradients. Terminal graphs
have empty actor slices and must be skipped during actor decoding. The
whole-matching Q critic is implemented separately with fresh weights and
critic-only gradients; see `structured_rl_critic.md`. Bounded CPU replay is also
implemented in `structured_rl_replay.md`. Critic-only TD updates are implemented
in `structured_rl_critic_learning.md`, preserving actor/buffer weights and
existing actor gradients during critic steps. Structured actor learning is now
implemented separately in `structured_rl_actor_learning.md`, preserving critic
weights/gradients during actor steps. `rl/trainer.py` connects collection,
warmup/cadence, replay, and fixed-bank validation; `rl/training_checkpoint.py`
persists full sessions and best policies. The paired experiment/comparison
runner and Slurm launchers are implemented. Remaining work is cluster
verification, the controlled pilot, and the final study with distribution
controls; see [the cluster guide](structured_rl_cluster.md).
