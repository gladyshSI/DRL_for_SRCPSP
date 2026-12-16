"""Restricted, atomic SRL checkpoints and episode-boundary continuation.

Only tensors and primitive containers go on disk. PyG/Data, GraphState,
Transition, models, optimizers and hidden sources are never pickled as objects.
"""

from dataclasses import asdict, fields
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import platform
from pickle import UnpicklingError
import random
import sys
import tempfile
from uuid import uuid4

import numpy as np
import scipy
import torch
import torch_geometric
from torch_geometric.data import Data

from rl.actor import FrozenBufferPolicy, StructuredActor
from rl.actor_learning import ACTOR_LEARNING_VERSION, ACTOR_TARGET_VERSION
from rl.objectives import WEIGHTED_OBJECTIVE_VERSION
from rl.baselines import scenario_fingerprint
from rl.critic_learning import CRITIC_LEARNING_VERSION, _compatible
from rl.graph_dataset import PROJECT_ROOT
from rl.graph_state import CRITIC_STATE_VERSION, GraphState
from rl.instance_dataset import _project_path
from rl.policy_factory import (POLICY_FORMAT_VERSION, PolicyBundle, ZeroBufferPolicy, _json_copy,
                               _modes, _new_model, save_policy, state_fingerprint)
from rl.replay_buffer import REPLAY_FORMAT_VERSION, ReplayBuffer, Transition
from rl.rewards import SUPPORT_INDEPENDENT_REWARD_VERSION
from rl.stochastic_instances import OBSERVATION_VERSION
from rl.trainer import TRAINER_VERSION, SRLTrainer, TrainingConfig, TrainingDataset, _int


TRAINING_CHECKPOINT_VERSION = "structured-training-checkpoint-v2"
_VERSIONS = {"trainer": TRAINER_VERSION, "policy": POLICY_FORMAT_VERSION,
             "observation": OBSERVATION_VERSION, "critic_state": CRITIC_STATE_VERSION,
             "replay": REPLAY_FORMAT_VERSION, "reward": SUPPORT_INDEPENDENT_REWARD_VERSION,
             "actor_learning": ACTOR_LEARNING_VERSION, "critic_learning": CRITIC_LEARNING_VERSION,
             "actor_targets": ACTOR_TARGET_VERSION, "weighted_objective": WEIGHTED_OBJECTIVE_VERSION}
_IMPLEMENTATIONS = (
    "rl/training_checkpoint.py", "rl/trainer.py", "rl/actor_learning.py", "rl/critic_learning.py",
    "rl/actor.py", "rl/policy_factory.py", "rl/critic.py", "rl/graph_state.py", "rl/state_batching.py",
    "rl/replay_buffer.py", "rl/matching_adapter.py", "rl/rewards.py", "rl/hidden_reward_env.py",
    "rl/scheduling_env.py", "rl/instance_dataset.py", "rl/stochastic_instances.py", "rl/duration_samplers.py",
    "rl/graph_dataset.py", "gnn_models/link_value_prediction.py", "lib/schedule.py",
    "lib/problem.py", "lib/job.py", "lib/graph.py", "lib/distribution.py",
    "experiments/use_coaml_model_for_sch.py", "engines/link_value_train_coaml.py",
    "srl/construct_srl_schedule.py",
    "rl/objectives.py",
    "rl/diagnostics.py",
)


def _implementations():
    return {name: hashlib.sha256((PROJECT_ROOT / name).read_bytes()).hexdigest() for name in _IMPLEMENTATIONS}


def _environment():
    return {"python": list(sys.version_info[:3]), "platform": sys.platform, "machine": platform.machine(),
            "torch": str(torch.__version__), "torch_build": hashlib.sha256(torch.__config__.show().encode()).hexdigest(),
            "numpy": np.__version__, "scipy": scipy.__version__, "pyg": torch_geometric.__version__,
            "torch_threads": torch.get_num_threads(), "interop_threads": torch.get_num_interop_threads(),
            "deterministic": torch.are_deterministic_algorithms_enabled(),
            "mkldnn": torch.backends.mkldnn.enabled,
            "cudnn_deterministic": torch.backends.cudnn.deterministic,
            "cudnn_benchmark": torch.backends.cudnn.benchmark,
            "matmul_tf32": torch.backends.cuda.matmul.allow_tf32,
            "matmul_precision": torch.get_float32_matmul_precision()}


def _tree(value):
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().contiguous().clone()
    if type(value) is dict:
        return {key: _tree(item) for key, item in value.items()}
    if type(value) in (list, tuple):
        return type(value)(_tree(item) for item in value)
    if value is None or type(value) in (str, int, float, bool):
        return value
    raise ValueError(f"Unsupported checkpoint value: {type(value).__name__}")


def _digest(value):
    """Integrity checksum independent of torch.save's zip/container bytes."""
    digest = hashlib.sha256()

    def visit(item):
        if isinstance(item, torch.Tensor):
            tensor = item.detach().cpu().contiguous()
            digest.update(json.dumps(["tensor", str(tensor.dtype), list(tensor.shape)]).encode())
            digest.update(tensor.reshape(-1).view(torch.uint8).numpy().tobytes())
        elif type(item) is dict:
            digest.update(f"dict:{len(item)}:".encode())
            for key in sorted(item, key=lambda k: (type(k).__name__, str(k))):
                visit(key)
                visit(item[key])
        elif type(item) in (tuple, list):
            digest.update(f"{type(item).__name__}:{len(item)}:".encode())
            for child in item:
                visit(child)
        elif item is None or type(item) in (str, int, float, bool):
            digest.update(json.dumps([type(item).__name__, item], allow_nan=False).encode())
        else:
            raise ValueError("Checkpoint contains nonprimitive metadata")
    visit(value)
    return digest.hexdigest()


def _output(path, trainer):
    output = _project_path(path, trainer.dataset.root)
    if (output.is_relative_to(trainer.dataset.root / "data/occidata/graphs")
            or output.is_relative_to(trainer.dataset.path.parent)):
        raise ValueError("Checkpoint outputs must be outside source graphs and instance artifacts")
    return output


def _atomic_new(path, write):
    """Publish a complete new file, with no replacement of any existing path."""
    if path.exists():
        raise FileExistsError(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".srl_stage_", dir=path.parent) as directory:
        stage = Path(directory) / path.name
        write(stage)
        with stage.open("r+b") as handle:
            os.fsync(handle.fileno())
        if os.name == "nt":
            os.rename(stage, path)  # Windows rename fails when destination exists.
        else:
            os.link(stage, path)  # Atomic and no-replace on POSIX.
    return path


def _state(state):
    if state is None:
        return None
    return {field.name: (getattr(state, field.name).to_dict() if field.name in ("actor", "critic")
                         and getattr(state, field.name) is not None else getattr(state, field.name))
            for field in fields(GraphState)}


def _restore_state(payload):
    if payload is None:
        return None
    if not isinstance(payload, dict) or set(payload) != {f.name for f in fields(GraphState)}:
        raise ValueError("Invalid replay GraphState schema")
    values = dict(payload)
    for name in ("actor", "critic"):
        if values[name] is not None:
            values[name] = Data(**values[name])
    return GraphState(**values)


def _replay_payload(replay):
    records = []
    for transition, _ in replay._entries:
        owned = transition.snapshot()
        records.append({"state": _state(owned.state), "action": owned.action, "buffers": owned.buffers,
                        "reward": owned.reward, "next_state": _state(owned.next_state), "done": owned.done})
    return {"max_entries": replay.max_entries, "max_bytes": replay.max_bytes, "size_bytes": replay.size_bytes,
            "rng": replay._rng.getstate(), "records": records}


def _restore_replay(payload, trainer):
    c = trainer.config
    if payload["max_entries"] != c.replay_max_entries or payload["max_bytes"] != c.replay_max_bytes:
        raise ValueError("Replay limits disagree with training configuration")
    replay = ReplayBuffer(c.replay_max_entries, c.replay_max_bytes)
    for row in payload["records"]:
        transition = Transition(_restore_state(row["state"]), row["action"], row["buffers"], row["reward"],
                                _restore_state(row["next_state"]), row["done"])
        if transition.state.instance_id not in trainer.dataset.train_ids:
            raise ValueError("Replay contains an instance outside the selected training split")
        if replay.add(transition):
            raise ValueError("Saved replay no longer fits its recorded limits")
    if replay.size_bytes != payload["size_bytes"]:
        raise ValueError("Replay retained-byte accounting changed on reload")
    replay._rng.setstate(payload["rng"])
    return replay


def _policy_payload(bundle):
    return {"metadata": bundle.metadata, "provenance": bundle.provenance,
            "actor": _tree(dict(bundle.actor.model.state_dict())),
            "buffers": _tree(dict(bundle.buffer_policy.model.state_dict()))
            if isinstance(bundle.buffer_policy, FrozenBufferPolicy) else None,
            "fingerprints": bundle.fingerprints()}


def _load_weights(model, state):
    expected = model.state_dict()
    if (not isinstance(state, dict) or set(state) != set(expected)
            or any(not isinstance(v, torch.Tensor) or v.shape != expected[k].shape or v.dtype != expected[k].dtype
                   or not torch.isfinite(v).all() for k, v in state.items())):
        raise ValueError("Model weights have incompatible names, shapes, dtypes or values")
    model.load_state_dict(state, strict=True)


def _restore_policy(payload, device):
    metadata = _json_copy(payload["metadata"])
    _modes(metadata["init_mode"], metadata["buffer_mode"])
    if (metadata["observation_version"] != OBSERVATION_VERSION
            or metadata["reward_version"] not in (SUPPORT_INDEPENDENT_REWARD_VERSION, WEIGHTED_OBJECTIVE_VERSION)):
        raise ValueError("Policy feature/reward versions are incompatible")
    with torch.random.fork_rng(devices=[]):
        actor = StructuredActor(_new_model(metadata["model_config"]))
        _load_weights(actor.model, payload["actor"])
        if metadata["buffer_mode"] == "pretrained":
            buffers = FrozenBufferPolicy(_new_model(metadata["model_config"]), metadata.get("buffer_threshold", 0.5))
            _load_weights(buffers.model, payload["buffers"])
        else:
            buffers = ZeroBufferPolicy()
            if payload["buffers"] is not None:
                raise ValueError("Zero-buffer checkpoint contains buffer weights")
        bundle = PolicyBundle(actor.to(device).eval(), buffers.to(device), metadata, payload["provenance"])
    if bundle.fingerprints() != payload["fingerprints"]:
        raise ValueError("Policy fingerprint mismatch")
    return bundle


def _models(trainer):
    return {"actor": trainer.policy.actor, "buffers": trainer.policy.buffer_policy,
            "critic": trainer.critic, "target": trainer.critic_learner.target}


def _global_rng():
    numpy = np.random.get_state()
    return {"python": random.getstate(),
            "numpy": (numpy[0], torch.from_numpy(numpy[1].astype(np.int64)), *numpy[2:]),
            "torch": torch.get_rng_state().clone(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_initialized() else []}


def _checked_global_rng(payload):
    # Validate with private generators before changing any caller RNG state.
    random.Random().setstate(payload["python"])
    numpy = payload["numpy"]
    numpy_state = (numpy[0], numpy[1].numpy().astype(np.uint32), *numpy[2:])
    np.random.RandomState().set_state(numpy_state)
    torch.Generator(device="cpu").set_state(payload["torch"])
    if payload["cuda"]:
        if not torch.cuda.is_available() or len(payload["cuda"]) != torch.cuda.device_count():
            raise ValueError("Resume requires the saved CUDA RNG device configuration")
        for index, state in enumerate(payload["cuda"]):
            torch.Generator(device=f"cuda:{index}").set_state(state)
    return numpy_state


def _boundary(trainer):
    if not isinstance(trainer, SRLTrainer) or not trainer.at_episode_boundary:
        raise ValueError("Save requires an SRLTrainer at a completed episode boundary")
    if len(trainer._episodes) != trainer.completed_episodes:
        raise ValueError("Episode counters/history disagree")
    trainer.report()  # Verify manifests, finite diagnostics and frozen buffers.
    _compatible(trainer.critic, trainer.critic_learner.target)
    for name, model in _models(trainer).items():
        if name in ("buffers", "target") and (any(m.training for m in model.modules())
                                                or any(p.requires_grad or p.grad is not None for p in model.parameters())):
            raise ValueError("Buffer/target models must remain frozen and in eval mode")
        if any(v.is_floating_point() and v.dtype != torch.float32 for v in model.state_dict().values()):
            raise ValueError("Training checkpoints currently support float32 model weights")
        if any(p.grad is not None and not torch.isfinite(p.grad).all() for p in model.parameters()):
            raise ValueError("Cannot save nonfinite model gradients")


def save_training_checkpoint(trainer: SRLTrainer, path: str | Path) -> Path:
    """Save an independent, self-contained model/training snapshot atomically."""
    _boundary(trainer)
    models = _models(trainer)
    payload = {"format_version": TRAINING_CHECKPOINT_VERSION, "versions": dict(_VERSIONS),
               "environment": _environment(), "implementation": _implementations(),
               "config": asdict(trainer.config), "dataset": trainer.dataset.metadata(),
               "policy": _policy_payload(trainer.policy), "critic": _tree(dict(trainer.critic.state_dict())),
               "target": _tree(dict(trainer.critic_learner.target.state_dict())),
               "actor_config": trainer.actor_learner.config, "critic_config": trainer.critic_learner.config,
               "actor_optimizer": _tree(trainer.actor_learner.optimizer.state_dict()),
               "critic_optimizer": _tree(trainer.critic_learner.optimizer.state_dict()),
               "modes": {name: {k: m.training for k, m in model.named_modules()} for name, model in models.items()},
               "gradients": {name: {k: None if p.grad is None else _tree(p.grad)
                                    for k, p in model.named_parameters()} for name, model in models.items()},
               "replay": _replay_payload(trainer.replay),
               "counters": {"episodes": trainer.completed_episodes, "transitions": trainer.transitions,
                            "actor": trainer.actor_learner.update_count, "critic": trainer.critic_learner.update_count,
                            "reward_draws": dict(trainer._reward_draws)},
               "episodes": _json_copy(trainer._episodes), "validations": _json_copy(trainer._validations),
               "best": _json_copy(trainer._best), "best_actor": _tree(trainer.best_actor_state),
               "initial_fingerprints": dict(trainer._initial_fingerprints),
               "validation_banks": {key: value[1] for key, value in trainer._validation_banks.items()},
               "rng": {"global": _global_rng(), "instances": trainer._instance_rng.getstate(),
                       "matching": trainer.actor_learner.sampler.get_rng_state()}}
    payload["sha256"] = _digest(payload)
    return _atomic_new(_output(path, trainer), lambda stage: torch.save(payload, stage))


def _optimizer(optimizer, payload):
    expected = optimizer.state_dict()
    if payload["param_groups"] != expected["param_groups"]:
        raise ValueError("Optimizer parameter groups/settings disagree with training configuration")
    parameters = [p for group in optimizer.param_groups for p in group["params"]]
    ids = [i for group in payload["param_groups"] for i in group["params"]]
    mapping = dict(zip(ids, parameters))
    if not set(payload["state"]).issubset(mapping):
        raise ValueError("Unknown optimizer parameter")
    for key, values in payload["state"].items():
        if set(values) != {"step", "exp_avg", "exp_avg_sq"}:
            raise ValueError("Invalid Adam state schema")
        for name, tensor in values.items():
            if (not isinstance(tensor, torch.Tensor) or not torch.isfinite(tensor).all()
                    or tensor.shape != (() if name == "step" else mapping[key].shape)
                    or (name != "step" and tensor.dtype != mapping[key].dtype)):
                raise ValueError("Invalid optimizer moment shape/dtype/value")
    optimizer.load_state_dict(payload)


def _restore_histories(trainer, payload):
    counters = payload["counters"]
    for name in ("episodes", "transitions", "actor", "critic"):
        _int(counters[name], name)
    episodes = _json_copy(payload["episodes"])
    validations = _json_copy(payload["validations"])
    if (len(episodes) != counters["episodes"] or [r["episode"] for r in episodes] != list(range(1, len(episodes)+1))
            or sum(r["transitions"] for r in episodes) != counters["transitions"]
            or sum(r["critic_updates"] for r in episodes) != counters["critic"]
            or sum(r["actor_updates"] for r in episodes) != counters["actor"]):
        raise ValueError("Training counters disagree with episode history")
    draws = {}
    for row in episodes:
        key = row["instance_id"]
        if key not in trainer.dataset.train_ids or row["split"] != "train" or row["scenario_draw_index"] != draws.get(key, 0):
            raise ValueError("Episode split/reward draw history is inconsistent")
        draws[key] = draws.get(key, 0) + 1
    if draws != counters["reward_draws"]:
        raise ValueError("Reward draw counters disagree with episode history")
    last = -1
    for validation in validations:
        if not last <= validation["episode"] <= counters["episodes"]:
            raise ValueError("Validation episode history is inconsistent")
        last = validation["episode"]
        if tuple(r["instance_id"] for r in validation["records"]) != trainer.dataset.validation_ids:
            raise ValueError("Validation history disagrees with selected pool")
    if bool(validations) != (payload["best"] is not None and payload["best_actor"] is not None):
        raise ValueError("Best actor/validation metadata is missing")
    if validations:
        best = min(validations, key=lambda row: tuple(row["selection_key"]))
        if payload["best"] != {k: v for k, v in best.items() if k != "records"}:
            raise ValueError("Best validation selection is inconsistent")
        model_state = {key.removeprefix("model."): value for key, value in payload["best_actor"].items()}
        if state_fingerprint(model_state) != best["actor_sha256"]:
            raise ValueError("Best actor fingerprint disagrees with validation")
        expected = trainer.policy.actor.state_dict()
        if (payload["best_actor"].keys() != expected.keys()
                or any(v.shape != expected[k].shape or v.dtype != expected[k].dtype for k, v in payload["best_actor"].items())):
            raise ValueError("Best actor schema disagrees with online actor")
    trainer._completed_episodes, trainer._transitions = counters["episodes"], counters["transitions"]
    trainer.actor_learner._update_count, trainer.critic_learner._update_count = counters["actor"], counters["critic"]
    trainer._reward_draws, trainer._episodes, trainer._validations = draws, episodes, validations
    trainer._best, trainer._best_actor = _json_copy(payload["best"]), _tree(payload["best_actor"])


def _load_training_checkpoint(path, *, project_root, device, expected_config):
    """Rebuild a new trainer; restore caller RNGs only after full validation.

    Exact continuation requires the saved software, code, device and thread
    configuration. The original COAML file is unnecessary; dataset artifacts
    remain required. Portable inference uses the separate best-policy bundle.
    """
    root = Path(project_root).resolve()
    path = _project_path(path, root)
    try:
        payload = torch.load(path, map_location="cpu", weights_only=True)
    except (UnpicklingError, RuntimeError, EOFError) as error:
        raise ValueError("Unsupported or incomplete training checkpoint") from error
    if not isinstance(payload, dict) or payload.get("format_version") != TRAINING_CHECKPOINT_VERSION:
        raise ValueError("Unsupported training checkpoint version")
    expected_hash = payload.pop("sha256", None)
    if expected_hash != _digest(payload):
        raise ValueError("Training checkpoint integrity checksum mismatch")
    if payload["versions"] != _VERSIONS or payload["implementation"] != _implementations():
        raise ValueError("Training code/feature/reward versions changed; exact resume is incompatible")
    if payload["environment"] != _environment():
        raise ValueError("Resume requires the saved software/backend/thread configuration")
    config = TrainingConfig(**payload["config"])
    if expected_config is not None and expected_config != config:
        raise ValueError("Requested training configuration differs from the checkpoint")
    if device is not None and str(torch.device(device)) != config.device:
        raise ValueError("Exact resume requires the saved training device")
    metadata = payload["dataset"]
    dataset = TrainingDataset(metadata["dataset_manifest"], project_root=root, **metadata["selection"])
    if dataset.metadata() != metadata:
        raise ValueError("Dataset manifests, splits or selected pools changed since checkpointing")
    policy = _restore_policy(payload["policy"], config.device)
    trainer = SRLTrainer(policy, dataset, config)
    if trainer.actor_learner.config != payload["actor_config"] or trainer.critic_learner.config != payload["critic_config"]:
        raise ValueError("Learner settings disagree with saved configuration")
    _load_weights(trainer.critic, payload["critic"])
    _load_weights(trainer.critic_learner.target, payload["target"])
    _optimizer(trainer.actor_learner.optimizer, payload["actor_optimizer"])
    _optimizer(trainer.critic_learner.optimizer, payload["critic_optimizer"])
    _restore_histories(trainer, payload)
    trainer._initial_fingerprints = dict(payload["initial_fingerprints"])
    trainer.replay = _restore_replay(payload["replay"], trainer)
    for name, model in _models(trainer).items():
        modules, gradients = dict(model.named_modules()), payload["gradients"][name]
        if set(payload["modes"][name]) != set(modules) or set(gradients) != set(dict(model.named_parameters())):
            raise ValueError("Model mode/gradient schema changed")
        for key, mode in payload["modes"][name].items():
            if type(mode) is not bool:
                raise ValueError("Invalid model mode")
            modules[key].training = mode
        for key, parameter in model.named_parameters():
            value = gradients[key]
            if value is not None:
                if (not parameter.requires_grad or value.shape != parameter.shape or value.dtype != parameter.dtype
                        or not torch.isfinite(value).all()):
                    raise ValueError("Invalid saved parameter gradient")
                parameter.grad = value.to(parameter.device).clone()
    trainer._instance_rng.setstate(payload["rng"]["instances"])
    trainer.actor_learner.sampler.set_rng_state(payload["rng"]["matching"])
    for instance_id, saved_hash in payload["validation_banks"].items():
        _, source = dataset.load(instance_id, split="validation")
        bank = source.sample_execution(config.validation_scenarios, stream="validation", draw_index=config.validation_draw_index)
        if scenario_fingerprint(bank) != saved_hash:
            raise ValueError("Regenerated validation bank differs from checkpoint")
        bank.flags.writeable = False
        trainer._validation_banks[instance_id] = bank, saved_hash
    numpy_rng = _checked_global_rng(payload["rng"]["global"])
    _boundary(trainer)
    random.setstate(payload["rng"]["global"]["python"])
    np.random.set_state(numpy_rng)
    torch.set_rng_state(payload["rng"]["global"]["torch"])
    if payload["rng"]["global"]["cuda"]:
        torch.cuda.set_rng_state_all(payload["rng"]["global"]["cuda"])
    return trainer


def load_training_checkpoint(path: str | Path, *, project_root=PROJECT_ROOT, device=None,
                             expected_config: TrainingConfig | None = None) -> SRLTrainer:
    """Restore a fresh trainer after schema, provenance and integrity checks.

    Saved software, device and thread settings must match. Global RNG states
    are restored only after validation succeeds. Inference bundles support
    portable device loading through policy_factory.load_policy().
    """
    try:
        return _load_training_checkpoint(path, project_root=project_root, device=device,
                                         expected_config=expected_config)
    except (KeyError, TypeError, AttributeError, IndexError, RuntimeError) as error:
        raise ValueError(f"Invalid or incompatible training checkpoint: {error}") from error


def save_best_policy(trainer: SRLTrainer, path: str | Path) -> Path:
    """Export the best actor as the existing portable load_policy() format."""
    _boundary(trainer)
    if trainer._best_actor is None:
        raise ValueError("Validate at least once before exporting the best policy")
    with torch.random.fork_rng(devices=[]):
        actor = StructuredActor(_new_model(trainer.policy.metadata["model_config"]))
        _load_weights(actor, trainer.best_actor_state)
        bundle = PolicyBundle(actor.eval(), trainer.policy.buffer_policy, trainer.policy.metadata)
        provenance = {"training_checkpoint_version": TRAINING_CHECKPOINT_VERSION,
                      "versions": dict(_VERSIONS), "dataset": trainer.dataset.metadata(),
                      "training_config": asdict(trainer.config), "validation": _json_copy(trainer._best),
                      "initial_fingerprints": dict(trainer._initial_fingerprints)}
        return _atomic_new(_output(path, trainer), lambda stage: save_policy(bundle, stage, provenance=provenance))


class RunCheckpoints:
    """Write uniquely named best/continuation/report files in a new run folder."""

    def __init__(self, trainer, output_dir=None, every=100):
        self.every = _int(every, "checkpoint_every", 1)
        if output_dir is None:
            name = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ_") + uuid4().hex[:8]
            output_dir = Path("data/structured_rl/runs") / name
        self.directory = _output(output_dir, trainer)
        self.directory.mkdir(parents=True, exist_ok=False)
        self._best_key = None
        self._saved_episodes = set()
        self.last_checkpoint = self.best_policy = self.report_path = None

    def _best(self, trainer):
        if trainer._best is None:
            return
        key = (trainer._best["episode"], trainer._best["actor_sha256"])
        if key != self._best_key:
            self.best_policy = save_best_policy(trainer, self.directory / f"best_episode_{key[0]:08d}.pt")
            self._best_key = key

    def _save(self, trainer):
        if trainer.completed_episodes in self._saved_episodes:
            return
        suffix = f"episode_{trainer.completed_episodes:08d}"
        self.last_checkpoint = save_training_checkpoint(trainer, self.directory / f"training_{suffix}.pt")
        report = trainer.report()
        self.report_path = _atomic_new(self.directory / f"report_{suffix}.json",
                                      lambda stage: stage.write_text(json.dumps(report, indent=2, allow_nan=False)+"\n", encoding="utf-8"))
        self._saved_episodes.add(trainer.completed_episodes)

    def after_episode(self, trainer):
        self._best(trainer)
        if trainer.completed_episodes % self.every == 0:
            self._save(trainer)

    def finish(self, trainer):
        self._best(trainer)
        self._save(trainer)
