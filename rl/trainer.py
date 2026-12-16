"""SRL collection, replay updates, warmup and fixed-bank validation."""

from collections import OrderedDict
from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path
import random
from time import perf_counter

import numpy as np
import torch

from rl.actor_learning import ActorLearner
from rl.baselines import scenario_fingerprint
from rl.critic import build_critic
from rl.critic_learning import CriticLearner, _evaluation, _number
from rl.duration_samplers import derive_seed
from rl.graph_dataset import PROJECT_ROOT
from rl.hidden_reward_env import HiddenRewardSchedulingEnv
from rl.instance_dataset import DEFAULT_INSTANCE_DIR, _project_path, _read_graph_index, load_prepared_instance
from rl.policy_factory import PolicyBundle, clone_policy
from rl.objectives import ObjectiveConfig
from rl.replay_buffer import DEFAULT_MAX_BYTES, DEFAULT_MAX_ENTRIES, ReplayBuffer, Transition
from rl.rewards import SUPPORT_INDEPENDENT_REWARD_VERSION, evaluate_execution_schedule, support_independent_reward
from rl.state_batching import batch_graph_states
from rl.stochastic_instances import OBSERVATION_VERSION
from srl.construct_srl_schedule import construct_schedule


TRAINER_VERSION = "structured-training-loop-v1"


def _int(value, name, minimum=0):
    if type(value) is not int or value < minimum or value >= 2**63:
        raise ValueError(f"{name} must be an integer in [{minimum}, 2**63)")
    return value


@dataclass(frozen=True)
class TrainingConfig:
    seed: int = 0
    batch_size: int = 16
    replay_max_entries: int = DEFAULT_MAX_ENTRIES
    replay_max_bytes: int = DEFAULT_MAX_BYTES
    train_scenarios: int = 64
    validation_scenarios: int = 512
    validation_draw_index: int = 0
    reward_chunk_size: int = 256
    warmup_episodes: int = 20
    warmup_critic_updates: int = 1000
    actor_update_every: int = 2
    validate_every: int = 100
    actor_learning_rate: float = 1e-5
    critic_learning_rate: float = 1e-3
    polyak_rate: float = 0.005
    max_grad_norm: float = 1.0
    temperature: float = 0.01
    n_candidates: int = 16
    n_fy_samples: int = 16
    forward_noise: float = 0.1
    backward_noise: float = 0.2
    fy_noise: float = 0.1
    critic_chunk_size: int = 16
    device: str = "cpu"
    objective: dict | None = None
    evaluation_device: str | None = None
    actor_target_estimator: str = "independent"
    skip_flat_actor_updates: bool = False

    def __post_init__(self):
        for name in ("seed", "validation_draw_index", "warmup_episodes", "warmup_critic_updates"):
            _int(getattr(self, name), name)
        for name in ("batch_size", "replay_max_entries", "replay_max_bytes", "train_scenarios",
                     "validation_scenarios", "reward_chunk_size", "actor_update_every", "validate_every",
                     "n_candidates", "n_fy_samples", "critic_chunk_size"):
            _int(getattr(self, name), name, 1)
        if self.batch_size > self.replay_max_entries:
            raise ValueError("Replay entry limit must hold at least one minibatch")
        for name in ("actor_learning_rate", "critic_learning_rate", "max_grad_norm", "temperature"):
            object.__setattr__(self, name, _number(getattr(self, name), name, positive=True))
        object.__setattr__(self, "polyak_rate", _number(self.polyak_rate, "polyak_rate", unit_interval=True))
        for name in ("forward_noise", "backward_noise", "fy_noise"):
            value = _number(getattr(self, name), name)
            if value < 0:
                raise ValueError("Noise scales must be nonnegative")
            object.__setattr__(self, name, value)
        object.__setattr__(self, "device", str(torch.device(self.device)))
        if self.objective is not None:
            object.__setattr__(self, "objective", ObjectiveConfig.parse(self.objective).to_dict())
        if self.evaluation_device is not None:
            object.__setattr__(self, "evaluation_device", str(torch.device(self.evaluation_device)))
        if self.actor_target_estimator not in ("independent", "shared_samples"):
            raise ValueError("Unknown actor target estimator")
        if type(self.skip_flat_actor_updates) is not bool:
            raise ValueError("skip_flat_actor_updates must be boolean")
        if self.actor_target_estimator == "shared_samples" and self.backward_noise != self.fy_noise:
            raise ValueError("Shared actor samples require identical backward and FY noise")


def actor_update_due(completed_episodes: int, critic_updates: int, config: TrainingConfig) -> bool:
    """Count the just-completed episode and just-finished critic update."""
    _int(completed_episodes, "completed_episodes")
    _int(critic_updates, "critic_updates")
    return (critic_updates > 0 and completed_episodes >= config.warmup_episodes
            and critic_updates >= config.warmup_critic_updates
            and critic_updates % config.actor_update_every == 0)


class TrainingDataset:
    """Approved, split-checked instance selection with a bounded verified cache."""

    def __init__(self, dataset_manifest_path=DEFAULT_INSTANCE_DIR / "instance_manifest.json", *,
                 job_counts=(32, 62, 122, 202, 402), train_instances_per_size=None,
                 validation_instances_per_size=1, max_cached_instances=8, project_root=PROJECT_ROOT,
                 diagnostic_instances_per_size=0):
        self.root = Path(project_root).resolve()
        self.path = _project_path(dataset_manifest_path, self.root)
        self._manifest_bytes = self.path.read_bytes()
        manifest = json.loads(self._manifest_bytes)
        if manifest.get("schema_version") != 1 or manifest.get("observation_version") != OBSERVATION_VERSION:
            raise ValueError("Unsupported instance manifest version")
        self.graph_path = _project_path(manifest["graph_manifest_path"], self.root)
        graph_rows, graph_hash = _read_graph_index(self.graph_path)
        if graph_hash != manifest["graph_manifest_sha256"]:
            raise ValueError("Graph manifest changed since instance preparation")
        authoritative = {row["path"]: row for row in graph_rows}
        self._graph_hash = graph_hash
        sizes = tuple(_int(n, "job count", 2) for n in job_counts)
        if not sizes or len(set(sizes)) != len(sizes):
            raise ValueError("job_counts must be nonempty and distinct")
        if train_instances_per_size is not None:
            _int(train_instances_per_size, "train_instances_per_size", 1)
        if validation_instances_per_size is not None:
            _int(validation_instances_per_size, "validation_instances_per_size", 1)
        self._cache_limit = _int(max_cached_instances, "max_cached_instances", 1)
        _int(diagnostic_instances_per_size, "diagnostic_instances_per_size")
        self._cache = OrderedDict()
        rows, groups = {}, {}
        for row in manifest["records"]:
            graph = authoritative.get(row["graph_path"])
            if (graph is None or row["split"] != graph["split"] or row["n_jobs"] != graph["n_jobs"]
                    or row["graph_fingerprint"] != graph["graph_fingerprint"]):
                raise ValueError("Instance index does not inherit authoritative graph metadata")
            if row["instance_id"] in rows:
                raise ValueError("Repeated instance identifier")
            if groups.setdefault(row["graph_fingerprint"], row["split"]) != row["split"]:
                raise ValueError("Graph variants cross dataset splits")
            rows[row["instance_id"]] = row
        selected = {"train": [], "validation": []}
        for split, limit in (("train", train_instances_per_size), ("validation", validation_instances_per_size)):
            for size in sizes:
                candidates = sorted((r for r in rows.values() if r["split"] == split and r["n_jobs"] == size),
                                    key=lambda r: (r["graph_path"], r["instance_id"]))
                if not candidates or (limit is not None and len(candidates) < limit):
                    raise ValueError(f"Insufficient {split} instances for job count {size}")
                selected[split].extend(r["instance_id"] for r in (candidates if limit is None else candidates[:limit]))
        self.train_ids = tuple(selected["train"])
        self.validation_ids = tuple(selected["validation"])
        diagnostic = []
        if diagnostic_instances_per_size:
            trained_topologies = {rows[i]["graph_fingerprint"] for i in self.train_ids}
            for size in sizes:
                candidates = sorted((r for r in rows.values() if r["split"] == "train" and r["n_jobs"] == size
                                     and r["graph_fingerprint"] not in trained_topologies),
                                    key=lambda r: (r["graph_path"], r["instance_id"]))
                unique = {}
                for candidate in candidates:
                    unique.setdefault(candidate["graph_fingerprint"], candidate["instance_id"])
                if len(unique) < diagnostic_instances_per_size:
                    raise ValueError("Insufficient reserved training topologies for diagnostics; limit the training pool")
                diagnostic.extend(list(unique.values())[:diagnostic_instances_per_size])
        self.diagnostic_ids = tuple(diagnostic)
        self._rows = {instance_id: rows[instance_id] for ids in selected.values() for instance_id in ids}
        self._selection = {"job_counts": list(sizes), "train_instances_per_size": train_instances_per_size,
                           "validation_instances_per_size": validation_instances_per_size,
                           "max_cached_instances": self._cache_limit}
        if diagnostic_instances_per_size:
            self._selection["diagnostic_instances_per_size"] = diagnostic_instances_per_size

    def verify_unchanged(self):
        if (self.path.read_bytes() != self._manifest_bytes
                or hashlib.sha256(self.graph_path.read_bytes()).hexdigest() != self._graph_hash):
            raise ValueError("Dataset/graph manifest changed during training")

    def load(self, instance_id: str, *, split: str):
        if split not in ("train", "validation") or instance_id not in self._rows or self._rows[instance_id]["split"] != split:
            raise ValueError("Instance is outside the selected training/validation split")
        if instance_id not in self._cache:
            observed, source = load_prepared_instance(self.path, instance_id, project_root=self.root)
            if observed.split != split or observed.graph_fingerprint != self._rows[instance_id]["graph_fingerprint"]:
                raise ValueError("Loaded observation disagrees with selected split/provenance")
            self._cache[instance_id] = observed, source
            while len(self._cache) > self._cache_limit:
                self._cache.popitem(last=False)
        self._cache.move_to_end(instance_id)
        return self._cache[instance_id]

    def metadata(self):
        return {"dataset_manifest": self.path.relative_to(self.root).as_posix(),
                "dataset_manifest_sha256": hashlib.sha256(self._manifest_bytes).hexdigest(),
                "graph_manifest_sha256": self._graph_hash,
                "selection": {**self._selection, "job_counts": list(self._selection["job_counts"])},
                "train_instance_ids": list(self.train_ids), "validation_instance_ids": list(self.validation_ids)}


def _means(records, names):
    return {name: sum(getattr(r, name) for r in records) / len(records) if records else None for name in names}


class SRLTrainer:
    """Live training session, optionally persisted by training_checkpoint.py.

    run() may be called again on this same object. Training draws, replay,
    optimizer moments, sampler streams and counters then continue in memory.
    """

    def __init__(self, policy: PolicyBundle, dataset: TrainingDataset, config: TrainingConfig | None = None):
        if not isinstance(policy, PolicyBundle) or not isinstance(dataset, TrainingDataset):
            raise TypeError("Trainer requires a PolicyBundle and TrainingDataset")
        self.config = TrainingConfig() if config is None else config
        if not isinstance(self.config, TrainingConfig):
            raise TypeError("config must be a TrainingConfig")
        self.policy, self.dataset = policy, dataset
        c = self.config
        self.objective = ObjectiveConfig.parse(c.objective)
        if self.objective.weighted:
            policy = PolicyBundle(policy.actor, policy.buffer_policy,
                                  {**policy.metadata, "reward_version": self.objective.version}, policy.provenance)
            self.policy = policy
        self.critic = build_critic(c.seed, device=c.device)
        self.critic_learner = CriticLearner(self.critic, policy.actor, policy.buffer_policy,
                                           c.critic_learning_rate, c.polyak_rate, c.max_grad_norm)
        self.actor_learner = ActorLearner(policy.actor, self.critic, policy.buffer_policy, seed=c.seed,
                                         learning_rate=c.actor_learning_rate, temperature=c.temperature,
                                         n_candidates=c.n_candidates, n_fy_samples=c.n_fy_samples,
                                         forward_noise=c.forward_noise, backward_noise=c.backward_noise,
                                         fy_noise=c.fy_noise, max_grad_norm=c.max_grad_norm,
                                         critic_chunk_size=c.critic_chunk_size,
                                         target_estimator=c.actor_target_estimator,
                                         skip_flat_updates=c.skip_flat_actor_updates)
        self._instance_seed = derive_seed(c.seed, TRAINER_VERSION, "instance-selection") % (2**63)
        self._replay_seed = derive_seed(c.seed, TRAINER_VERSION, "replay") % (2**63)
        self._instance_rng = random.Random(self._instance_seed)
        self.replay = ReplayBuffer(c.replay_max_entries, c.replay_max_bytes, self._replay_seed)
        self._env = HiddenRewardSchedulingEnv(c.train_scenarios, c.reward_chunk_size, self.objective)
        self._reward_draws = {}
        self._validation_banks = {}
        self._episodes, self._validations = [], []
        self._completed_episodes = self._transitions = 0
        self._best = self._best_actor = None
        self._initial_fingerprints = policy.fingerprints()
        self._at_episode_boundary = True

    @property
    def completed_episodes(self):
        return self._completed_episodes

    @property
    def transitions(self):
        return self._transitions

    @property
    def at_episode_boundary(self):
        return self._at_episode_boundary

    @property
    def best_actor_state(self):
        return None if self._best_actor is None else {name: value.clone() for name, value in self._best_actor.items()}

    def _sync(self):
        device = torch.device(self.config.device)
        if device.type == "cuda":
            torch.cuda.synchronize(device)

    def validate(self):
        """Deterministic construction; fixed independent banks and no optimizer/RNG calls."""
        if not self.at_episode_boundary:
            raise RuntimeError("Validation requires a completed episode boundary")
        self.dataset.verify_unchanged()
        before = self.policy.fingerprints()
        if before["buffers"] != self._initial_fingerprints["buffers"]:
            raise RuntimeError("Frozen buffer weights changed during training")
        self._sync()
        begin = perf_counter()
        rows = []
        evaluation_policy = (clone_policy(self.policy, self.config.evaluation_device)
                             if self.config.evaluation_device is not None else self.policy)
        with _evaluation(evaluation_policy.actor, evaluation_policy.buffer_policy):
            for instance_id in self.dataset.validation_ids:
                observed, source = self.dataset.load(instance_id, split="validation")
                if instance_id not in self._validation_banks:
                    bank = source.sample_execution(self.config.validation_scenarios, stream="validation",
                                                   draw_index=self.config.validation_draw_index)
                    bank.flags.writeable = False
                    self._validation_banks[instance_id] = bank, scenario_fingerprint(bank)
                bank, bank_hash = self._validation_banks[instance_id]
                schedule = construct_schedule(observed.problem, evaluation_policy.actor, evaluation_policy.buffer_policy)
                evaluation = evaluate_execution_schedule(schedule, bank, chunk_size=self.config.reward_chunk_size)
                if scenario_fingerprint(bank) != bank_hash:
                    raise RuntimeError("Validation bank changed during evaluation")
                rows.append({"instance_id": instance_id, "graph_fingerprint": observed.graph_fingerprint,
                             "split": "validation", "n_jobs": observed.problem.n_jobs,
                             "n_workers": observed.problem.n_workers, "feasible": True,
                             "scenario_stream": "validation", "scenario_draw_index": self.config.validation_draw_index,
                             "scenario_bank_sha256": bank_hash, "evaluation": asdict(evaluation),
                             "reward": self.objective.reward(evaluation),
                             "mean_start_delay": evaluation.mean_start_delay,
                             "objective_value": self.objective.value(evaluation),
                             "normalized_delay": evaluation.mean_total_start_delay /
                                                  (observed.problem.n_jobs * evaluation.horizon_scale)})
        self._sync()
        key = self.objective.selection_key(rows)
        improved = self._best is None or key < tuple(self._best["selection_key"])
        record = {"episode": self.completed_episodes, "critic_updates": self.critic_learner.update_count,
                  "actor_updates": self.actor_learner.update_count, "selection_key": list(key),
                  "mean_reward": float(np.mean([r["reward"] for r in rows])),
                  "mean_objective_value": float(np.mean([r["objective_value"] for r in rows])),
                  "evaluation_device": str(next(evaluation_policy.actor.parameters()).device),
                  "feasible_fraction": 1.0, "seconds": perf_counter()-begin, "improved": improved,
                  "actor_sha256": before["actor"], "records": rows}
        if self.policy.fingerprints() != before:
            raise RuntimeError("Validation changed actor/buffer weights")
        if improved:
            self._best = {k: v for k, v in record.items() if k != "records"}
            self._best_actor = {name: value.detach().cpu().clone() for name, value in self.policy.actor.state_dict().items()}
        self._validations.append(record)
        return json.loads(json.dumps(record, allow_nan=False))

    def run_episode(self):
        if not self.at_episode_boundary:
            raise RuntimeError("The previous episode did not complete; resume a saved checkpoint")
        self._sync()
        begin = perf_counter()
        self.dataset.verify_unchanged()
        self._at_episode_boundary = False
        instance_id = self._instance_rng.choice(self.dataset.train_ids)
        observed, source = self.dataset.load(instance_id, split="train")
        draw_index = self._reward_draws.get(instance_id, 0)
        self._env.reset(observed, source, stream="reward", draw_index=draw_index)
        self._reward_draws[instance_id] = draw_index + 1
        bank_hash = scenario_fingerprint(self._env.scenarios)
        steps, evictions, critic_records, actor_records, actor_steps, skipped = 0, 0, [], [], [], 0
        while True:
            state = self._env.graph_state(observed)
            sampled = self.actor_learner.sample_forward(batch_graph_states([state]))
            actions, buffers = sampled.unbatch_controls()
            _, reward, done, info = self._env.step(actions[0], buffers[0])
            successor = None if done else self._env.graph_state(observed)
            evictions += self.replay.add(Transition(state, actions[0], buffers[0], reward, successor, done))
            steps += 1
            self._transitions += 1
            if done:
                self._completed_episodes += 1
            if len(self.replay) >= self.config.batch_size:
                batch = self.replay.sample_batch(self.config.batch_size)
                critic_records.append(self.critic_learner.update(batch))
                if actor_update_due(self.completed_episodes, self.critic_learner.update_count, self.config):
                    update = self.actor_learner.update(batch.states)
                    actor_records.append(update)
                    if update.skipped:
                        skipped += 1
                    else:
                        actor_steps.append(self.critic_learner.update_count)
            if done:
                break
        self._sync()
        evaluation = info["evaluation"]
        record = {"episode": self.completed_episodes, "instance_id": instance_id, "split": "train",
                  "n_jobs": observed.problem.n_jobs, "n_workers": observed.problem.n_workers,
                  "scenario_stream": "reward", "scenario_draw_index": draw_index,
                  "scenario_bank_sha256": bank_hash, "reward": float(reward),
                  "makespan": evaluation.makespan, "mean_total_start_delay": evaluation.mean_total_start_delay,
                  "mean_start_delay": evaluation.mean_start_delay, "objective_value": self.objective.value(evaluation),
                  "feasible": True, "transitions": steps, "total_transitions": self.transitions,
                  "critic_updates": len(critic_records), "actor_updates": len(actor_records)-skipped,
                  "skipped_actor_updates": skipped,
                  "total_critic_updates": self.critic_learner.update_count,
                  "total_actor_updates": self.actor_learner.update_count, "actor_update_steps": actor_steps,
                  "critic_metrics": _means(critic_records, ("loss", "grad_norm", "q_mean", "target_mean", "mean_abs_td_error")),
                  "actor_metrics": _means(actor_records, ("loss", "grad_norm", "mean_candidate_q", "mean_weight_entropy",
                                                         "mean_unique_candidates", "direction_norm", "mean_q_spread",
                                                         "mean_q_spread_over_temperature", "mean_score_std",
                                                         "mean_noise_to_score_std", "mean_greedy_candidate_fraction")),
                  "replay_entries": len(self.replay), "replay_bytes": self.replay.size_bytes,
                  "evicted_transitions": evictions, "seconds": perf_counter()-begin}
        self._episodes.append(record)
        self._at_episode_boundary = True
        return json.loads(json.dumps(record, allow_nan=False))

    def run(self, episodes: int, *, progress=None, final_validation=True, on_episode_end=None) -> dict:
        """Run additional complete episodes; validate initially, periodically and finally."""
        _int(episodes, "episodes", 1)
        if progress is not None and not callable(progress):
            raise TypeError("progress must be callable or None")
        if type(final_validation) is not bool:
            raise ValueError("final_validation must be boolean")
        if on_episode_end is not None and not callable(on_episode_end):
            raise TypeError("on_episode_end must be callable or None")

        def validation_event():
            record = self.validate()
            if progress is not None:
                progress({"event": "validation", **{k: v for k, v in record.items() if k != "records"}})

        if not self._validations:
            validation_event()
        for index in range(episodes):
            record = self.run_episode()
            if progress is not None:
                progress({"event": "episode", **record})
            if self.completed_episodes % self.config.validate_every == 0:
                validation_event()
            if (index == episodes - 1 and final_validation
                    and self._validations[-1]["episode"] != self.completed_episodes):
                validation_event()
            if on_episode_end is not None:
                on_episode_end(self)
        return self.report()

    def report(self):
        self.dataset.verify_unchanged()
        final = self.policy.fingerprints()
        if final["buffers"] != self._initial_fingerprints["buffers"]:
            raise RuntimeError("Frozen buffer weights changed")
        data = {"version": TRAINER_VERSION, "stage": "srl_training", "config": asdict(self.config),
                "observation_version": OBSERVATION_VERSION, "reward_version": self.objective.version,
                "objective": self.objective.to_dict(),
                "dataset": self.dataset.metadata(), "policy_metadata": self.policy.metadata,
                "initial_fingerprints": self._initial_fingerprints, "current_fingerprints": final,
                "critic_config": self.critic_learner.config, "actor_config": self.actor_learner.config,
                "instance_selection_seed": self._instance_seed, "replay_seed": self._replay_seed,
                "completed_episodes": self.completed_episodes, "transitions": self.transitions,
                "critic_updates": self.critic_learner.update_count, "actor_updates": self.actor_learner.update_count,
                "reward_draw_counters": dict(self._reward_draws), "episodes": self._episodes,
                "validations": self._validations, "best_validation": self._best,
                "software": {"torch": str(torch.__version__), "numpy": np.__version__,
                             "torch_threads": torch.get_num_threads()},
                "implementation_sha256": {name: hashlib.sha256((PROJECT_ROOT / name).read_bytes()).hexdigest()
                                          for name in ("rl/trainer.py", "rl/actor_learning.py", "rl/critic_learning.py",
                                                       "rl/replay_buffer.py", "rl/hidden_reward_env.py")}}
        return json.loads(json.dumps(data, allow_nan=False))
