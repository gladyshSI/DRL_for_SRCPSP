"""Private trainer adapter; learning/collection semantics copied from COAML-200.

Only initialization, references, persistence identity and isolated probes differ.
The original trainer is intentionally not edited while cluster jobs use it.
"""

from collections import Counter
from dataclasses import asdict
import json
import random
from pathlib import Path
from time import perf_counter
from uuid import uuid4

import numpy as np
import torch

from rl.actor_learning import ActorLearner
from rl.baselines import scenario_fingerprint
from rl.critic import build_critic
from rl.duration_samplers import derive_seed
from rl.objectives import WEIGHTED_OBJECTIVE_VERSION
from rl.policy_factory import build_policy, PolicyBundle, save_policy, load_policy, state_fingerprint, clone_policy
from rl.rewards import evaluate_execution_schedule
from rl.scheduling_env import SchedulingEnv
from rl.state_batching import batch_graph_states
from rl.training_checkpoint import _tree, _environment, _digest
from srl.large_scale_scratch_b.common import (ARMS, Config, implementations, file_hash, publish_json,
    publish_tensors, read_tensors, peak_rss_bytes)
from srl.large_scale_coaml.rewards import decompose_rewards
from srl.large_scale_coaml.replay import EpisodeRecord, EpisodeReplay
from srl.large_scale_coaml.banks import decision, choose_step, collect_bank, BankPool, ActionBank
from srl.large_scale_scratch_b.learning import TDOnlyCriticLearner


from srl.large_scale_coaml.trainer import collect_episode


class Session:
    def __init__(self, config, dataset, arm, seed, directory, *, scale, gap_weight, calibration_identity,
                 run_identity):
        if arm != "B" or seed != 0:
            raise ValueError("Scratch diagnostic accepts only B seed0")
        self.config, self.dataset, self.arm, self.seed = config, dataset, arm, seed
        self.run_identity = run_identity
        self.directory = Path(directory)
        self.mode, self.balanced = ARMS[arm]
        self.calibration_identity = calibration_identity
        self.policy = build_policy("scratch", "pretrained", seed,
            checkpoint_path=dataset.root/config.checkpoint, device=config.device, buffer_threshold=.5)
        self.policy = PolicyBundle(self.policy.actor, self.policy.buffer_policy,
            {**self.policy.metadata, "reward_version": WEIGHTED_OBJECTIVE_VERSION}, self.policy.provenance)
        self.original = _tree(dict(self.policy.actor.state_dict()))
        self.initial_fingerprints = self.policy.fingerprints()
        self.critic = build_critic(seed, config.device)
        self.initial_critic_sha256 = state_fingerprint(self.critic.state_dict())
        self.reference = build_policy("coaml", "pretrained", 0,
            checkpoint_path=dataset.root/config.checkpoint, device=config.evaluation_device)
        self.reference.actor.requires_grad_(False)
        if self.reference.fingerprints()["actor"] == self.initial_fingerprints["actor"]:
            raise ValueError("Scratch actor unexpectedly equals pretrained COAML")
        self.learner = TDOnlyCriticLearner(self.critic, self.policy.actor, self.policy.buffer_policy, config, scale, gap_weight)
        self.actor = ActorLearner(self.policy.actor, self.critic, self.policy.buffer_policy, seed=seed,
            learning_rate=config.actor_lr, temperature=config.temperature, n_candidates=config.n_candidates,
            n_fy_samples=config.n_candidates, forward_noise=config.sigma, backward_noise=config.sigma,
            fy_noise=config.fy_sigma, max_grad_norm=config.max_grad_norm, critic_chunk_size=config.critic_chunk_size,
            target_estimator="shared_samples", skip_flat_updates=True)
        sizes = {i: dataset.rows[i]["n_jobs"] for i in dataset.train_ids}
        self.replay = EpisodeReplay(sizes, config.replay_max_entries, config.replay_max_bytes, derive_seed(seed, "replay"))
        self.banks = BankPool(config.bank_capacity, config.bank_max_actor_age, derive_seed(seed, "banks"))
        self.project_rng = random.Random(derive_seed(seed, "project-order"))
        self.bank_rng = random.Random(derive_seed(seed, "state-selection"))
        self.order, self.project_visits = [], Counter()
        self.completed, self.warmup_done, self.first_actor_update = 0, False, None
        self.actor_attempts, self.skipped_actor_updates = 0, 0
        self.episodes, self.validations, self.best = [], [], None
        self.best_state = None
        self.compute, self.validation_banks = Counter(), {}
        self.baseline = {}
        self.initial_baseline, self.fixed_probes = {}, {}
        self.code = implementations()
        self.environment = _environment()
        self.shards = {"episodes": {}, "banks": {}}
        self.attempt_id = uuid4().hex[:12]
        self.progress_files, self.validation_files = {}, {}
        self.last_checkpoint = None
        self.directory.mkdir(parents=True, exist_ok=True)
        initial_path = self.directory/"policies/initial.pt"
        if initial_path.exists():
            if load_policy(initial_path).fingerprints() != self.initial_fingerprints:
                raise ValueError("Existing initial policy differs")
        else:
            save_policy(self.policy, initial_path, provenance={"experiment": "large_scale_scratch_b",
                "selection": {"episode": 0}, "run_identity": run_identity})
        self.started = perf_counter()
        if torch.device(config.device).type == "cuda":
            torch.cuda.reset_peak_memory_stats(config.device)

    def drift(self):
        total, initial = 0., 0.
        for name, value in self.policy.actor.state_dict().items():
            old = self.original[name].to(value.device)
            total += float((value.detach().double()-old.double()).square().sum())
            initial += float(old.double().square().sum())
        return {"parameter_l2": total**.5, "relative_parameter_l2": (total/max(initial, 1e-30))**.5}

    def _add_shard(self, kind, identifier, payload):
        if kind == "episodes":
            if (any(r > 1e-12 for r in payload["rewards"]) or
                    abs(sum(payload["rewards"])+payload["prefix_costs"][-1]/100) > 1e-10):
                raise ValueError("Scratch reward sign/normalization failure")
        path = self._unused_path(f"shards/{kind}/{identifier}.pt")
        filename = path.relative_to(self.directory).as_posix()
        publish_tensors(path, payload)
        self.shards[kind][str(identifier)] = {"path": filename, "sha256": file_hash(path)}

    def _unused_path(self, relative):
        """A forced-kill orphan never blocks replaying the last saved boundary."""
        path = self.directory/relative
        if path.exists():
            path = path.with_name(f"{path.stem}_{self.attempt_id}_{uuid4().hex[:8]}{path.suffix}")
        return path

    def _critic_step(self, actor_allowed):
        config = self.config
        batch = self.replay.sample(config.batch_size, config.device)
        banks = self.banks.sample(self.actor.update_count, config.bank_batch_size) if self.balanced else []
        metrics = self.learner.update(batch, banks, mode=self.mode,
            diagnostics=(self.learner.update_count+1) % config.gradient_every == 0)
        actor_metrics = None
        if actor_allowed and self.learner.update_count % config.actor_update_every == 0:
            self.actor_attempts += 1
            update = self.actor.update(batch.states)
            actor_metrics = asdict(update)
            if update.skipped:
                self.skipped_actor_updates += 1
            elif self.first_actor_update is None:
                self.first_actor_update = {"episode": self.completed,
                    "preceding_critic_updates": self.learner.update_count,
                    "distinct_projects": len(self.project_visits)}
        return metrics, actor_metrics

    def train_episode(self):
        tick = perf_counter()
        self.dataset.verify()
        if not self.order:
            self.order = sorted(self.dataset.train_ids)
            self.project_rng.shuffle(self.order)
        identifier = self.order.pop()
        observed, source = self.dataset.load(identifier, role="train")
        visit = self.project_visits[identifier]
        draw = derive_seed(self.seed, "main-training", identifier, visit)
        episode, _ = collect_episode(observed, source, self.policy, self.completed+1, self.actor.update_count,
            self.mode, self.config.train_scenarios, draw, actor_learner=self.actor)
        self.completed += 1
        self.project_visits[identifier] += 1
        evicted = self.replay.add(episode)
        self._add_shard("episodes", str(self.completed), episode.payload())
        self.compute.update(episode.provenance["calls"])
        if self.balanced and self.completed % self.config.bank_every == 0:
            ordinal = self.completed//self.config.bank_every-1
            step = choose_step(episode, ordinal % 3, self.bank_rng)
            bank = collect_bank(observed, source, self.policy, episode, step, self.config,
                seed=derive_seed(self.seed, "bank-proposals", self.completed), bank_id=f"episode_{self.completed:06d}")
            self.banks.add(bank)
            self._add_shard("banks", bank.bank_id, bank.payload())
            self.compute.update({"branch_"+key: value for key, value in bank.provenance["calls"].items()})
            self.compute["branch_seconds"] += bank.provenance["seconds"]
        critics, actors = [], []
        just_warmed = False
        if not self.warmup_done and len(self.project_visits) >= self.config.replay_warmup_projects:
            if set(self.project_visits)-{e.instance_id for e in self.replay.episodes}:
                raise ValueError("Replay warmup lost exposed project coverage")
            for _ in range(self.config.critic_warmup_updates):
                critic, _ = self._critic_step(False)
                critics.append(critic)
            self.warmup_done, just_warmed = True, True
        if self.warmup_done and not just_warmed:
            for _ in range(self.config.critic_updates_per_episode):
                critic, actor = self._critic_step(True)
                critics.append(critic)
                if actor is not None:
                    actors.append(actor)
        evaluation = episode.provenance["evaluation"]
        self.compute["training_seconds"] += perf_counter()-tick
        record = {"episode": self.completed, "instance_id": identifier, "n_jobs": episode.n_jobs,
            "project_visit": self.project_visits[identifier], "pass": (self.completed-1)//len(self.dataset.train_ids)+1,
            "C": evaluation["makespan"], "D": evaluation["mean_start_delay"], "J": episode.provenance["objective"],
            "return": sum(episode.rewards), "telescoping_error": episode.provenance["telescoping_error"],
            "transitions": len(episode.states), "critic_updates": self.learner.update_count,
            "actor_updates": self.actor.update_count, "actor_attempts": self.actor_attempts,
            "replay_entries": self.replay.entries, "replay_bytes": self.replay.size_bytes,
            "replay_evictions": len(evicted), "eligible_banks": len(self.banks.banks),
            "expired_banks": self.banks.expired, "seconds": perf_counter()-tick, **self.drift()}
        self.episodes.append(record)
        path = self._unused_path(f"progress/episode_{self.completed:06d}.json")
        publish_json(path,
            {"episode": record, "critic": critics, "actor": actors})
        self.progress_files[str(self.completed)] = path.relative_to(self.directory).as_posix()
        if self.policy.fingerprints()["buffers"] != self.initial_fingerprints["buffers"]:
            raise ValueError("Frozen buffer policy changed")
        return record

    @torch.no_grad()
    def validate(self):
        from srl.construct_srl_schedule import construct_schedule
        from srl.large_scale_coaml.evaluation import measure_bank
        tick = perf_counter()
        self.dataset.verify()
        policy = clone_policy(self.policy, self.config.evaluation_device)
        fingerprint = self.policy.fingerprints()
        rows, diagnostics = [], []
        size_counts = Counter()
        for identifier in self.dataset.validation_ids:
            observed, source = self.dataset.load(identifier, role="validation")
            stream = "reward" if self.dataset.monitor_only else "validation"
            draw = derive_seed(self.config.dataset_seed, "training-monitor") if self.dataset.monitor_only else 0
            if identifier not in self.validation_banks:
                bank = source.sample_execution(self.config.validation_scenarios, stream=stream, draw_index=draw)
                bank.flags.writeable = False
                self.validation_banks[identifier] = bank
                self.compute["evaluation_joint_scenarios_generated"] += len(bank)
            bank = self.validation_banks[identifier]
            schedule = construct_schedule(observed.problem, policy.actor, policy.buffer_policy)
            result = evaluate_execution_schedule(schedule, bank)
            self.compute["evaluation_schedule_constructions"] += 1
            self.compute["evaluation_scenario_schedule_evaluations"] += len(bank)
            value = result.makespan+result.mean_start_delay
            if identifier not in self.baseline:
                reference = construct_schedule(observed.problem, self.reference.actor, self.reference.buffer_policy)
                ref_result = evaluate_execution_schedule(reference, bank)
                self.baseline[identifier] = {"C": ref_result.makespan, "D": ref_result.mean_start_delay,
                    "J": ref_result.makespan+ref_result.mean_start_delay,
                    "scenario_bank_sha256": scenario_fingerprint(bank)}
                self.compute["reference_schedule_constructions"] += 1
                self.compute["reference_scenario_schedule_evaluations"] += len(bank)
            if self.completed == 0:
                self.initial_baseline[identifier] = {"C": result.makespan, "D": result.mean_start_delay, "J": value}
            baseline = self.baseline[identifier]
            if baseline["scenario_bank_sha256"] != scenario_fingerprint(bank):
                raise ValueError("COAML reference/validation scenario pairing changed")
            row = {"instance_id": identifier, "graph_fingerprint": observed.graph_fingerprint,
                "n_jobs": observed.problem.n_jobs, "C": result.makespan, "D": result.mean_start_delay, "J": value,
                "baseline_J": baseline["J"], "delta_J": value-baseline["J"],
                "baseline_kind": "frozen_COAML", "initial_J": self.initial_baseline[identifier]["J"],
                "delta_initial_J": value-self.initial_baseline[identifier]["J"],
                "scenario_bank_sha256": scenario_fingerprint(bank), "n_scenarios": len(bank),
                "actor_sha256": fingerprint["actor"], "split": "training_monitor" if self.dataset.monitor_only else "validation"}
            row.update(scenario_stream=stream, scenario_draw_index=draw,
                       scenario_seed=derive_seed(dict(source.stream_seeds)[stream], "execution-bank", draw))
            rows.append(row)
            size = observed.problem.n_jobs
            if size_counts[size] < self.config.diagnostic_projects_per_size:
                diagnostic_episode, _ = collect_episode(observed, source, policy, self.completed, self.actor.update_count,
                    self.mode, len(bank), draw, scenarios=bank, stream=stream)
                self.compute["diagnostic_schedule_constructions"] += 1
                self.compute["diagnostic_scenario_schedule_evaluations"] += len(bank)
                step = choose_step(diagnostic_episode, (self.completed//self.config.validate_every) % 3,
                                   random.Random(derive_seed(self.seed, "heldout-state", identifier, self.completed)))
                diagnostic_bank = collect_bank(observed, source, policy, diagnostic_episode, step, self.config,
                    seed=derive_seed(self.seed, "heldout-proposals", identifier, self.completed),
                    bank_id=f"heldout_{self.completed}_{identifier}",
                    role="training_monitor" if self.dataset.monitor_only else "validation", scenarios=bank, scenario_draw_index=draw)
                diagnostics.append(measure_bank(self.critic, diagnostic_bank, self.mode, self.config.device))
                self.compute.update({"diagnostic_"+key: value for key, value in diagnostic_bank.provenance["calls"].items()})
                size_counts[size] += 1
        for bank in self.banks.banks[-8:]:
            if self.actor.update_count-bank.policy_version <= self.config.bank_max_actor_age:
                diagnostics.append({**measure_bank(self.critic, bank, self.mode, self.config.device),
                    "actor_age": self.actor.update_count-bank.policy_version})
        if self.config.diagnostic_projects_per_size:
            diagnostics.extend(self.fixed_state_diagnostics())
        mean_j = float(np.mean([r["J"] for r in rows]))
        improved = self.best is None or mean_j < self.best["mean_J"]
        record = {"episode": self.completed, "mean_J": mean_j,
            "mean_C": float(np.mean([r["C"] for r in rows])), "mean_D": float(np.mean([r["D"] for r in rows])),
            "mean_delta_J": float(np.mean([r["delta_J"] for r in rows])),
            "mean_delta_initial_J": float(np.mean([r["delta_initial_J"] for r in rows])),
            "baseline_kind": "frozen_COAML", "actor_init": "scratch",
            "median_J": float(np.median([r["J"] for r in rows])), "improved": improved,
            "rows": rows, "critic_diagnostics": diagnostics, "actor_sha256": fingerprint["actor"],
            "seconds": perf_counter()-tick, **self.drift()}
        if improved:
            self.best = {k: v for k, v in record.items() if k not in ("rows", "critic_diagnostics")}
            self.best_state = _tree(dict(self.policy.actor.state_dict()))
        if fingerprint != self.policy.fingerprints():
            raise ValueError("Evaluation modified training policy")
        self.validations.append(record)
        self.compute["validation_seconds"] += record["seconds"]
        path = self._unused_path(f"validation/episode_{self.completed:06d}.json")
        publish_json(path, record)
        self.validation_files[str(self.completed)] = path.relative_to(self.directory).as_posix()
        return record

    @torch.no_grad()
    def fixed_state_diagnostics(self):
        """Fixed training prefixes, refreshed current-policy labels; never optimizer banks."""
        from dataclasses import replace
        from srl.large_scale_coaml.evaluation import measure_bank
        result = []
        for size in (32, 62):
            identifier = next(i for i in sorted(self.dataset.train_ids) if self.dataset.rows[i]["n_jobs"] == size)
            observed, source = self.dataset.load(identifier, role="train")
            draw = derive_seed(self.seed, "scratch-fixed-probe", identifier)
            scenarios = source.sample_execution(self.config.bank_scenarios, stream="reward", draw_index=draw)
            self.compute["fixed_probe_joint_scenarios_generated"] += len(scenarios)
            key = str(size)
            if key not in self.fixed_probes:
                episode, _ = collect_episode(observed, source, self.policy, 0, self.actor.update_count,
                    "dense", len(scenarios), draw, scenarios=scenarios)
                step = choose_step(episode, 1, random.Random(derive_seed(self.seed, "scratch-fixed-step", size)))
                self.fixed_probes[key] = {"episode": episode.payload(), "step": step}
                self.compute.update({"fixed_probe_"+k: v for k, v in episode.provenance["calls"].items()})
            fixed = self.fixed_probes[key]
            episode = replace(EpisodeRecord.restore(fixed["episode"]), policy_version=self.actor.update_count)
            bank = collect_bank(observed, source, self.policy, episode, fixed["step"], self.config,
                seed=derive_seed(self.seed, "scratch-fixed-proposals", size),
                bank_id=f"fixed_{size}_{self.completed}", role="training_monitor",
                scenarios=scenarios, scenario_draw_index=draw)
            diagnostic = measure_bank(self.critic, bank, "dense", self.config.device)
            diagnostic.update(fixed_state_probe=True, step=fixed["step"], never_used_for_optimizer=True)
            result.append(diagnostic)
            self.compute.update({"fixed_probe_"+k: v for k, v in bank.provenance["calls"].items()})
        return result

    def save(self):
        tick = perf_counter()
        replay = self.replay.metadata()
        episode_ids = [str(i) for i in replay["episode_ids"]]
        bank_ids = [b.bank_id for b in self.banks.banks]
        payload = {"config": self.config.to_dict(), "dataset": self.dataset.metadata(), "arm": self.arm, "seed": self.seed,
            "run_identity": self.run_identity, "actor_init": "scratch",
            "initial_critic_sha256": self.initial_critic_sha256,
            "initial_baseline": self.initial_baseline, "fixed_probes": self.fixed_probes,
            "scale": self.learner.scale, "gap_weight": self.learner.gap_weight, "calibration_identity": self.calibration_identity,
            "code": self.code, "environment": self.environment, "source_checkpoint_sha256": file_hash(self.dataset.root/self.config.checkpoint),
            "initial_fingerprints": self.initial_fingerprints,
            "actor": dict(self.policy.actor.state_dict()), "buffers": dict(self.policy.buffer_policy.state_dict()),
            "critic": dict(self.critic.state_dict()), "target": dict(self.learner.target.state_dict()),
            "actor_optimizer": self.actor.optimizer.state_dict(), "critic_optimizer": self.learner.optimizer.state_dict(),
            "actor_rng": self.actor.sampler.get_rng_state(), "project_rng": self.project_rng.getstate(),
            "bank_rng": self.bank_rng.getstate(), "python_rng": random.getstate(),
            "numpy_rng": _numpy_rng(), "torch_rng": torch.get_rng_state(),
            "cuda_rng": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
            "order": self.order, "project_visits": dict(self.project_visits), "completed": self.completed,
            "warmup_done": self.warmup_done, "first_actor_update": self.first_actor_update,
            "actor_attempts": self.actor_attempts, "skipped_actor_updates": self.skipped_actor_updates,
            "actor_updates": self.actor.update_count, "critic_updates": self.learner.update_count,
            "replay": replay, "bank_pool": {"bank_ids": bank_ids, "queue": self.banks.queue,
                "rng": self.banks.rng.getstate(), "visits": dict(self.banks.visits), "expired": self.banks.expired},
            "shards": {"episodes": {i: self.shards["episodes"][i] for i in episode_ids},
                       "banks": {i: self.shards["banks"][i] for i in bank_ids}},
            "episodes": self.episodes, "validations": self.validations, "baseline": self.baseline,
            "progress_files": self.progress_files, "validation_files": self.validation_files,
            "best": self.best, "best_state": self.best_state, "compute": dict(self.compute)}
        path = self._unused_path(f"checkpoints/episode_{self.completed:06d}.pt")
        # Same boundary is saved once; resume verification compares logical payloads.
        publish_tensors(path, payload)
        self.compute["checkpoint_seconds"] += perf_counter()-tick
        self.last_checkpoint = path.relative_to(self.directory).as_posix()
        return path

    @classmethod
    def resume(cls, path, dataset, *, expected_config=None, expected_identity=None):
        path = Path(path)
        value = read_tensors(path)
        config = Config(**value["config"])
        if expected_config is not None and config.to_dict() != expected_config.to_dict():
            raise ValueError("Resume configuration differs")
        if value.get("actor_init") != "scratch" or (expected_identity is not None and value["run_identity"] != expected_identity):
            raise ValueError("Resume scratch identity differs")
        if value["arm"] != "B" or value["seed"] != 0 or value["bank_pool"]["bank_ids"]:
            raise ValueError("Scratch B resume requires B seed0 with no optimizer action banks")
        if (value["dataset"] != dataset.metadata() or value["code"] != implementations() or
                value["environment"] != _environment() or
                value["source_checkpoint_sha256"] != file_hash(dataset.root/config.checkpoint)):
            raise ValueError("Resume data/code/runtime/source differs")
        directory = path.parent.parent
        session = cls(config, dataset, value["arm"], value["seed"], directory, scale=value["scale"],
            gap_weight=value["gap_weight"], calibration_identity=value["calibration_identity"],
            run_identity=value["run_identity"])
        for name, model in (("actor", session.policy.actor), ("buffers", session.policy.buffer_policy),
                            ("critic", session.critic), ("target", session.learner.target)):
            model.load_state_dict(value[name], strict=True)
        session.actor.optimizer.load_state_dict(value["actor_optimizer"])
        session.learner.optimizer.load_state_dict(value["critic_optimizer"])
        session.actor._update_count, session.learner.update_count = value["actor_updates"], value["critic_updates"]
        session.actor.sampler.set_rng_state(value["actor_rng"])
        session.project_rng.setstate(value["project_rng"])
        session.bank_rng.setstate(value["bank_rng"])
        session.shards = value["shards"]
        for identifier in value["replay"]["episode_ids"]:
            shard = value["shards"]["episodes"][str(identifier)]
            if file_hash(directory/shard["path"]) != shard["sha256"]:
                raise ValueError("Replay shard changed")
            session.replay.add(EpisodeRecord.restore(read_tensors(directory/shard["path"])))
        session.replay.rng.setstate(value["replay"]["rng"])
        session.replay.queues = value["replay"]["queues"]
        session.replay.sample_visits = Counter(value["replay"]["sample_visits"])
        session.replay.evictions = value["replay"]["evictions"]
        for identifier in value["bank_pool"]["bank_ids"]:
            shard = value["shards"]["banks"][identifier]
            if file_hash(directory/shard["path"]) != shard["sha256"]:
                raise ValueError("Bank shard changed")
            bank = ActionBank.restore(read_tensors(directory/shard["path"]))
            if bank.state.instance_id not in dataset.train_ids or bank.policy_version > session.actor.update_count:
                raise ValueError("Bank crosses project/policy boundary")
            session.banks.add(bank)
        session.banks.queue = value["bank_pool"]["queue"]
        session.banks.rng.setstate(value["bank_pool"]["rng"])
        session.banks.visits = Counter(value["bank_pool"]["visits"])
        session.banks.expired = value["bank_pool"]["expired"]
        for key in ("order", "completed", "warmup_done", "first_actor_update", "actor_attempts", "skipped_actor_updates",
                    "episodes", "validations", "baseline", "best", "best_state", "initial_fingerprints",
                    "progress_files", "validation_files"):
            setattr(session, key, value[key])
        for key in ("initial_baseline", "fixed_probes", "initial_critic_sha256"):
            setattr(session, key, value[key])
        session.project_visits, session.compute = Counter(value["project_visits"]), Counter(value["compute"])
        random.setstate(value["python_rng"])
        _restore_numpy_rng(value["numpy_rng"])
        torch.set_rng_state(value["torch_rng"])
        if value["cuda_rng"]:
            torch.cuda.set_rng_state_all(value["cuda_rng"])
        session.last_checkpoint = path.relative_to(directory).as_posix()
        return session

    def run(self, *, until=None, progress=True, stop_requested=None):
        budget = self.config.episodes if until is None else until
        if not self.completed <= budget <= self.config.episodes:
            raise ValueError("Run boundary outside total episode budget")
        if not self.validations:
            self.validate()
        while self.completed < budget:
            record = self.train_episode()
            if progress:
                print(json.dumps({"event": "episode", "arm": self.arm, "seed": self.seed, "actor_init": "scratch", **record}), flush=True)
            if self.completed % self.config.validate_every == 0:
                validation = self.validate()
                if progress:
                    print(json.dumps({"event": "validation", **{k: v for k, v in validation.items()
                        if k not in ("rows", "critic_diagnostics")}}), flush=True)
            if self.completed % self.config.checkpoint_every == 0 or self.completed == budget:
                self.save()
            if stop_requested is not None and stop_requested():
                if self.completed % self.config.checkpoint_every and self.completed != budget:
                    self.save()
                return {"status": "interrupted", "episode": self.completed}
        if self.completed == self.config.episodes:
            return self.finish()
        return {"status": "partial", "episode": self.completed}

    def finish(self):
        if not self.validations or self.validations[-1]["episode"] != self.completed:
            self.validate()
        if not self.actor.update_count:
            raise ValueError("Budget ended before any actual actor update")
        selected = clone_policy(self.policy, "cpu")
        selected.actor.load_state_dict(self.best_state)
        provenance = {"experiment": "large_scale_scratch_b", "arm": self.arm, "seed": self.seed,
            "run_identity": self.run_identity, "actor_init": "scratch",
            "config": self.config.to_dict(), "dataset": self.dataset.metadata(),
            "calibration_identity": self.calibration_identity}
        for name, bundle, selection in (("selected", selected, self.best), ("final", self.policy, {"episode": self.completed})):
            target = self.directory/f"policies/{name}.pt"
            if not target.exists():
                save_policy(bundle, target, provenance={**provenance, "selection": selection})
        result = {"status": "complete", "arm": self.arm, "seed": self.seed, "config": self.config.to_dict(),
            "run_identity": self.run_identity, "actor_init": "scratch", "baseline_kind": "frozen_COAML",
            "initial_critic_sha256": self.initial_critic_sha256,
            "baseline": self.baseline, "initial_baseline": self.initial_baseline,
            "dataset": self.dataset.metadata(), "calibration_identity": self.calibration_identity,
            "initial_fingerprints": self.initial_fingerprints, "final_fingerprints": self.policy.fingerprints(),
            "best": self.best, "first_actor_update": self.first_actor_update, "episodes": self.completed,
            "critic_updates": self.learner.update_count, "actor_updates": self.actor.update_count,
            "actor_attempts": self.actor_attempts, "skipped_actor_updates": self.skipped_actor_updates,
            "project_visits": dict(self.project_visits), "replay_sample_visits": dict(self.replay.sample_visits),
            "bank_visits": dict(self.banks.visits), "expired_banks": self.banks.expired,
            "scale": self.learner.scale, "gap_weight": self.learner.gap_weight,
            "selected_policy": "policies/selected.pt", "final_policy": "policies/final.pt",
            "initial_policy": "policies/initial.pt", "initial_policy_sha256": file_hash(self.directory/"policies/initial.pt"),
            "selected_policy_sha256": file_hash(self.directory/"policies/selected.pt"),
            "final_policy_sha256": file_hash(self.directory/"policies/final.pt"),
            "compute": dict(self.compute), "peak_rss_bytes": peak_rss_bytes(),
            "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated(self.config.device)
                if torch.device(self.config.device).type == "cuda" else None,
            "code": self.code, "environment": self.environment}
        result.update(progress_files=self.progress_files, validation_files=self.validation_files,
                      last_checkpoint=self.last_checkpoint)
        publish_json(self.directory/"result.json", result)
        return result


def _numpy_rng():
    name, values, position, has_gauss, cached = np.random.get_state()
    return [name, torch.tensor(values.astype(np.int64)), position, has_gauss, cached]


def _restore_numpy_rng(value):
    np.random.set_state((value[0], value[1].numpy().astype(np.uint32), value[2], value[3], value[4]))
