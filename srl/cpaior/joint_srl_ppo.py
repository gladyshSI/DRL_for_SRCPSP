"""Shared-trajectory assignment SRL and buffer PPO."""

from dataclasses import asdict, replace
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from rl.actor import DEFAULT_CHECKPOINT, PROJECT_ROOT
from rl.state_batching import batch_graph_states
from rl.stochastic_instances import ObservableInstance
from rl.training_checkpoint import _atomic_new, _digest, _load_weights, _optimizer, _tree
from srl.cplex_scratch_comparison.common import file_hash
from srl.cpaior.assignment_srl import (
    AssignmentSRL, TD_HORIZON, episode_reward_bank, monitoring_bank, write_episode_plot,
)
from srl.cpaior.baselines import BaselineResult, greedy_snapshot
from srl.cpaior.buffer_ppo import BufferPPO, episode_advantages
from srl.cpaior.cohort import _publish_json
from srl.cpaior.protocol import LearnerRecord, ObservationPrefix, integer
from srl.cpaior.scoring import LEGACY_OBJECTIVE, reward_version, score_training_plan
from srl.large_scale_coaml.replay import EpisodeRecord

METHOD = "joint_srl_ppo"
STATE_VERSION = "cpaior-joint-v1"


class JointSRLPPO:
    def __init__(self, manifest, *, case_id, series_id, seed=0, checkpoint=DEFAULT_CHECKPOINT,
                 device="cpu", mode="joint"):
        if mode not in ("joint", "assignment_only", "buffer_only"):
            raise ValueError("Unknown joint learner mode")
        self.manifest, self.mode = manifest, mode
        self.case_id, self.series_id = case_id, series_id
        self.seed = integer(seed, "Learner seed")
        options = dict(case_id=case_id, series_id=series_id, seed=seed, checkpoint=checkpoint, device=device)
        self.assignment = AssignmentSRL(manifest, **options)
        self.buffer = BufferPPO(manifest, **options)
        # PPO owns only its buffer scorer and value head. Use the single assignment
        # model for rollout/deployment, with no shared optimizer parameters.
        self.buffer.actor = self.assignment.actor
        if mode == "buffer_only":
            self.assignment.actor.requires_grad_(False).eval()
        self._identity = {
            "case_id": case_id, "series_id": series_id, "seed": self.seed, "mode": mode,
            "pretrained_sha256": file_hash(PROJECT_ROOT / Path(checkpoint)),
            "assignment": asdict(manifest.assignment_srl), "buffer": asdict(manifest.buffer_ppo),
            "checkpoints": manifest.checkpoints, "max_history": manifest.max_history,
            "reward_scenarios": manifest.reward_scenarios,
            "manifest_seed": manifest.seed, "split": manifest.split, "reward_version": reward_version(self.manifest.training_objective),
            "device_type": self.assignment.device.type, "torch": str(torch.__version__), "numpy": np.__version__,
        }
        if manifest.training_objective != LEGACY_OBJECTIVE:
            self._identity["training_objective"] = manifest.training_objective
        self._prefix = None
        self._ready = True

    @property
    def completed_episodes(self):
        return self.assignment.completed_episodes

    @property
    def learner_record(self):
        version = f"{METHOD}:{self.series_id}:{self.assignment.actor_learner.update_count}:{self.buffer.optimizer_updates}"
        return LearnerRecord(version, None if self._prefix is None else self._prefix.h, self.completed_episodes)

    def _current(self, project, history):
        if not self._ready:
            raise ValueError("Restore a completed session before reusing an interrupted joint learner")
        return self.assignment._prefix(project, history)

    def build(self, project, history):
        begin = perf_counter()
        prefix = self._current(project, history)
        policy = self.assignment.buffer_policy if self.mode == "assignment_only" else self.buffer.buffer_policy
        plan = greedy_snapshot(project, history, self.assignment.actor, policy)
        prefix_id = prefix.prefix_id
        return BaselineResult(METHOD, self.series_id, prefix.h, prefix_id, prefix_id, plan,
                              perf_counter() - begin, "constructed", details=asdict(self.learner_record))

    def _collect_episode(self, project, history, observed, problem, bank, episode_id, buffer_version):
        assignment = self.assignment
        states, costs = [], [0.0]

        def choose_matching(env, _graph):
            state = env.graph_state(observed)
            states.append(state)
            batch = batch_graph_states([state]).to(assignment.device)
            scores = assignment.actor.edge_scores(batch.actor)
            draw, = assignment.actor_learner.sampler.sample(batch, scores, stream="forward")
            return draw[0].bool()

        steps, plan, cost, total = self.buffer._collect(
            project, history, problem, bank, observed.instance_id, buffer_version,
            choose_matching=choose_matching, on_cost=costs.append)
        steps = [replace(step, graph=state.actor) for state, step in zip(states, steps)]
        actions = [step.matching.long() for step in steps]
        controls = [step.buffers for step in steps]
        jobs = [state.pair_job_ids[step.matching].tolist() for state, step in zip(states, steps)]
        episode = EpisodeRecord(episode_id, observed.instance_id, project.n_jobs,
                                assignment.actor_learner.update_count, states, actions, controls,
                                [step.reward for step in steps], jobs, costs,
                                {"prefix_id": observed.instance_id, "bank_id": bank.ref.bank_id,
                                 "pmf_hash": bank.ref.pmf_hash, "reward_version": reward_version(self.manifest.training_objective),
                                 "buffer_behavior_version": buffer_version}).validate()
        return episode, steps, plan, cost, total

    def _train_both(self, project, history, prefix, count, include_actions, observe_episode, episode_offset):
        assignment, buffer = self.assignment, self.buffer
        assignment.buffer_policy.model.load_state_dict(buffer.buffer_policy.model.state_dict())
        assignment._clear_replay()
        start_episodes = self.completed_episodes
        prefix_id = prefix.prefix_id
        assignment_version, buffer_version = assignment._version(), buffer._version()
        problem = history.to_problem()
        observed = ObservableInstance(prefix_id, project.project_hash, self.manifest.split,
                                      problem, np.asarray(prefix.rows, dtype=np.int64))
        monitor = monitoring_bank(history, self.manifest)
        episodes, ppo_steps, advantages, returns, trace = [], [], [], [], []
        collection_seconds = monitoring_seconds = 0.0
        for index in range(1, count + 1):
            tick = perf_counter()
            bank = episode_reward_bank(history, self.manifest, episode_offset + index)
            episode, steps, plan, cost, total = self._collect_episode(
                project, history, observed, problem, bank, start_episodes + index, buffer_version)
            episodes.append(episode)
            ppo_steps.extend(steps)
            adv, ret = episode_advantages(steps, buffer.settings.gae_lambda)
            advantages.extend(adv)
            returns.extend(ret)
            elapsed = perf_counter() - tick
            collection_seconds += elapsed
            tick = perf_counter()
            monitored = score_training_plan(project, plan, monitor, self.manifest.training_objective)
            training_metrics = score_training_plan(project, plan, bank, self.manifest.training_objective)
            monitoring_seconds += perf_counter() - tick
            row = {"case_id": self.case_id, "method": METHOD, "series_id": self.series_id, "seed": self.seed,
                   "history": prefix.h, "episode": episode_offset + index, "completed_episodes": start_episodes + index,
                   "assignment_behavior_version": assignment_version, "buffer_behavior_version": buffer_version,
                   **episode.provenance, "plan_hash": plan.plan_hash, "empirical_cost": cost,
                   "planned_length": plan.planned_length, "mean_start_delay": training_metrics["expected_start_deviation"],
                   "expected_makespan": training_metrics["expected_makespan"],
                   "training_objective": self.manifest.training_objective,
                   "scaled_return": total, "step_rewards": episode.rewards, "construction_steps": len(steps),
                   "monitoring_bank_id": monitor.ref.bank_id, "monitored_cost": monitored["cost"],
                   "collection_seconds": elapsed}
            if include_actions:
                row["actions"] = [{"matching": step.matching.tolist(), "buffers": step.buffers.tolist(),
                                   "old_log_probability": step.old_log_probability, "old_value": step.old_value,
                                   "done": step.done} for step in steps]
            trace.append(row)
            if observe_episode is not None:
                observe_episode(plan, row)

        tick = perf_counter()
        initial_actor = assignment.actor_learner.update_count
        initial_critic = assignment.critic_learner.update_count
        candidates = 0
        for row, episode in zip(trace, episodes):
            assignment._remember(episode)
            assignment.completed_episodes += 1
            critic, actor = assignment._learn()
            row.update(critic=critic, actor=actor)
            if actor is not None:
                candidates += actor["num_graphs"] * assignment.settings.n_candidates
        assignment_seconds = perf_counter() - tick
        tick = perf_counter()
        updates, ratio_error = buffer._optimize(ppo_steps, advantages, returns,
                                                prefix_id=prefix_id, behavior_version=buffer_version)
        buffer_seconds = perf_counter() - tick
        assignment._clear_replay()
        return {"episodes": trace, "shared_episodes": count, "decisions": len(ppo_steps),
                "assignment_behavior_version": assignment_version, "buffer_behavior_version": buffer_version,
                "initial_ratio_max_error": ratio_error, "td_horizon": TD_HORIZON,
                "assignment_updates": assignment.actor_learner.update_count - initial_actor,
                "critic_updates": assignment.critic_learner.update_count - initial_critic,
                "ppo_updates": updates, "extra_candidate_evaluations": candidates,
                "timing": {"collection": collection_seconds, "assignment_learning": assignment_seconds,
                           "ppo_learning": buffer_seconds, "monitoring": monitoring_seconds}}

    def train_checkpoint(self, project, history, episodes, *, output=None, include_actions=False,
                         observe_episode=None, continue_at_prefix=False):
        prefix = self._current(project, history)
        count = integer(episodes, "Completed episode budget", 1)
        if count > min(self.assignment.settings.episode_cap, self.buffer.settings.episode_cap):
            raise ValueError("Episode budget exceeds the shared checkpoint cap")
        continuing = continue_at_prefix and self.mode != "assignment_only" and prefix == self._prefix
        if prefix.h not in self.manifest.checkpoints or (
                self._prefix is not None and prefix.h <= self._prefix.h and not continuing):
            raise ValueError("Train once at each successive checkpoint")
        output = Path(output) if output is not None else None
        if output is not None and any((output / f"history-{prefix.h}.{ext}").exists() for ext in ("json", "pt")):
            raise FileExistsError("Joint checkpoint output already exists")
        tick = perf_counter()
        start_episodes = self.completed_episodes
        self._ready = False
        if self.mode == "assignment_only":
            report = self.assignment.train_checkpoint(project, history, count, observe_episode=observe_episode)
        elif self.mode == "buffer_only":
            report = self.buffer.train_checkpoint(project, history, count, include_actions=include_actions,
                                                  observe_episode=observe_episode, continue_at_prefix=continuing)
        else:
            report = self._train_both(project, history, prefix, count, include_actions, observe_episode,
                                      start_episodes if continuing else 0)
        for learner in (self.assignment, self.buffer):
            learner.completed_episodes = start_episodes + count
            learner._trained_prefix = prefix
        self.assignment._clear_replay()
        self._prefix = prefix
        self._ready = True
        report.update(method=METHOD, mode=self.mode, case_id=self.case_id, series_id=self.series_id,
                      shared_episodes=count, history=prefix.h, prefix_id=prefix.prefix_id,
                      learner=asdict(self.learner_record), seconds=perf_counter() - tick)
        if output is not None:
            self.save_checkpoint(output / f"history-{prefix.h}.pt")
            _publish_json(output / f"history-{prefix.h}.json", report)
            write_episode_plot(output, self.manifest.checkpoints)
        return report

    def _state(self):
        assignment, buffer = self.assignment, self.buffer
        return _tree({
            "version": STATE_VERSION, "identity": self._identity, "prefix": self._prefix.to_dict(),
            "completed_episodes": self.completed_episodes,
            "assignment": {
                "actor": dict(assignment.actor.state_dict()), "critic": dict(assignment.critic.state_dict()),
                "target": dict(assignment.critic_learner.target.state_dict()),
                "actor_optimizer": assignment.actor_learner.optimizer.state_dict(),
                "critic_optimizer": assignment.critic_learner.optimizer.state_dict(),
                "actor_updates": assignment.actor_learner.update_count,
                "critic_updates": assignment.critic_learner.update_count,
                "matching_rng": assignment.actor_learner.sampler.get_rng_state(),
                "replay_rng": assignment._replay_rng.getstate(),
            },
            "buffer": {
                "policy": dict(buffer.buffer_policy.state_dict()), "optimizer": buffer.optimizer.state_dict(),
                "updates": buffer.optimizer_updates, "action_rng": buffer._action_rng.get_state(),
                "minibatch_rng": buffer._minibatch_rng.get_state(),
            },
        })

    def save_checkpoint(self, path):
        if self._prefix is None or not self._ready:
            raise ValueError("Joint checkpoints require a completed training session")
        state = self._state()
        return _atomic_new(Path(path), lambda stage: torch.save({"state": state, "sha256": _digest(state)}, stage))

    def restore_checkpoint(self, path):
        if self._prefix is not None or self.completed_episodes or not self._ready:
            raise ValueError("Restore into a fresh joint learner")
        envelope = torch.load(path, map_location="cpu", weights_only=True)
        state = envelope["state"]
        if state["version"] != STATE_VERSION or _digest(state) != envelope["sha256"]:
            raise ValueError("Invalid joint checkpoint version or checksum")
        if state["identity"] != self._identity:
            raise ValueError("Joint checkpoint series or training configuration differs")
        prefix = ObservationPrefix.from_dict(state["prefix"])
        if prefix.series_id != self.series_id or prefix.h not in self.manifest.checkpoints:
            raise ValueError("Invalid checkpoint prefix")
        total = integer(state["completed_episodes"], "Completed episodes", 1)
        assignment, buffer = self.assignment, self.buffer
        a, b = state["assignment"], state["buffer"]
        self._ready = False
        _load_weights(assignment.actor, a["actor"])
        _load_weights(assignment.critic, a["critic"])
        _load_weights(assignment.critic_learner.target, a["target"])
        _load_weights(buffer.buffer_policy, b["policy"])
        _optimizer(assignment.actor_learner.optimizer, a["actor_optimizer"])
        _optimizer(assignment.critic_learner.optimizer, a["critic_optimizer"])
        _optimizer(buffer.optimizer, b["optimizer"])
        assignment.actor_learner._update_count = integer(a["actor_updates"], "Assignment updates")
        assignment.critic_learner._update_count = integer(a["critic_updates"], "Critic updates")
        buffer.optimizer_updates = integer(b["updates"], "Buffer updates")
        assignment.actor_learner.sampler.set_rng_state(a["matching_rng"])
        assignment._replay_rng.setstate(a["replay_rng"])
        buffer._action_rng.set_state(b["action_rng"])
        buffer._minibatch_rng.set_state(b["minibatch_rng"])
        for learner in (assignment, buffer):
            learner.completed_episodes = total
            learner._trained_prefix = prefix
        self._prefix = prefix
        self._ready = True
        return self.learner_record
