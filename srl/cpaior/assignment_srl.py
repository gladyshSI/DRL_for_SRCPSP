"""Assignment-only SRL for a single CPAIOR observation series."""

from dataclasses import asdict
from io import BytesIO
from itertools import cycle
import json
import math
from pathlib import Path
import random
from time import perf_counter

import numpy as np
import torch

from rl.actor import DEFAULT_CHECKPOINT, load_pretrained_bundle
from rl.actor_learning import ActorLearner, softmax_matching_target
from rl.critic import build_critic
from rl.critic_learning import CriticLearner, decode_next_actions
from rl.duration_samplers import derive_seed
from rl.matching_adapter import solve_progress_matching
from rl.policy_factory import state_fingerprint
from rl.scheduling_env import SchedulingEnv
from rl.state_batching import batch_graph_states
from rl.stochastic_instances import ObservableInstance
from srl.cpaior.baselines import BaselineResult, _inputs, greedy_snapshot, snapshot_schedule
from srl.cpaior.cohort import _publish_json
from srl.cpaior.protocol import LearnerRecord, integer, require_text
from srl.cpaior.scoring import DenseEpisodeReward, reward_version, score_training_plan
from srl.large_scale_coaml.replay import EpisodeRecord, make_batch

METHOD = "assignment_srl"
REWARD_VERSION = "cpaior-dense-mc-v1"
TD_HORIZON = 5


def monitoring_bank(history, manifest):
    prefix = history.prefix
    seed = derive_seed(manifest.seed, "empirical-monitoring", prefix.series_id, prefix.prefix_id)
    return history.sample_bank(purpose="empirical_check", seed=seed, scenario_count=manifest.reward_scenarios)


def episode_reward_bank(history, manifest, index):
    prefix = history.prefix
    seed = derive_seed(manifest.seed, "empirical-reward", prefix.series_id, prefix.prefix_id, index)
    return history.sample_bank(purpose="empirical_reward", seed=seed, scenario_count=manifest.reward_scenarios)


def write_episode_plot(output, checkpoints, *, session_dirs=False):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.colors import TABLEAU_COLORS
    from matplotlib.figure import Figure

    figure = Figure(figsize=(8, 5), layout="constrained")
    axis = figure.subplots()
    for h, color in zip(checkpoints, cycle(TABLEAU_COLORS.values())):
        path = output / f"history-{h}.json"
        if session_dirs:
            path = output / f"history-{h}" / "trace.json"
        if path.exists():
            trace = json.loads(path.read_bytes())["episodes"]
            axis.plot([row["episode"] for row in trace], [row["monitored_cost"] for row in trace],
                      color=color, marker="." if len(trace) == 1 else None, label=str(h))
    axis.set(xlabel="Episode within session", ylabel="Empirical selection cost (time units)")
    axis.legend(title="History")
    payload = BytesIO()
    FigureCanvasAgg(figure).print_png(payload)
    (output / "episodes.png").write_bytes(payload.getvalue())


class AssignmentSRL:
    def __init__(self, manifest, *, case_id, series_id, seed=0, checkpoint=DEFAULT_CHECKPOINT, device="cpu"):
        require_text(case_id=case_id, series_id=series_id)
        self.manifest, self.settings = manifest, manifest.assignment_srl
        self.case_id, self.series_id = case_id, series_id
        self.seed = integer(seed, "Learner seed")
        self.device = torch.device(device)
        self.actor, self.buffer_policy = load_pretrained_bundle(checkpoint, device=self.device)
        self.critic = build_critic(self._seed("critic") % (2**63), device=self.device)
        self.actor_learner = ActorLearner(
            self.actor, self.critic, self.buffer_policy, seed=self._seed("exploration") % (2**63),
            learning_rate=self.settings.actor_learning_rate, n_candidates=self.settings.n_candidates,
            n_fy_samples=self.settings.n_fy_samples)
        self.critic_learner = CriticLearner(
            self.critic, self.actor, self.buffer_policy, learning_rate=self.settings.critic_learning_rate)
        self._replay_rng = random.Random(self._seed("replay"))
        self._replay = []
        self._replay_bytes = 0
        self._trained_prefix = None
        self.completed_episodes = 0

    def _seed(self, purpose):
        return derive_seed(self.seed, METHOD, self.series_id, purpose)

    def _prefix(self, project, history):
        prefix = _inputs(project, history)
        if prefix.series_id != self.series_id:
            raise ValueError("Use a fresh learner for each independent series")
        trained = self._trained_prefix
        if trained is not None and (prefix.project_hash != trained.project_hash or
                                    prefix.rows[:trained.h] != trained.rows):
            raise ValueError("Current prefix must extend the learner's last trained prefix")
        return prefix

    def _version(self):
        return f"{METHOD}:{self.series_id}:{self.actor_learner.update_count}"

    @property
    def learner_record(self):
        trained = self._trained_prefix
        return LearnerRecord(self._version(), trained.h if trained is not None else None, self.completed_episodes)

    def build(self, project, history):
        begin = perf_counter()
        prefix = self._prefix(project, history)
        prefix_id = prefix.prefix_id
        plan = greedy_snapshot(project, history, self.actor, self.buffer_policy)
        return BaselineResult(METHOD, self.series_id, prefix.h, prefix_id, prefix_id, plan,
                              perf_counter() - begin, "constructed", details=asdict(self.learner_record))

    @torch.no_grad()
    def _collect(self, project, history, observed, bank):
        reward = DenseEpisodeReward(project, history, bank, self.manifest.training_objective)
        env = SchedulingEnv()
        graph = env.reset(observed.problem)
        states, actions, buffers, jobs, rewards, costs = [], [], [], [], [], [0.0]
        bits = [0] * project.n_jobs
        while graph is not None:
            state = env.graph_state(observed)
            sampled = self.actor_learner.sample_forward(batch_graph_states([state]).to(self.device))
            action, control = sampled.actions.cpu(), sampled.buffers.cpu()
            graph, done, info = env.step(action, control)
            assignments = info["assignments"]
            for _, job, bit in assignments:
                bits[job] = bit
            schedule = env.schedule
            if done:
                plan = snapshot_schedule(project, history.nominal_durations, schedule, bits)
                value = reward.finish(plan)
            else:
                starts = {job: schedule.get_scheduled_start_time(job) for job in schedule.get_scheduled()}
                value = reward.step(starts, schedule.get_execution_orders())
            states.append(state)
            actions.append(action)
            buffers.append(control)
            jobs.append([job for _, job, _ in assignments])
            rewards.append(value)
            costs.append(reward.cost)
        if not math.isclose(math.fsum(rewards), -reward.cost / 100, abs_tol=1e-12):
            raise ValueError("Dense rewards failed to telescope")
        episode = EpisodeRecord(self.completed_episodes + 1, observed.instance_id, project.n_jobs,
                                self.actor_learner.update_count, states, actions, buffers, rewards, jobs, costs,
                                {"prefix_id": observed.instance_id, "bank_id": bank.ref.bank_id,
                                 "pmf_hash": bank.ref.pmf_hash, "reward_version": reward_version(self.manifest.training_objective)})
        return episode.validate(), plan

    def _remember(self, episode):
        size = episode.nbytes
        count = len(episode.states)
        if size > self.settings.replay_max_bytes or count > self.settings.replay_max_entries:
            raise ValueError("Replay budget cannot fit a complete episode")
        self._replay.append((episode, size))
        self._replay_bytes += size
        while (self._replay_bytes > self.settings.replay_max_bytes or
               sum(len(entry.states) for entry, _ in self._replay) > self.settings.replay_max_entries):
            _, expired_size = self._replay.pop(0)
            self._replay_bytes -= expired_size

    def _clear_replay(self):
        self._replay.clear()
        self._replay_bytes = 0

    def _learn(self):
        pool = [(episode, i) for episode, _ in self._replay for i in range(len(episode.states))]
        settings = self.settings
        if len(pool) < settings.batch_size:
            return None, None
        for _ in range(settings.critic_updates_per_episode):
            examples = self._replay_rng.sample(pool, settings.batch_size)
            batch = make_batch(examples, self.device, horizon=TD_HORIZON)
            critic = self.critic_learner.update_n_step(batch)
        if (self.completed_episodes < settings.warmup_episodes or
                self.critic_learner.update_count < settings.warmup_critic_updates):
            return asdict(critic), None
        states = batch_graph_states([episode.states[i] for episode, i in examples]).to(self.device)
        before = decode_next_actions(states, self.actor, self.buffer_policy)
        actor = self.actor_learner.update(states)
        after = decode_next_actions(states, self.actor, self.buffer_policy)
        changed = sum(not torch.equal(left, right) for left, right in zip(
            before.split_pair_values(before.actions), after.split_pair_values(after.actions)))
        return asdict(critic), {**asdict(actor), "changed_greedy_matchings": changed}

    @torch.no_grad()
    def _ranking(self, project, history, observed, episode, bank):
        state = episode.states[0]
        batch = batch_graph_states([state]).to(self.device)
        greedy = decode_next_actions(batch, self.actor, self.buffer_policy)
        primary, control = greedy.actions.cpu(), greedy.buffers.cpu()
        alternative = episode.actions[0]
        if torch.equal(primary, alternative):
            for index in range(primary.numel()):
                singleton = torch.zeros_like(primary)
                singleton[index] = 1
                if not torch.equal(singleton, primary):
                    alternative = singleton
                    break
        if torch.equal(primary, alternative):
            return {"status": "one_matching", "candidate_completions": 0}
        values = self.critic(batch_graph_states([state, state], actions=[primary, alternative],
                                               buffers=[control, control]).to(self.device)).tolist()
        _, weights = softmax_matching_target(torch.stack((primary, alternative)), torch.tensor(values))
        costs = []
        for first in (primary, alternative):
            env = SchedulingEnv()
            graph = env.reset(observed.problem)
            bits = [0] * project.n_jobs
            action, buffers = first, control
            while graph is not None:
                graph, _, info = env.step(action, buffers)
                for _, job, bit in info["assignments"]:
                    bits[job] = bit
                if graph is not None:
                    graph = graph.to(self.device)
                    action = solve_progress_matching(*graph.edges_eval_index, self.actor.edge_scores(graph))
                    buffers = self.buffer_policy.predict(graph)
            plan = snapshot_schedule(project, history.nominal_durations, env.schedule, bits)
            costs.append(score_training_plan(project, plan, bank, self.manifest.training_objective)["cost"])
        return {"status": "compared", "candidate_completions": 2, "bank_id": bank.ref.bank_id,
                "q": values, "critic_weights": weights.tolist(), "empirical_costs": costs,
                "ranking_agreement": bool(np.sign(values[0] - values[1]) == np.sign(costs[1] - costs[0]))}

    def train_checkpoint(self, project, history, episodes, *, output=None, diagnose_ranking=False,
                         observe_episode=None):
        prefix = self._prefix(project, history)
        count = integer(episodes, "Completed episode budget", 1)
        if count > self.settings.episode_cap:
            raise ValueError("Episode budget exceeds the checkpoint cap")
        if prefix.h not in self.manifest.checkpoints or (
                self._trained_prefix is not None and prefix.h <= self._trained_prefix.h):
            raise ValueError("Train once at each successive checkpoint")
        output = Path(output) if output is not None else None
        if output is not None and (output / f"history-{prefix.h}.json").exists():
            raise FileExistsError("Checkpoint trace already exists")
        start = perf_counter()
        prefix_id = prefix.prefix_id
        observed = ObservableInstance(prefix_id, project.project_hash, self.manifest.split,
                                      history.to_problem(), np.asarray(prefix.rows, dtype=np.int64))
        self._clear_replay()
        monitor = monitoring_bank(history, self.manifest)
        buffer_before = state_fingerprint(self.buffer_policy.model.state_dict())
        trace = []
        ranking = None
        timings = {"collection": 0.0, "assignment_learning": 0.0, "monitoring": 0.0}
        for index in range(1, count + 1):
            tick = perf_counter()
            bank = episode_reward_bank(history, self.manifest, index)
            episode, plan = self._collect(project, history, observed, bank)
            self._remember(episode)
            self.completed_episodes += 1
            learning_start = perf_counter()
            timings["collection"] += learning_start - tick
            critic, actor = self._learn()
            if diagnose_ranking and ranking is None and actor is not None:
                ranking = self._ranking(project, history, observed, episode, bank)
            monitoring_start = perf_counter()
            timings["assignment_learning"] += monitoring_start - learning_start
            monitored = score_training_plan(project, plan, monitor, self.manifest.training_objective)
            training_metrics = score_training_plan(project, plan, bank, self.manifest.training_objective)
            timings["monitoring"] += perf_counter() - monitoring_start
            cost = episode.prefix_costs[-1]
            trace.append({"case_id": self.case_id, "method": METHOD, "seed": self.seed,
                          "series_id": self.series_id, "history": prefix.h, "episode": index,
                          "completed_episodes": self.completed_episodes, "plan_hash": plan.plan_hash,
                          "policy_version": f"{METHOD}:{self.series_id}:{episode.policy_version}",
                          **episode.provenance,
                          "empirical_cost": cost, "planned_length": plan.planned_length,
                          "mean_start_delay": training_metrics["expected_start_deviation"],
                          "expected_makespan": training_metrics["expected_makespan"],
                          "training_objective": self.manifest.training_objective, "scaled_return": math.fsum(episode.rewards),
                          "step_rewards": episode.rewards, "prefix_costs": episode.prefix_costs,
                          "construction_steps": len(episode.states), "monitored_cost": monitored["cost"],
                          "monitoring_bank_id": monitor.ref.bank_id, "critic": critic, "actor": actor,
                          "critic_updates": self.critic_learner.update_count,
                          "actor_updates": self.actor_learner.update_count, "seconds": perf_counter() - tick})
            if observe_episode is not None:
                observe_episode(plan, trace[-1])
        if state_fingerprint(self.buffer_policy.model.state_dict()) != buffer_before:
            raise ValueError("Assignment training changed frozen buffer weights")
        self._trained_prefix = prefix
        report = {"case_id": self.case_id, "method": METHOD, "series_id": self.series_id,
                  "history": prefix.h, "prefix_id": prefix_id, "td_horizon": TD_HORIZON,
                  "learner": asdict(self.learner_record), "settings": asdict(self.settings),
                  "frozen_buffer_hash": buffer_before, "ranking": ranking, "episodes": trace,
                  "timing": timings, "seconds": perf_counter() - start}
        if output is not None:
            _publish_json(output / f"history-{prefix.h}.json", report)
            write_episode_plot(output, self.manifest.checkpoints)
        return report
