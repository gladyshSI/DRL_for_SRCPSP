"""On-policy buffer adaptation with a pretrained, frozen assignment scorer."""

from dataclasses import asdict, dataclass
import math
from pathlib import Path
from time import perf_counter

import torch
from torch import nn
from torch.nn import functional as F

from rl.actor import DEFAULT_CHECKPOINT, _encode_pairs, _score_and_value, load_pretrained_bundle
from rl.duration_samplers import derive_seed
from rl.matching_adapter import solve_progress_matching
from rl.policy_factory import state_fingerprint
from rl.scheduling_env import SchedulingEnv
from srl.cpaior.assignment_srl import episode_reward_bank, monitoring_bank, write_episode_plot
from srl.cpaior.baselines import BaselineResult, _inputs, greedy_snapshot, snapshot_schedule
from srl.cpaior.cohort import _publish_json
from srl.cpaior.protocol import LearnerRecord, integer, require_text
from srl.cpaior.scoring import DenseEpisodeReward, reward_version, score_training_plan

METHOD = "buffer_ppo"


def joint_log_probability(logits, bits):
    """Log probability of all selected Bernoulli choices for one matching."""
    return -F.binary_cross_entropy_with_logits(logits, bits.to(logits), reduction="sum")


class TrainableBufferPolicy(nn.Module):
    def __init__(self, model, threshold):
        super().__init__()
        self.model = model.requires_grad_(True)
        self.threshold = threshold
        with torch.random.fork_rng(devices=[]):
            self.value_head = nn.Linear(2 * model.config["out_dim"], 1)
        nn.init.zeros_(self.value_head.weight)
        nn.init.zeros_(self.value_head.bias)
        self.to(device=next(model.parameters()).device)

    @torch.no_grad()
    def predict(self, graph):
        _, raw = _score_and_value(self.model, graph)
        return (raw > self.threshold).long()

    def selected_parameters(self, graph, mask):
        if (mask.dtype != torch.bool or mask.shape != (graph.edges_eval_index.shape[1],)
                or not mask.any()):
            raise ValueError("Buffer actions require a nonempty matching mask in prediction-edge order")
        source, destination = _encode_pairs(self.model, graph)
        mask = mask.to(source.device)
        source, destination = source[mask], destination[mask]
        _, raw = self.model.score_and_value(source, destination)
        logits = raw - self.threshold
        value = self.value_head(torch.cat((source, destination), dim=1).mean(0)).squeeze()
        return logits, value

    @torch.no_grad()
    def sample(self, graph, mask, rng):
        logits, value = self.selected_parameters(graph, mask)
        uniforms = torch.rand(logits.shape, generator=rng, device="cpu").to(logits.device)
        selected = (uniforms < logits.sigmoid()).long()
        local = torch.zeros(mask.shape, dtype=torch.long)
        local[mask.cpu()] = selected.cpu()
        return local, float(joint_log_probability(logits, selected)), float(value)

    def evaluate(self, step):
        logits, value = self.selected_parameters(step.graph, step.matching)
        bits = step.buffers
        if (bits.shape != step.matching.shape or not ((bits == 0) | (bits == 1)).all()
                or bits[~step.matching].any()):
            raise ValueError("Executed buffer bits must be binary and zero outside the matching")
        log_probability = joint_log_probability(logits, bits[step.matching])
        entropy = torch.distributions.Bernoulli(logits=logits).entropy().sum()
        return log_probability, value, entropy


@dataclass(frozen=True)
class PPOStep:
    graph: object
    matching: torch.Tensor
    buffers: torch.Tensor
    old_log_probability: float
    old_value: float
    reward: float
    done: bool
    prefix_id: str
    behavior_version: str


def episode_advantages(steps, gae_lambda):
    """Gamma-one GAE with a zero bootstrap at the completed schedule."""
    if not steps or not steps[-1].done or any(step.done for step in steps[:-1]):
        raise ValueError("PPO needs one complete trajectory with a final terminal decision")
    advantages = [0.0] * len(steps)
    after_value = advantage = 0.0
    for index in range(len(steps) - 1, -1, -1):
        step = steps[index]
        advantage = step.reward + after_value - step.old_value + gae_lambda * advantage
        advantages[index] = advantage
        after_value = step.old_value
    return advantages, [advantage + step.old_value for advantage, step in zip(advantages, steps)]


class BufferPPO:
    def __init__(self, manifest, *, case_id, series_id, seed=0, checkpoint=DEFAULT_CHECKPOINT, device="cpu"):
        require_text(case_id=case_id, series_id=series_id)
        self.manifest, self.settings = manifest, manifest.buffer_ppo
        self.case_id, self.series_id = case_id, series_id
        self.seed = integer(seed, "Learner seed")
        self.actor, frozen = load_pretrained_bundle(checkpoint, device=device)
        self.actor.requires_grad_(False).eval()
        self.buffer_policy = TrainableBufferPolicy(frozen.model, frozen.threshold).eval()
        self.optimizer = torch.optim.Adam(self.buffer_policy.parameters(), lr=self.settings.learning_rate)
        self._action_rng = self._generator("buffer-actions")
        self._minibatch_rng = self._generator("minibatches")
        self._trained_prefix = None
        self.completed_episodes = 0
        self.optimizer_updates = 0

    def _generator(self, purpose):
        seed = derive_seed(self.seed, METHOD, self.series_id, purpose)
        return torch.Generator(device="cpu").manual_seed(seed)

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
        return f"{METHOD}:{self.series_id}:{self.optimizer_updates}"

    @property
    def learner_record(self):
        trained = self._trained_prefix
        return LearnerRecord(self._version(), trained.h if trained is not None else None, self.completed_episodes)

    def build(self, project, history):
        start = perf_counter()
        prefix = self._prefix(project, history)
        plan = greedy_snapshot(project, history, self.actor, self.buffer_policy)
        prefix_id = prefix.prefix_id
        return BaselineResult(METHOD, self.series_id, prefix.h, prefix_id, prefix_id, plan,
                              perf_counter() - start, "constructed", details=asdict(self.learner_record))

    def _matching(self, graph):
        src, dst = graph.edges_eval_index
        return solve_progress_matching(src, dst, self.actor.edge_scores(graph)).bool().cpu()

    @torch.no_grad()
    def _collect(self, project, history, problem, bank, prefix_id, behavior_version, *,
                 choose_matching=None, choose_buffers=None, on_cost=None):
        reward = DenseEpisodeReward(project, history, bank, self.manifest.training_objective)
        env = SchedulingEnv()
        graph = env.reset(problem)
        transitions, all_bits = [], [0] * project.n_jobs
        while graph is not None:
            matching = self._matching(graph) if choose_matching is None else choose_matching(env, graph)
            sample_buffers = self.buffer_policy.sample if choose_buffers is None else choose_buffers
            buffers, log_probability, value = sample_buffers(graph, matching, self._action_rng)
            next_graph, done, info = env.step(matching, buffers)
            for _, job, bit in info["assignments"]:
                all_bits[job] = bit
            schedule = env.schedule
            if done:
                plan = snapshot_schedule(project, history.nominal_durations, schedule, all_bits)
                dense = reward.finish(plan)
            else:
                starts = {job: schedule.get_scheduled_start_time(job) for job in schedule.get_scheduled()}
                dense = reward.step(starts, schedule.get_execution_orders())
            if on_cost is not None:
                on_cost(reward.cost)
            transitions.append(PPOStep(graph, matching, buffers, log_probability, value,
                                       dense, done, prefix_id, behavior_version))
            graph = next_graph
        total = math.fsum(step.reward for step in transitions)
        if not math.isclose(total, -reward.cost / 100, abs_tol=1e-12):
            raise ValueError("Dense rewards failed to telescope")
        return transitions, plan, reward.cost, total

    def _optimize(self, steps, advantages, returns, *, prefix_id, behavior_version):
        if any(step.prefix_id != prefix_id or step.behavior_version != behavior_version for step in steps):
            raise ValueError("PPO batch mixes observation prefixes or behavior versions")
        parameter = next(self.buffer_policy.parameters())
        advantages = parameter.new_tensor(advantages)
        centered = advantages - advantages.mean()
        if advantages.max() == advantages.min():
            advantages = torch.zeros_like(advantages)
        else:
            advantages = centered / advantages.std(unbiased=False)
        returns = parameter.new_tensor(returns)
        old = parameter.new_tensor([step.old_log_probability for step in steps])
        with torch.no_grad():
            fresh = torch.stack([self.buffer_policy.evaluate(step)[0] for step in steps])
            initial_ratios = (fresh - old).exp()
            if not torch.allclose(initial_ratios, torch.ones_like(initial_ratios), rtol=1e-5, atol=1e-6):
                raise ValueError("The PPO batch must start with importance ratios of one")
        settings = self.settings
        updates = []
        for epoch in range(settings.epochs):
            order = torch.randperm(len(steps), generator=self._minibatch_rng).tolist()
            for offset in range(0, len(order), settings.minibatch_size):
                batch = order[offset:offset + settings.minibatch_size]
                log_prob, value, entropy = map(torch.stack, zip(*(self.buffer_policy.evaluate(steps[i]) for i in batch)))
                log_ratio = log_prob - old[batch]
                ratio = log_ratio.exp()
                adv = advantages[batch]
                clipped = ratio.clamp(1 - settings.clip_range, 1 + settings.clip_range)
                policy_loss = -torch.minimum(ratio * adv, clipped * adv).mean()
                value_loss = F.mse_loss(value, returns[batch])
                entropy = entropy.mean()
                loss = policy_loss + settings.value_coefficient * value_loss - settings.entropy_coefficient * entropy
                if not torch.isfinite(loss):
                    raise ValueError("Nonfinite PPO loss")
                self.optimizer.zero_grad(set_to_none=True)
                loss.backward()
                norm = nn.utils.clip_grad_norm_(self.buffer_policy.parameters(), settings.max_grad_norm,
                                                error_if_nonfinite=True)
                self.optimizer.step()
                self.optimizer_updates += 1
                with torch.no_grad():
                    updates.append({"epoch": epoch + 1, "optimizer_update": self.optimizer_updates,
                                    "decisions": len(batch), "policy_loss": float(policy_loss.detach()),
                                    "value_loss": float(value_loss.detach()), "entropy": float(entropy.detach()),
                                    "approx_kl": float((ratio - 1 - log_ratio).mean()),
                                    "clip_fraction": float(((ratio - 1).abs() > settings.clip_range).float().mean()),
                                    "gradient_norm": float(norm)})
        return updates, float((initial_ratios - 1).abs().max())

    def train_checkpoint(self, project, history, episodes, *, output=None, include_actions=False,
                         observe_episode=None, continue_at_prefix=False):
        prefix = self._prefix(project, history)
        count = integer(episodes, "Completed episode budget", 1)
        if count > self.settings.episode_cap:
            raise ValueError("Episode budget exceeds the checkpoint cap")
        continuing = continue_at_prefix and prefix == self._trained_prefix
        if prefix.h not in self.manifest.checkpoints or (
                self._trained_prefix is not None and prefix.h <= self._trained_prefix.h and not continuing):
            raise ValueError("Train once at each successive checkpoint")
        episode_offset = self.completed_episodes if continuing else 0
        output = Path(output) if output is not None else None
        if output is not None and (output / f"history-{prefix.h}.json").exists():
            raise FileExistsError("Checkpoint trace already exists")
        start = perf_counter()
        problem = history.to_problem()
        prefix_id = prefix.prefix_id
        behavior_version = self._version()
        assignment_hash = state_fingerprint(self.actor.model.state_dict())
        monitor = monitoring_bank(history, self.manifest)
        steps, advantages, returns, episode_trace = [], [], [], []
        timings = {"collection": 0.0, "monitoring": 0.0, "ppo_learning": 0.0}
        for index in range(1, count + 1):
            tick = perf_counter()
            bank = episode_reward_bank(history, self.manifest, episode_offset + index)
            trajectory, plan, cost, total = self._collect(project, history, problem, bank, prefix_id, behavior_version)
            adv, ret = episode_advantages(trajectory, self.settings.gae_lambda)
            steps.extend(trajectory)
            advantages.extend(adv)
            returns.extend(ret)
            monitoring_start = perf_counter()
            timings["collection"] += monitoring_start - tick
            monitored = score_training_plan(project, plan, monitor, self.manifest.training_objective)
            training_metrics = score_training_plan(project, plan, bank, self.manifest.training_objective)
            timings["monitoring"] += perf_counter() - monitoring_start
            trace = {"case_id": self.case_id, "method": METHOD, "seed": self.seed, "series_id": self.series_id,
                     "history": prefix.h, "prefix_id": prefix_id, "episode": episode_offset + index,
                     "completed_episodes": self.completed_episodes + index, "plan_hash": plan.plan_hash,
                     "policy_version": behavior_version, "reward_version": reward_version(self.manifest.training_objective),
                     "empirical_cost": cost, "planned_length": plan.planned_length,
                     "mean_start_delay": training_metrics["expected_start_deviation"],
                     "expected_makespan": training_metrics["expected_makespan"],
                     "training_objective": self.manifest.training_objective, "scaled_return": total,
                     "step_rewards": [step.reward for step in trajectory], "construction_steps": len(trajectory),
                     "bank_id": bank.ref.bank_id, "pmf_hash": bank.ref.pmf_hash,
                     "monitored_cost": monitored["cost"], "monitoring_bank_id": monitor.ref.bank_id,
                     "seconds": perf_counter() - tick}
            if include_actions:
                trace["actions"] = [{"matching": step.matching.tolist(), "buffers": step.buffers.tolist(),
                                     "old_log_probability": step.old_log_probability, "old_value": step.old_value,
                                     "done": step.done} for step in trajectory]
            episode_trace.append(trace)
            if observe_episode is not None:
                observe_episode(plan, trace)
        learning_start = perf_counter()
        updates, ratio_error = self._optimize(steps, advantages, returns,
                                              prefix_id=prefix_id, behavior_version=behavior_version)
        timings["ppo_learning"] = perf_counter() - learning_start
        if state_fingerprint(self.actor.model.state_dict()) != assignment_hash:
            raise ValueError("Buffer PPO changed frozen assignment weights")
        self.completed_episodes += count
        self._trained_prefix = prefix
        report = {"case_id": self.case_id, "method": METHOD, "series_id": self.series_id, "history": prefix.h,
                  "prefix_id": prefix_id, "behavior_version": behavior_version, "learner": asdict(self.learner_record),
                  "settings": asdict(self.settings), "frozen_assignment_hash": assignment_hash,
                  "initial_ratio_max_error": ratio_error, "decisions": len(steps), "updates": updates,
                  "episodes": episode_trace, "timing": timings, "seconds": perf_counter() - start}
        if output is not None:
            _publish_json(output / f"history-{prefix.h}.json", report)
            write_episode_plot(output, self.manifest.checkpoints)
        return report
