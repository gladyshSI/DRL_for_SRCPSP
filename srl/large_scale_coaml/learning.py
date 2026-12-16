"""Three-step current-policy TD and globally scaled balanced bank learning."""

import math
import torch

from rl.critic_learning import make_target_critic, polyak_update, decode_next_actions, _evaluation
from srl.action_capacity_fitting import parameter_groups


@torch.no_grad()
def td3_targets(batch, target, actor, buffer_policy):
    result = batch.reward_sums.detach().clone()
    if batch.bootstrap_states is not None:
        controls = decode_next_actions(batch.bootstrap_states, actor, buffer_policy)
        with _evaluation(target):
            result.index_add_(0, batch.bootstrap_indices, target(controls))
    if not torch.isfinite(result).all():
        raise ValueError("Nonfinite three-step targets")
    return result.detach()


def bank_components(prediction, targets, scale, gap_weight):
    if (prediction.ndim != 1 or prediction.shape != targets.shape or prediction.numel() == 0
            or targets.requires_grad or not math.isfinite(scale) or scale <= 0
            or not math.isfinite(gap_weight) or gap_weight <= 0):
        raise ValueError("Aligned detached labels and finite positive fixed scales required")
    anchor = (prediction.mean()-targets.mean()).square()
    error = (prediction-prediction.mean())-(targets-targets.mean())
    gap = error.square().mean()
    scaled = gap_weight*gap/scale**2
    return anchor, gap, scaled


def gradient_vectors(losses, model):
    groups = parameter_groups(model)
    parameters = [p for params in groups.values() for p in params]
    result = {}
    for name, loss in losses.items():
        grads = torch.autograd.grad(loss, parameters, retain_graph=True, allow_unused=True)
        offset, vectors = 0, {}
        for group, params in groups.items():
            vectors[group] = torch.cat([(torch.zeros_like(p) if g is None else g).detach().flatten().double()
                for p, g in zip(params, grads[offset:offset+len(params)])])
            offset += len(params)
        result[name] = vectors
    return result


def gradient_metrics(losses, model):
    vectors = gradient_vectors(losses, model)
    norms = {name: {group: float(value.norm()) for group, value in groups.items()} for name, groups in vectors.items()}
    cosines = {}
    names = list(vectors)
    for i, left in enumerate(names):
        for right in names[i+1:]:
            cosines[f"{left}:{right}"] = {}
            for group in vectors[left]:
                a, b = vectors[left][group], vectors[right][group]
                denominator = float(a.norm()*b.norm())
                cosines[f"{left}:{right}"][group] = float(a.dot(b))/denominator if denominator else None
    return {"objective_gradient_norms": norms, "objective_gradient_cosines": cosines}


class BalancedCriticLearner:
    def __init__(self, critic, actor, buffer_policy, config, scale, gap_weight):
        self.critic, self.actor, self.buffer_policy, self.config = critic, actor, buffer_policy, config
        self.scale, self.gap_weight = scale, gap_weight
        self.target = make_target_critic(critic)
        self.optimizer = torch.optim.Adam(critic.parameters(), lr=config.critic_lr)
        self.update_count = 0

    def update(self, batch, banks=(), *, mode="dense", diagnostics=False):
        self.critic.train()
        targets = td3_targets(batch, self.target, self.actor, self.buffer_policy)
        prediction = self.critic(batch.states)
        td = (prediction-targets).square().mean()
        anchor = td.new_zeros(())
        gap = td.new_zeros(())
        scaled = td.new_zeros(())
        for bank in banks:
            q = self.critic(bank.batch(prediction.device))
            a, g, s = bank_components(q, bank.targets(mode, prediction.device), self.scale, self.gap_weight)
            anchor, gap, scaled = anchor+a/len(banks), gap+g/len(banks), scaled+s/len(banks)
        losses = {"td3": td}
        if banks:
            losses.update(anchor=self.config.beta*anchor, gap=self.config.beta*scaled)
        loss = td+self.config.beta*(anchor+scaled)
        if not torch.isfinite(loss):
            raise ValueError("Nonfinite combined critic loss")
        self.optimizer.zero_grad(set_to_none=True)
        metrics = gradient_metrics(losses, self.critic) if diagnostics else {}
        loss.backward()
        group_norms = {name: float(torch.stack([p.grad.detach().double().square().sum() for p in params
                    if p.grad is not None]).sum().sqrt()) for name, params in parameter_groups(self.critic).items()}
        norm = torch.nn.utils.clip_grad_norm_(self.critic.parameters(), self.config.max_grad_norm, error_if_nonfinite=True)
        self.optimizer.step()
        polyak_update(self.critic, self.target, self.config.polyak)
        self.update_count += 1
        return {"update": self.update_count, "loss": float(loss.detach()), "td3_loss": float(td.detach()),
            "anchor_loss": float(anchor.detach()), "gap_loss": float(gap.detach()), "weighted_gap_loss": float(scaled.detach()),
            "mean_abs_td_error": float((prediction-targets).detach().abs().mean()),
            "q_mean": float(prediction.detach().mean()), "target_mean": float(targets.mean()),
            "pre_clip_norm": float(norm), "clipped": bool(norm > self.config.max_grad_norm),
            "group_pre_clip_norms": group_norms, "bootstrap_count": len(batch.bootstrap_indices),
            "bank_ids": [b.bank_id for b in banks], **metrics}
