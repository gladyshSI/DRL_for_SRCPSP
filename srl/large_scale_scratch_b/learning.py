"""The shared arm B learner, with a guard against optimizer action banks."""

from srl.large_scale_coaml.learning import BalancedCriticLearner


class TDOnlyCriticLearner(BalancedCriticLearner):
    def update(self, batch, banks=(), *, mode="dense", diagnostics=False):
        if banks or mode != "dense":
            raise ValueError("Scratch B requires dense three-step TD with no balanced action-bank objective")
        return super().update(batch, (), mode="dense", diagnostics=diagnostics)
