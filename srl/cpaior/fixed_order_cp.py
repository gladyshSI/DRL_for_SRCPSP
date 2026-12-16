"""Reconstruction and buffer relocation with the Frozen COAML worker order."""

from dataclasses import asdict, dataclass, replace
from time import perf_counter

from srl.cpaior.baselines import CP_LEX, OBJECTIVES, BaselineResult, _inputs, _solve_model, optimization_bank
from srl.cpaior.protocol import PlanSnapshot
from srl.cpaior.scoring import score_held_out

METHOD = "fixed_order_cp_lex"


def parent_padding_violations(project, plan):
    """Find where the parent's starts cannot express the same bits as CP padding."""
    constraints = {(left, right): {"precedence"} for left, right in project.edges}
    for queue in plan.worker_orders:
        for edge in zip(queue, queue[1:]):
            constraints.setdefault(edge, set()).add("worker_order")
    violations = []
    for (left, right), kinds in sorted(constraints.items()):
        required = plan.starts[left] + plan.nominal_durations[left] + plan.buffers[left]
        if required > plan.starts[right]:
            violations.append({"predecessor": left, "successor": right, "kinds": sorted(kinds),
                               "required_start": required, "parent_start": plan.starts[right]})
    return tuple(violations)


@dataclass(frozen=True)
class FixedOrderSolve:
    plan: PlanSnapshot | None
    native: dict | None
    elapsed_seconds: float
    failure: str | None

    def to_dict(self):
        return {"plan": None if self.plan is None else self.plan.to_dict(),
                "plan_hash": None if self.plan is None else self.plan.plan_hash,
                "native": self.native, "elapsed_seconds": self.elapsed_seconds, "failure": self.failure,
                "status": "native_incumbent" if self.plan is not None else "unavailable"}


@dataclass(frozen=True)
class FixedOrderResult:
    series_id: str
    current_history: int
    current_prefix_id: str
    plan_built_prefix_id: str
    parent: PlanSnapshot
    reconstruction: FixedOrderSolve
    relocation: FixedOrderSolve
    optimization_bank_id: str
    details: dict
    padding_violations: tuple
    selected_variant: str
    fallback_reason: str | None
    elapsed_seconds: float
    carried_forward: bool = False
    method: str = METHOD

    @property
    def plan(self):
        if self.selected_variant == "optimized":
            return self.relocation.plan
        if self.selected_variant == "reconstructed":
            return self.reconstruction.plan
        return self.parent

    def to_dict(self):
        return {"method": self.method, "series_id": self.series_id, "current_history": self.current_history,
                "current_prefix_id": self.current_prefix_id, "plan_built_prefix_id": self.plan_built_prefix_id,
                "parent_plan_hash": self.parent.plan_hash, "original": self.parent.to_dict(),
                "reconstruction": self.reconstruction.to_dict(), "relocation": self.relocation.to_dict(),
                "optimization_bank_id": self.optimization_bank_id, "details": self.details,
                "parent_timing_representable": not self.padding_violations,
                "padding_violations": self.padding_violations, "selected_variant": self.selected_variant,
                "plan_hash": self.plan.plan_hash, "fallback_reason": self.fallback_reason,
                "elapsed_seconds": self.elapsed_seconds, "carried_forward": self.carried_forward}


def _attempt(project, history, settings, bank, parent, *, keep_buffers, execfile):
    begin = perf_counter()
    try:
        plan, native, failure = _solve_model(
            CP_LEX, project, history, settings, bank, sum(parent.buffers), execfile,
            fixed_order_parent=parent, fixed_buffer_bits=keep_buffers)
    except Exception as exc:
        plan, native, failure = None, None, f"solver_error: {type(exc).__name__}: {exc}"
    if plan is not None and (plan.assignments != parent.assignments or plan.worker_orders != parent.worker_orders
                             or plan.nominal_durations != parent.nominal_durations
                             or sum(plan.buffers) != sum(parent.buffers)
                             or (keep_buffers and plan.buffers != parent.buffers)):
        plan, failure = None, "invalid_export: frozen assignments, order or buffer restriction changed"
    return FixedOrderSolve(plan, native, perf_counter() - begin, failure)


def build_fixed_order_baseline(project, history, *, settings, horizon, seed, parent=None, previous=None,
                               execfile=None, relocation_only=False):
    """Solve both controls on a CP refresh, or retain the prior deployed plan."""
    begin = perf_counter()
    prefix = _inputs(project, history)
    prefix_id = prefix.prefix_id
    if previous is not None and (previous.series_id != prefix.series_id or previous.current_history >= prefix.h
                                 or previous.plan.project_hash != project.project_hash):
        raise ValueError("Previous fixed-order result must belong to an earlier release of the same series")
    if not relocation_only and not settings.due(prefix.h, horizon):
        if previous is None:
            raise ValueError("An intervening CP release requires a previous fixed-order result")
        return replace(previous, current_history=prefix.h, current_prefix_id=prefix_id,
                       carried_forward=True, elapsed_seconds=perf_counter() - begin)
    if (not isinstance(parent, BaselineResult) or parent.method != "frozen_coaml"
            or parent.series_id != prefix.series_id or parent.current_history != prefix.h
            or parent.current_prefix_id != prefix_id or parent.plan_built_prefix_id != prefix_id
            or parent.plan.nominal_durations != history.nominal_durations
            or parent.plan.buffer_placement != "before_worker_job"):
        raise ValueError("A CP refresh needs the current greedy Frozen COAML parent")
    original = parent.plan
    original.validate(project)
    violations = parent_padding_violations(project, original)
    bank = optimization_bank(history, settings, seed=seed)
    reconstruction = (FixedOrderSolve(None, None, 0.0, None) if relocation_only else
                      _attempt(project, history, settings, bank, original, keep_buffers=True, execfile=execfile))
    relocation = _attempt(project, history, settings, bank, original, keep_buffers=False, execfile=execfile)
    if relocation.plan is not None:
        selected, fallback = "optimized", None
    else:
        selected = "reconstructed" if reconstruction.plan is not None else "original"
        fallback = relocation.failure or "no_incumbent"
    details = {"objectives": OBJECTIVES[CP_LEX], "settings": asdict(settings),
               "buffer_budget": sum(original.buffers), "nominal_slot": 0,
               "optimization_rows": bank.ref.scenario_count, "optimization_seed": bank.ref.seed,
               "pmf_hash": bank.ref.pmf_hash}
    return FixedOrderResult(prefix.series_id, prefix.h, prefix_id, prefix_id, original, reconstruction,
                            relocation, bank.ref.bank_id, details, violations, selected, fallback,
                            perf_counter() - begin)


def score_variants(project, result, bank, *, chunk_size=4096):
    """Score the available variants on the same explicit or streamed held-out bank."""
    scores, by_hash = {}, {}
    for label, plan in (("original", result.parent), ("reconstructed", result.reconstruction.plan),
                        ("optimized", result.relocation.plan)):
        if plan is not None:
            plan_hash = plan.plan_hash
            if plan_hash not in by_hash:
                by_hash[plan_hash] = score_held_out(project, plan, bank, chunk_size=chunk_size)
            scores[label] = by_hash[plan_hash]
    return scores
