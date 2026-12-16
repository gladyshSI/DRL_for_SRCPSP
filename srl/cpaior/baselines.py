"""Prefix-only Frozen COAML, CP-DET, and full CP-LEX baseline adapters."""

from dataclasses import asdict, dataclass
from io import StringIO
from pathlib import Path
from time import perf_counter

import numpy as np

from rl.duration_samplers import derive_seed
from srl.cpaior.protocol import PlanSnapshot, fingerprint, integer

CP_DET = "cp_det"
CP_LEX = "cp_lex"
OBJECTIVES = {CP_DET: ("nominal_sink_end",),
              CP_LEX: ("padded_nominal_sink_end", "sum_sampled_sink_start_delay")}


@dataclass(frozen=True)
class BaselineResult:
    method: str
    series_id: str
    current_history: int
    current_prefix_id: str
    plan_built_prefix_id: str
    plan: PlanSnapshot
    elapsed_seconds: float
    status: str
    carried_forward: bool = False
    fallback_reason: str | None = None
    native: dict | None = None
    optimization_bank_id: str | None = None
    details: dict | None = None

    def to_dict(self):
        return {**asdict(self), "plan": self.plan.to_dict(), "plan_hash": self.plan.plan_hash}


def _inputs(project, history):
    prefix = history.prefix
    eligible = tuple(range(project.n_workers))
    if prefix.project_hash != project.project_hash or any(row != eligible for row in project.eligible_workers):
        raise ValueError("Baseline adapters require the matching all-eligible public project")
    return prefix


def snapshot_schedule(project, nominal, schedule, bits):
    jobs = range(project.n_jobs)
    return PlanSnapshot.commit(project, starts=tuple(schedule.get_scheduled_start_time(j) for j in jobs),
                               nominal_durations=nominal,
                               assignments=tuple(schedule.get_scheduled_worker(j) for j in jobs),
                               worker_orders=schedule.get_execution_orders(), buffers=bits,
                               buffer_placement="before_worker_job")


def greedy_snapshot(project, history, actor, buffer_policy):
    from srl.construct_srl_schedule import construct_schedule

    bits = [0] * project.n_jobs

    def record(assignments):
        for _, job, bit in assignments:
            bits[job] = bit

    schedule = construct_schedule(history.to_problem(), actor, buffer_policy, on_assignments=record)
    return snapshot_schedule(project, history.nominal_durations, schedule, bits)


class FrozenCOAML:
    def __init__(self, checkpoint=None, *, device="cpu"):
        from rl.actor import DEFAULT_CHECKPOINT, PROJECT_ROOT, load_pretrained_bundle
        from srl.cplex_scratch_comparison.common import file_hash

        checkpoint = DEFAULT_CHECKPOINT if checkpoint is None else Path(checkpoint)
        checkpoint = PROJECT_ROOT / checkpoint
        self._actor, self._buffers = load_pretrained_bundle(checkpoint, device=device)
        self._actor.requires_grad_(False).eval()
        self._buffers.requires_grad_(False).eval()
        self._checkpoint = {"path": str(checkpoint.relative_to(PROJECT_ROOT)) if checkpoint.is_relative_to(PROJECT_ROOT)
                            else str(checkpoint), "sha256": file_hash(checkpoint)}
        self._fingerprints = self.weight_fingerprints()

    def weight_fingerprints(self):
        from rl.policy_factory import state_fingerprint

        return {"actor": state_fingerprint(self._actor.model.state_dict()),
                "buffer": state_fingerprint(self._buffers.model.state_dict())}

    def build(self, project, history):
        begin = perf_counter()
        prefix = _inputs(project, history)
        plan = greedy_snapshot(project, history, self._actor, self._buffers)
        prefix_id = prefix.prefix_id
        return BaselineResult("frozen_coaml", prefix.series_id, prefix.h, prefix_id, prefix_id, plan,
                              perf_counter() - begin, "constructed",
                              details={"weights": dict(self._fingerprints), "checkpoint": dict(self._checkpoint)})


def optimization_bank(history, settings, *, seed):
    """Shared bank for full and fixed-order CP-LEX at one prefix."""
    prefix = history.prefix
    bank_seed = derive_seed(seed, "cp-optimization", prefix.series_id, prefix.prefix_id)
    return history.sample_bank(seed=bank_seed, scenario_count=settings.optimization_scenarios,
                               purpose="cp_optimization")


def _serial_plan(project, history):
    order = history.to_problem().graph.topological_sort()
    starts = [0] * project.n_jobs
    current = 0
    nominal = history.nominal_durations
    for job in order:
        starts[job] = current
        current += nominal[job]
    return PlanSnapshot.commit(project, starts=starts, nominal_durations=nominal,
                               assignments=(0,) * project.n_jobs,
                               worker_orders=(tuple(order), *((),) * (project.n_workers - 1)),
                               buffers=(0,) * project.n_jobs, buffer_placement="before_worker_job")


def _det_decisions(problem, variables, result):
    starts, assignments = [], []
    for job in range(problem.n_jobs):
        selected = [(worker, interval.get_start()) for worker in range(problem.n_workers)
                    if (interval := result.get_var_solution(variables[job, worker])).is_present()]
        (worker, start), = selected
        starts.append(start)
        assignments.append(worker)
    rank = {job: index for index, job in enumerate(problem.graph.topological_sort())}
    queues = [sorted((job for job in range(problem.n_jobs) if assignments[job] == worker),
                     key=lambda job: (starts[job], rank[job])) for worker in range(problem.n_workers)]
    return {"starts": starts, "workers": assignments, "worker_orders": queues, "buffers": (0,) * problem.n_jobs}


def _solve_model(method, project, history, settings, bank, buffer_budget, execfile, *,
                 fixed_order_parent=None, fixed_buffer_bits=False):
    from srl.cplex_scratch_comparison.runner import native_metrics

    problem = history.to_problem()
    nominal = history.nominal_durations
    if method == CP_DET:
        from cp_models.cp_simple import build_cplex_simple

        model, variables = build_cplex_simple(problem, p=nominal)
        placement = "before_worker_job"
    else:
        from srl.cplex_scratch_comparison.model import build_model, fix_worker_order
        from srl.cplex_scratch_comparison.solutions import extract_snapshot

        rows = np.concatenate([np.asarray([nominal]), *bank.iter_rows()])
        cp = build_model(problem, rows, "LEX", num_of_buf_modes=2, sum_of_buf=buffer_budget)
        if fixed_order_parent is not None:
            fix_worker_order(cp, fixed_order_parent.assignments, fixed_order_parent.worker_orders,
                             buffers=fixed_order_parent.buffers if fixed_buffer_bits else None)
        model = cp.model
        placement = "cp_interval_padding"
    options = dict(TimeLimit=settings.time_limit_seconds, TimeMode="ElapsedTime",
                   Workers=settings.workers, RandomSeed=settings.seed, LogVerbosity="Quiet",
                   log_output=StringIO())
    if execfile is not None:
        options["execfile"] = str(execfile)
    result = model.solve(**options)
    if result is None:
        return None, None, "no_incumbent"
    native = native_metrics(result)
    if not native["is_solution"]:
        return None, native, "no_incumbent"
    try:
        decisions = (_det_decisions(problem, variables, result) if method == CP_DET
                     else extract_snapshot(cp, result))
        plan = PlanSnapshot.commit(project, starts=decisions["starts"], nominal_durations=nominal,
                                   assignments=decisions["workers"], worker_orders=decisions["worker_orders"],
                                   buffers=decisions["buffers"], buffer_placement=placement)
    except (ValueError, TypeError, AttributeError, KeyError) as exc:
        return None, native, f"invalid_export: {exc}"
    return plan, native, None


def build_cp_baseline(method, project, history, *, settings, horizon, seed, previous=None,
                      fixture_buffer_budget=None, execfile=None, force_solve=False):
    """Run CP when due, retaining the original snapshot on a carry-forward."""
    if method not in OBJECTIVES:
        raise ValueError("Unknown CP baseline")
    if fixture_buffer_budget is not None and method != CP_LEX:
        raise ValueError("Fixture buffer override applies only to CP-LEX")
    begin = perf_counter()
    prefix = _inputs(project, history)
    prefix_id = prefix.prefix_id
    if previous is not None and (previous.method != method or previous.series_id != prefix.series_id
                                 or previous.current_history >= prefix.h
                                 or previous.plan.project_hash != project.project_hash):
        raise ValueError("Previous baseline must belong to an earlier release of the same method and series")
    budget = 0 if method == CP_DET else 5 * project.n_workers
    if fixture_buffer_budget is not None:
        budget = integer(fixture_buffer_budget, "Fixture buffer budget")
    details = {"objectives": OBJECTIVES[method], "settings": asdict(settings), "buffer_budget": budget}
    due = force_solve or settings.due(prefix.h, horizon)
    plan, native, reason, bank_id = None, None, None, None
    if due:
        bank = optimization_bank(history, settings, seed=seed) if method == CP_LEX else None
        if bank is not None:
            bank_id = bank.ref.bank_id
            details.update(nominal_slot=0, optimization_rows=bank.ref.scenario_count,
                           optimization_seed=bank.ref.seed, pmf_hash=bank.ref.pmf_hash,
                           nominal_input_hash=fingerprint(history.nominal_durations))
        try:
            plan, native, reason = _solve_model(method, project, history, settings, bank, budget, execfile)
        except Exception as exc:
            reason = f"solver_error: {type(exc).__name__}: {exc}"
    built_from = prefix_id
    carried = False
    if plan is not None:
        status = "native_incumbent"
    elif previous is not None:
        plan, built_from = previous.plan, previous.plan_built_prefix_id
        carried, status = True, "carry_forward"
        if not due:
            reason = previous.fallback_reason
    else:
        plan = _serial_plan(project, history)
        status, reason = "serial_fallback", reason or "no_previous_plan_between_solves"
    return BaselineResult(method, prefix.series_id, prefix.h, prefix_id, built_from, plan,
                          perf_counter() - begin, status, carried, reason, native, bank_id, details)
