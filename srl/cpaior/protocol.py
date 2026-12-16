"""Versioned records at the planning, commitment and scoring boundaries."""

from dataclasses import asdict, dataclass, field, fields
from graphlib import TopologicalSorter
import hashlib
import json
import math
from numbers import Integral
from typing import ClassVar


def fingerprint(value) -> str:
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def integer(value, name: str, minimum: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return int(value)


def _ids(values, name):
    return tuple(integer(value, name) for value in values)


def require_text(**values):
    for name, value in values.items():
        if not isinstance(value, str) or not value:
            raise ValueError(f"{name} must be nonempty text")


def _durations(values):
    row = _ids(values, "Duration")
    if len(row) < 3 or row[0] != 0 or row[-1] != 0 or any(d == 0 for d in row[1:-1]):
        raise ValueError("Duration vector must contain zero dummies and positive productive durations")
    return row


def _require_dag(n_jobs, edges, starts=None, nominal=None):
    sorter = TopologicalSorter({job: () for job in range(n_jobs)})
    for left, right in edges:
        if starts is not None and starts[left] + nominal[left] > starts[right]:
            raise ValueError("Saved starts violate precedence or worker order")
        sorter.add(right, left)
    tuple(sorter.static_order())


class JsonRecord:
    schema_version: ClassVar[int] = 1

    def to_dict(self) -> dict:
        return {"schema_version": self.schema_version, **asdict(self)}

    @classmethod
    def from_dict(cls, data: dict):
        record_fields = fields(cls)
        expected = {item.name for item in record_fields} | {"schema_version"}
        if data.keys() != expected or type(data["schema_version"]) is not int or data["schema_version"] != cls.schema_version:
            raise ValueError(f"Invalid {cls.__name__} fields or schema version")
        record = cls(**{item.name: data[item.name] for item in record_fields if item.init})
        if any(data[item.name] != getattr(record, item.name) for item in record_fields if not item.init):
            raise ValueError(f"Invalid {cls.__name__} derived value")
        return record


@dataclass(frozen=True)
class PublicProject(JsonRecord):
    project_id: str
    n_workers: int
    edges: tuple[tuple[int, int], ...]
    eligible_workers: tuple[tuple[int, ...], ...]
    time_unit: str = "project_time_unit"

    def __post_init__(self):
        require_text(project_id=self.project_id, time_unit=self.time_unit)
        workers = integer(self.n_workers, "Worker count", 1)
        eligible = tuple(tuple(sorted(set(_ids(row, "Eligible worker")))) for row in self.eligible_workers)
        if len(eligible) < 3 or any(not row or row[-1] >= workers for row in eligible):
            raise ValueError("Each job, including the dummies, must have an eligible worker")
        edges = tuple(sorted(set(_ids(edge, "Precedence endpoint") for edge in self.edges)))
        sink = len(eligible) - 1
        sources, destinations = set(), set()
        for left, right in edges:
            if left >= sink or not 0 < right <= sink:
                raise ValueError("Precedence endpoints must respect the source and sink")
            sources.add(left)
            destinations.add(right)
        if sources != set(range(sink)) or destinations != set(range(1, sink + 1)):
            raise ValueError("Project must have a unique dummy source and sink")
        _require_dag(len(eligible), edges)
        object.__setattr__(self, "n_workers", workers)
        object.__setattr__(self, "edges", edges)
        object.__setattr__(self, "eligible_workers", eligible)

    @property
    def n_jobs(self) -> int:
        return len(self.eligible_workers)

    @property
    def productive_size(self) -> int:
        return self.n_jobs - 2

    @property
    def project_hash(self) -> str:
        data = self.to_dict()
        del data["project_id"]
        return fingerprint(data)

    def duration_row(self, values) -> tuple[int, ...]:
        row = _durations(values)
        if len(row) != self.n_jobs:
            raise ValueError("Duration vector must align with project jobs")
        return row


@dataclass(frozen=True)
class RevealedObservation(JsonRecord):
    series_id: str
    observation_index: int
    durations: tuple[int, ...]

    def __post_init__(self):
        require_text(series_id=self.series_id)
        object.__setattr__(self, "observation_index", integer(self.observation_index, "Observation index", 1))
        object.__setattr__(self, "durations", _durations(self.durations))


@dataclass(frozen=True)
class ObservationPrefix(JsonRecord):
    project_hash: str
    series_id: str
    rows: tuple[tuple[int, ...], ...]

    def __post_init__(self):
        require_text(project_hash=self.project_hash, series_id=self.series_id)
        rows = tuple(_durations(row) for row in self.rows)
        if not rows or any(len(row) != len(rows[0]) for row in rows):
            raise ValueError("Prefix must contain aligned rows beginning with observation 1")
        object.__setattr__(self, "rows", rows)

    @classmethod
    def start(cls, project: PublicProject, observation: RevealedObservation):
        if observation.observation_index != 1:
            raise ValueError("The first observation index must be 1")
        return cls(project.project_hash, observation.series_id, (project.duration_row(observation.durations),))

    @property
    def h(self) -> int:
        return len(self.rows)

    @property
    def prefix_id(self) -> str:
        return fingerprint(self.to_dict())

    def reveal(self, observation: RevealedObservation):
        if observation.series_id != self.series_id or observation.observation_index != self.h + 1:
            raise ValueError("Expected the next observation from the current series")
        if len(observation.durations) != len(self.rows[0]):
            raise ValueError("Revealed row must align with the prefix jobs")
        return ObservationPrefix(self.project_hash, self.series_id, (*self.rows, observation.durations))


@dataclass(frozen=True)
class PlanSnapshot(JsonRecord):
    project_hash: str
    starts: tuple[int, ...]
    nominal_durations: tuple[int, ...]
    assignments: tuple[int, ...]
    worker_orders: tuple[tuple[int, ...], ...]
    buffers: tuple[int, ...]
    buffer_placement: str
    planned_length: int = field(init=False)

    def __post_init__(self):
        require_text(project_hash=self.project_hash)
        for name in ("starts", "assignments", "buffers"):
            object.__setattr__(self, name, _ids(getattr(self, name), name))
        object.__setattr__(self, "nominal_durations", _durations(self.nominal_durations))
        orders = tuple(_ids(queue, "Queued job") for queue in self.worker_orders)
        object.__setattr__(self, "worker_orders", orders)
        n_jobs = len(self.nominal_durations)
        if any(len(vector) != n_jobs for vector in (self.starts, self.assignments, self.buffers)):
            raise ValueError("Plan vectors must align with the nominal durations")
        if any(buffer not in (0, 1) for buffer in self.buffers):
            raise ValueError("Plan buffers must be binary")
        if self.buffer_placement not in ("before_worker_job", "cp_interval_padding"):
            raise ValueError("Unknown buffer placement convention")
        if sorted(job for queue in orders for job in queue) != list(range(n_jobs)):
            raise ValueError("Worker queues must contain each job exactly once")
        if any(self.assignments[job] != worker for worker, queue in enumerate(orders) for job in queue):
            raise ValueError("Assignments must agree with the exact worker queues")
        planned = max(start + duration for start, duration in zip(self.starts, self.nominal_durations))
        object.__setattr__(self, "planned_length", planned)

    @classmethod
    def commit(cls, project: PublicProject, **decisions):
        plan = cls(project.project_hash, **decisions)
        plan.validate(project)
        return plan

    def validate(self, project: PublicProject):
        if (self.project_hash != project.project_hash or len(self.starts) != project.n_jobs
                or len(self.worker_orders) != project.n_workers):
            raise ValueError("Plan must match the public project")
        if any(worker not in project.eligible_workers[j] for j, worker in enumerate(self.assignments)):
            raise ValueError("Plan assigns a job to an ineligible worker")
        worker_edges = tuple(edge for queue in self.worker_orders for edge in zip(queue, queue[1:]))
        _require_dag(project.n_jobs, (*project.edges, *worker_edges), self.starts, self.nominal_durations)

    @property
    def plan_hash(self) -> str:
        return fingerprint(self.to_dict())


@dataclass(frozen=True)
class ScenarioBankRef(JsonRecord):
    project_hash: str
    purpose: str
    source_id: str
    payload_hash: str
    scenario_count: int
    payload_ref: str | None = None
    observation_index: int | None = None
    seed: int | None = None
    pmf_hash: str | None = None

    def __post_init__(self):
        require_text(project_hash=self.project_hash, source_id=self.source_id, payload_hash=self.payload_hash)
        if self.payload_ref is not None:
            require_text(payload_ref=self.payload_ref)
        if self.pmf_hash is not None:
            require_text(pmf_hash=self.pmf_hash)
        count = integer(self.scenario_count, "Scenario count", 1)
        object.__setattr__(self, "scenario_count", count)
        if self.purpose not in ("empirical_reward", "empirical_check", "cp_optimization", "held_out", "realized"):
            raise ValueError("Unknown scenario bank purpose")
        if self.purpose == "realized":
            if count != 1:
                raise ValueError("A realized score uses one observation")
            index = integer(self.observation_index, "Realized observation index", 1)
            object.__setattr__(self, "observation_index", index)
        elif self.observation_index is not None:
            raise ValueError("Observation indices apply only to realized banks")
        if self.seed is not None:
            object.__setattr__(self, "seed", integer(self.seed, "Bank seed"))

    @classmethod
    def from_rows(cls, project: PublicProject, rows, *, purpose: str, source_id: str, **provenance):
        rows = tuple(project.duration_row(row) for row in rows)
        return cls(project.project_hash, purpose, source_id, fingerprint(rows), len(rows), **provenance)

    @property
    def bank_id(self) -> str:
        data = self.to_dict()
        del data["payload_ref"]
        return fingerprint(data)


@dataclass(frozen=True)
class LearnerRecord(JsonRecord):
    policy_version: str
    last_trained_history: int | None = None
    completed_episodes: int = 0

    def __post_init__(self):
        require_text(policy_version=self.policy_version)
        episodes = integer(self.completed_episodes, "Completed synthetic episodes")
        object.__setattr__(self, "completed_episodes", episodes)
        if self.last_trained_history is not None:
            history = integer(self.last_trained_history, "Last trained history", 1)
            object.__setattr__(self, "last_trained_history", history)
        elif episodes:
            raise ValueError("Completed training episodes require a last trained history")


@dataclass(frozen=True)
class ReleaseRecord(JsonRecord):
    series_id: str
    method_id: str
    prefix_id: str
    current_history: int
    plan_built_prefix_id: str
    plan_hash: str
    learner: LearnerRecord
    phase: str
    kind: str
    release_index: int | None
    next_observation_index: int | None

    def __post_init__(self):
        require_text(series_id=self.series_id, method_id=self.method_id, prefix_id=self.prefix_id,
                     plan_built_prefix_id=self.plan_built_prefix_id, plan_hash=self.plan_hash)
        if isinstance(self.learner, dict):
            object.__setattr__(self, "learner", LearnerRecord(**self.learner))
        if not isinstance(self.learner, LearnerRecord):
            raise ValueError("Release requires a learner record")
        h = integer(self.current_history, "Current history", 1)
        object.__setattr__(self, "current_history", h)
        if self.kind not in ("reference", "deployment", "prospective"):
            raise ValueError("Unknown release kind")
        if self.phase not in ("pre_training", "post_training", "inference"):
            raise ValueError("Unknown learner phase")
        trained = self.learner.last_trained_history
        if trained is not None and trained > h:
            raise ValueError("Training history cannot exceed current history")
        if self.phase == "post_training" and trained != h:
            raise ValueError("Post-training plan must use the update at the current history")
        if self.kind == "reference" or self.phase == "pre_training":
            if (self.kind, self.phase, h, trained) != ("reference", "pre_training", 1, None):
                raise ValueError("The pre-training reference is saved at history 1 before any update")
        if self.kind == "deployment":
            index = integer(self.release_index, "Deployment index", 1)
            next_index = integer(self.next_observation_index, "Next observation index", 2)
            if (index, next_index) != (h, h + 1):
                raise ValueError("A deployment at h precedes observation h+1")
            object.__setattr__(self, "release_index", index)
            object.__setattr__(self, "next_observation_index", next_index)
        elif self.release_index is not None or self.next_observation_index is not None:
            raise ValueError("Reference and prospective records have no deployment or reveal index")

    @classmethod
    def commit(cls, prefix: ObservationPrefix, plan: PlanSnapshot, *, horizon: int,
               method_id: str, kind: str, phase: str, learner: LearnerRecord,
               built_from: ObservationPrefix | None = None):
        horizon = integer(horizon, "History horizon", 1)
        h = prefix.h
        if h > horizon or (kind == "deployment" and h == horizon) or (kind == "prospective" and h != horizon):
            raise ValueError("Deployments precede the horizon and the prospective plan uses the full history")
        origin = prefix if built_from is None else built_from
        if (plan.project_hash != prefix.project_hash or origin.project_hash != prefix.project_hash
                or origin.series_id != prefix.series_id or origin.rows != prefix.rows[:origin.h]):
            raise ValueError("Plan origin must belong to the current project's observed series")
        return cls(prefix.series_id, method_id, prefix.prefix_id, h, origin.prefix_id,
                   plan.plan_hash, learner, phase, kind, h if kind == "deployment" else None,
                   h + 1 if kind == "deployment" else None)


@dataclass(frozen=True)
class ScoreRecord(JsonRecord):
    plan_hash: str
    bank_id: str
    purpose: str
    evaluator_version: str
    time_unit: str
    scenario_count: int
    planned_length: int
    mean_start_delay: float
    cost: float = field(init=False)

    def __post_init__(self):
        require_text(plan_hash=self.plan_hash, bank_id=self.bank_id, purpose=self.purpose,
                     evaluator_version=self.evaluator_version, time_unit=self.time_unit)
        object.__setattr__(self, "scenario_count", integer(self.scenario_count, "Scenario count", 1))
        object.__setattr__(self, "planned_length", integer(self.planned_length, "Planned length"))
        if not math.isfinite(self.mean_start_delay) or self.mean_start_delay < 0:
            raise ValueError("Mean start delay must be finite and nonnegative")
        object.__setattr__(self, "mean_start_delay", float(self.mean_start_delay))
        object.__setattr__(self, "cost", self.planned_length + self.mean_start_delay)

    @classmethod
    def for_bank(cls, project: PublicProject, plan: PlanSnapshot, bank: ScenarioBankRef, *,
                 evaluator_version: str, mean_start_delay: float):
        if bank.project_hash != project.project_hash:
            raise ValueError("The scoring bank and plan must match the public project")
        plan.validate(project)
        return cls(plan.plan_hash, bank.bank_id, bank.purpose, evaluator_version, project.time_unit,
                   bank.scenario_count, plan.planned_length, mean_start_delay)
