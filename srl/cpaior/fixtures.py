"""Deterministic examples to use before the CPAIOR adapters are available."""

from dataclasses import dataclass

from srl.cpaior.private import PrivateCase
from srl.cpaior.protocol import (
    LearnerRecord,
    ObservationPrefix,
    PlanSnapshot,
    PublicProject,
    ReleaseRecord,
    RevealedObservation,
    ScenarioBankRef,
    ScoreRecord,
)


def _initial_prefix(project, series_id, row):
    return ObservationPrefix.start(project, RevealedObservation(series_id, 1, row))


@dataclass(frozen=True)
class TwoWorkerFixture:
    project: PublicProject
    prefix: ObservationPrefix
    base: PlanSnapshot
    moved: PlanSnapshot
    reference: ReleaseRecord
    deployment: ReleaseRecord

    def plan(self, project: PublicProject, prefix: ObservationPrefix) -> PlanSnapshot:
        if project != self.project or prefix != self.prefix:
            raise ValueError("This planning stub accepts the fixture's public project and first prefix")
        return self.base

    def train(self, project: PublicProject, prefix: ObservationPrefix) -> LearnerRecord:
        self.plan(project, prefix)
        return LearnerRecord("fixture-updated", last_trained_history=1, completed_episodes=1)


def two_worker_fixture() -> TwoWorkerFixture:
    project = PublicProject("fixture-two-worker", 2,
                            ((0, 1), (0, 2), (0, 4), (1, 3), (2, 3), (3, 5), (4, 5)),
                            ((0, 1),) * 6)
    nominal = (0, 2, 2, 2, 1, 0)
    prefix = _initial_prefix(project, "fixture-series-1", nominal)
    decisions = dict(nominal_durations=nominal, assignments=(0, 0, 1, 0, 1, 0),
                     worker_orders=((0, 1, 3, 5), (2, 4)), buffer_placement="before_worker_job")
    base = PlanSnapshot.commit(project, starts=(0, 0, 0, 2, 3, 4),
                               buffers=(0, 0, 0, 0, 1, 0), **decisions)
    moved = PlanSnapshot.commit(project, starts=(0, 0, 0, 3, 2, 5),
                                buffers=(0, 0, 0, 1, 0, 0), **decisions)
    learner = LearnerRecord("fixture-frozen")
    reference = ReleaseRecord.commit(prefix, base, horizon=2, method_id="frozen",
                                     kind="reference", phase="pre_training", learner=learner)
    deployment = ReleaseRecord.commit(prefix, base, horizon=2, method_id="frozen",
                                      kind="deployment", phase="inference", learner=learner)
    return TwoWorkerFixture(project, prefix, base, moved, reference, deployment)


@dataclass(frozen=True)
class DiamondFixture:
    project: PublicProject
    prefix: ObservationPrefix
    plan: PlanSnapshot
    private_case: PrivateCase
    held_out_rows: tuple[tuple[int, ...], ...]
    bank: ScenarioBankRef
    actual_starts: tuple[tuple[int, ...], ...]

    def score(self, project: PublicProject, plan: PlanSnapshot, bank: ScenarioBankRef) -> ScoreRecord:
        if project != self.project or plan != self.plan or bank != self.bank:
            raise ValueError("This scoring stub accepts the diamond's exact plan and bank")
        return ScoreRecord.for_bank(project, plan, bank, evaluator_version="fixture-v1", mean_start_delay=1.0)


def diamond_fixture() -> DiamondFixture:
    project = PublicProject("fixture-diamond", 2, ((0, 1), (1, 2), (1, 3), (2, 4), (3, 4), (4, 5)),
                            ((0, 1),) * 6)
    nominal = (0, 2, 1, 1, 1, 0)
    prefix = _initial_prefix(project, "fixture-series-2", nominal)
    plan = PlanSnapshot.commit(project, starts=(0, 0, 2, 2, 3, 4), nominal_durations=nominal,
                               assignments=(0, 0, 0, 1, 0, 0), worker_orders=((0, 1, 2, 4, 5), (3,)),
                               buffers=(0,) * 6, buffer_placement="before_worker_job")
    private_case = PrivateCase(project.project_hash, "fixture-case-2", (0, 3.5, 1, 1, 1, 0), "two_point")
    rows = (nominal, (0, 5, 1, 1, 1, 0))
    bank = ScenarioBankRef.from_rows(project, rows, purpose="held_out", source_id="fixture-held-out-2")
    return DiamondFixture(project, prefix, plan, private_case, rows, bank,
                          (plan.starts, (0, 0, 5, 5, 6, 7)))
