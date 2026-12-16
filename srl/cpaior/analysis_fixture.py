"""Build small development archives for verifying the CPAIOR report."""

import argparse
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np

from srl.cplex_scratch_comparison.common import file_hash
from srl.cpaior.analysis import primary_design
from srl.cpaior.assignment_srl import episode_reward_bank, monitoring_bank
from srl.cpaior.baselines import BaselineResult
from srl.cpaior.cohort import _publish_json
from srl.cpaior.final_runs import audit_journal, freeze_deployments, series_path
from srl.cpaior.fixed_order_cp import FixedOrderResult, FixedOrderSolve
from srl.cpaior.fixed_order_fixture import fixture_inputs
from srl.cpaior.history import EmpiricalHistory
from srl.cpaior.manifest import manifest_settings, CPSettings, GraphSettings, LAW_IDS, CohortManifest
from srl.cpaior.offline import score_case
from srl.cpaior.pilot import diagnostic_g, fixed_prefix_search
from srl.cpaior.protocol import (
    LearnerRecord, ObservationPrefix, PlanSnapshot, PublicProject, RevealedObservation, fingerprint,
)
from srl.cpaior.runner import ADAPTIVE, CP_LEX, FROZEN, inventory, read_json, run_series
from srl.cpaior.runner_fixture import inputs as diamond_inputs
from srl.cpaior.scoring import ExplicitBank, score_empirical
from srl.cpaior.streams import SAMPLER_VERSION, HeldOutBank, _pmf_hash


def fixture_manifest(expanded=False):
    counts = {4: 2, 6: 1} if expanded else {4: 1}
    settings = {size: GraphSettings(2, (1, 1), (1, 1)) for size in counts}
    return CohortManifest("development", 902, tuple(counts.items()), tuple(settings.items()), LAW_IDS,
                          7, 12, 6, cp=CPSettings(refresh_interval=3, optimization_scenarios=3, workers=1,
                                                   time_limit_seconds=5))


class _Source:
    def __init__(self, case, task):
        self.series = task["series_id"]
        self.replicate = task["replicate"]
        self.size = case.graph.productive_size
        self.law = LAW_IDS.index(case.law_id)

    def observation(self, index):
        row = (0, *(1 + (index + 2 * job + self.law + self.replicate) % _fixture_support_size(job)
                    for job in range(self.size)), 0)
        return RevealedObservation(self.series, index, row)


def _fixture_support_size(job):
    return 3 + job % 3


def _fixture_bank(streams, case, project, scenarios):
    supports = [(0,)] + [tuple(range(1, 1 + _fixture_support_size(job)))
                         for job in range(project.productive_size)] + [(0,)]
    records, keys = {}, []
    pmf_root = streams / "pmfs"
    for support in supports:
        spec = {"family": "development_fixture", "support": support}
        key = fingerprint(spec)
        if key not in records:
            record = {"spec": spec, "support": support, "mass": [1 / len(support)] * len(support)}
            _publish_json(pmf_root / f"{key}.json", record)
            records[key] = record
        keys.append(key)
    recipe = streams / "cases" / case.case_id / "held-out.json"
    _publish_json(recipe, {"schema_version": 1, "case_id": case.case_id, "project_hash": project.project_hash,
                           "sampler": SAMPLER_VERSION, "numpy_version": np.__version__, "pmf_hash": _pmf_hash(keys, records),
                           "shape": [scenarios, project.n_jobs], "seed": case.seed_for("held-out"), "pmfs_by_job": keys})
    return HeldOutBank(recipe, pmf_root)


def _project(graph):
    size = graph.productive_size
    edges = tuple((i, i + 1) for i in range(size + 1))
    if graph.graph_index:
        edges += ((0, 2 + graph.graph_index % (size - 1)),)
    return PublicProject(graph.graph_id, 2, edges, ((0, 1),) * (size + 2))


def _plan(project, history, *, delay=0, location=1, cp=False):
    nominal = history.nominal_durations
    bits = tuple(int(i == location) for i in range(project.n_jobs))
    starts, end = [], 0
    for i, duration in enumerate(nominal):
        padding = (bits[i - 1] if i else 0) if cp else bits[i]
        begin = end + padding + (delay if i == 1 else 0)
        starts.append(begin)
        end = begin + duration
    return PlanSnapshot.commit(project, starts=starts, nominal_durations=nominal,
                               assignments=(0,) * project.n_jobs,
                               worker_orders=(tuple(range(project.n_jobs)), ()), buffers=bits,
                               buffer_placement="cp_interval_padding" if cp else "before_worker_job")


def _result(method, history, plan, **extra):
    prefix = history.prefix
    return BaselineResult(method, prefix.series_id, prefix.h, prefix.prefix_id, prefix.prefix_id, plan, 0.01,
                          "development_fixture", **extra)


class _Frozen:
    def __init__(self, *args, **kwargs):
        pass

    def build(self, project, history):
        return _result(FROZEN, history, _plan(project, history, delay=2 + (history.h % 2)))


class _Learner:
    def __init__(self, manifest, *, case_id, series_id, seed, mode, **kwargs):
        self.method, = [method for method, name in ADAPTIVE.items() if name == mode]
        self.manifest, self.case_id, self.series_id, self.seed, self.mode = manifest, case_id, series_id, seed, mode
        self.learner_record = LearnerRecord("fixture-initial")

    def build(self, project, history):
        initialized = self.learner_record.last_trained_history > 1
        delay = {"assignment_only": 2, "buffer_only": (0 if initialized else 4),
                 "joint": (0 if initialized else 3)}[self.mode]
        delay += self.seed % 2
        if self.mode == "buffer_only" and history.prefix.rows[0][1] == 3:
            delay += 4
        return _result(self.method, history, _plan(project, history, delay=delay, location=2))

    def train_checkpoint(self, project, history, count):
        h, prefix_id = history.h, history.prefix.prefix_id
        self.learner_record = LearnerRecord(f"fixture-{self.mode}-{h}", h,
                                           self.learner_record.completed_episodes + count)
        monitor = monitoring_bank(history, self.manifest)
        plan = self.build(project, history).plan
        monitored = score_empirical(project, plan, monitor)
        trace = []
        for i in range(1, count + 1):
            reward = episode_reward_bank(history, self.manifest, i)
            score = score_empirical(project, plan, reward)
            trace.append({"episode": i, "seed": self.seed, "prefix_id": prefix_id, "plan_hash": plan.plan_hash,
                          "empirical_cost": score.cost, "planned_length": score.planned_length,
                          "mean_start_delay": score.mean_start_delay, "scaled_return": -score.cost / 100,
                          "bank_id": score.bank_id, "monitored_cost": monitored.cost,
                          "monitoring_bank_id": monitored.bank_id})
        return {"method": "joint_srl_ppo", "mode": self.mode, "case_id": self.case_id, "series_id": self.series_id,
                "history": h, "prefix_id": prefix_id, "learner": asdict(self.learner_record),
                "seconds": 0.05, "shared_episodes": count, "episodes": trace}

    def save_checkpoint(self, path):
        _publish_json(path, asdict(self.learner_record))

    def restore_checkpoint(self, path):
        self.learner_record = LearnerRecord(**read_json(path))


def _native(plan, *, timeout=False):
    return {"is_solution": True, "solve_status": "fixture",
            "stop_cause": "TimeLimit" if timeout else "Completed",
            "objective_values": [plan.planned_length, 0], "objective_bounds": [plan.planned_length, 0],
            "objective_gaps": [0.0, 0.0]}


def _carry(previous, history):
    return replace(previous, current_history=history.h, current_prefix_id=history.prefix.prefix_id,
                   elapsed_seconds=0.0, carried_forward=True)


def _cp(method, project, history, *, settings, horizon, previous, **kwargs):
    if not settings.due(history.h, horizon):
        return _carry(previous, history)
    plan = _plan(project, history, delay=0 if method == CP_LEX else 2, location=2, cp=True)
    return _result(method, history, plan, native=_native(plan, timeout=method == CP_LEX))


def _fixed(project, history, *, settings, horizon, parent, previous, **kwargs):
    if not settings.due(history.h, horizon):
        return _carry(previous, history)
    reconstruction = _plan(project, history, delay=1, location=1, cp=True)
    optimized = _plan(project, history, location=2, cp=True)
    # This fixture also exercises a missing relocation and a deployed reconstruction fallback.
    missing = history.h == 1 and history.prefix.rows[0][1] == 2
    relocation = (FixedOrderSolve(None, None, 0.01, "fixture_timeout") if missing else
                  FixedOrderSolve(optimized, _native(optimized, timeout=True), 0.01, None))
    prefix = history.prefix
    return FixedOrderResult(prefix.series_id, prefix.h, prefix.prefix_id, prefix.prefix_id,
                            parent.plan, FixedOrderSolve(reconstruction, _native(reconstruction), 0.01, None),
                            relocation, "fixture-optimization-bank", {}, (),
                            "reconstructed" if missing else "optimized", "fixture_timeout" if missing else None, 0.02)


def _fixture_pilots(root):
    pilot = root / "pilot"
    ranking_path, search_path = pilot / "diagnostic-g.json", pilot / "one-plan.json"
    if not ranking_path.exists():
        project, history, parent, _ = fixture_inputs()
        report = diagnostic_g(project, history, parent.plan, exact=True)
        _publish_json(ranking_path, {"stage": "diagnostic-g", "split": "development",
                                    "case_id": "buffer-ranking-fixture", "prefix_id": history.prefix.prefix_id,
                                    "data": {"small": report}})
    if not search_path.exists():
        fixture, source, manifest = diamond_inputs()
        prefix = ObservationPrefix.start(fixture.project, source.observation(1))
        history = EmpiricalHistory.from_prefix(fixture.project, prefix)
        report = fixed_prefix_search(fixture.project, history, manifest, "one-plan-fixture", 0.02)
        _publish_json(search_path, {"stage": "one-plan", "split": "development", "case_id": "one-plan-fixture",
                                   "prefix_id": prefix.prefix_id, "data": report})
    return {stage: {"path": str(path.resolve()), "sha256": file_hash(path)}
            for stage, path in (("diagnostic-g", ranking_path), ("one-plan", search_path))}


def build_fixture(root, manifest, *, replicates=(0,), seeds=(0,), episodes=2, pilots=False, with_distributions=False):
    if manifest.split != "development":
        raise ValueError("Use a development manifest for the analysis fixture")
    root = Path(root)
    matrix = inventory(manifest, replicates, seeds)
    cases = {case.case_id: case for case in manifest.cases()}
    projects = {graph.graph_id: _project(graph) for graph in manifest.graphs()}
    _publish_json(root / "manifest.json", {
        **manifest_settings(manifest), "schema_version": 1, "checkpoint_rule": "pow2_minus_one",
        "graphs_by_size": dict(manifest.graphs_by_size),
        "graph_settings_by_size": {size: asdict(settings) for size, settings in manifest.graph_settings_by_size}})
    protocol_path, deployment_path = root / "protocol-lock.json", root / "deployment-lock.json"
    _publish_json(protocol_path, {"schema_version": 1, "manifest_hash": fingerprint(manifest_settings(manifest)),
                                  "matrix": matrix, "episodes": episodes, "practical_margin": 1.0,
                                  "primary_contrast": primary_design(manifest),
                                  "pilot_provenance": _fixture_pilots(root) if pilots else {}})
    journals = []
    for task in matrix:
        case, project = cases[task["case_id"]], projects[task["graph_id"]]
        path = series_path(root / "runs", task)
        run_series(project, _Source(case, task), manifest, case_id=case.case_id, series_id=task["series_id"],
                   learner_seed=task["learner_seed"], episodes=episodes, output=path, learner_factory=_Learner,
                   frozen_factory=_Frozen, cp_builder=_cp, fixed_builder=_fixed)
        journals.append(audit_journal(project, manifest, task, path, episodes))
    protocol_hash = file_hash(protocol_path)
    freeze_deployments(manifest, matrix, [{"status": "finished"}] * len(matrix), journals,
                       protocol_hash, deployment_path)
    for case in cases.values():
        if with_distributions:
            score_case(deployment_path, protocol_hash, case.case_id,
                       lambda project: _fixture_bank(root / "streams", case, project, manifest.held_out_scenarios),
                       root / "offline")
            continue
        source = _Source(case, {"series_id": case.series_id(0), "replicate": 0})
        rows = [source.observation(i + manifest.max_history + 1).durations
                for i in range(manifest.held_out_scenarios)]
        score_case(deployment_path, protocol_hash, case.case_id,
                   lambda project: ExplicitBank.from_rows(project, rows, purpose="held_out", source_id=case.case_id),
                   root / "offline")


def main(argv=None):
    import torch

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--expanded", action="store_true")
    parser.add_argument("--with-distributions", action="store_true", help="Include cached fixture PMFs")
    args = parser.parse_args(argv)
    torch.set_num_threads(1)
    build_fixture(args.output, fixture_manifest(args.expanded), replicates=(0, 1) if args.expanded else (0,),
                  pilots=True, with_distributions=args.with_distributions)


if __name__ == "__main__":
    main()
