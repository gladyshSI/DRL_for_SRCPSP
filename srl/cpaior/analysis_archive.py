"""Read Step 11 archives without opening a held-out duration bank."""

from collections import OrderedDict
from math import isclose, isfinite
from pathlib import Path

import numpy as np

from srl.cpaior.assignment_srl import monitoring_bank
from srl.cpaior.history import EmpiricalHistory
from srl.cpaior.offline import _cached, _case, _key, verify_locked_journal
from srl.cpaior.protocol import (
    ObservationPrefix, ReleaseRecord, RevealedObservation, ScenarioBankRef, ScoreRecord, fingerprint,
)
from srl.cpaior.runner import ADAPTIVE, FIXED, FROZEN, METHODS, Journal, read_json
from srl.cpaior.scoring import SCORER_VERSION, ExplicitBank, score_empirical

CONTROLS = {"original": None, "reconstructed": "reconstruction", "optimized": "relocation"}


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _check_score(score, plan, bank, project):
    _require((score.plan_hash, score.planned_length, score.bank_id, score.scenario_count,
              score.time_unit, score.purpose, score.evaluator_version)
             == (plan.plan_hash, plan.planned_length, bank.bank_id, bank.scenario_count,
                 project.time_unit, bank.purpose, SCORER_VERSION),
             f"Score disagrees with its committed plan, {bank.purpose} bank or evaluator: {plan.plan_hash}")


def score_fields(score, label):
    return {f"{label}_cost": score.cost, f"{label}_start_delay": score.mean_start_delay,
            f"{label}_bank_id": score.bank_id, f"{label}_scenario_count": score.scenario_count}


def _native_fields(native):
    native = native or {}
    return {"native": native, "stop_cause": native.get("stop_cause"),
            "native_objectives": native.get("objective_values"),
            "native_bounds": native.get("objective_bounds"),
            "native_gaps": native.get("objective_gaps"),
            "solver_status": native.get("solve_status"), "native_solver_seconds": native.get("solver_seconds")}


class CaseJournals:
    def __init__(self, deployment, case):
        self.case = case
        self.scenario_count = deployment["scenario_count"]
        self.project, self.sources, self.links = _case(deployment, case.case_id)
        self.entries = [entry for entry in deployment["journals"] if entry["task"]["case_id"] == case.case_id]
        _require((self.project.productive_size, self.project.project_id, self.project.n_workers)
                 == (case.graph.productive_size, case.graph.graph_id, case.graph.settings.n_workers),
                 "Journal project disagrees with the manifest")
        for entry in self.entries:
            verify_locked_journal(entry)


class CaseArchive:
    def __init__(self, journals, deployment_hash, root, *, vector_cache_bytes=128 << 20):
        case = self.case = journals.case
        self.project, self.entries = journals.project, journals.entries
        sources, links = journals.sources, journals.links
        self.root = Path(root) / case.case_id
        self.index_path = self.root / "index.json"
        index = read_json(self.index_path)
        self.bank = ScenarioBankRef.from_dict(index["bank"])
        _require(index["schema_version"] == 1 and index["deployment_sha256"] == deployment_hash
                 and index["case_id"] == case.case_id and self.bank.source_id == case.case_id
                 and self.bank.purpose == "held_out" and self.bank.project_hash == self.project.project_hash
                 and self.bank.scenario_count == journals.scenario_count,
                 "Offline index or bank disagrees with the deployment lock")
        if case.graph.split == "test":
            _require(self.bank.seed == case.seed_for("held-out") and self.bank.pmf_hash and self.bank.payload_ref,
                     "Held-out bank disagrees with the case generator provenance")
        _require(read_json(self.root / "bank.json") == {"deployment_sha256": deployment_hash, "bank": index["bank"]},
                 "Offline bank reference disagrees with the index")
        _require(index["links"] == [{**link, "score_key": _key(case.case_id, self.bank, link["plan_hash"])}
                                    for link in links], "Offline index changed the locked pairing")
        _require(index["scores"].keys() == sources.keys(), "Offline scores do not cover exactly the locked plans")
        self.plans, self.scores, self.seconds, self.cost_paths = {}, {}, {}, {}
        self._vectors = OrderedDict()
        self._checked_vectors = set()
        self._cache_bytes = vector_cache_bytes
        self._bytes = 0
        for digest, source in sources.items():
            item = index["scores"][digest]
            plan = Journal(source, self.project).plan(digest)
            plan.validate(self.project)
            relative = Path("plans") / _key(case.case_id, self.bank, digest)
            _require(item["score_path"] == (relative / "score.json").as_posix()
                     and item["cost_path"] == (relative / "costs.npz").as_posix(),
                     "Offline score paths disagree with the locked cache key")
            folder = self.root / relative
            _require(folder.resolve().is_relative_to(self.root.resolve()), "Score path escapes the case archive")
            metadata = _cached(folder, digest=digest, bank_ref=self.bank)
            _require(metadata["score"] == item["score"], "Indexed score disagrees with its archived record")
            score = ScoreRecord.from_dict(metadata["score"])
            _check_score(score, plan, self.bank, self.project)
            self.plans[digest], self.scores[digest] = plan, score
            self.seconds[digest], self.cost_paths[digest] = metadata["seconds"], folder / "costs.npz"

    def vector(self, digest):
        if digest in self._vectors:
            self._vectors.move_to_end(digest)
            return self._vectors[digest]
        with np.load(self.cost_paths[digest], allow_pickle=False) as payload:
            costs = payload["costs"]
        if digest not in self._checked_vectors:
            score = self.scores[digest]
            _require(costs.dtype == np.float64 and costs.shape == (self.bank.scenario_count,)
                     and np.isfinite(costs).all() and np.min(costs) >= score.planned_length
                     and np.isclose(costs.mean(), score.cost, rtol=1e-12, atol=1e-10),
                     f"Scenario vector disagrees with its archived score: {digest}")
            self._checked_vectors.add(digest)
        if costs.nbytes <= self._cache_bytes:
            while self._bytes + costs.nbytes > self._cache_bytes:
                _, evicted = self._vectors.popitem(last=False)
                self._bytes -= evicted.nbytes
            self._vectors[digest] = costs
            self._bytes += costs.nbytes
        return costs


def _trace(root, filename, series, h, method, monitor, episodes):
    trace = read_json(root / filename)
    _require((trace["case_id"], trace["series_id"], trace["mode"], trace["history"], trace["prefix_id"])
             == (series["case_id"], series["series_id"], ADAPTIVE[method], h, monitor.ref.source_id)
             and trace["shared_episodes"] == episodes and len(trace["episodes"]) == episodes,
             "Training trace disagrees with its paired checkpoint")
    rows = []
    for i, row in enumerate(trace["episodes"], 1):
        _require((row["episode"], row["monitoring_bank_id"], row["prefix_id"], row["seed"])
                 == (i, monitor.ref.bank_id, monitor.ref.source_id, series["learner_seed"])
                 and row["bank_id"] != monitor.ref.bank_id
                 and isfinite(row["monitored_cost"]) and row["monitored_cost"] >= row["planned_length"]
                 and isclose(row["empirical_cost"], row["planned_length"] + row["mean_start_delay"])
                 and isclose(row["scaled_return"], -row["empirical_cost"] / 100, abs_tol=1e-8),
                 "Episode index, monitoring bank or reward arithmetic disagrees with its trace")
        fields = ("episode", "plan_hash", "planned_length", "empirical_cost", "mean_start_delay",
                  "scaled_return", "bank_id", "monitoring_bank_id", "monitored_cost", "seconds",
                  "policy_version", "assignment_behavior_version", "buffer_behavior_version",
                  "construction_steps", "actor_updates", "critic_updates")
        rows.append({**{key: row[key] for key in fields if key in row}, **series, "history": h,
                     "method": method, "trace_path": str(root / filename)})
    return trace, rows


def locked_observations(entry, horizon):
    root, task = Path(entry["journal"]), entry["task"]
    for h in range(1, horizon + 1):
        relative = f"observations/{h}.json"
        _require(relative in entry["files"], "Observation is absent from the deployment lock")
        observation = RevealedObservation.from_dict(read_json(root / relative))
        _require((observation.series_id, observation.observation_index) == (task["series_id"], h),
                 "Locked observation has the wrong series or history")
        yield observation


def read_series(archive, entry, manifest, episodes):
    task, root = entry["task"], Path(entry["journal"])
    series = {key: task[key] for key in ("case_id", "series_id", "replicate", "learner_seed", "graph_id")}
    series.update(law=archive.case.law_id, productive_jobs=archive.case.graph.productive_size)
    project = archive.project
    observations = list(locked_observations(entry, manifest.max_history))
    history = EmpiricalHistory.from_prefix(project, ObservationPrefix.start(project, observations[0]))
    links = {(link["history"], link["kind"], link["method"]): link for link in entry["links"]}
    _require(len(links) == len(entry["links"]), "Duplicate locked links for one case and series")
    origins, releases, costs, controls, traces, episode_rows, empirical = {}, {}, {}, [], [], [], []
    learners = {}

    def link_plan(h, kind, method):
        link = links.pop((h, kind, method))
        return link, archive.plans[link["plan_hash"]]

    def write_empirical(plan, row, monitor, relative):
        # Several methods can commit the same snapshot at one prefix.
        if plan.plan_hash not in monitored:
            monitored[plan.plan_hash] = score_empirical(project, plan, monitor)
        score = monitored[plan.plan_hash]
        _check_score(score, plan, monitor.ref, project)
        data = {**row, **score_fields(score, "empirical"),
                "empirical_minus_external": score.cost - row["external_cost"],
                "observation_prefix_path": str(root / relative)}
        empirical.append(data)
        return data

    def cost_row(h, kind, method, release, plan, relative):
        _require(release.plan_hash == plan.plan_hash and release.series_id == task["series_id"]
                 and (release.current_history, release.kind, release.method_id) == (h, kind, method)
                 and release.prefix_id == prefix_id and plan.nominal_durations == origins[release.plan_built_prefix_id],
                 "Release or committed nominal vector disagrees with the observed prefix")
        return {**series, "history": h, "kind": kind, "method": method, "phase": release.phase,
                "prefix_id": prefix_id, "plan_built_prefix_id": release.plan_built_prefix_id,
                "plan_hash": plan.plan_hash, "planned_length": plan.planned_length,
                "buffer_count": sum(plan.buffers), "time_unit": project.time_unit,
                "commit_path": str(root / relative), "plan_path": str(root / f"plans/{plan.plan_hash}.json"),
                "offline_index_path": str(archive.index_path),
                **score_fields(archive.scores[plan.plan_hash], "external")}

    for h in range(1, manifest.max_history + 1):
        prefix_id = history.prefix.prefix_id
        origins[prefix_id] = history.nominal_durations
        monitor = monitoring_bank(history, manifest) if h in manifest.checkpoints else None
        monitored = {}
        at_prefix = {}
        observation_path = f"observations/{h}.json"
        if h == 1:
            _, plan = link_plan(1, "reference", FROZEN)
            reference = ReleaseRecord.from_dict(read_json(root / "reference.json")["release"])
            costs[1, "reference", FROZEN] = cost_row(1, "reference", FROZEN, reference, plan, "reference.json")
            write_empirical(plan, costs[1, "reference", FROZEN], monitor, observation_path)
        kind = "deployment" if h < manifest.max_history else "prospective"
        commit_path = f"releases/{h}/commit.json"
        event = read_json(root / commit_path)
        _require(event["prefix_id"] == prefix_id and event["history"] == h and set(event["methods"]) == set(METHODS),
                 "Archive commit has the wrong release index, prefix or methods")
        outcome, realized_bank = {}, None
        if kind == "deployment":
            next_observation = observations[h]
            outcome = read_json(root / f"releases/{h}/realized.json")
            _require(outcome["observation_index"] == h + 1 and set(outcome["scores"]) == set(METHODS),
                     "Realized scores do not pair all methods on the next release observation")
            realized_bank = ExplicitBank.from_rows(
                project, (next_observation.durations,), purpose="realized",
                source_id=task["series_id"], observation_index=h + 1).ref
        for method in METHODS:
            saved = event["methods"][method]
            release, result = ReleaseRecord.from_dict(saved["release"]), saved["result"]
            link, plan = link_plan(h, kind, method)
            _require((link["prefix_id"], link["plan_built_prefix_id"]) == (prefix_id, release.plan_built_prefix_id)
                     and result["plan_hash"] == release.plan_hash
                     and release.phase == ("post_training" if monitor and method in ADAPTIVE else "inference"),
                     "Journal and locked release differ")
            row = cost_row(h, kind, method, release, plan, commit_path)
            if outcome:
                score = ScoreRecord.from_dict(outcome["scores"][method])
                _check_score(score, plan, realized_bank, project)
                row.update(score_fields(score, "realized"), next_observation_index=h + 1,
                           realized_path=str(root / f"releases/{h}/realized.json"))
            row.update({flag: link[flag] for flag in ("fallback", "timeout", "carried_forward")},
                       planning_seconds=result["elapsed_seconds"],
                       optimization_bank_id=result.get("optimization_bank_id"),
                       last_trained_history=release.learner.last_trained_history,
                       completed_episodes=release.learner.completed_episodes, **_native_fields(result.get("native")))
            costs[h, kind, method] = row
            releases[h, method] = row
            if monitor:
                at_prefix[method] = write_empirical(plan, row, monitor, observation_path)
            if method in ADAPTIVE:
                if monitor:
                    path = f"training/{method}/history-{h}/trace.json"
                    trace, rows = _trace(root, path, series, h, method, monitor, episodes)
                    learners[method] = trace["learner"]
                    episode_rows.extend(rows)
                    traces.append({**series, **{key: value for key, value in trace.items() if key != "episodes"},
                                   "method": method, "trace_path": str(root / path)})
                _require(release.learner.to_dict() == {"schema_version": 1, **learners[method]},
                         "Release learner changed outside its archived training checkpoint")
        if monitor:
            frozen = at_prefix[FROZEN]
            for row in at_prefix.values():
                empirical_gain = frozen["empirical_cost"] - row["empirical_cost"]
                external_gain = frozen["external_cost"] - row["external_cost"]
                row.update(empirical_gain_vs_frozen=empirical_gain, external_gain_vs_frozen=external_gain,
                           gain_sign_reversal=empirical_gain * external_gain < 0)
        _require(h != 1 or releases[h, FROZEN]["plan_hash"] == costs[1, "reference", FROZEN]["plan_hash"],
                 "Frozen initial release disagrees with its pre-training reference")
        fixed = event["methods"][FIXED]["result"]
        origin = fixed["plan_built_prefix_id"]
        parent = archive.plans[fixed["parent_plan_hash"]]
        _require(parent.nominal_durations == origins[origin], "Fixed-order parent has the wrong nominal vector")
        for label, name in CONTROLS.items():
            attempt = fixed[name] if name else {}
            digest = attempt["plan_hash"] if name else parent.plan_hash
            row = {**series, "history": h, "release_kind": kind, "variant": label, "prefix_id": prefix_id,
                   "solve_prefix_id": origin, "parent_plan_hash": parent.plan_hash, "plan_hash": digest,
                   "commit_path": str(root / commit_path), "offline_index_path": str(archive.index_path),
                   "selected_variant": fixed["selected_variant"], "selected_fallback": fixed["fallback_reason"],
                   "optimization_bank_id": fixed["optimization_bank_id"],
                   "carried_forward": fixed["carried_forward"], "parent_timing_representable":
                   fixed["parent_timing_representable"], "status": attempt.get("status", "parent"),
                   "failure": attempt.get("failure"), **_native_fields(attempt.get("native"))}
            if not fixed["carried_forward"]:
                row["solve_seconds"] = attempt.get("elapsed_seconds")
                _require(parent.plan_hash == releases[h, FROZEN]["plan_hash"] and origin == prefix_id,
                         "Fresh fixed-order solve has a different Frozen parent")
            if digest is not None:
                link, variant = link_plan(h, label, FIXED)
                _require(variant.plan_hash == digest and link["parent_plan_hash"] == parent.plan_hash
                         and link["plan_built_prefix_id"] == origin and variant.assignments == parent.assignments
                         and variant.worker_orders == parent.worker_orders
                         and variant.nominal_durations == parent.nominal_durations
                         and sum(variant.buffers) == sum(parent.buffers)
                         and (label != "reconstructed" or variant.buffers == parent.buffers),
                         "Locked fixed-order variant violates its parent restrictions")
                row.update(score_fields(archive.scores[digest], "external"),
                           planned_length=variant.planned_length, buffer_count=sum(variant.buffers),
                           plan_path=str(root / f"plans/{digest}.json"))
            controls.append(row)
        if h < manifest.max_history:
            history.advance(observations[h])
        else:
            _require(not (root / f"releases/{h}/realized.json").is_file(),
                     "Prospective plan has a realized outcome")
    _require(not links, "Journal contains unexpected scoring links")
    return {"series": series, "costs": costs, "releases": releases, "controls": controls,
            "empirical": empirical, "traces": traces, "episodes": episode_rows}
