"""Durable chronological commit/reveal runner for CPAIOR."""

import argparse
from dataclasses import asdict
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter, time
from uuid import uuid4

from rl.actor import DEFAULT_CHECKPOINT, PROJECT_ROOT
from srl.cplex_scratch_comparison.common import exclusive_lock, file_hash
from srl.cpaior.assignment_srl import write_episode_plot
from srl.cpaior.baselines import CP_DET, CP_LEX, BaselineResult, FrozenCOAML, build_cp_baseline
from srl.cpaior.cohort import _publish_json
from srl.cpaior.fixed_order_cp import METHOD as FIXED, FixedOrderResult, FixedOrderSolve, build_fixed_order_baseline
from srl.cpaior.history import EmpiricalHistory
from srl.cpaior.joint_srl_ppo import JointSRLPPO
from srl.cpaior.manifest import manifest_settings, DEFAULT_MANIFEST, load_manifest
from srl.cpaior.protocol import (LearnerRecord, ObservationPrefix, PlanSnapshot, PublicProject,
                                  ReleaseRecord, RevealedObservation, fingerprint, integer)
from srl.cpaior.scheduler_io import read_json
from srl.cpaior.scoring import score_realized
from srl.cpaior.streams import PhysicalStream

ADAPTIVE = {"assignment_srl": "assignment_only", "buffer_ppo": "buffer_only", "joint_srl_ppo": "joint"}
FROZEN = "frozen_coaml"
METHODS = (FROZEN, *ADAPTIVE, CP_DET, CP_LEX, FIXED)


def inventory(manifest, replicates=(0,), learner_seeds=(0,)):
    replicates, learner_seeds = tuple(replicates), tuple(learner_seeds)
    for name, labels in (("Replicate", replicates), ("Learner seed", learner_seeds)):
        if not labels or len(set(labels)) != len(labels):
            raise ValueError(f"Expected unique {name.lower()} labels")
        for label in labels:
            integer(label, name)
    return [{"case_id": case.case_id, "graph_id": case.graph.graph_id, "replicate": replicate,
             "series_id": case.series_id(replicate), "learner_seed": seed,
             "checkpoints": manifest.checkpoints, "methods": METHODS,
             "deployments": manifest.max_history - 1, "prospective": 1}
            for case in manifest.cases() for replicate in replicates for seed in learner_seeds]


class Journal:
    def __init__(self, output, project):
        self.path, self.project = Path(output), project

    def save_plan(self, plan):
        plan.validate(self.project)
        _publish_json(self.path / "plans" / f"{plan.plan_hash}.json", plan.to_dict())
        return plan.plan_hash

    def plan(self, plan_hash):
        plan = PlanSnapshot.from_dict(read_json(self.path / "plans" / f"{plan_hash}.json"))
        if plan.plan_hash != plan_hash:
            raise ValueError("Committed plan hash mismatch")
        return plan

    def pack(self, result):
        data = result.to_dict()
        if result.method == FIXED:
            self.save_plan(result.parent)
            del data["original"]
            for name, attempt in (("reconstruction", result.reconstruction), ("relocation", result.relocation)):
                if attempt.plan is not None:
                    self.save_plan(attempt.plan)
                del data[name]["plan"]
        else:
            self.save_plan(result.plan)
            del data["plan"]
        return data

    def unpack(self, data):
        data = dict(data)
        plan_hash = data.pop("plan_hash")
        if data["method"] != FIXED:
            return BaselineResult(**data, plan=self.plan(plan_hash))
        parent = self.plan(data.pop("parent_plan_hash"))
        del data["parent_timing_representable"]
        for label in ("reconstruction", "relocation"):
            attempt = dict(data[label])
            digest = attempt.pop("plan_hash")
            del attempt["status"]
            data[label] = FixedOrderSolve(**attempt, plan=self.plan(digest) if digest else None)
        result = FixedOrderResult(**data, parent=parent)
        if result.plan.plan_hash != plan_hash:
            raise ValueError("Fixed-order deployment hash mismatch")
        return result

    def observation(self, index, source, *, committed=None):
        path = self.path / "observations" / f"{index}.json"
        if index > 1 and (committed is None or not committed.is_file()):
            raise ValueError("Persist all release plans before revealing the next observation")
        if index > 1:
            event = read_json(committed)
            if (event["history"] != index - 1 or set(event["methods"]) != set(METHODS)
                    or any(entry["release"]["next_observation_index"] != index
                           for entry in event["methods"].values())):
                raise ValueError("Persist all release plans before revealing the next observation")
        if not path.exists():
            row = source.observation(index)
            if row.observation_index != index:
                raise ValueError("Observation source returned the wrong row index")
            self.project.duration_row(row.durations)
            _publish_json(path, row.to_dict())
        return RevealedObservation.from_dict(read_json(path))

    def session(self, method, h):
        return self.path / "training" / method / f"history-{h}"

    def publish_session(self, method, h, learner, report):
        destination = self.session(method, h)
        destination.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=destination.parent, prefix=".stage-") as stage:
            bundle = Path(stage) / "session"
            learner.save_checkpoint(bundle / "state.pt")
            _publish_json(bundle / "trace.json", report)
            os.rename(bundle, destination)


def run_series(project, source, manifest, *, case_id, series_id, learner_seed, episodes, output,
               checkpoint=DEFAULT_CHECKPOINT, device="cpu", execfile=None, hook=lambda event, h: None,
               learner_factory=JointSRLPPO, frozen_factory=FrozenCOAML, cp_builder=build_cp_baseline,
               fixed_builder=build_fixed_order_baseline):
    """Run or resume one series. Source exposes indexed physical observations only."""
    episodes = integer(episodes, "Episode budget", 1)
    if episodes > min(manifest.assignment_srl.episode_cap, manifest.buffer_ppo.episode_cap):
        raise ValueError("Episode budget exceeds the shared learner cap")
    journal = Journal(output, project)
    root = journal.path
    identity = {"schema_version": 1, "case_id": case_id, "series_id": series_id, "seed": learner_seed,
                "project_hash": project.project_hash, "manifest": manifest_settings(manifest), "episodes": episodes,
                "device": device, "checkpoint_hash": file_hash(PROJECT_ROOT / Path(checkpoint))}
    if hasattr(source, "payload_hash"):
        identity["physical_payload_hash"] = source.payload_hash
    with exclusive_lock(root / ".writer.lock"):
        _publish_json(root / "run.json", identity)
        attempt = root / "attempts" / f"{os.environ.get('SLURM_JOB_ID', 'local')}-{uuid4().hex}"
        job = {"job_id": os.environ.get("SLURM_JOB_ID"), "partition": os.environ.get("SLURM_JOB_PARTITION"),
               "run_id": fingerprint(identity), "started": time()}
        _publish_json(attempt / "start.json", job)
        begin = perf_counter()
        result = _run(journal, source, manifest, case_id, series_id, learner_seed, episodes, checkpoint, device,
                      execfile, hook, learner_factory, frozen_factory, cp_builder, fixed_builder)
        _publish_json(attempt / "finish.json", {**job, "elapsed_seconds": perf_counter() - begin})
        return result


def _run(journal, source, manifest, case_id, series_id, seed, episodes, checkpoint, device,
         execfile, hook, learner_factory, frozen_factory, cp_builder, fixed_builder):
    project, root = journal.project, journal.path
    first = journal.observation(1, source)
    if first.series_id != series_id:
        raise ValueError("Observation source series does not match the requested run")
    history = EmpiricalHistory.from_prefix(project, ObservationPrefix.start(project, first))
    frozen = None
    reference_path = root / "reference.json"
    if not reference_path.exists():
        frozen = frozen_factory(checkpoint, device=device)
        initial = frozen.build(project, history)
        record = ReleaseRecord.commit(history.prefix, initial.plan, horizon=manifest.max_history, method_id=FROZEN,
                                      kind="reference", phase="pre_training", learner=LearnerRecord("pretrained"))
        _publish_json(reference_path, {"release": record.to_dict(), "result": journal.pack(initial)})
    previous = {}
    prefix_sizes = {}
    learners = {}
    for h in range(1, manifest.max_history + 1):
        prefix = history.prefix
        prefix_id = prefix.prefix_id
        prefix_sizes[prefix_id] = h
        event = root / "releases" / str(h)
        commit_path = event / "commit.json"
        if not commit_path.exists():
            for method, mode in ADAPTIVE.items():
                last = max((i for i in manifest.checkpoints if i <= h and journal.session(method, i).exists()),
                           default=None)
                learner = learners.get(method)
                if learner is None:
                    learner = learner_factory(manifest, case_id=case_id, series_id=series_id, seed=seed,
                                              checkpoint=checkpoint, device=device, mode=mode)
                    learners[method] = learner
                    if last is not None:
                        learner.restore_checkpoint(journal.session(method, last) / "state.pt")
                if h in manifest.checkpoints:
                    if last != h:
                        hook(f"before-training:{method}", h)
                        report = learner.train_checkpoint(project, history, episodes)
                        journal.publish_session(method, h, learner, report)
                        hook(f"after-training:{method}", h)
                    write_episode_plot(journal.session(method, h).parent, manifest.checkpoints, session_dirs=True)
            if h == 1:
                current = journal.unpack(read_json(reference_path)["result"])
            else:
                if frozen is None:
                    frozen = frozen_factory(checkpoint, device=device)
                current = frozen.build(project, history)
            results = {FROZEN: current}
            results.update((method, learner.build(project, history)) for method, learner in learners.items())
            cp_args = dict(settings=manifest.cp, horizon=manifest.max_history, seed=manifest.seed, execfile=execfile)
            for method in (CP_DET, CP_LEX):
                results[method] = cp_builder(method, project, history, previous=previous.get(method), **cp_args)
            results[FIXED] = fixed_builder(project, history, parent=current, previous=previous.get(FIXED), **cp_args)
            entries = {}
            for method in METHODS:
                result = results[method]
                origin_h = prefix_sizes[result.plan_built_prefix_id]
                origin = prefix if origin_h == h else ObservationPrefix(prefix.project_hash, prefix.series_id,
                                                                         prefix.rows[:origin_h])
                adaptive = method in learners
                learner = learners[method].learner_record if adaptive else LearnerRecord(method)
                record = ReleaseRecord.commit(
                    prefix, result.plan, horizon=manifest.max_history, method_id=method,
                    kind="prospective" if h == manifest.max_history else "deployment",
                    phase="post_training" if adaptive and h in manifest.checkpoints else "inference",
                    learner=learner, built_from=origin)
                packed = journal.pack(result)
                entries[method] = {"release": record.to_dict(), "result": {**packed, "method": method}}
            _publish_json(commit_path, {"history": h, "prefix_id": prefix_id, "methods": entries})
            hook("after-commit", h)
        commit = read_json(commit_path)
        if commit["prefix_id"] != prefix_id or set(commit["methods"]) != set(METHODS):
            raise ValueError("Committed release disagrees with current prefix or methods")
        previous = {method: journal.unpack(commit["methods"][method]["result"]) for method in (CP_DET, CP_LEX, FIXED)}
        if h == manifest.max_history:
            break
        observed_path = root / "observations" / f"{h + 1}.json"
        fresh = not observed_path.exists()
        row = journal.observation(h + 1, source, committed=commit_path)
        if fresh:
            hook("after-reveal", h)
        scores_path = event / "realized.json"
        if not scores_path.exists():
            scores = {method: score_realized(project, journal.plan(entry["release"]["plan_hash"]), row).to_dict()
                      for method, entry in commit["methods"].items()}
            _publish_json(scores_path, {"observation_index": row.observation_index, "scores": scores})
        history.advance(row)
    result = {"observations": history.h, "deployments": history.h - 1, "prospective_history": history.h,
              "method_count": len(METHODS), "training_checkpoints": manifest.checkpoints}
    _publish_json(root / "complete.json", result)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("inventory", "run"))
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--replicate", action="append", type=int)
    parser.add_argument("--seed", action="append", type=int)
    parser.add_argument("--case")
    parser.add_argument("--cohort", type=Path)
    parser.add_argument("--streams", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--episodes", type=int)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--execfile", type=Path)
    parser.add_argument("--lock", type=Path)
    args = parser.parse_args(argv)
    manifest = load_manifest(args.manifest)
    rows = inventory(manifest, args.replicate or (0,), args.seed or (0,))
    if args.stage == "inventory":
        print(json.dumps(rows, indent=2))
        return
    selected = [row for row in rows if row["case_id"] == args.case]
    if len(selected) != 1 or None in (args.cohort, args.streams, args.output, args.episodes):
        parser.error("run requires one case, replicate, seed, cohort, streams, output, and episode budget")
    if manifest.split == "test":
        from srl.cpaior.pilot import verify_lock
        verify_lock(args.lock, manifest, args.episodes, selected[0], checkpoint=args.checkpoint)
    task = selected[0]
    cohort = read_json(args.cohort)
    row, = [row for row in cohort["graphs"] if row["graph_id"] == task["graph_id"]]
    project = PublicProject.from_dict(read_json(args.cohort.parent.parent / row["public_path"]))
    if project.project_hash != row["project_hash"]:
        raise ValueError("Cohort project hash mismatch")
    stream = PhysicalStream(project, args.streams / "cases" / args.case / f"{task['series_id']}.json")
    result = run_series(project, stream, manifest, case_id=args.case, series_id=task["series_id"],
                        learner_seed=task["learner_seed"], episodes=args.episodes,
                        output=args.output / task["series_id"] / f"seed-{task['learner_seed']}",
                        checkpoint=args.checkpoint, device=args.device, execfile=args.execfile)
    print(json.dumps(result))


if __name__ == "__main__":
    main()
