"""Independent CPAIOR checkpoint jobs, inputs, lock and aggregate reports."""

import argparse
import csv
from dataclasses import replace
from io import StringIO
import json
import os
from pathlib import Path
from statistics import fmean
from tempfile import NamedTemporaryFile
from time import perf_counter

from rl.actor import DEFAULT_CHECKPOINT
from srl.cplex_scratch_comparison.common import exclusive_lock, file_hash
from srl.cpaior.analysis_distance import history_distances
from srl.cpaior.baselines import CP_DET, CP_LEX, BaselineResult, FrozenCOAML, build_cp_baseline
from srl.cpaior.cohort import _publish_json, publish_cohort
from srl.cpaior.fixed_order_cp import METHOD as FIXED, build_fixed_order_baseline
from srl.cpaior.history import EmpiricalHistory
from srl.cpaior.joint_srl_ppo import JointSRLPPO
from srl.cpaior.laws import _validate_pmf
from srl.cpaior.manifest import DEFAULT_MANIFEST, CheckpointManifest, load_manifest, manifest_settings
from srl.cpaior.protocol import ObservationPrefix, PlanSnapshot, PublicProject, fingerprint, integer
from srl.cpaior.runner import ADAPTIVE, FROZEN, read_json
from srl.cpaior.scoring import AGGREGATE_SCORER_VERSION, LEGACY_OBJECTIVE, reward_version, score_checkpoint_plan, score_held_out
from srl.cpaior.scheduler_io import output_path
from srl.cpaior.streams import HeldOutBank, PhysicalStream, prepare_streams, read_held_out_pmfs

BENCHMARK_MANIFEST = DEFAULT_MANIFEST.with_name("checkpoint_benchmark.json")
DEFAULT_LAWS = ("uniform", "lognormal")
PILOT_HISTORIES = (2, 32, 1024)
PILOT_EPISODES = 100
ROLLOUT_EPISODES = 10
CPU_METHODS = (CP_DET, CP_LEX, FROZEN, FIXED)
STUDY_VERSION = "cpaior-checkpoint-v1"
CPU_PARTITION = "24CPUNodes"
GPU_PARTITION = "RTX6000Node"


def select_cases(manifest, laws):
    if not laws or len(set(laws)) != len(laws) or not set(laws) <= set(manifest.laws):
        raise ValueError("Select unique laws from the benchmark manifest")
    return [case for case in manifest.cases() if case.law_id in laws]


def pilot_manifest(manifest):
    settings = dict(manifest.graph_settings_by_size)[400]
    return replace(manifest, split="development", graphs_by_size=((400, 1),),
                   graph_settings_by_size=((400, settings),), laws=("uniform",), max_history=1024)


def tasks(manifest, laws, *, pilot=False):
    for case in select_cases(manifest, laws):
        histories = PILOT_HISTORIES if pilot else manifest.checkpoints
        for history in histories:
            methods = tuple(ADAPTIVE) if pilot else CPU_METHODS + (tuple(ADAPTIVE) if history > 1 else ())
            for method in methods:
                key = f"{case.case_id}/{history}/{method}"
                stage = ("checkpoint-cuda" if method in ADAPTIVE else
                         "checkpoint-cpu" if method == FROZEN else "checkpoint-cp")
                parents = (f"{case.case_id}/{history}/{FROZEN}",) if method == FIXED else ()
                yield key, stage, parents
                if not pilot:
                    yield f"{key}/score", "checkpoint-cpu", (key,)
        diagnostic = "profile" if pilot else "distance"
        yield f"{case.case_id}/{diagnostic}", "checkpoint-cpu", ()



def design(manifest):
    settings = manifest_settings(manifest)
    return {"version": STUDY_VERSION, "manifest": fingerprint(settings),
            "checkpoint_rule": manifest.checkpoint_rule, "checkpoints": list(manifest.checkpoints),
            "rollout_episodes": ROLLOUT_EPISODES, "learner_seed": 0, "replicate": 0,
            "scorer": AGGREGATE_SCORER_VERSION}


def prepare(manifest, root, laws, *, development_cohort=None):
    cases = select_cases(manifest, laws)
    with exclusive_lock(root / ".prepare.lock"):
        _publish_json(root / "design.json", design(manifest))
        cohort_pointer = root / "cohort.json"
        if cohort_pointer.exists():
            cohort = root / read_json(cohort_pointer)["index"]
            if development_cohort is not None:
                test_topologies = {row["topology_hash"] for row in read_json(cohort)["graphs"]}
                if any(row["topology_hash"] in test_topologies for row in read_json(development_cohort)["graphs"]):
                    raise ValueError("Benchmark and development cohorts overlap")
        else:
            cohort = publish_cohort(manifest, root, development_cohorts=(
                (development_cohort,) if development_cohort is not None else ()))
            _publish_json(cohort_pointer, {"index": cohort.relative_to(root).as_posix()})
        selected_ids = [case.case_id for case in cases]
        prepare_streams(manifest, cohort, root / "streams", case_ids=selected_ids)
        for case in cases:
            project = read_project(root, case)
            series = case.series_id(0)
            source = PhysicalStream(project, root / "streams" / "cases" / case.case_id / f"{series}.json")
            rows = tuple(source.observation(h).durations for h in range(1, manifest.max_history + 1))
            for history in manifest.checkpoints:
                prefix = ObservationPrefix(project.project_hash, series, rows[:history])
                _publish_json(root / "prefixes" / case.case_id / f"{history}.json",
                              {"prefix": prefix.to_dict(), "prefix_id": prefix.prefix_id})
        return cohort


def read_project(root, case):
    return PublicProject.from_dict(read_json(root / "public" / f"{case.graph.graph_id}.json"))


def read_prefix(root, case, project, history):
    data = read_json(root / "prefixes" / case.case_id / f"{history}.json")
    prefix = ObservationPrefix.from_dict(data["prefix"])
    if (prefix.project_hash, prefix.series_id, prefix.h, prefix.prefix_id) != (
            project.project_hash, case.series_id(0), history, data["prefix_id"]):
        raise ValueError("Prepared prefix does not match its benchmark cell")
    return prefix


def held_out(root, case, project, manifest):
    streams = root / "streams"
    bank = HeldOutBank(streams / "cases" / case.case_id / "held-out.json", streams / "pmfs")
    if (bank.ref.project_hash, bank.ref.source_id, bank.ref.seed, bank.ref.scenario_count) != (
            project.project_hash, case.case_id, case.seed_for("held-out"), manifest.held_out_scenarios):
        raise ValueError("True-law bank does not match the benchmark case")
    return bank


def train_best(manifest, project, history, case, method, episodes, *, device="cuda", learner_factory=JointSRLPPO):
    import torch

    episodes = integer(episodes, "Episode budget", 1)
    if episodes > min(manifest.assignment_srl.episode_cap, manifest.buffer_ppo.episode_cap):
        raise ValueError("Episode budget exceeds the shared cap")
    started = perf_counter()
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    learner = learner_factory(manifest, case_id=case.case_id, series_id=history.prefix.series_id,
                              seed=0, checkpoint=DEFAULT_CHECKPOINT, device=device, mode=ADAPTIVE[method])
    trace, best = [], None

    def record(plan, row):
        nonlocal best
        objective = row["monitored_cost"]
        if best is None or objective < best["objective"]:
            best = {"plan": plan, "episode": row["episode"], "objective": objective}
        trace.append({"episode": row["episode"], "objective": objective, "best_so_far": best["objective"],
                      "training_objective": row["empirical_cost"], "plan_hash": plan.plan_hash,
                      "monitoring_bank_id": row["monitoring_bank_id"], "reward_bank_id": row["bank_id"],
                      "policy_version": row.get("policy_version", row.get("buffer_behavior_version"))})

    block = episodes if method == "assignment_srl" else ROLLOUT_EPISODES
    for offset in range(0, episodes, block):
        learner.train_checkpoint(project, history, min(block, episodes - offset),
                                 observe_episode=record, continue_at_prefix=offset > 0)
    if ([row["episode"] for row in trace] != list(range(1, episodes + 1))
            or len({row["monitoring_bank_id"] for row in trace}) != 1
            or len({row["reward_bank_id"] for row in trace}) != episodes):
        raise ValueError("Training did not record the expected episode and bank provenance")
    return best["plan"], {"status": "trained", "best_episode": best["episode"],
                          "training_objective": manifest.training_objective,
                          "selection_objective": manifest.training_objective,
                          "reward_version": reward_version(manifest.training_objective),
                          "empirical_objective": best["objective"], "episodes": trace,
                          "seconds": perf_counter() - started,
                          "peak_gpu_bytes": torch.cuda.max_memory_allocated() if device == "cuda" else None}


def create_lock(manifest, root, episodes):
    episodes = integer(episodes, "Final episode budget", 1)
    if episodes > min(manifest.assignment_srl.episode_cap, manifest.buffer_ppo.episode_cap):
        raise ValueError("Final episode budget exceeds the shared cap")
    pilot = pilot_manifest(manifest)
    pilot_root = root / "pilot"
    pilot_id = pilot_protocol(pilot)
    provenance = {}
    for key, stage, _ in tasks(pilot, pilot.laws, pilot=True):
        path = output_path(pilot_root, key)
        record = read_result(path, key, pilot_id)
        expected_partition = GPU_PARTITION if stage == "checkpoint-cuda" else CPU_PARTITION
        if (record["partition"] != expected_partition or not record["job_id"]
                or (stage == "checkpoint-cuda" and len(record["episodes"]) != PILOT_EPISODES)):
            raise ValueError(f"Incomplete or incompatible development pilot {key}")
        provenance[key] = file_hash(path)
    profile = next(read_json(output_path(pilot_root, key))["result"]
                   for key in provenance if key.endswith("/profile"))
    locked = {**design(manifest), "episodes": episodes, "chunk_size": profile["selected_chunk_size"],
              "checkpoint_sha256": file_hash(DEFAULT_CHECKPOINT), "pilot": provenance,
              "laws": list(manifest.laws)}
    _publish_json(root / "protocol-lock.json", {"protocol": locked, "sha256": fingerprint(locked)})


def read_lock(manifest, root):
    envelope = read_json(root / "protocol-lock.json")
    locked = envelope["protocol"]
    if (envelope["sha256"] != fingerprint(locked) or
            any(locked[key] != value for key, value in design(manifest).items())):
        raise ValueError("The protocol lock does not match the benchmark manifest")
    return locked, envelope["sha256"]


def pilot_protocol(manifest):
    return fingerprint({**design(manifest), "episodes": PILOT_EPISODES,
                        "checkpoint_sha256": file_hash(DEFAULT_CHECKPOINT)})


def read_result(path, key, protocol_id):
    envelope = read_json(path)
    result = envelope["result"]
    if (envelope["sha256"] != fingerprint(result) or
            (result["key"], result["protocol_id"]) != (key, protocol_id)):
        raise ValueError(f"Invalid benchmark artifact {path}")
    return result


def publish_result(path, result):
    _publish_json(path, {"result": result, "sha256": fingerprint(result)})


def published_plan(root, key, protocol_id, project, prefix):
    parent = read_result(output_path(root, key), key, protocol_id)
    plan = PlanSnapshot.from_dict(parent["plan"])
    plan.validate(project)
    if parent["plan_hash"] != plan.plan_hash or parent["prefix_id"] != prefix.prefix_id:
        raise ValueError("Published schedule does not match its plan hash or checkpoint")
    return parent, plan


def evaluate(manifest, root, case, project, plan, *, chunk_size, cache_root=None):
    bank = held_out(root, case, project, manifest)
    identity = fingerprint([case.case_id, bank.ref.bank_id, plan.plan_hash, AGGREGATE_SCORER_VERSION])
    cache_root = root if cache_root is None else cache_root
    target = cache_root / "score-cache" / case.case_id / f"{identity}.json"
    with exclusive_lock(target.with_suffix(".lock"), blocking=True):
        if not target.exists():
            score = score_checkpoint_plan(project, plan, bank, chunk_size=chunk_size)
            _publish_json(target, {"score": score, "sha256": fingerprint(score)})
        stored = read_json(target)
        score = stored["score"]
        if (stored["sha256"] != fingerprint(score) or
                (score["plan_hash"], score["bank_id"], score["scenario_count"], score["evaluator_version"]) !=
                (plan.plan_hash, bank.ref.bank_id, manifest.held_out_scenarios, AGGREGATE_SCORER_VERSION)):
            raise ValueError("Cached score does not match the plan and bank")
    return score


def measure_distance(manifest, root, case, project):
    streams = root / "streams"
    recipe, bank, records = read_held_out_pmfs(
        streams / "cases" / case.case_id / "held-out.json", streams / "pmfs")
    if (bank.project_hash, bank.source_id, bank.seed) != (
            project.project_hash, case.case_id, case.seed_for("held-out")):
        raise ValueError("True PMFs do not match the public case")
    marginals = {key: _validate_pmf(record) for key, record in records.items()}
    pmfs = [dict(zip(*marginals[key])) for key in recipe["pmfs_by_job"][1:-1]]
    prefixes = [read_prefix(root, case, project, h) for h in manifest.checkpoints]
    rows = prefixes[-1].rows
    if any(rows[:prefix.h] != prefix.rows for prefix in prefixes):
        raise ValueError("Checkpoint inputs do not share the same observation stream")
    distances = history_distances((row[1:-1] for row in rows), pmfs, checkpoints=set(manifest.checkpoints))
    return [{"history": prefix.h, "prefix_id": prefix.prefix_id, "distance": distance, "pmf_hash": bank.pmf_hash}
            for prefix, distance in zip(prefixes, distances, strict=True)]


def profile_scorer(manifest, root, case, project):
    prefix = read_prefix(root, case, project, 32)
    history = EmpiricalHistory.from_prefix(project, prefix)
    plan = FrozenCOAML().build(project, history).plan
    bank = held_out(root, case, project, manifest)
    started = perf_counter()
    reference = score_held_out(project, plan, bank)
    reference_seconds = perf_counter() - started
    timings = []
    for chunk_size in (2048, 4096, 8192):
        started = perf_counter()
        score = score_checkpoint_plan(project, plan, bank, chunk_size=chunk_size)
        _publish_json(root / "profile" / case.case_id / f"{chunk_size}.json", score)
        timings.append({"chunk_size": chunk_size, "seconds": perf_counter() - started, **score})
        if abs(score["objective"] - reference.cost) > 1e-9:
            raise ValueError("Chunked NumPy objective differs from the reference scorer")
    selected = min(timings, key=lambda row: row["seconds"])
    return {"timings": timings, "reference_seconds": reference_seconds,
            "selected_chunk_size": selected["chunk_size"], "meets_six_minute_target": selected["seconds"] <= 360}


def run_task(manifest, root, key, *, pilot=False, execfile=None):
    all_tasks = {name: stage for name, stage, _ in tasks(manifest, manifest.laws, pilot=pilot)}
    stage = all_tasks[key]
    partition = GPU_PARTITION if stage == "checkpoint-cuda" else CPU_PARTITION
    job_id = os.environ.get("SLURM_JOB_ID")
    if not job_id or os.environ.get("SLURM_JOB_PARTITION") != partition:
        raise ValueError(f"Task requires a Slurm allocation on {partition}")
    import torch

    torch.set_num_threads(int(os.environ.get("SLURM_CPUS_PER_TASK", "1")))
    if read_json(root / "design.json") != design(manifest):
        raise ValueError("Prepared inputs do not match the benchmark design")
    locked, protocol_id = (None, pilot_protocol(manifest)) if pilot else read_lock(manifest, root)
    target = output_path(root, key)
    with exclusive_lock(target.with_suffix(".lock")):
        if target.exists():
            return read_result(target, key, protocol_id)
        if locked is not None and len(key.split("/")) == 3 and locked["checkpoint_sha256"] != file_hash(DEFAULT_CHECKPOINT):
            raise ValueError("The pretrained checkpoint changed after the protocol was locked")
        started = perf_counter()
        case_id, *parts = key.split("/")
        case = next(case for case in manifest.cases() if case.case_id == case_id)
        project = read_project(root, case)
        result = {"key": key, "protocol_id": protocol_id, "job_id": job_id, "partition": partition,
                  "case_id": case_id, "graph_id": case.graph.graph_id, "law": case.law_id}
        if len(parts) == 1:
            if parts[0] == "distance":
                result["distances"] = measure_distance(manifest, root, case, project)
            else:
                result.update(profile_scorer(manifest, root, case, project))
        else:
            history_index, method, *evaluation = parts
            h = int(history_index)
            prefix = read_prefix(root, case, project, h)
            result.update(history=h, method=method, prefix_id=prefix.prefix_id)
            if evaluation:
                plan_key = f"{case_id}/{h}/{method}"
                _, plan = published_plan(root, plan_key, protocol_id, project, prefix)
                result.update(evaluate(manifest, root, case, project, plan, chunk_size=locked["chunk_size"]))
            else:
                history = EmpiricalHistory.from_prefix(project, prefix)
                plan, details = solve(manifest, root, case, project, history, method, protocol_id,
                                      PILOT_EPISODES if pilot else locked["episodes"], execfile)
                if plan.nominal_durations != history.nominal_durations:
                    raise ValueError("Schedule did not preserve its empirical nominal durations")
                plan.validate(project)
                result.update(details, plan=plan.to_dict(), plan_hash=plan.plan_hash)
        result["wall_seconds"] = perf_counter() - started
        publish_result(target, result)
        return result


def solve(manifest, root, case, project, history, method, protocol_id, episodes, execfile):
    if method in ADAPTIVE:
        return train_best(manifest, project, history, case, method, episodes)
    cp_args = dict(settings=manifest.cp, horizon=manifest.max_history, seed=manifest.seed, execfile=execfile)
    if method == FROZEN:
        solved = FrozenCOAML().build(project, history)
    elif method == FIXED:
        prefix = history.prefix
        key = f"{case.case_id}/{prefix.h}/{FROZEN}"
        _, frozen = published_plan(root, key, protocol_id, project, prefix)
        parent = BaselineResult(FROZEN, prefix.series_id, prefix.h, prefix.prefix_id, prefix.prefix_id,
                                frozen, 0.0, "constructed")
        solved = build_fixed_order_baseline(project, history, parent=parent, relocation_only=True, **cp_args)
        return solved.plan, {"native": solved.relocation.native, "fallback_reason": solved.fallback_reason,
                             "status": solved.selected_variant, "parent_plan_hash": frozen.plan_hash,
                             "optimization_bank_id": solved.optimization_bank_id}
    else:
        solved = build_cp_baseline(method, project, history, force_solve=True, **cp_args)
    return solved.plan, {"status": solved.status, "native": solved.native,
                         "fallback_reason": solved.fallback_reason, "details": solved.details,
                         "optimization_bank_id": solved.optimization_bank_id}


EPISODE_COLUMNS = ("law", "case_id", "history", "method", "episode", "objective", "best_so_far",
                   "training_objective", "plan_hash", "monitoring_bank_id", "reward_bank_id", "policy_version")


def export_pilot_report(manifest, root, laws, output, states):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    protocol_id = pilot_protocol(manifest)
    summary, episodes, timings = [], [], []
    figure = Figure(figsize=(10, 7), layout="constrained")
    plots = dict(zip(ADAPTIVE, figure.subplots(3, 1, sharex=True), strict=True))
    for key, stage, _ in tasks(manifest, laws, pilot=True):
        path = output_path(root, key)
        if stage != "checkpoint-cuda":
            if path.exists():
                record = read_result(path, key, protocol_id)
                timings.extend({"selected": row["chunk_size"] == record["selected_chunk_size"],
                                "reference_seconds": record["reference_seconds"], **row} for row in record["timings"])
            continue
        case_id, h, method = key.split("/")
        row = {"case_id": case_id, "history": int(h), "method": method, "status": states[key]["status"]}
        if path.exists():
            record = read_result(path, key, protocol_id)
            row.update(best_episode=record["best_episode"], empirical_objective=record["empirical_objective"],
                       seconds=record["seconds"], peak_gpu_bytes=record["peak_gpu_bytes"])
            trace = record["episodes"]
            plots[method].plot([step["episode"] for step in trace], [step["best_so_far"] for step in trace],
                               label=f"h={h}")
            episodes.extend({"law": record["law"], "case_id": case_id, "history": int(h), "method": method, **step}
                            for step in trace)
        summary.append(row)
    for method, axis in plots.items():
        axis.set_title(method)
        axis.set_ylabel("Best empirical objective")
        if axis.lines:
            axis.legend()
    axis.set_xlabel("Episode")
    save_csv(output / "pilot_summary.csv", summary, ("case_id", "history", "method", "status", "best_episode",
                                                     "empirical_objective", "seconds", "peak_gpu_bytes"))
    save_csv(output / "episodes.csv", episodes, EPISODE_COLUMNS)
    save_csv(output / "scoring_profile.csv", timings, ("chunk_size", "seconds", "reference_seconds", "selected",
                                                      "plan_hash", *SCORE_COLUMNS))
    FigureCanvasAgg(figure).print_png(output / "objective_curves.png")


def export_report(manifest, root, laws, output, states):
    _, protocol_id = read_lock(manifest, root)
    rows, distances, episodes = [], [], []
    groups = {}
    case_laws = {case.case_id: case.law_id for case in select_cases(manifest, laws)}
    for key, _, parents in tasks(manifest, laws):
        path = output_path(root, key)
        if key.endswith("/distance"):
            if path.exists():
                record = read_result(path, key, protocol_id)
                distances.extend({"case_id": record["case_id"], "graph_id": record["graph_id"],
                                  "law": record["law"], **row} for row in record["distances"])
            continue
        if not key.endswith("/score"):
            continue
        plan_key, = parents
        case_id, h, method = plan_key.split("/")
        row = {"case_id": case_id, "law": case_laws[case_id], "history": int(h), "method": method,
               "status": states[key]["status"], "plan_status": states[plan_key]["status"]}
        plan_path = output_path(root, plan_key)
        if plan_path.exists():
            plan = read_result(plan_path, plan_key, protocol_id)
            row.update(prefix_id=plan["prefix_id"], plan_hash=plan["plan_hash"], solver_status=plan["status"],
                       fallback_reason=plan.get("fallback_reason"), best_episode=plan.get("best_episode"),
                       empirical_objective=plan.get("empirical_objective"))
            episodes.extend({"law": row["law"], "case_id": case_id, "history": int(h), "method": method, **entry}
                            for entry in plan.get("episodes", ()))
        if path.exists():
            score = read_result(path, key, protocol_id)
            if (score["prefix_id"], score["plan_hash"]) != (row.get("prefix_id"), row.get("plan_hash")):
                raise ValueError(f"Score does not match its published plan {key}")
            row.update({metric: score[metric] for metric in SCORE_COLUMNS})
        rows.append(row)
        groups.setdefault((row["history"], method), []).append(row)
    distance_by_prefix = {(row["case_id"], row["prefix_id"]): row["distance"] for row in distances}
    for row in rows:
        row["distance"] = distance_by_prefix.get((row["case_id"], row.get("prefix_id")))
    summary = []
    for (h, method), members in groups.items():
        finished = [row for row in members if "objective" in row]
        by_law = {law: [row for row in finished if row["law"] == law] for law in laws}
        entry = {"history": h, "method": method, "complete": len(finished), "expected": len(members),
                 "laws_scored": len([law for law in by_law if by_law[law]]), "laws_expected": len(laws)}
        if len(finished) == len(members):
            for metric in MEAN_COLUMNS:
                entry[metric] = fmean(fmean(row[metric] for row in by_law[law]) for law in laws)
        summary.append(entry)
    save_csv(output / "results.csv", rows, ("case_id", "law", "history", "method", "status", "plan_status", "prefix_id",
                                           "plan_hash", "solver_status", "fallback_reason", "best_episode",
                                           "empirical_objective", *SCORE_COLUMNS, "distance"))
    save_csv(output / "summary.csv", summary, ("history", "method", "complete", "expected", "laws_scored",
                                               "laws_expected", *MEAN_COLUMNS))
    save_csv(output / "distribution_distance.csv", distances,
             ("case_id", "graph_id", "law", "history", "prefix_id", "distance", "pmf_hash"))
    save_csv(output / "episodes.csv", episodes, EPISODE_COLUMNS)


MEAN_COLUMNS = ("planned_makespan", "expected_start_deviation", "objective", "expected_makespan")
SCORE_COLUMNS = (*MEAN_COLUMNS, "scenario_count", "bank_id", "evaluator_version", "time_unit")


def save_csv(path, rows, fields):
    out = StringIO(newline="")
    writer = csv.DictWriter(out, fieldnames=fields)
    writer.writeheader()
    writer.writerows(rows)
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as target:
        temp = Path(target.name)
        target.write(out.getvalue().encode("utf-8"))
    try:
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("inventory", "prepare", "dry-run", "submit", "status", "lock", "report",
                                           "worker"))
    parser.add_argument("--manifest", type=Path, default=BENCHMARK_MANIFEST)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--laws", nargs="+")
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--episodes", type=int)
    parser.add_argument("--key")
    parser.add_argument("--execfile", type=Path)
    parser.add_argument("--report", type=Path)
    args = parser.parse_args(argv)
    manifest = load_manifest(args.manifest)
    if not isinstance(manifest, CheckpointManifest):
        parser.error("Supply a powers-of-two benchmark manifest")
    root = args.root.resolve()
    if args.action == "lock":
        if args.pilot or args.episodes is None:
            parser.error("Lock requires your chosen final --episodes after the pilot")
        create_lock(manifest, root, args.episodes)
        print(root / "protocol-lock.json")
        return
    if args.pilot:
        manifest, root = pilot_manifest(manifest), root / "pilot"
    laws = args.laws or (manifest.laws if args.pilot else DEFAULT_LAWS)
    if args.action == "prepare":
        development = root / "pilot" / "cohort.json"
        cohort = root / "pilot" / read_json(development)["index"] if development.exists() else None
        print(prepare(manifest, root, laws, development_cohort=cohort))
        return
    if args.action == "worker":
        if args.key is None:
            parser.error("Worker requires --key")
        result = run_task(manifest, root, args.key, pilot=args.pilot, execfile=args.execfile)
        print(json.dumps({"key": result["key"], "wall_seconds": result["wall_seconds"]}))
        return
    selected = list(tasks(manifest, laws, pilot=args.pilot))
    if args.action == "inventory":
        print(json.dumps([{"key": key, "stage": stage, "depends_on": parents}
                          for key, stage, parents in selected], indent=2))
        return
    from srl.cpaior.checkpoint_slurm import dispatch, task_states

    if args.action in ("dry-run", "submit"):
        dispatch(args.manifest.resolve(), manifest, root, selected, pilot=args.pilot, live=args.action == "submit")
        return
    states = task_states(root, selected)
    if args.action == "report":
        if args.pilot:
            export_pilot_report(manifest, root, laws, args.report or root / "report", states)
        else:
            export_report(manifest, root, laws, args.report or root / "reports" / "-".join(sorted(laws)), states)
    else:
        print(json.dumps(states, indent=2))


if __name__ == "__main__":
    main()
