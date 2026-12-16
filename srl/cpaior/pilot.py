"""Development diagnostics, timings, and evidence-gated CPAIOR protocol lock."""

import argparse
from dataclasses import asdict, replace
from graphlib import TopologicalSorter
from itertools import product
import math
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import torch

from rl.actor import DEFAULT_CHECKPOINT, PROJECT_ROOT
from srl.cplex_scratch_comparison.common import file_hash
from srl.cpaior.baselines import CP_DET, CP_LEX, FrozenCOAML, build_cp_baseline
from srl.cpaior.buffer_ppo import BufferPPO, episode_advantages
from srl.cpaior.cohort import _publish_json, generate_graph
from srl.cpaior.fixed_order_cp import build_fixed_order_baseline
from srl.cpaior.fixed_order_fixture import fixture_inputs
from srl.cpaior.history import EmpiricalHistory
from srl.cpaior.joint_srl_ppo import JointSRLPPO
from srl.cpaior.laws import PmfCache, allocate_classes, build_case_pmfs
from srl.cpaior.manifest import manifest_settings, DEFAULT_MANIFEST, load_manifest
from srl.cpaior.protocol import ObservationPrefix, PlanSnapshot, ScenarioBankRef, fingerprint, integer
from srl.cpaior.runner import ADAPTIVE, inventory, read_json
from srl.cpaior.scoring import ExplicitBank, score_empirical, score_held_out
from srl.cpaior.streams import DurationSampler

ROUTES = {"diagnostic-g": "24CPUNodes", "one-plan": "24CPUNodes",
          "timing-cpu": "24CPUNodes", "timing-cuda": "RTX6000Node"}


def development_inputs(manifest):
    """Use a separate seeded 400-job development graph with a seven-row prefix."""
    original = dict(manifest.graph_settings_by_size)[400]
    development = replace(manifest, split="development", graphs_by_size=((400, 1),),
                          graph_settings_by_size=((400, original),), laws=("uniform",), max_history=7)
    case, = development.cases()
    graph = generate_graph(case.graph)
    with TemporaryDirectory() as directory:
        cache = PmfCache(directory, development.seed)
        classes = allocate_classes(400, case.graph.seed_for("reliability-classes"))
        keys = build_case_pmfs(case, graph.target_means, classes, cache)
        rows = next(DurationSampler(keys, cache.records, case.seed_for("pilot-physical", 0)).iter_rows(0, 7))
    prefix = ObservationPrefix(graph.project.project_hash, case.series_id(0), rows)
    return development, case.case_id, graph.project, EmpiricalHistory.from_prefix(graph.project, prefix)


def retime(project, plan, bits):
    """Rebuild earliest starts under the parent's fixed assignments and queues."""
    preds = {job: set() for job in range(project.n_jobs)}
    worker_prev = {}
    for left, right in project.edges:
        preds[right].add(left)
    for queue in plan.worker_orders:
        for left, right in zip(queue, queue[1:]):
            worker_prev[right] = left
            preds[right].add(left)
    starts = [0] * project.n_jobs
    nominal = plan.nominal_durations
    for job in TopologicalSorter(preds).static_order():
        finish = max((starts[p] + nominal[p] for p in preds[job]), default=0)
        tail = worker_prev.get(job)
        free = 0 if tail is None else starts[tail] + nominal[tail]
        starts[job] = max(finish, free + bits[job])
    return PlanSnapshot.commit(project, starts=starts, nominal_durations=nominal,
                               assignments=plan.assignments, worker_orders=plan.worker_orders,
                               buffers=bits, buffer_placement="before_worker_job")


def relocation_candidates(project, parent, limit):
    if not any(parent.buffers) or all(parent.buffers):
        bits = [0] * project.n_jobs
        bits[1] = 1
        parent = retime(project, parent, bits)
    plans = [parent]
    for source, present in enumerate(parent.buffers):
        if not present:
            continue
        for destination, occupied in enumerate(parent.buffers):
            if occupied or destination in (0, project.n_jobs - 1):
                continue
            bits = list(parent.buffers)
            bits[source], bits[destination] = 0, 1
            plans.append(retime(project, parent, bits))
            if len(plans) >= limit:
                return plans
    return plans


def _ordered_scores(project, plans, bank):
    scores = []
    for plan in plans:
        parts = []
        score_empirical(project, plan, bank, compress=False, scenario_sink=parts.append)
        scores.append(np.concatenate(parts))
    return np.stack(scores)


def diagnostic_g(project, history, parent, *, scenarios=1000, exact=False):
    start = perf_counter()
    plans = relocation_candidates(project, parent, 8)
    if exact:
        atoms = list(product(*(zip(m.support, m.probabilities) for m in history.marginals)))
        rows = [tuple(value for value, _ in atom) for atom in atoms]
        weights = np.asarray([math.prod(p for _, p in atom) for atom in atoms])
        bank = ExplicitBank.from_rows(project, rows, purpose="empirical_check", source_id=history.prefix.prefix_id)
    else:
        bank = history.sample_bank(seed=120, scenario_count=20_000, purpose="empirical_check")
        weights = np.full(bank.ref.scenario_count, 1 / bank.ref.scenario_count)
    reference = _ordered_scores(project, plans, bank)
    differences = reference - reference[0]
    expected = reference @ weights
    deltas = differences @ weights
    resolved = np.abs(deltas) > (1e-12 if exact else 1.96 * differences.std(axis=1, ddof=1) / math.sqrt(len(weights)))
    results = []
    for seed in (101, 102, 103):
        sample = history.sample_bank(seed=seed, scenario_count=scenarios, purpose="empirical_check")
        values = _ordered_scores(project, plans, sample).mean(axis=1)
        selected = int(values.argmin())
        estimated = values - values[0]
        results.append({"bank_id": sample.ref.bank_id, "estimated_differences": estimated.tolist(),
                        "errors": (estimated - deltas).tolist(), "resolved_count": int(resolved.sum()),
                        "sign_matches": int((np.sign(estimated[resolved]) == np.sign(deltas[resolved])).sum()),
                        "selection_regret": float(expected[selected] - expected.min())})
    return {"exact": exact, "plan_hashes": [p.plan_hash for p in plans], "reference_bank_id": bank.ref.bank_id,
            "reference_scenarios": bank.ref.scenario_count, "reference_differences": deltas.tolist(),
            "replicates": results, "seconds": perf_counter() - start}


def fixed_prefix_search(project, history, manifest, case_id, seconds):
    opts = dict(case_id=case_id, series_id=history.prefix.series_id, seed=manifest.seed)
    initial = FrozenCOAML().build(project, history).plan
    selection = history.sample_bank(seed=402, scenario_count=manifest.reward_scenarios, purpose="empirical_check")
    search_bank = history.sample_bank(seed=401, scenario_count=manifest.reward_scenarios)
    report = {}
    for method in ("fixed_policy", "direct", "ppo"):
        learner = BufferPPO(manifest, **opts)
        problem = history.to_problem()
        incumbent, incumbent_cost = (), score_empirical(project, initial, search_bank).cost
        if method == "direct":
            def greedy(graph, mask, rng):
                return learner.buffer_policy.predict(graph).cpu() * mask.long(), 0.0, 0.0

            incumbent, greedy_plan, incumbent_cost, _ = learner._collect(
                project, history, problem, search_bank, history.prefix.prefix_id, learner._version(),
                choose_buffers=greedy)
            if greedy_plan.plan_hash != initial.plan_hash:
                raise ValueError("Fixed-prefix search did not reproduce the common Frozen plan")
        candidates = [initial]
        decisions = attempts = 0
        start = perf_counter()
        while perf_counter() - start < seconds:
            index = 0
            target = attempts % max(1, len(incumbent))

            def neighbor(graph, mask, rng):
                nonlocal index
                bits = learner.buffer_policy.predict(graph).cpu() * mask.long()
                if index < len(incumbent) and torch.equal(incumbent[index].matching, mask):
                    bits = incumbent[index].buffers.clone()
                if index == target:
                    selected = mask.nonzero().flatten()
                    bit = selected[(attempts // max(1, len(incumbent))) % len(selected)]
                    bits[bit] = 1 - bits[bit]
                index += 1
                return bits, 0.0, 0.0

            version = learner._version()
            steps, plan, cost, _ = learner._collect(
                project, history, problem, search_bank, history.prefix.prefix_id, version,
                choose_buffers=neighbor if method == "direct" else None)
            decisions += len(steps)
            attempts += 1
            if perf_counter() - start >= seconds:
                break
            candidates.append(plan)
            if method == "direct" and cost < incumbent_cost:
                incumbent, incumbent_cost = steps, cost
            if method == "ppo":
                adv, returns = episode_advantages(steps, learner.settings.gae_lambda)
                learner._optimize(steps, adv, returns, prefix_id=history.prefix.prefix_id, behavior_version=version)
        elapsed = perf_counter() - start
        tick = perf_counter()
        scores = [score_empirical(project, plan, selection).cost for plan in candidates]
        selected = min(range(len(scores)), key=scores.__getitem__)
        report[method] = {"candidate_count": len(candidates), "attempts": attempts, "partial_scores": decisions,
                          "optimizer_updates": learner.optimizer_updates, "seconds": elapsed,
                          "overrun_seconds": max(0.0, elapsed - seconds),
                          "selection_seconds": perf_counter() - tick, "selected_plan": candidates[selected].plan_hash,
                          "selected_cost": scores[selected]}
    return {"budget_seconds": seconds, "parent": initial.plan_hash, "selection_bank_id": selection.ref.bank_id,
            "search_bank_id": search_bank.ref.bank_id, "methods": report}


class TimingBank:
    def __init__(self, project, history, count):
        keys = list(range(project.n_jobs))
        records = {j: {"support": m.support, "mass": m.probabilities} for j, m in enumerate(history.marginals)}
        seed = 306
        content_hash = fingerprint(records)
        self.ref = ScenarioBankRef(project.project_hash, "held_out", "development-time-only", content_hash,
                                   count, seed=seed, pmf_hash=content_hash)
        self.sampler = DurationSampler(keys, records, seed)

    def iter_rows(self, chunk_size):
        return self.sampler.iter_rows(0, self.ref.scenario_count, chunk_size)


def timing_cpu(project, history, manifest, execfile, cp_seconds):
    tick = perf_counter()
    frozen = FrozenCOAML()
    initialized = perf_counter() - tick
    parent = frozen.build(project, history)
    settings = replace(manifest.cp, time_limit_seconds=cp_seconds)
    arguments = dict(settings=settings, horizon=history.h, seed=manifest.seed, execfile=execfile)
    det = build_cp_baseline(CP_DET, project, history, **arguments)
    lex = build_cp_baseline(CP_LEX, project, history, **arguments)
    fixed = build_fixed_order_baseline(project, history, parent=parent, **arguments)
    bank = TimingBank(project, history, manifest.held_out_scenarios)
    tick = perf_counter()
    score_held_out(project, parent.plan, bank)
    score_seconds = perf_counter() - tick
    return {"model_initialization_seconds": initialized, "frozen_inference_seconds": parent.elapsed_seconds,
            "cp": {"det": {"seconds": det.elapsed_seconds, "native": det.native},
                   "lex": {"seconds": lex.elapsed_seconds, "native": lex.native},
                   "reconstruction": {"seconds": fixed.reconstruction.elapsed_seconds,
                                      "native": fixed.reconstruction.native},
                   "relocation": {"seconds": fixed.relocation.elapsed_seconds, "native": fixed.relocation.native}},
            "cp_limit_seconds": cp_seconds, "final_bank_rows": bank.ref.scenario_count,
            "scoring_seconds_per_unique_plan": score_seconds}


def timing_cuda(project, history, manifest, case_id, episodes):
    result = {}
    for method, mode in ADAPTIVE.items():
        tick = perf_counter()
        learner = JointSRLPPO(manifest, case_id=case_id, series_id=history.prefix.series_id,
                              seed=manifest.seed, device="cuda", mode=mode)
        init = perf_counter() - tick
        torch.cuda.reset_peak_memory_stats()
        report = learner.train_checkpoint(project, history, episodes)
        build = learner.build(project, history)
        result[method] = {"episodes": report["shared_episodes"], "timing": report["timing"],
                          "decisions": sum(row["construction_steps"] for row in report["episodes"]),
                          "seconds": report["seconds"], "learner": report["learner"],
                          "td_horizon": report.get("td_horizon"),
                          "initialization_seconds": init, "inference_seconds": build.elapsed_seconds,
                          "peak_allocated_gpu_bytes": torch.cuda.max_memory_allocated()}
    return result


def _job(stage):
    partition = os.environ.get("SLURM_JOB_PARTITION")
    identifier = os.environ.get("SLURM_JOB_ID")
    if not identifier or partition != ROUTES[stage]:
        raise ValueError(f"Stage requires a Slurm allocation on {ROUTES[stage]}")
    return {"job_id": identifier, "partition": partition, "run_id": f"cpaior-{stage}-{identifier}"}


def build_lock(manifest, paths, *, episodes, margin=1.0, replicates=(0,), seeds=(0,)):
    episodes = integer(episodes, "Episode budget", 1)
    if episodes > min(manifest.assignment_srl.episode_cap, manifest.buffer_ppo.episode_cap):
        raise ValueError("Episode budget exceeds the shared learner cap")
    if not math.isfinite(margin) or margin <= 0:
        raise ValueError("Practical margin must be finite and positive")
    reports, sources, development_inputs_seen = {}, {}, set()
    for path in paths:
        report = read_json(path)
        stage = report["stage"]
        if (stage not in ROUTES or stage in reports or report["split"] != "development"
                or not report["job"]["job_id"] or report["job"]["partition"] != ROUTES[stage]
                or report["productive_jobs"] != 400):
            raise ValueError("Invalid or duplicate cluster pilot artifact")
        reports[stage] = report["data"]
        sources[stage] = {"path": str(path), "sha256": file_hash(path), **report["job"]}
        development_inputs_seen.add((report["case_id"], report["prefix_id"]))
    if reports.keys() != ROUTES.keys():
        raise ValueError("Protocol lock requires all four completed cluster pilot stages")
    if len(development_inputs_seen) != 1:
        raise ValueError("Pilot stages must use the same development case and prefix")
    tasks = inventory(manifest, replicates, seeds)
    series = len(tasks)
    sessions = series * len(manifest.checkpoints)
    cp_refreshes = sum(manifest.cp.due(h, manifest.max_history) for h in range(1, manifest.max_history + 1))
    timings = reports["timing-cuda"]
    cpu = reports["timing-cpu"]
    if (set(timings) != set(ADAPTIVE) or cpu["final_bank_rows"] != manifest.held_out_scenarios
            or any(timings[method]["td_horizon"] != 5 for method in ("assignment_srl", "joint_srl_ppo"))
            or any(attempt["native"] is None for attempt in cpu["cp"].values())):
        raise ValueError("Pilot timings must cover every arm, CP variant, and the configured scoring count")
    forecast = {"sessions_per_arm": sessions, "total_episodes": sessions * episodes * len(ADAPTIVE),
                "arm_seconds": {}, "cp_calls_per_variant": series * cp_refreshes,
                "cp_search_seconds_budget": series * cp_refreshes * 4 * manifest.cp.time_limit_seconds,
                "cp_pilot": cpu["cp"], "offline_seconds_per_unique_plan": cpu["scoring_seconds_per_unique_plan"],
                "offline_upper_plan_count": series * (7 * manifest.max_history + cp_refreshes)}
    for method, measured in timings.items():
        forecast["arm_seconds"][method] = {
            phase: value / measured["episodes"] * episodes * sessions
            for phase, value in measured["timing"].items()
        }
        forecast["arm_seconds"][method]["inference"] = measured["inference_seconds"] * series * manifest.max_history
    forecast["frozen_inference_seconds"] = cpu["frozen_inference_seconds"] * series * manifest.max_history
    forecast["cp_pilot_rate_seconds_by_variant"] = {
        variant: data["seconds"] * forecast["cp_calls_per_variant"] for variant, data in cpu["cp"].items()
    }
    forecast["offline_seconds_at_upper_plan_count"] = (
        forecast["offline_seconds_per_unique_plan"] * forecast["offline_upper_plan_count"])
    return {"schema_version": 1, "manifest_hash": fingerprint(manifest_settings(manifest)),
            "pretrained_sha256": file_hash(DEFAULT_CHECKPOINT),
            "episodes": episodes, "practical_margin": margin, "td_horizon": 5,
            "primary_contrast": {"method": "buffer_ppo", "comparator": "frozen_coaml",
                                 "metric": "paired-next-plan-gain", "history": manifest.checkpoints,
                                 "case_weights": "equal", "checkpoint_weights": "equal"},
            "pilot_provenance": sources, "matrix": tasks, "forecast": forecast}


def verify_lock(path, manifest, episodes, task, *, checkpoint=DEFAULT_CHECKPOINT):
    if path is None:
        raise ValueError("Final runs require a protocol lock backed by completed cluster pilot artifacts")
    lock = read_json(path)
    pilot_paths = [source["path"] for source in lock["pilot_provenance"].values()]
    rebuilt = build_lock(manifest, pilot_paths, episodes=episodes, margin=lock["practical_margin"],
                         replicates=sorted({row["replicate"] for row in lock["matrix"]}),
                         seeds=sorted({row["learner_seed"] for row in lock["matrix"]}))
    if (fingerprint(lock) != fingerprint(rebuilt)
            or rebuilt["pretrained_sha256"] != file_hash(PROJECT_ROOT / Path(checkpoint))
            or not any(fingerprint(row) == fingerprint(task) for row in rebuilt["matrix"])):
        raise ValueError("Requested run does not match the locked protocol")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=(*ROUTES, "lock"))
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--execfile", type=Path)
    parser.add_argument("--pilot-file", action="append", type=Path, default=[])
    parser.add_argument("--episodes", type=int, default=20)
    parser.add_argument("--search-seconds", type=float, default=120)
    parser.add_argument("--cp-seconds", type=int, default=120)
    parser.add_argument("--margin", type=float, default=1.0)
    parser.add_argument("--replicate", action="append", type=int)
    parser.add_argument("--seed", action="append", type=int)
    args = parser.parse_args(argv)
    manifest = load_manifest(args.manifest)
    if args.stage == "lock":
        _publish_json(args.output, build_lock(manifest, args.pilot_file, episodes=args.episodes,
                                               margin=args.margin, replicates=args.replicate or (0,),
                                               seeds=args.seed or (0,)))
        return
    if not math.isfinite(args.search_seconds) or args.search_seconds <= 0 or args.cp_seconds < 1:
        parser.error("Pilot time budgets must be positive and finite")
    job = _job(args.stage)
    if args.stage == "timing-cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA timing requires an exposed GPU")
    torch.set_num_threads(int(os.environ.get("SLURM_CPUS_PER_TASK", "1")))
    started = perf_counter()
    development, case_id, project, history = development_inputs(manifest)
    if args.stage == "diagnostic-g":
        small, small_history, small_parent, _ = fixture_inputs()
        parent = FrozenCOAML().build(project, history).plan
        data = {"small": diagnostic_g(small, small_history, small_parent.plan, exact=True),
                "large": diagnostic_g(project, history, parent)}
    elif args.stage == "one-plan":
        data = fixed_prefix_search(project, history, development, case_id, args.search_seconds)
    elif args.stage == "timing-cpu":
        data = timing_cpu(project, history, development, args.execfile, args.cp_seconds)
    else:
        data = timing_cuda(project, history, development, case_id, args.episodes)
    _publish_json(args.output, {"stage": args.stage, "split": development.split, "productive_jobs": project.productive_size,
                               "case_id": case_id, "prefix_id": history.prefix.prefix_id, "job": job,
                               "elapsed_seconds": perf_counter() - started, "data": data})


if __name__ == "__main__":
    main()
