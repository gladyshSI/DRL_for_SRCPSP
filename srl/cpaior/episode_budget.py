"""Replay and score the Joint SRL + PPO plan returned at each stopping budget."""

import argparse
import os
from pathlib import Path

from rl.actor import DEFAULT_CHECKPOINT
from srl.cpaior import checkpoint_benchmark as benchmark
from srl.cpaior.history import EmpiricalHistory
from srl.cpaior.joint_srl_ppo import JointSRLPPO
from srl.cpaior.manifest import load_manifest
from srl.cpaior.protocol import PlanSnapshot
from srl.cpaior.runner import read_json
from srl.cplex_scratch_comparison.common import exclusive_lock, file_hash


METHOD = "joint_srl_ppo"
LAWS = ("uniform", "two_point", "lognormal", "gamma")
HISTORIES = (2, 64, 1024)
CELLS = tuple((law, h) for law in LAWS for h in HISTORIES)
FIELDS = ("case_id", "law", "history", "method", "episode_budget", "selected_episode",
          "empirical_selection_cost", "plan_hash", "prefix_id", "bank_id", "scenario_count",
          "expected_makespan", "expected_start_deviation", "execution_cost", "trace_kind",
          "first_different_episode", "archived_final_plan_hash")


def returned_trace(trace):
    """Select solely on the empirical monitor, retaining the earliest tie."""
    best = None
    for budget, row in enumerate(trace, 1):
        if row["episode"] != budget:
            raise ValueError(f"Episode sequence breaks at {budget}")
        if best is None or row["objective"] < best["objective"]:
            best = row
        yield best


def capture(manifest, case, project, prefix, archived, budget):
    snapshots = {}

    class CapturingJoint(JointSRLPPO):
        def train_checkpoint(self, *args, observe_episode, **kwargs):
            def record(plan, row):
                snapshots[plan.plan_hash] = plan
                observe_episode(plan, row)
            return super().train_checkpoint(*args, observe_episode=record, **kwargs)

    winner, details = benchmark.train_best(
        manifest, project, EmpiricalHistory.from_prefix(project, prefix), case, METHOD, budget,
        learner_factory=CapturingJoint)
    trace = details["episodes"]
    old_trace = archived["episodes"]
    if len(trace) != budget or len(old_trace) != budget:
        raise ValueError("Incomplete original or replayed session")
    selected = list(returned_trace(trace))
    if (selected[-1]["plan_hash"] != winner.plan_hash or
            list(returned_trace(old_trace))[-1]["plan_hash"] != archived["plan_hash"]):
        raise ValueError("Final empirical winner disagrees with its published plan")
    first_difference = next((r["episode"] for r, old in zip(trace, old_trace) if r != old), None)
    if first_difference:
        print(f"Replay differs from the archive at episode {first_difference}; scoring the entire new run.")
    hashes = dict.fromkeys(r["plan_hash"] for r in selected)
    plans = {key: snapshots[key].to_dict() for key in hashes}
    return {"trace": trace, "first_different_episode": first_difference, "plans": plans}


def score_capture(manifest, root, case, project, prefix, archived, replay, chunk_size, protocol_id):
    key = archived["key"] + "/score"
    original = benchmark.read_result(benchmark.output_path(root, key), key, protocol_id)
    bank = benchmark.held_out(root, case, project, manifest)
    if (original["plan_hash"], original["prefix_id"], original["bank_id"]) != (
            archived["plan_hash"], prefix.prefix_id, bank.ref.bank_id):
        raise ValueError("Archived score does not match the final plan, prefix, or bank")
    scores = {}
    for plan_hash, raw in replay["plans"].items():
        plan = PlanSnapshot.from_dict(raw)
        plan.validate(project)
        if plan.plan_hash != plan_hash:
            raise ValueError("Saved snapshot hash mismatch")
        if plan_hash == original["plan_hash"]:
            score = original
        else:
            score = benchmark.evaluate(manifest, root, case, project, plan, chunk_size=chunk_size)
        if (score["plan_hash"], score["bank_id"], score["scenario_count"], score["evaluator_version"]) != (
                plan_hash, original["bank_id"], manifest.held_out_scenarios, benchmark.AGGREGATE_SCORER_VERSION):
            raise ValueError("Inconsistent held-out evaluation")
        scores[plan_hash] = {field: score[field] for field in
                             ("bank_id", "scenario_count", "expected_makespan", "expected_start_deviation")}
    rows = []
    difference = replay["first_different_episode"]
    for budget, selected in enumerate(returned_trace(replay["trace"]), 1):
        plan_hash = selected["plan_hash"]
        score = scores[plan_hash]
        rows.append({"case_id": case.case_id, "law": case.law_id, "history": prefix.h, "method": METHOD,
                     "episode_budget": budget, "selected_episode": selected["episode"],
                     "empirical_selection_cost": selected["objective"], "plan_hash": plan_hash,
                     "prefix_id": prefix.prefix_id, **score,
                     "execution_cost": score["expected_makespan"] + score["expected_start_deviation"],
                     "trace_kind": "repeat" if difference else "archived",
                     "first_different_episode": difference, "archived_final_plan_hash": original["plan_hash"]})
    if not difference and rows[-1]["plan_hash"] != original["plan_hash"]:
        raise ValueError("Faithful replay did not recover the archived endpoint")
    return rows


def cell_path(root, case_id, h, phase):
    return root / "episode-budget" / case_id / str(h) / f"{phase}.json"


def work(manifest, root, case, h, phase, lock, protocol_id):
    archive_key = f"{case.case_id}/{h}/{METHOD}"
    project = benchmark.read_project(root, case)
    prefix = benchmark.read_prefix(root, case, project, h)
    archived, _ = benchmark.published_plan(root, archive_key, protocol_id, project, prefix)
    task_key = f"{archive_key}/episode-budget/{phase}"
    target = cell_path(root, case.case_id, h, phase)
    target.parent.mkdir(parents=True, exist_ok=True)
    with exclusive_lock(target.with_suffix(".lock"), blocking=True):
        if target.exists():
            benchmark.read_result(target, task_key, protocol_id)
            return
        if phase == "replay":
            if file_hash(DEFAULT_CHECKPOINT) != lock["checkpoint_sha256"]:
                raise ValueError("Pretrained checkpoint differs from the original protocol")
            values = capture(manifest, case, project, prefix, archived, lock["episodes"])
        else:
            replay = benchmark.read_result(cell_path(root, case.case_id, h, "replay"),
                                           f"{archive_key}/episode-budget/replay", protocol_id)
            rows = score_capture(manifest, root, case, project, prefix, archived, replay,
                                 lock["chunk_size"], protocol_id)
            values = {"rows": rows}
        benchmark.publish_result(target, {"key": task_key, "protocol_id": protocol_id,
                                          "job_id": os.environ.get("SLURM_JOB_ID"), **values})


def export(manifest, root, protocol_id, budget):
    cases = {case.law_id: case for case in manifest.cases()}
    rows = []
    for law, h in CELLS:
        case = cases[law]
        key = f"{case.case_id}/{h}/{METHOD}/episode-budget/score"
        record = benchmark.read_result(cell_path(root, case.case_id, h, "score"), key, protocol_id)
        block = record["rows"]
        if ([r["episode_budget"] for r in block] != list(range(1, budget + 1)) or
                any((r["law"], r["case_id"], r["history"], r["method"]) !=
                    (law, case.case_id, h, METHOD) for r in block)):
            raise ValueError(f"Incomplete or wrong cell at {law}, h={h}")
        rows.extend(block)
    out = root / "reports" / "combined" / "returned-schedules.csv"
    benchmark.save_csv(out, rows, FIELDS)
    print(f"{len(rows)} returned schedules written to {out}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("replay", "score", "report"))
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--task", type=int, choices=range(len(CELLS)))
    args = parser.parse_args()
    root = args.root.resolve()
    manifest = load_manifest(benchmark.BENCHMARK_MANIFEST)
    lock, protocol_id = benchmark.read_lock(manifest, root)
    if lock["episodes"] != 100 or manifest.held_out_scenarios != 1_000_000:
        raise ValueError("This episode study uses the published 100-episode, million-scenario protocol")
    if args.phase == "report":
        export(manifest, root, protocol_id, lock["episodes"])
        return
    if args.task is None:
        parser.error("Replay and score require --task")
    expected = benchmark.GPU_PARTITION if args.phase == "replay" else benchmark.CPU_PARTITION
    if not os.environ.get("SLURM_JOB_ID") or os.environ.get("SLURM_JOB_PARTITION") != expected:
        parser.error(f"{args.phase} runs on {expected}")
    import torch

    torch.set_num_threads(int(os.environ.get("SLURM_CPUS_PER_TASK", "1")))
    law, h = CELLS[args.task]
    case = next(case for case in manifest.cases() if case.law_id == law)
    work(manifest, root, case, h, args.phase, lock, protocol_id)


if __name__ == "__main__":
    main()
