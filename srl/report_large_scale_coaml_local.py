"""Summarize completed local verification/pilots without opening held-out tests."""

import json
from pathlib import Path
from collections import Counter

from rl.graph_dataset import PROJECT_ROOT
from srl.large_scale_coaml.common import load_config, publish_json, save_csv, file_hash, implementations
from srl.large_scale_coaml.data import SelectedDataset
from srl.large_scale_coaml.calibration import load_calibration, calibration_path
from srl.large_scale_coaml.evaluation import cluster_summary


def main():
    config = load_config()
    base = PROJECT_ROOT/config.directory
    dataset = SelectedDataset(base/"dataset/selection.json")
    constants, calibration_hash = load_calibration(config, dataset)
    pilots = sorted((base/"pilot").glob("*/result.json"))
    if not pilots:
        raise ValueError("Complete the training-only pilot first")
    path = pilots[-1]
    directory = path.parent
    result = json.loads(path.read_bytes())
    validations = [json.loads((directory/p).read_bytes()) for _, p in
        sorted(result["validation_files"].items(), key=lambda pair: int(pair[0]))]
    initial, final = validations[0], validations[-1]
    selected = next(v for v in validations if v["episode"] == result["best"]["episode"])
    output = base/"local_report"/calibration_hash[:12]
    output.mkdir(parents=True, exist_ok=True)
    statistics = {name: cluster_summary(record["rows"], config.bootstrap_replicates, 20261103)
        for name, record in (("selected", selected), ("final", final))}
    project_rows = [{"checkpoint": name, "episode": record["episode"], **row}
        for name, record in (("initial", initial), ("selected", selected), ("final", final)) for row in record["rows"]]
    keys = sorted({key for row in project_rows for key in row})
    save_csv(output/"pilot_per_project.csv", [{k: row.get(k) for k in keys} for row in project_rows])
    summaries = [{"checkpoint": name, "size": size, **metrics} for name, values in statistics.items() for size, metrics in values.items()]
    save_csv(output/"pilot_summary.csv", summaries)
    diagnostics = {}
    for role in ("train", "training_monitor"):
        banks = [r for r in final["critic_diagnostics"] if r["role"] == role]
        resolved = sum(r["resolved_pairs"] for r in banks)
        diagnostics[role] = {"banks": len(banks), "resolved_pairs": resolved,
            "ranking_accuracy": sum(r["resolved_pairs"]*(r["ranking_accuracy"] or 0) for r in banks)/resolved if resolved else None,
            "mean_choice_regret_J": sum(r["critic_choice_regret_J"] for r in banks)/len(banks) if banks else None}
    raw_compute = result["compute"]
    audited_compute = dict(raw_compute)
    provenance_correction = None
    # The initial pilot predates the final provided-bank accounting correction.
    if "scenario_draw_index" not in initial["rows"][0]:
        audited_compute["diagnostic_joint_scenarios_generated"] = 0
        audited_compute["diagnostic_scenario_banks_generated"] = 0
        provenance_correction = ("Pilot diagnostic banks reused existing monitor scenarios. The original counters counted them as newly generated; "
            "audited counters remove that duplication. Final source records supplied-bank seeds and zero new-generation cost. "
            "Training rewards, evaluated schedules, optimizer budgets and calibrated numerical constants are unchanged.")
    matching_constants = result["scale"] == constants["scale"] and result["gap_weight"] == constants["gap_weight"]
    if not matching_constants:
        raise ValueError("Final calibration differs numerically from the pilot; rerun the pilot before reporting readiness")
    counts = Counter((r["split"], r["n_jobs"]) for r in dataset.rows.values())
    report = {"config": config.to_dict(), "dataset_sha256": dataset.sha256,
        "dataset_counts": {f"{split}_{size}": value for (split, size), value in counts.items()},
        "prior_use_exclusions": len(dataset.value["prior_use_exclusions"]),
        "calibration_path": calibration_path(config, dataset)[0].relative_to(PROJECT_ROOT).as_posix(),
        "calibration_sha256": calibration_hash,
        "calibration": {k: constants[k] for k in ("scale", "gap_weight", "beta", "production_ready", "weighted_gap_to_anchor_gradient_ratios", "compute")},
        "pilot_result": path.relative_to(PROJECT_ROOT).as_posix(), "pilot_result_sha256": file_hash(path),
        "pilot_episodes": result["episodes"], "critic_updates": result["critic_updates"], "actor_updates": result["actor_updates"],
        "first_actor_update": result["first_actor_update"], "project_visits": result["project_visits"],
        "pilot_constants_match_final_calibration": matching_constants,
        "initial": {k: initial[k] for k in ("mean_J", "mean_C", "mean_D")},
        "pilot_statistics": statistics, "pilot_critic_diagnostics": diagnostics,
        "raw_pilot_compute": raw_compute, "audited_pilot_compute": audited_compute,
        "provenance_correction": provenance_correction,
        "peak_rss_bytes": result["peak_rss_bytes"], "peak_cuda_allocated_bytes": result["peak_cuda_allocated_bytes"],
        "research_evidence": "Training-only D pilot; no scientific factorial or reserved-test conclusions.",
        "test_scenarios_opened": False, "cluster_jobs_submitted": False,
        "full_matrix": config.tasks, "final_implementations": implementations()}
    publish_json(output/"summary.json", report)
    m = statistics["selected"]["all"]
    lines = ["# COAML-200 implementation and local pilot", "",
        "The isolated pipeline, data, integrity checks and training-only pilot are complete. Full cluster runs are prepared and have not been submitted. Reserved test execution scenarios remain unopened.", "",
        "## Verified implementation", "",
        "- 200 training projects (100 per size), 64 validation projects and 64 reserved tests; original topology splits and duration protocol retained.",
        f"- {len(dataset.value['prior_use_exclusions'])} prior-use project exclusions recorded; selected topologies were checked for isomorphism.",
        "- Dense rewards, terminal-safe three-step targets, remaining-return MC labels, gradient isolation, Polyak updates, factorial switches, seed pairing, checkpoint/resume and test sealing are tested.",
        "- Real-checkpoint smoke: 24 critic updates, eight actor updates; uninterrupted/resumed models, optimizers, target, replay byte counts and samplers agree exactly.",
        "- Final local integrity logs are under verification/. CUDA and actual scheduler/container signal delivery remain cluster checks.", "",
        "## Frozen training-only calibration", "",
        f"d_global={constants['scale']}; lambda={constants['gap_weight']:.15g}; beta={constants['beta']}. Twenty training projects, 60 banks and 500 disposable critic updates per reward convention were used.",
        "No validation/test outcomes selected these constants. A final calibration rerun followed the diagnostic provenance correction.", "",
        "## Completed training-only pilot", "",
        f"Arm D, seed 0: {result['episodes']} episodes, {result['critic_updates']} critic updates, {result['actor_updates']} actor updates. Each of 20 training projects received three episodes. First actor step: episode {result['first_actor_update']['episode']}, after {result['first_actor_update']['preceding_critic_updates']} critic updates.", "",
        "| Policy | Monitor mean J | Mean C | Mean D |", "|---|---:|---:|---:|",
        f"| Frozen COAML | {initial['mean_J']:.6f} | {initial['mean_C']:.6f} | {initial['mean_D']:.6f} |",
        f"| Selected D pilot | {selected['mean_J']:.6f} | {selected['mean_C']:.6f} | {selected['mean_D']:.6f} |",
        f"| Final D pilot | {final['mean_J']:.6f} | {final['mean_C']:.6f} | {final['mean_D']:.6f} |", "",
        f"Paired monitor Delta J={m['mean_delta_J']:.6f} ({m['percent_improvement']:.6f}% improvement); project-cluster 95% interval {m['delta_J_CI95']}. These eight monitor projects belong to the training pool and are separate from the pilot optimizer projects. This is not held-out improvement evidence or an intervention comparison.", "",
        f"Final explanatory critic diagnostics: {json.dumps(diagnostics, sort_keys=True)}. Sampled-bank MC-best values are optimistic and cannot establish actor-policy improvement.", "",
        "## Compute and prepared production", "",
        f"Pilot training seconds: {audited_compute.get('training_seconds', 0):.2f}; validation seconds: {audited_compute.get('validation_seconds', 0):.2f}; peak CPU RSS: {result['peak_rss_bytes']} bytes. This was CPU execution; these timings are not GPU wall-time estimates.",
        provenance_correction or "Scenario generation accounting distinguishes provided banks from new draws.",
        "Counts, per-project/per-seed-equivalent pilot tables, calibrated gradient diagnostics, bank visits and learning curves accompany the run. Old experiment artifacts were not rewritten.", "",
        "The full matrix is A/B/C/D crossed with seeds 0/1/2. Each run uses 2,000 episodes, ten project passes, 58,600 critic updates and at most 28,800 actor steps. One GPU/four CPUs and existing cluster/container paths are retained.", "",
        "```bash", "sbatch --array=0-11 srl/cluster/large_scale_coaml.sh --stage train --execute", "```", "",
        "Use the final transfer inventory and verified ZIP. Run validation comparison after completed trials; seal policy/config/data identities before explicitly requesting test evaluation. No full-run, causal-factorial, cross-seed consistency or reserved-test improvement claims are supported yet."]
    (output/"report.md").write_text("\n".join(lines)+"\n", encoding="utf-8")
    return {"report": str(output/"report.md"), "summary": str(output/"summary.json"),
        "pilot_delta_J": m["mean_delta_J"], "pilot_delta_J_CI95": m["delta_J_CI95"], "heldout_improvement_claim": False}


if __name__ == "__main__":
    print(json.dumps(main(), indent=2))
