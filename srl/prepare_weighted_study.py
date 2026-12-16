"""Prepare one gated study stage; dry-run by default and never submit cluster jobs."""

import argparse
from dataclasses import replace
import json
from pathlib import Path

from rl.experiment_config import load_experiment_config
from rl.graph_dataset import PROJECT_ROOT
from rl.instance_dataset import _project_path
from rl.policy_comparison import save_json_new
from srl.analyze_weighted_results import nondominated


BASE_CONFIG = "srl/configs/weighted_pilot.json"
ALPHAS = (0, .5, 1, 2, 4, 8, 16)
RATES = (1e-6, 3e-6, 1e-5)
TEMPERATURES = (.003, .01, .03)


def _reports(paths, root):
    reports = [json.loads(_project_path(path, root).read_bytes()) for path in paths]
    if not reports or any(r.get("stage") != "trained_policy_comparison" or r.get("split") != "validation"
                          or r.get("objective", {}).get("kind") != "weighted_sum" for r in reports):
        raise ValueError("Selection requires weighted validation comparison reports; test results are never used")
    if len({r["config_sha256"] for r in reports}) != len(reports):
        raise ValueError("Supply exactly one comparison report per configuration")
    signatures = set()
    for report in reports:
        banks = sorted({(r["instance_id"], r["scenario_bank_sha256"]) for r in report["records"]})
        sources = sorted({p["metadata"]["source_checkpoint_sha256"] for p in report["policies"]})
        signatures.add(json.dumps([banks, sources, report["dataset_manifest_sha256"]]))
    if len(signatures) != 1:
        raise ValueError("Selection reports must use identical instances, scenario banks and source checkpoint")
    return reports


def _scores(report, init=None):
    return [r["mean_objective_value"] for r in report["summaries"] if r["n_jobs"] is None
            and r["policy_id"].split(":")[0] in ((init+"_srl",) if init else ("scratch_srl", "coaml_srl"))]


def select_estimator(reports):
    eligible = []
    for report in reports:
        training = report["config"]["training"]
        if report["objective"]["alpha"] != 1:
            raise ValueError("Estimator selection uses alpha=1 only")
        if training["backward_noise"] != training["fy_noise"]:
            continue
        estimator = training["actor_target_estimator"]
        values = _scores(report)
        if values:
            eligible.append((sum(values)/len(values), estimator))
    if {e for _, e in eligible} != {"independent", "shared_samples"}:
        raise ValueError("Supply both aligned independent and shared-sample diagnosis reports")
    return min(eligible, key=lambda p: (p[0], p[1] != "shared_samples"))[1]


def select_hyperparameters(reports):
    observed = set()
    estimators = set()
    for report in reports:
        cfg = report["config"]
        settings = cfg["training"]
        if report["objective"]["alpha"] != 1:
            raise ValueError("Learning-setting selection uses alpha=1 only")
        observed.add((settings["actor_learning_rate"], settings["temperature"]))
        estimators.add(settings["actor_target_estimator"])
    if observed != {(lr, t) for lr in RATES for t in TEMPERATURES} or len(estimators) != 1:
        raise ValueError("Supply the complete nine-configuration screen with one common estimator")
    overrides = {}
    for init in ("scratch", "coaml"):
        options = []
        for report in reports:
            values = _scores(report, init)
            if not values:
                raise ValueError("Screen reports must contain both initializations")
            settings = report["config"]["training"]
            options.append((sum(values)/len(values), settings["actor_learning_rate"], -settings["temperature"]))
        _, lr, negative_temperature = min(options)
        overrides[init] = {"actor_learning_rate": lr, "temperature": -negative_temperature}
    return next(iter(estimators)), overrides


def select_confirmation_alphas(reports):
    if {r["objective"]["alpha"] for r in reports} != set(ALPHAS):
        raise ValueError("Supply all seven alpha-sweep validation reports")
    candidates = []
    for report in reports:
        summaries = [s for s in report["summaries"] if s["n_jobs"] is None]
        reference = next((s for s in summaries if s["policy_id"] == "coaml_zero_shot:zero:0"), None)
        if reference is None:
            raise ValueError("The alpha sweep requires the unchanged zero-buffer COAML reference")
        for method in ("scratch_srl", "coaml_srl"):
            for mode in ("pretrained", "zero"):
                selected = [s for s in summaries if s["policy_id"].startswith(method+":"+mode+":")]
                if not selected:
                    raise ValueError("The alpha sweep must include both initializations and buffer controls")
                candidates.append({"alpha": report["objective"]["alpha"],
                                   "mean_makespan": sum(s["total_planned_makespan"]/s["instances"] for s in selected)/len(selected),
                                   "mean_start_delay": sum(s["mean_start_delay"] for s in selected)/len(selected),
                                   "growth": sum(s["total_planned_makespan"] for s in selected)/len(selected)/reference["total_planned_makespan"]-1})
    front = nondominated(candidates)
    chosen = {1.0}
    for limit in (.03, .05):
        eligible = [p for p in front if p["growth"] <= limit]
        if eligible:
            chosen.add(min(eligible, key=lambda p: (p["mean_start_delay"], p["mean_makespan"], p["alpha"]))["alpha"])
    return sorted(chosen)


def prepare(stage, base, *, reports=(), gate_path=None):
    configs = []
    if stage == "diagnosis":
        for name, estimator, backward in (("mismatched_independent", "independent", .2),
                                          ("aligned_independent", "independent", .1),
                                          ("shared_samples", "shared_samples", .1)):
            configs.append(replace(base, name="weighted_diagnosis_"+name,
                                   training={**base.training, "actor_target_estimator": estimator, "backward_noise": backward}))
    elif stage == "screen":
        estimator = select_estimator(reports)
        for lr in RATES:
            for temperature in TEMPERATURES:
                name = f"weighted_screen_lr{lr:g}_t{temperature:g}".replace(".", "p").replace("+", "")
                configs.append(replace(base, name=name,
                                       training={**base.training, "actor_target_estimator": estimator,
                                                 "actor_learning_rate": lr, "temperature": temperature}))
    elif stage == "alpha":
        if not gate_path:
            raise ValueError("Alpha expansion requires a passing critic --gate report")
        estimator, overrides = select_hyperparameters(reports)
        for alpha in ALPHAS:
            configs.append(replace(base, name=f"weighted_alpha_{alpha:g}".replace(".", "p"),
                                   objective={**base.objective, "alpha": alpha}, seeds=(0, 1, 2),
                                   buffer_modes=("pretrained", "zero"), ranking_gate_path=str(gate_path),
                                   training_overrides=overrides,
                                   training={**base.training, "actor_target_estimator": estimator}))
    elif stage == "confirm":
        if not gate_path:
            raise ValueError("Confirmation requires a passing critic --gate report")
        alphas = select_confirmation_alphas(reports)
        configurations = [r["config"] for r in reports]
        overrides = configurations[0].get("training_overrides", {})
        estimator = configurations[0]["training"]["actor_target_estimator"]
        if any(c.get("training_overrides", {}) != overrides or c["training"]["actor_target_estimator"] != estimator
               for c in configurations):
            raise ValueError("The alpha sweep must use the same selected learning settings")
        for alpha in alphas:
            configs.append(replace(base, name=f"weighted_confirmation_{alpha:g}".replace(".", "p"),
                                   objective={**base.objective, "alpha": alpha}, seeds=(0, 1, 2, 3, 4),
                                   buffer_modes=("pretrained", "zero"), episodes=500,
                                   train_instances_per_size=64, validation_instances_per_size=None,
                                   evaluation_instances_per_size=None, ranking_gate_path=str(gate_path),
                                   training_overrides=overrides,
                                   training={**base.training, "actor_target_estimator": estimator}))
    else:
        raise ValueError("Choose diagnosis, screen, alpha or confirm")
    return configs


def main(stage="diagnosis", *, base_config=BASE_CONFIG, report_paths=(), gate_path=None,
         output_dir=None, write=False, project_root=PROJECT_ROOT):
    root = Path(project_root).resolve()
    base = load_experiment_config(base_config, project_root=root)
    reports = _reports(report_paths, root) if report_paths else []
    if stage == "select":
        estimator, overrides = select_hyperparameters(reports)
        checkpoints = []
        for init, settings in overrides.items():
            winner = next(r for r in reports if all(r["config"]["training"][k] == v for k, v in settings.items()))
            checkpoints.extend(t["last_checkpoint"] for t in winner["trials"] if t["task"]["init_mode"] == init)
        selected = {"stage": "screen_selection", "estimator": estimator, "training_overrides": overrides,
                "checkpoint_paths": checkpoints,
                "diagnostic_config": next(r["config"] for r in reports if r["config"]["training"]["actor_target_estimator"] == estimator)}
        if write:
            directory = _project_path(output_dir or "srl/configs/weighted_selected", root)
            if (directory/"selection.json").exists() or (directory/"diagnostic_config.json").exists():
                raise FileExistsError("Selection already exists; choose a new output directory")
            save_json_new({"schema_version": 1, **selected["diagnostic_config"]}, directory/"diagnostic_config.json")
            save_json_new(selected, directory/"selection.json")
            selected.update(selection_path=str(directory/"selection.json"),
                            diagnostic_config_path=str(directory/"diagnostic_config.json"))
        return selected
    configs = prepare(stage, base, reports=reports, gate_path=gate_path)
    if gate_path:
        from rl.diagnostics import verify_ranking_gate
        for config in configs:
            verify_ranking_gate(config, root)
    directory = _project_path(output_dir or f"srl/configs/weighted_{stage}", root)
    paths = [directory/(c.name+".json") for c in configs]
    if write:
        if any(path.exists() for path in paths):
            raise FileExistsError("Stage configurations already exist; choose a new output directory")
        for path, config in zip(paths, configs):
            save_json_new({"schema_version": 1, **config.to_dict()}, path)
    return {"stage": stage, "written": write, "configurations": len(configs),
            "training_tasks": sum(len(c.tasks) for c in configs),
            "configs": [{"path": str(p), "settings": c.to_dict()} for p, c in zip(paths, configs)]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("diagnosis", "screen", "select", "alpha", "confirm"), default="diagnosis")
    parser.add_argument("--base-config", default=BASE_CONFIG)
    parser.add_argument("--report", action="append", default=[])
    parser.add_argument("--gate")
    parser.add_argument("--output-dir")
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    print(json.dumps(main(args.stage, base_config=args.base_config, report_paths=args.report,
                          gate_path=args.gate, output_dir=args.output_dir, write=args.write), indent=2))
