"""Select/freeze Stage B action banks and diagnose supervised critic fitting."""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
from uuid import uuid4

import torch

from rl.graph_dataset import PROJECT_ROOT
from rl.instance_dataset import _project_path
from rl.policy_comparison import file_sha256
from rl.training_checkpoint import _digest
from srl import action_capacity_data as data
from srl import action_capacity_analysis as analysis
from srl import action_capacity_fitting as fitting


def main(source_stage_b_dir, *, config_path=data.DEFAULT_CONFIG, stage="plan", experiment="single", output_dir=None,
         case_id=None, single_run_dir=None, resume=False, project_root=PROJECT_ROOT):
    if stage not in ("plan", "smoke", "run") or experiment not in ("single", "multi-gap"):
        raise ValueError("Choose plan/smoke/run and single/multi-gap")
    if resume and stage == "plan":
        raise ValueError("Read-only planning cannot resume a fit")
    if experiment == "multi-gap" and (single_run_dir is None or case_id is not None):
        raise ValueError("Multi-state fitting requires --single-run-dir and retains its fixed primary case")
    root = Path(project_root).resolve()
    config = data.load_config(config_path, root)
    previous_threads = torch.get_num_threads()
    torch.set_num_threads(config.torch_threads)
    try:
        if torch.get_num_interop_threads() != config.interop_threads:
            torch.set_num_interop_threads(config.interop_threads)
        source = data.read_source(source_stage_b_dir, root, allow_fixture=stage in ("plan", "smoke"))
        metadata = data.source_metadata(source, root)
        inventory, eligible = data.case_inventory(source, config)
        primary = (fitting.successful_primary(_project_path(single_run_dir, root), metadata, config)
                   if experiment == "multi-gap" else None)
        if stage == "plan" and not eligible:
            return {"stage": "plan", "read_only": True, "valid": False, "inventory": inventory,
                    "message": "No eligible fixed 4,096-scenario case; no replacement data were generated."}
        cases = data.choose_cases(eligible, case_id=case_id, primary_case=primary)
        identity = {"version": data.VERSION, "source": metadata, "config": config.to_dict(), "config_sha256": config.sha256,
                    "experiment": experiment, "smoke": stage == "smoke", "implementations": data.implementations(),
                    "environment": data.shared._environment(), "case_sha256": _digest(cases),
                    "case_ids": [c["case_id"] for c in cases], "single_run_dir": single_run_dir,
                    "output_units": "-J/100", "source_states_are_now_in_sample": True}
        if stage == "plan":
            return {"stage": stage, "read_only": True, "valid": True, "identity": identity, "inventory": inventory,
                    "selection": [{"case_id": c["case_id"], "project": c["project"], "candidate_ids": c["candidate_ids"],
                                   "mixed_vs_default": c["mixed_vs_default"], "criteria": c["criteria"]} for c in cases],
                    "optimizer_updates": 0, "new_scenarios": 0}
        if output_dir is None:
            raise ValueError("Supply a new --output-dir below data/structured_rl/action_capacity")
        directory = data.output_path(output_dir, root)
        manifest_path = directory/"manifest.json"
        if manifest_path.exists():
            if not resume:
                raise FileExistsError("Capacity output exists; use a new directory or --resume")
            manifest = data.shared.shared.read_artifact(manifest_path)
            if (manifest["identity_sha256"] != data.shared.shared.digest_json(identity)
                    or manifest["identity"] != identity):
                raise ValueError("Source/configuration/cases/environment differ from this capacity run")
            frozen = data.read_tensors(directory/"frozen_cases.pt")["cases"]
            if _digest(frozen) != _digest(cases):
                raise ValueError("Frozen capacity data changed")
        else:
            directory.mkdir(parents=True, exist_ok=False)
            data.shared.shared.save_artifact(manifest_path, {"identity": identity, "identity_sha256": data.shared.shared.digest_json(identity),
                                             "created_utc": datetime.now(timezone.utc).isoformat()})
        with data.shared.shared.run_lock(directory):
            try:
                if (directory/"artifact_index.json").exists():
                    data.shared.verify_index(directory)
                    result = data.shared.shared.read_artifact(directory/"summary.json")
                else:
                    data.save_tensors(directory/"frozen_cases.pt", {"cases": cases})
                    data.shared.shared.save_artifact(directory/"case_inventory.json", {"inventory": inventory})
                    data.shared.save_csv(directory/"case_inventory.csv", analysis.normalized_rows(inventory))
                    result = fitting.fit(directory, cases, config, experiment, stage == "smoke", resume=resume)
                    analysis.report_outputs(directory, cases, result, identity)
                    # Recheck source and implementation identities before publishing success.
                    if (file_sha256(source["directory"]/"artifact_index.json") != source["index_sha256"]
                            or source["policy"].fingerprints() != source["identity"]["policy_fingerprints"]
                            or file_sha256(_project_path(metadata["checkpoint_path"], root)) != metadata["checkpoint_sha256"]
                            or data.implementations() != identity["implementations"] or _digest(cases) != identity["case_sha256"]):
                        raise ValueError("Frozen source, actor, cases or implementation changed during fitting")
                    data.shared.verify_index(source["directory"])
                    data.shared.shared.save_artifact(directory/"summary.json", result)
                    data.shared.shared.save_artifact(directory/"artifact_index.json", {"files": data.shared.file_index(directory)})
                return {"stage": stage, "valid": result["valid"], "complete": result["complete"],
                        "experiment": experiment, "memorization_success": result["memorization_success"],
                        "completed_updates": result["completed_updates"],
                        "report": (directory/"report.md").relative_to(root).as_posix()}
            except Exception as error:
                data.shared.shared.save_artifact(directory/"failures"/(uuid4().hex+".json"),
                                                {"valid": False, "complete": False, "error": str(error)})
                raise
    finally:
        torch.set_num_threads(previous_threads)


def cli():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-stage-b-dir", required=True)
    parser.add_argument("--config", default=data.DEFAULT_CONFIG)
    parser.add_argument("--stage", choices=("plan", "smoke", "run"), default="plan")
    parser.add_argument("--experiment", choices=("single", "multi-gap"), default="single")
    parser.add_argument("--output-dir")
    parser.add_argument("--case-id")
    parser.add_argument("--single-run-dir")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    try:
        result = main(args.source_stage_b_dir, config_path=args.config, stage=args.stage, experiment=args.experiment,
                      output_dir=args.output_dir, case_id=args.case_id, single_run_dir=args.single_run_dir, resume=args.resume)
        print(json.dumps(result, indent=2, allow_nan=False), flush=True)
        return 0 if result.get("valid", False) else 2
    except (ValueError, OSError, RuntimeError, KeyError, TypeError) as error:
        print(json.dumps({"valid": False, "complete": False, "error": str(error)}, indent=2), flush=True)
        return 2


if __name__ == "__main__":
    sys.exit(cli())
