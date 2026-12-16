"""Compare cached MC MSE and centered-gap critics without a capacity-success gate."""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
from time import perf_counter
from uuid import uuid4

import torch

from rl.graph_dataset import PROJECT_ROOT
from rl.training_checkpoint import _digest
from srl import mc_objective_data as data
from srl import mc_objective_fitting as fitting
from srl import mc_objective_reporting as reporting


def main(source_stage_b_dir, prior_capacity_dir, *, config_path=data.DEFAULT_CONFIG, stage="plan",
         output_dir=None, resume=False, project_root=PROJECT_ROOT):
    tick = perf_counter()
    if stage not in ("plan", "smoke", "run") or (resume and stage == "plan"):
        raise ValueError("Choose plan/smoke/run; read-only planning cannot resume fitting")
    root = Path(project_root).resolve()
    config = data.load_config(config_path, root)
    previous_threads = torch.get_num_threads()
    torch.set_num_threads(config.torch_threads)
    try:
        if torch.get_num_interop_threads() != config.interop_threads:
            torch.set_num_interop_threads(config.interop_threads)
        source = data.capacity.read_source(source_stage_b_dir, root, allow_fixture=stage in ("plan", "smoke"))
        prior = data.read_prior(prior_capacity_dir, source, root)
        banks, inventory = data.load_banks(source, prior, smoke=stage == "smoke")
        identity = {"version": data.VERSION, "experiment": "mc-objective-comparison", "smoke": stage == "smoke",
            "source": data.capacity.source_metadata(source, root), "prior": prior, "config": config.to_dict(),
            "config_sha256": config.sha256, "settings": config.settings(stage == "smoke"),
            "implementations": data.implementations(), "environment": data.common._environment(),
            "banks_sha256": _digest(banks), "bank_ids": [b["bank_id"] for b in banks],
            "training_bank_ids": [b["bank_id"] for b in banks if b["role"] == "train"],
            "primary_heldout_bank_ids": [b["bank_id"] for b in banks if b["role"] == "heldout"],
            "previously_inspected_bank_ids": [b["bank_id"] for b in banks if b["role"] == "inspected"],
            "requires_single_state_success": False, "output_units": "-J/100"}
        if stage == "plan":
            counts = {role: {"projects": len({b["project"]["instance_id"] for b in banks if b["role"] == role}),
                             "states": sum(b["role"] == role for b in banks)} for role in ("train", "heldout", "inspected")}
            return {"stage": "plan", "read_only": True, "valid": True, "identity": identity,
                    "counts": counts, "inventory": inventory, "optimizer_updates": 0,
                    "new_execution_scenarios": 0, "schedule_constructions": 0}
        if output_dir is None:
            raise ValueError("Supply a new --output-dir below data/structured_rl/mc_objectives")
        directory = data.output_path(output_dir, root)
        manifest_path = directory/"manifest.json"
        identity_sha = data.common.shared.digest_json(identity)
        if manifest_path.exists():
            if not resume:
                raise FileExistsError("Comparison output exists; use a new directory or --resume")
            manifest = data.common.shared.read_artifact(manifest_path)
            if manifest["identity_sha256"] != identity_sha or manifest["identity"] != identity:
                raise ValueError("Source, exclusions, configuration, implementation or environment differ from this run")
        else:
            directory.mkdir(parents=True, exist_ok=False)
            data.common.shared.save_artifact(manifest_path, {"identity": identity, "identity_sha256": identity_sha,
                "created_utc": datetime.now(timezone.utc).isoformat()})
        with data.common.shared.run_lock(directory):
            try:
                if (directory/"artifact_index.json").exists():
                    data.common.verify_index(directory)
                    result = data.common.shared.read_artifact(directory/"summary.json")
                elif (directory/"summary.json").exists():
                    # Recover a crash between the final summary and index publication.
                    result = data.common.shared.read_artifact(directory/"summary.json")
                    if (result["identity_sha256"] != identity_sha or not result["valid"] or not result["complete"]
                            or result["completed_updates"] != dict.fromkeys(data.ARMS, identity["settings"]["updates"])):
                        raise ValueError("Interrupted completion summary differs from this comparison")
                    for name, checksum in result["files_before_completion"].items():
                        path = (directory/name).resolve()
                        if not path.is_relative_to(directory) or data.common.file_sha256(path) != checksum:
                            raise ValueError(f"Interrupted completion artifact differs: {name}")
                    data.common.shared.save_artifact(directory/"artifact_index.json", {"files": data.common.file_index(directory)})
                else:
                    data.save_tensors(directory/"frozen_banks.pt", {"banks": banks})
                    data.common.save_csv(directory/"bank_inventory.csv", inventory)
                    data.common.shared.save_artifact(directory/"bank_inventory.json", {"inventory": inventory})
                    fit_summary = fitting.fit(directory, banks, config, smoke=stage == "smoke", resume=resume,
                                              identity_sha256=identity_sha)
                    evaluated = reporting.report_outputs(directory, banks, identity, fit_summary, source, config)
                    # Validate immutable sources again before publishing a completed run.
                    data.common.verify_index(source["directory"])
                    if (data.capacity.source_metadata(source, root) != identity["source"]
                            or data.read_prior(prior_capacity_dir, source, root) != prior
                            or source["policy"].fingerprints() != source["identity"]["policy_fingerprints"]
                            or data.common.file_sha256(source["directory"]/"artifact_index.json") != source["index_sha256"]
                            or data.common.file_sha256(root/identity["source"]["checkpoint_path"]) != identity["source"]["checkpoint_sha256"]
                            or data.implementations() != identity["implementations"] or _digest(banks) != identity["banks_sha256"]):
                        raise ValueError("Frozen policy, source, exclusions, implementation or banks changed")
                    result = {**fit_summary, **evaluated, "identity_sha256": identity_sha,
                              "report": (directory/"report.md").relative_to(root).as_posix(),
                              "end_to_end_seconds_this_invocation": perf_counter()-tick,
                              "peak_rss_bytes_after_reporting": data.common.peak_rss_bytes(),
                              "files_before_completion": data.common.file_index(directory)}
                    data.common.shared.save_artifact(directory/"summary.json", result)
                    data.common.shared.save_artifact(directory/"artifact_index.json", {"files": data.common.file_index(directory)})
                return {"stage": stage, "valid": result["valid"], "complete": result["complete"],
                        "completed_updates": result["completed_updates"], "conclusion": result["conclusion"], "report": result["report"]}
            except Exception as error:
                data.common.shared.save_artifact(directory/"failures"/(uuid4().hex+".json"),
                                                {"valid": False, "complete": False, "error": str(error)})
                raise
    finally:
        torch.set_num_threads(previous_threads)


def cli():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-stage-b-dir", required=True)
    parser.add_argument("--prior-capacity-dir", required=True)
    parser.add_argument("--config", default=data.DEFAULT_CONFIG)
    parser.add_argument("--stage", choices=("plan", "smoke", "run"), default="plan")
    parser.add_argument("--output-dir")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    try:
        result = main(args.source_stage_b_dir, args.prior_capacity_dir, config_path=args.config, stage=args.stage,
                      output_dir=args.output_dir, resume=args.resume)
        print(json.dumps(result, indent=2, allow_nan=False), flush=True)
        return 0 if result.get("valid", False) else 2
    except (ValueError, OSError, RuntimeError, KeyError, TypeError) as error:
        print(json.dumps({"valid": False, "complete": False, "error": str(error)}, indent=2), flush=True)
        return 2


if __name__ == "__main__":
    sys.exit(cli())
