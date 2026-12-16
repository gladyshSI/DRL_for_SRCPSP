"""Frozen-COAML counterfactual suffixes and shared-scenario Stage B labels."""

from itertools import combinations
import json
from time import perf_counter

import numpy as np
import torch

from rl.actor_learning import MatchingSampler
from rl.duration_samplers import derive_seed
from rl.experiment_config import load_experiment_config
from rl.instance_dataset import _project_path, load_prepared_instance
from rl.policy_comparison import file_sha256
from rl.policy_factory import build_policy
from rl.scheduling_env import SchedulingEnv
from rl.state_batching import batch_graph_states
from rl.training_checkpoint import _digest, _state, _restore_state
from rl.replay_buffer import Transition
from srl.construct_srl_schedule import construct_schedule
from srl.critic_ranking_analysis import paired_interval
from srl import stage_b_common as common


def select_projects(rows, config, smoke=False):
    """Split the original 16+16 training pool; never select from the full manifest."""
    if len(rows) != 32 or len({r["graph_fingerprint"] for r in rows}) != 32:
        raise ValueError("Stage B requires the original 32 distinct training topologies")
    if any(r["split"] != "train" for r in rows):
        raise ValueError("Stage B source projects must all belong to the existing training split")
    selected = []
    settings = config.settings(smoke)
    for size in config.job_counts:
        ordered = sorted((r for r in rows if r["n_jobs"] == size), key=lambda r: (
            derive_seed(config.master_seed, "stage-b-split", r["graph_fingerprint"]), r["instance_id"]))
        if len(ordered) != 16:
            raise ValueError(f"Need 16 source projects with {size} jobs; found {len(ordered)}")
        for role, group in (("train", ordered[:10]), ("heldout", ordered[10:])):
            for row in group[:settings["projects_per_size"][role]]:
                selected.append({**row, "role": role})
    train = {r["graph_fingerprint"] for r in selected if r["role"] == "train"}
    heldout = {r["graph_fingerprint"] for r in selected if r["role"] == "heldout"}
    if train & heldout:
        raise ValueError("Stage B project fingerprints overlap")
    return selected


def frozen_policy(config, root):
    bundle = build_policy("coaml", "pretrained", seed=0,
                          checkpoint_path=_project_path(config.checkpoint_path, root),
                          device="cpu", buffer_threshold=config.buffer_threshold)
    bundle.actor.eval().requires_grad_(False)
    bundle.buffer_policy.eval().requires_grad_(False)
    return bundle


def plan_identity(config, root, smoke=False):
    source = load_experiment_config(config.source_experiment_config, project_root=root)
    if (source.job_counts != config.job_counts or source.train_instances_per_size != 16
            or source.objective_config.to_dict() != {"kind": "weighted_sum", "alpha": 1., "reward_scale": 100.}):
        raise ValueError("Source configuration must identify the original weighted 16+16 training pool")
    dataset = source.dataset(root)
    manifest = json.loads(_project_path(source.dataset_manifest_path, root).read_bytes())
    by_id = {r["instance_id"]: r for r in manifest["records"]}
    projects = select_projects([by_id[i] for i in dataset.train_ids], config, smoke)
    bundle = frozen_policy(config, root)
    source_path = _project_path(source.checkpoint_path, root)
    source_sha = file_sha256(source_path)
    if file_sha256(_project_path(config.checkpoint_path, root)) != source_sha:
        raise ValueError("Stage B checkpoint differs from the original COAML checkpoint")
    settings = config.settings(smoke)
    return {"version": common.VERSION, "config": config.to_dict(), "config_sha256": config.sha256,
            "settings": settings, "source_config": config.source_experiment_config,
            "source_config_sha256": source.sha256,
            "source_config_file_sha256": file_sha256(_project_path(config.source_experiment_config, root)),
            "source_dataset": dataset.metadata(), "dataset_manifest_path": source.dataset_manifest_path,
            "projects": projects, "checkpoint_path": config.checkpoint_path,
            "checkpoint_sha256": source_sha, "policy_fingerprints": bundle.fingerprints(),
            "implementations": common.implementations(), "environment": common._environment(),
            "state_counts": {role: sum(p["role"] == role for p in projects)*len(settings["phases"])*
                             settings["states_per_phase"][role] for role in ("train", "heldout")}}


def phase_of(progress):
    return common.PHASES[min(2, int(3*progress))]


def selected_steps(trace, phases, per_phase):
    result = []
    for phase in phases:
        k = common.PHASES.index(phase)
        choices = [i for i, r in enumerate(trace) if phase_of(r["progress"]) == phase]
        if len(choices) < per_phase:
            raise ValueError(f"Insufficient {phase} states: {len(choices)} available, {per_phase} required")
        targets = [(k+(j+1)/(per_phase+1))/3 for j in range(per_phase)]
        best = min(combinations(choices, per_phase), key=lambda ids: (
            sum(abs(trace[i]["progress"]-target) for i, target in zip(ids, targets)), ids))
        result.extend(best)
    return result


def candidate_bank(state, scores, default, config, settings, seed):
    batch = batch_graph_states([state])
    main = MatchingSampler(seed % 2**63, backward_noise=config.sigma).sample(
        batch, scores, stream="backward", n_samples=settings["n_candidates"])[0]
    banks = {"sigma_0.1": main}
    if main.unique(dim=0).shape[0] <= config.probe_threshold:
        banks["sigma_0.2"] = MatchingSampler(derive_seed(seed, "probe") % 2**63, backward_noise=config.probe_sigma).sample(
            batch, scores, stream="backward", n_samples=settings["n_candidates"])[0]
    actions, keys, draws = [default.clone()], {tuple(default.tolist()): 0}, {}
    for bank, values in banks.items():
        draws[bank] = []
        for action in values:
            key = tuple(action.tolist())
            if key not in keys:
                keys[key] = len(actions)
                actions.append(action.clone())
            draws[bank].append(keys[key])
    return actions, draws


@torch.no_grad()
def collect_project(observed, bundle, project, config, settings):
    """Persist no hidden source/scenario objects; prefix is provenance, never training."""
    tick = perf_counter()
    before = bundle.fingerprints()
    env, trace, prefix = SchedulingEnv(), [], []
    graph = env.reset(observed.problem)
    while graph is not None:
        state = env.graph_state(observed)
        scores, buffers, action = common.shared._decision(graph, bundle)
        progress = (int(state.critic.x[:state.n_jobs, 2].sum())-1)/(state.n_jobs-1)
        trace.append({"state": state, "scores": scores, "buffers": buffers, "action": action,
                      "prefix": list(prefix), "progress": progress})
        prefix.append(common.shared._step_payload(action, buffers))
        graph, _, _ = env.step(action, buffers)
    baseline = common.shared.schedule_payload(env.schedule)
    if common.shared.schedule_payload(construct_schedule(observed.problem, bundle.actor, bundle.buffer_policy)) != baseline:
        raise ValueError("Unchanged COAML rollout is not deterministic")
    state_store, selected, trajectories, schedules = {}, [], {}, {}
    calls = {"baseline_constructions": 2, "counterfactual_completions": 0,
             "prefix_step_calls": 0, "suffix_step_calls": 0, "baseline_step_calls": 2*len(trace)}

    def register(state):
        packed = _state(state.snapshot())
        key = _digest(packed)
        state_store.setdefault(key, packed)
        return key

    for step in selected_steps(trace, settings["phases"], settings["states_per_phase"][project["role"]]):
        item = trace[step]
        state_id = f"{observed.instance_id[:16]}_{step:04d}"
        seed = derive_seed(config.master_seed, "stage-b-proposals", project["role"], observed.graph_fingerprint, step)
        actions, draws = candidate_bank(item["state"], item["scores"], item["action"], config, settings, seed)
        state_record = {"state_id": state_id, "state_sha256": register(item["state"]),
                        "construction_step": step, "phase": phase_of(item["progress"]), "progress": item["progress"],
                        "prefix": item["prefix"], "proposal_seed": seed, "draw_ids": draws,
                        "score_std": float(item["scores"].double().std(unbiased=False)), "candidates": []}
        for candidate_id, action in enumerate(actions):
            continuation = SchedulingEnv()
            current = continuation.reset(observed.problem)
            for entry in item["prefix"]:
                current, _, _ = continuation.step(torch.tensor(entry["action"]), torch.tensor(entry["buffers"]))
                calls["prefix_step_calls"] += 1
            if _digest(_state(continuation.graph_state(observed))) != state_record["state_sha256"]:
                raise ValueError("Counterfactual prefix changed state, mappings or planned timing")
            if candidate_id == 0:
                partial = continuation.schedule
                state_record["planned_partial_schedule"] = {
                    "jobs": [{"job": j, "worker": int(partial.get_scheduled_worker(j)),
                              "start": int(partial.get_scheduled_start_time(j)), "end": int(partial.get_scheduled_end_time(j))}
                             for j in sorted(partial.get_scheduled())],
                    "worker_orders": partial.get_execution_orders()}
            trajectory_id = f"{state_id}_a{candidate_id:03d}"
            records, construction = [], list(item["prefix"])
            first = True
            while current is not None:
                current_state = continuation.graph_state(observed)
                _, buffers, greedy = common.shared._decision(current, bundle)
                chosen = action if first else greedy
                state_key = register(current_state)
                if first and not torch.equal(buffers, item["buffers"]):
                    raise ValueError("Forced-action state has changed per-edge buffer predictions")
                progress = (int(current_state.critic.x[:current_state.n_jobs, 2].sum())-1)/(current_state.n_jobs-1)
                current, done, info = continuation.step(chosen, buffers)
                next_key = None if done else register(continuation.graph_state(observed))
                records.append({"state": state_key, "action": chosen.clone(), "buffers": buffers.clone(),
                                "next_state": next_key, "done": done, "forced": first,
                                "progress": progress, "phase": phase_of(progress), "assignments": info["assignments"]})
                construction.append(common.shared._step_payload(chosen, buffers))
                calls["suffix_step_calls"] += 1
                first = False
            payload = common.shared.schedule_payload(continuation.schedule)
            if candidate_id == 0 and payload != baseline:
                raise ValueError("Forced-default schedule differs from uninterrupted COAML")
            schedule_key = common.shared.digest_json(payload)
            schedules.setdefault(schedule_key, {"schedule": payload, "construction": construction})
            trajectories[trajectory_id] = {"trajectory_id": trajectory_id, "origin_state": state_id,
                                           "candidate_id": candidate_id, "schedule_sha256": schedule_key,
                                           "training_eligible": candidate_id == 0 or candidate_id in draws["sigma_0.1"],
                                           "transitions": records}
            edges = action.nonzero().flatten().tolist()
            state_record["candidates"].append({"candidate_id": candidate_id, "trajectory_id": trajectory_id,
                "schedule_sha256": schedule_key, "makespan": payload["makespan"], "action": action.tolist(),
                "assignments": [[int(item["state"].pair_worker_ids[e]), int(item["state"].pair_job_ids[e])] for e in edges],
                "selected_buffers": [int(item["buffers"][e]) for e in edges], "cardinality": len(edges),
                "multiplicity_main": draws["sigma_0.1"].count(candidate_id),
                "multiplicity_probe": draws.get("sigma_0.2", []).count(candidate_id)})
            calls["counterfactual_completions"] += 1
        selected.append(state_record)
    if bundle.fingerprints() != before:
        raise ValueError("Frozen actor/buffer policy changed during collection")
    return {"project": project, "states": state_store, "selected_states": selected, "trajectories": trajectories,
            "schedules": schedules, "baseline_schedule": baseline, "calls": calls, "seconds": perf_counter()-tick,
            "mechanics_passed": True, "actor_buffers_unchanged": True, "prefix_is_provenance_only": True}


def family_size(collection):
    return max(1, sum(len(s["candidates"])*(len(s["candidates"])-1)//2 for s in collection["selected_states"]))


def unresolved_pairs(collection, losses, looks):
    count = 0
    for state in collection["selected_states"]:
        for left, right in combinations(state["candidates"], 2):
            if left["schedule_sha256"] == right["schedule_sha256"]:
                continue
            interval = paired_interval(losses[left["schedule_sha256"]]-losses[right["schedule_sha256"]],
                                       comparisons=family_size(collection), looks=looks)
            count += interval["lower"] <= 0 <= interval["upper"]
    return int(count)


def label_project(directory, observed, source, collection, config, settings):
    tick = perf_counter()
    heldout = collection["project"]["role"] == "heldout"
    targets = settings["reference_looks"] if heldout else [settings["train_scenarios"]]
    block_size = targets[0]
    schedule_hashes = sorted(collection["schedules"])
    block_dir = directory/"blocks"
    samples = {key: [] for key in schedule_hashes}
    blocks, looks, completed = [], [], 0
    # Reconstruct each unique schedule once, rather than once for every scenario block.
    schedules = {}
    for key in schedule_hashes:
        schedule = common.shared.replay_schedule(observed, collection["schedules"][key]["construction"])
        if common.shared.digest_json(common.shared.schedule_payload(schedule)) != key:
            raise ValueError("Counterfactual schedule changed when reconstructed for execution")
        schedules[key] = schedule
    for target in targets:
        while completed*block_size < target:
            index = completed
            draw = derive_seed(config.master_seed, "stage-b-execution", collection["project"]["role"],
                               observed.graph_fingerprint, index)
            stream = "validation" if heldout else "reward"
            expected = {"stream": stream, "draw_index": draw, "n_scenarios": block_size,
                        "derived_seed": derive_seed(dict(source.stream_seeds)[stream], "execution-bank", draw)}
            marker = block_dir/f"block_{index:04d}.json"
            if marker.exists():
                meta = common.shared.read_artifact(marker)
                if meta["sampling"] != expected or meta["schedule_hashes"] != schedule_hashes:
                    raise ValueError("Scenario block identity differs from Stage B inputs")
                for kind in ("bank", "loss"):
                    if file_sha256(block_dir/meta[f"{kind}_file"]) != meta[f"{kind}_file_sha256"]:
                        raise ValueError("Scenario bank or per-scenario losses changed")
                with np.load(block_dir/meta["bank_file"], allow_pickle=False) as arrays:
                    bank = arrays["scenarios"]
                if common.shared.scenario_fingerprint(bank) != meta["scenario_bank_sha256"]:
                    raise ValueError("Scenario fingerprint changed")
                with np.load(block_dir/meta["loss_file"], allow_pickle=False) as arrays:
                    values = {key: arrays[key] for key in schedule_hashes}
            else:
                start = perf_counter()
                bank = source.sample_execution(block_size, stream=stream, draw_index=draw)
                bank.flags.writeable = False
                fingerprint = common.shared.scenario_fingerprint(bank)
                values = {key: common.shared.scenario_losses(schedules[key], bank) for key in schedule_hashes}
                if common.shared.scenario_fingerprint(bank) != fingerprint:
                    raise ValueError("Execution evaluator modified the shared scenario bank")
                bank_name, loss_name = f"bank_{index:04d}.npz", f"losses_{index:04d}.npz"
                common.shared.publish(block_dir/bank_name, common.shared._npz_bytes(scenarios=bank))
                common.shared.publish(block_dir/loss_name, common.shared._npz_bytes(**values))
                meta = {"sampling": expected, "scenario_bank_sha256": fingerprint,
                        "schedule_hashes": schedule_hashes, "bank_file": bank_name, "loss_file": loss_name,
                        "bank_file_sha256": file_sha256(block_dir/bank_name),
                        "loss_file_sha256": file_sha256(block_dir/loss_name), "seconds": perf_counter()-start}
                common.shared.save_artifact(marker, meta)
            for key in schedule_hashes:
                if values[key].shape != (block_size,) or not np.isfinite(values[key]).all():
                    raise ValueError("Per-scenario loss dimensions or values differ")
                samples[key].append(values[key])
            blocks.append(meta)
            completed += 1
        combined = {key: np.concatenate(value) for key, value in samples.items()}
        unresolved = unresolved_pairs(collection, combined, len(targets))
        looks.append({"n_scenarios": target, "unresolved_pairs": unresolved})
        print(json.dumps({"event": "stage_b_reference", "project": observed.instance_id,
                          "role": collection["project"]["role"], **looks[-1]}), flush=True)
        if not unresolved:
            break
    labels = {}
    for key in schedule_hashes:
        values = combined[key]
        makespan = collection["schedules"][key]["schedule"]["makespan"]
        objective = float(values.mean())
        labels[key] = {"C": makespan, "D": objective-makespan, "J": objective,
                       "return_float64": -objective/100., "return_float32": float(torch.tensor(-objective/100., dtype=torch.float32)),
                       "mc_q_se": float(values.std(ddof=1)/np.sqrt(len(values))/100.), "n_scenarios": len(values)}
    logical = len(schedule_hashes)*completed*block_size
    return {"labels": labels, "blocks": blocks, "looks": looks,
            "family_comparisons": family_size(collection), "planned_looks": len(targets),
            "scenario_count": completed*block_size, "logical_scenario_schedule_evaluations": logical,
            "right_shift_scenario_schedule_evaluations": 2*logical,
            "schedule_reconstruction_calls": len(schedules),
            "reconstruction_step_calls": sum(len(v["construction"]) for v in collection["schedules"].values()),
            "reference_independent_of_critic_predictions": True, "seconds": perf_counter()-tick}


def make_offline_index(collection, reference):
    """Retain every raw trajectory; deduplicate sampling examples by identical suffix."""
    examples, keys, transitions = [], {}, []
    project = collection["project"]
    for trajectory_id, trajectory in sorted(collection["trajectories"].items()):
        label = reference["labels"][trajectory["schedule_sha256"]]["return_float32"]
        objective = reference["labels"][trajectory["schedule_sha256"]]
        if (not np.isclose(objective["J"], objective["C"]+objective["D"], rtol=0, atol=1e-10)
                or label != float(torch.tensor(-objective["J"]/100., dtype=torch.float32))):
            raise ValueError("MC label differs from the original complete terminal objective")
        records = trajectory["transitions"]
        if not records or not records[0]["forced"] or any(r["forced"] for r in records[1:]):
            raise ValueError("Counterfactual training suffix must start at its only forced action")
        suffix = trajectory["schedule_sha256"]
        suffix_keys = {}
        for step in reversed(range(len(records))):
            row = records[step]
            if row["done"] != (step == len(records)-1):
                raise ValueError("Only the final suffix transition may be terminal")
            suffix = _digest({"state": row["state"], "action": row["action"], "buffers": row["buffers"], "suffix": suffix})
            suffix_keys[step] = suffix
        for step, row in enumerate(records):
            if not row["done"] and row["next_state"] != records[step+1]["state"]:
                raise ValueError("Counterfactual trajectory successor is misaligned")
            # Reuse the native representation and feasibility validation; no three-step
            # successor is ever substituted for the original one-step successor.
            Transition(_restore_state(collection["states"][row["state"]]), row["action"], row["buffers"],
                       label if row["done"] else 0.,
                       None if row["done"] else _restore_state(collection["states"][row["next_state"]]),
                       row["done"]).snapshot()
            item = {"trajectory_id": trajectory_id, "step": step, "state_sha256": row["state"],
                    "forced": row["forced"], "training_eligible": trajectory["training_eligible"],
                    "reward": label if row["done"] else 0., "mc_label": label, "done": row["done"],
                    "bootstrap_step": step+3 if step+3 < len(records) else None,
                    "reward_sum3": label if step+3 >= len(records) else 0.,
                    "phase": row["phase"], "progress": row["progress"], "n_jobs": project["n_jobs"],
                    "instance_id": project["instance_id"], "role": project["role"]}
            transitions.append(item)
            if not trajectory["training_eligible"]:
                continue
            key = (row["forced"], suffix_keys[step])
            if key in keys:
                examples[keys[key]]["multiplicity"] += 1
            else:
                keys[key] = len(examples)
                examples.append({**item, "example_id": _digest(list(key)), "multiplicity": 1})
    return {"examples": examples, "transitions": transitions,
            "raw_transition_count": len(transitions), "unique_sampling_examples": len(examples),
            "probe_trajectories_trainable": False, "prefix_transitions_trainable": False}


def prepare(directory, identity, config, root, *, resume=False):
    started = perf_counter()
    destination = directory/"dataset"
    if (destination/"artifact_index.json").exists():
        if not resume:
            raise FileExistsError("Prepared dataset exists; use --resume to verify it")
        return common.verify_index(destination)
    bundle = frozen_policy(config, root)
    if bundle.fingerprints() != identity["policy_fingerprints"]:
        raise ValueError("Original COAML identity changed")
    results = []
    for project in identity["projects"]:
        project_dir = destination/"projects"/project["instance_id"]
        if (project_dir/"artifact_index.json").exists():
            if not resume:
                raise FileExistsError("Partial preparation exists; use --resume")
            common.verify_index(project_dir)
            results.append(common.shared.read_artifact(project_dir/"summary.json"))
            continue
        observed, source = load_prepared_instance(_project_path(identity["dataset_manifest_path"], root), project["instance_id"], project_root=root)
        if (observed.graph_fingerprint != project["graph_fingerprint"] or observed.split != "train"
                or observed.problem.n_jobs != project["n_jobs"]):
            raise ValueError("Prepared project differs from the Stage B split")
        collection_path = project_dir/"collection.pt"
        if collection_path.exists():
            if not resume:
                raise FileExistsError("Partial collection exists; use --resume")
            collection = common.read_tensors(collection_path)
            if collection["project"] != project:
                raise ValueError("Collected project identity differs")
        else:
            collection = collect_project(observed, bundle, project, config, identity["settings"])
            common.save_tensors(collection_path, collection)
        reference_path = project_dir/"reference.json"
        if reference_path.exists():
            if not resume:
                raise FileExistsError("Return labels exist; use --resume")
            reference = common.shared.read_artifact(reference_path)
            expected_schedules = set(collection["schedules"])
            if set(reference["labels"]) != expected_schedules or reference["family_comparisons"] != family_size(collection):
                raise ValueError("Saved return labels differ from the collected schedules")
            for block in reference["blocks"]:
                for kind in ("bank", "loss"):
                    if file_sha256(project_dir/"blocks"/block[f"{kind}_file"]) != block[f"{kind}_file_sha256"]:
                        raise ValueError("Saved reference bank or losses changed")
        else:
            reference = label_project(project_dir, observed, source, collection, config, identity["settings"])
            common.shared.save_artifact(reference_path, reference)
        offline = make_offline_index(collection, reference)
        common.save_tensors(project_dir/"offline_index.pt", offline)
        from srl.critic_ranking_analysis import csv_text
        common.shared.publish(project_dir/"transitions.csv", csv_text(offline["transitions"]).encode("utf-8"))
        summary = {"project": project, "states": len(collection["selected_states"]), "calls": collection["calls"],
                   "raw_transitions": offline["raw_transition_count"], "sampling_examples": offline["unique_sampling_examples"],
                   "scenario_count": reference["scenario_count"], "schedule_reconstruction_calls": reference["schedule_reconstruction_calls"],
                   "reconstruction_step_calls": reference["reconstruction_step_calls"],
                   "logical_scenario_schedule_evaluations": reference["logical_scenario_schedule_evaluations"],
                   "right_shift_scenario_schedule_evaluations": reference["right_shift_scenario_schedule_evaluations"],
                   "collection_seconds": collection["seconds"], "reference_seconds": reference["seconds"],
                   "peak_rss_bytes": common.peak_rss_bytes(),
                   "mechanics_passed": True}
        common.shared.save_artifact(project_dir/"summary.json", summary)
        common.shared.save_artifact(project_dir/"artifact_index.json", {"files": common.file_index(project_dir)})
        results.append(summary)
        print(json.dumps({"event": "stage_b_project_prepared", "instance_id": project["instance_id"],
                          "role": project["role"], "states": summary["states"]}), flush=True)
    if bundle.fingerprints() != identity["policy_fingerprints"]:
        raise ValueError("Frozen policies changed during preparation")
    common.shared.save_artifact(destination/"summary.json", {"projects": results, "complete": True,
                                "actor_buffers_unchanged": True, "state_counts": identity["state_counts"],
                                "seconds_this_invocation": perf_counter()-started,
                                "peak_rss_bytes": max([common.peak_rss_bytes(), *[p["peak_rss_bytes"] for p in results]])})
    common.shared.save_artifact(destination/"artifact_index.json", {"files": common.file_index(destination)})
    return common.verify_index(destination)
