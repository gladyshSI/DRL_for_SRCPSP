"""Stdlib-only readiness and immutable input tracking (no Torch imports)."""

from dataclasses import dataclass, field
import hashlib
import json
import math
from pathlib import Path


CONFIGS = ("srl/configs/large_scale_coaml/main.json", "srl/configs/large_scale_scratch/seed0.json",
           "srl/configs/cplex_scratch_comparison/main.json")
NAMESPACE = Path("data/structured_rl/combined_research_report")
TERMINAL_CP = {"complete", "no_incumbent", "solver_error", "extraction_error", "worker_error",
               "budget_uncertain_after_hard_kill"}
EVALUATION_CODE = ("rl/rewards.py", "rl/policy_factory.py", "rl/actor.py", "rl/critic.py", "rl/graph_state.py",
    "rl/matching_adapter.py", "rl/stochastic_instances.py", "rl/duration_samplers.py",
    "rl/instance_dataset.py", "rl/graph_dataset.py", "srl/construct_srl_schedule.py",
    "srl/cplex_scratch_comparison/solutions.py", "lib/schedule.py", "lib/problem.py",
    "lib/job.py", "lib/graph.py", "lib/distribution.py", "rl/state_batching.py",
    "experiments/use_coaml_model_for_sch.py", "engines/link_value_train_coaml.py",
    "gnn_models/link_value_prediction.py")


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def file_hash(path):
    hasher = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024*1024), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


class Snapshot:
    def __init__(self, root):
        self.root = Path(root).resolve()
        self.hashes = {}

    def path(self, name):
        path = (self.root/Path(name)).resolve()
        if not path.is_relative_to(self.root):
            raise ValueError(f"Input path escapes project: {name}")
        return path

    def remember(self, path, actual, expected=None):
        name = path.relative_to(self.root).as_posix()
        if expected is not None and actual != expected:
            raise ValueError(f"Input hash mismatch: {name}")
        if name in self.hashes and self.hashes[name] != actual:
            raise ValueError(f"Input changed while reporting: {name}")
        self.hashes[name] = actual

    def file(self, name, expected=None):
        path = self.path(name)
        self.remember(path, file_hash(path), expected)
        return path

    def json(self, name, expected=None):
        path = self.path(name)
        payload = path.read_bytes()
        self.remember(path, hashlib.sha256(payload).hexdigest(), expected)
        return json.loads(payload)

    def verify(self):
        for name, expected in self.hashes.items():
            if file_hash(self.path(name)) != expected:
                raise ValueError(f"Input changed before publication: {name}")


@dataclass
class Inventory:
    snapshot: Snapshot
    configs: list = field(default_factory=list)
    coaml_base: Path | None = None
    scratch_base: Path | None = None
    cp_base: Path | None = None
    selection_path: Path | None = None
    selection: dict = field(default_factory=dict)
    resolved: dict = field(default_factory=dict)
    calibration: dict = field(default_factory=dict)
    runs: list = field(default_factory=list)
    tasks: list = field(default_factory=list)
    errors: list = field(default_factory=list)

    def readiness(self):
        return {"ready": not self.errors, "expected_training_runs": 13, "completed_training_runs": len(self.runs),
            "expected_CP_tasks": 128, "terminal_CP_results": len(self.tasks), "issues": self.errors,
            "jobs_submitted": False, "test_scenarios_opened": False}


def _schema(value):
    if value.get("schema_version") != 1:
        raise ValueError("Expected configuration schema_version=1")
    return {key: item for key, item in value.items() if key != "schema_version"}


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _relative(snapshot, directory, name):
    path = snapshot.path(directory/name)
    if not path.is_relative_to(snapshot.path(directory)):
        raise ValueError(f"Artifact escapes its trial: {name}")
    return path


def _check_rows(rows, selected, fingerprint=None):
    ids = [row["instance_id"] for row in rows]
    _require(len(ids) == len(set(ids)) and set(ids) == set(selected), "Validation project identities differ")
    for row in rows:
        original = selected[row["instance_id"]]
        _require(row["n_jobs"] == original["n_jobs"] and row["graph_fingerprint"] == original["graph_fingerprint"],
                 "Validation topology/size differs")
        _require(row["n_scenarios"] == 1024 and row["scenario_stream"] == "validation" and
                 row["scenario_draw_index"] == 0, "Validation scenario protocol differs (smoke/pilot not permitted)")
        _require(abs(row["J"]-row["C"]-row["D"]) <= 1e-9, "Validation J is inconsistent with C+D")
        if fingerprint is not None:
            _require(row["actor_sha256"] == fingerprint, "Validation actor fingerprint differs")


def inspect(root):
    inv = Inventory(Snapshot(root))
    snap = inv.snapshot
    try:
        inv.configs = [snap.json(name) for name in CONFIGS]
        coaml, scratch, cp = map(_schema, inv.configs)
        _require(scratch["source_config"] == cp["source_config"] == CONFIGS[0] and
                 cp["scratch_spec"] == CONFIGS[1], "Configurations do not refer to the same source protocol")
        _require(scratch["source_config_sha256"] == cp["source_config_sha256"] and
                 scratch["source_selection_sha256"] == cp["selection_sha256"], "Pinned source identities differ")
        _require((scratch["arm"], scratch["seed"], scratch["actor_init"], scratch["buffer_init"]) ==
                 ("D", 0, "scratch", "pretrained"), "Expected scratch D/seed0 with pretrained frozen buffers")
        _require((cp["scenario_slots"], cp["validation_scenarios"], cp["search_seconds"], cp["solver_workers"]) ==
                 (30, 1024, 7200, 2), "CP budget/scenario protocol differs")
        inv.coaml_base = Path("data/structured_rl/large_scale_coaml")/(coaml["name"]+"_"+scratch["source_config_sha256"][:12])
        inv.scratch_base = Path("data/structured_rl/large_scale_scratch")/(scratch["name"]+"_"+digest(scratch)[:12])
        inv.cp_base = Path("data/structured_rl/cplex_scratch_comparison")/(cp["name"]+"_"+digest(cp)[:12])
        inv.selection_path = inv.coaml_base/"dataset/selection.json"
        inv.selection = snap.json(inv.selection_path, scratch["source_selection_sha256"])
        records = inv.selection["records"]
        counts = {(split, size): sum(r["split"] == split and r["n_jobs"] == size for r in records)
            for split in ("train", "validation", "test") for size in (32, 62)}
        _require(counts == {(split, size): count for split, count in (("train", 100), ("validation", 32), ("test", 32))
                            for size in (32, 62)}, "Expected authoritative 200/64/64 selection")
        _require(len({r["instance_id"] for r in records}) == 328 and
                 len({r["graph_fingerprint"] for r in records}) == 328, "Duplicate selected identity/topology")
        snap.file(inv.selection["source_manifest"], inv.selection["source_manifest_sha256"])
        snap.file(inv.selection["graph_manifest_path"], inv.selection["graph_manifest_sha256"])
        snap.file("srl/cplex_scratch_comparison/reference_model.txt", cp["reference_sha256"])
    except (OSError, ValueError, KeyError, TypeError) as error:
        inv.errors.append(f"Protocol/data: {error}")
        return inv
    selected = {r["instance_id"]: r for r in records if r["split"] == "validation"}
    expected = [(f"post_{arm}_seed{seed}", inv.coaml_base/f"trials/{arm}_seed{seed}", arm, seed)
                for arm in "ABCD" for seed in range(3)]
    expected.append(("scratch_D_seed0", inv.scratch_base/"trials/D_seed0", "D", 0))
    calibration_hash = None
    for label, directory, arm, seed in expected:
        try:
            state = snap.json(directory/"result.json")
            cfg = state["config"]
            _require(state["status"] == "complete" and state["episodes"] == cfg["episodes"] == 2000,
                     "Run is incomplete or not the 2000-episode production run")
            _require(state["arm"] == arm and state["seed"] == seed, "Arm/seed mismatch")
            _require(digest(cfg) == scratch["source_config_sha256"] and all(cfg.get(k) == v for k, v in coaml.items()),
                     "Resolved training configuration differs from pinned source")
            _require(cfg["arms"] == list("ABCD") and cfg["seeds"] == [0, 1, 2], "Expected four arms and three seeds")
            _require(state["dataset"]["selection_sha256"] == scratch["source_selection_sha256"] and
                     not state["dataset"].get("monitor_only"), "Wrong dataset or training-only monitor")
            _require(set(state["dataset"]["validation_ids"]) == set(selected) and
                     set(state["dataset"]["train_ids"]) == {r["instance_id"] for r in records if r["split"] == "train"},
                     "Run uses a different project subset")
            if label.startswith("scratch"):
                _require(state["actor_init"] == "scratch" and state["baseline_kind"] == "frozen_COAML", "Wrong scratch initialization")
            _require(not state.get("test_scenarios_opened", False), "Training result reports reserved-test access")
            if calibration_hash is None:
                calibration_hash = state["calibration_identity"]
            _require(calibration_hash == state["calibration_identity"], "Calibration differs across runs")
            _require(set(state["progress_files"]) == {str(i) for i in range(1, 2001)}, "Incomplete episode manifest")
            _require(len(set(state["progress_files"].values())) == 2000, "Duplicate progress artifact references")
            _require(set(state["validation_files"]) == {str(i) for i in range(0, 2001, 100)}, "Incomplete validation manifest")
            for name in state["progress_files"].values():
                _require(_relative(snap, directory, name).is_file(), f"Missing progress record: {name}")
            validations = []
            for episode, name in sorted(state["validation_files"].items(), key=lambda p: int(p[0])):
                value = snap.json(_relative(snap, directory, name))
                _require(value["episode"] == int(episode), "Validation episode differs from manifest")
                _check_rows(value["rows"], selected, value["actor_sha256"])
                for metric in ("J", "C", "D"):
                    mean = sum(r[metric] for r in value["rows"])/64
                    _require(math.isfinite(value["mean_"+metric]) and abs(mean-value["mean_"+metric]) <= 1e-9,
                             "Validation aggregate differs from its project rows")
                validations.append(value)
            by_episode = {v["episode"]: v for v in validations}
            best = min(validations, key=lambda v: (v["mean_J"], v["episode"]))
            _require(state["best"]["episode"] == best["episode"], "Selected checkpoint differs from recorded validation selection")
            for selection in ("selected", "final"):
                snap.file(_relative(snap, directory, state[selection+"_policy"]), state[selection+"_policy_sha256"])
            if label.startswith("scratch"):
                snap.file(_relative(snap, directory, state["initial_policy"]), state["initial_policy_sha256"])
            for name in EVALUATION_CODE:
                if name in state["code"]:
                    snap.file(name, state["code"][name])
            _require(by_episode[0]["actor_sha256"] == state["initial_fingerprints"]["actor"] and
                     by_episode[2000]["actor_sha256"] == state["final_fingerprints"]["actor"], "Initial/final actor provenance differs")
            inv.runs.append({"label": label, "directory": directory, "state": state, "validations": validations})
            inv.resolved = cfg
        except (OSError, ValueError, KeyError, TypeError) as error:
            inv.errors.append(f"{label}: {error}")
    try:
        proof = snap.json(inv.cp_base/"protocol.json")
        _require(proof["protocol"] == cp and proof["dataset"]["selection_sha256"] == cp["selection_sha256"],
                 "Prepared CP protocol/data differs")
        ordered = sorted(selected, key=lambda i: (selected[i]["n_jobs"], i))
        matrix = [{"index": 2*i+j, "instance_id": identifier, "n_jobs": selected[identifier]["n_jobs"], "objective": objective}
                  for i, identifier in enumerate(ordered) for j, objective in enumerate(("LEX", "J"))]
        _require(snap.json(inv.cp_base/"matrix.json") == matrix, "CP matrix differs")
        for name in EVALUATION_CODE:
            if name in proof["code"]:
                snap.file(name, proof["code"][name])
    except (OSError, ValueError, KeyError, TypeError) as error:
        inv.errors.append(f"CP preparation: {error}")
        matrix = []
    for task in matrix:
        try:
            directory = inv.cp_base/f"tasks/{task['index']:03d}_{task['objective']}"
            result = snap.json(directory/"result.json")
            _require(result["task"] == task and result["status"] in TERMINAL_CP, "CP task identity/status is incomplete")
            _require(not result.get("test_scenarios_opened", False), "CP task reports reserved-test access")
            _require(result["identity"]["protocol_sha256"] == digest(proof) and result["identity"]["task"] == task,
                     "CP result belongs to another preparation/task")
            snap.file(inv.cp_base/f"banks/{task['instance_id']}.json", result["identity"]["bank_sha256"])
            incumbent = None
            if result["best_incumbent"]:
                path = _relative(snap, inv.cp_base, result["best_incumbent"])
                _require(path.is_relative_to(snap.path(directory)), "Incumbent belongs to another task")
                incumbent = snap.json(path, result["best_incumbent_sha256"])
            _require(result["status"] != "complete" or incumbent is not None, "Completed CP task has no incumbent")
            inv.tasks.append({"task": task, "result": result, "incumbent": incumbent, "directory": directory})
        except (OSError, ValueError, KeyError, TypeError) as error:
            inv.errors.append(f"CP task {task['index']}: {error}")
    if inv.resolved:
        try:
            snap.file(inv.resolved["checkpoint"])
            from_code = {name: value for name, value in inv.runs[0]["state"]["code"].items() if name.startswith("rl/") or
                         name.rsplit("/", 1)[-1] in ("calibration.py", "banks.py", "learning.py", "replay.py", "rewards.py", "trainer.py")}
            identity = {"config_sha256": scratch["source_config_sha256"], "dataset_sha256": scratch["source_selection_sha256"], "code": from_code}
            inv.calibration = snap.json(inv.coaml_base/"calibration"/digest(identity)[:12]/"constants.json", calibration_hash)
            _require(inv.calibration["identity"] == identity and inv.calibration["production_ready"], "Calibration identity/readiness differs")
        except (OSError, ValueError, KeyError, TypeError) as error:
            inv.errors.append(f"Calibration/checkpoint: {error}")
    return inv
