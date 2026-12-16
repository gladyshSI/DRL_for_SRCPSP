"""Frozen comparison specification, data binding and atomic artifacts."""

from contextlib import contextmanager
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import re

from rl.graph_dataset import PROJECT_ROOT
from rl.baselines import scenario_fingerprint
from rl.duration_samplers import derive_seed
from rl.training_checkpoint import _atomic_new, _environment
from srl.large_scale_coaml.common import (
    Config, digest_json, file_hash, publish_json, implementations as shared_implementations,
)
from srl.large_scale_coaml.data import SelectedDataset


DEFAULT_CONFIG = "srl/configs/cplex_scratch_comparison/main.json"
NAMESPACE = Path("data/structured_rl/cplex_scratch_comparison")
REFERENCE = Path("srl/cplex_scratch_comparison/reference_model.txt")
OBJECTIVES = ("LEX", "J")


@dataclass(frozen=True)
class Protocol:
    name: str
    source_config: str
    source_config_sha256: str
    selection_sha256: str
    scratch_spec: str
    reference_sha256: str
    scenario_slots: int = 30
    validation_scenarios: int = 1024
    search_seconds: int = 7200
    seed: int = 0
    solver_workers: int = 2
    partition: str = "24CPUNodes"
    memory: str = "24G"
    execfile: str = "/apps/CPLEX_Studio2211/cpoptimizer/bin/x86-64_linux/cpoptimizer"

    def __post_init__(self):
        for name in ("scenario_slots", "validation_scenarios", "search_seconds", "seed", "solver_workers"):
            if type(getattr(self, name)) is not int:
                raise ValueError("Counts and seed must be integers")
        if not re.fullmatch(r"[A-Za-z0-9_-]+", self.name):
            raise ValueError("Use a plain comparison namespace")
        if (self.scenario_slots, self.validation_scenarios, self.search_seconds, self.seed,
                self.solver_workers, self.partition, self.memory) != (30, 1024, 7200, 0, 2, "24CPUNodes", "24G"):
            raise ValueError("This protocol fixes 30 slots, 7200s, seed0, 2 CPUs, 24G, 24CPUNodes")
        for name in ("source_config_sha256", "selection_sha256", "reference_sha256"):
            if not re.fullmatch(r"[a-f0-9]{64}", getattr(self, name)):
                raise ValueError("Pin SHA256 inputs")

    def to_dict(self):
        return asdict(self)

    @property
    def directory(self):
        return NAMESPACE/f"{self.name}_{digest_json(self.to_dict())[:12]}"


def load_protocol(path=DEFAULT_CONFIG):
    value = json.loads((PROJECT_ROOT/path).read_bytes())
    if value.pop("schema_version", None) != 1:
        raise ValueError("Expected comparison schema 1")
    return Protocol(**value)


def stamp():
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")


def implementations():
    return {**shared_implementations(), **{
        p.relative_to(PROJECT_ROOT).as_posix(): file_hash(p)
        for p in sorted((PROJECT_ROOT/"srl/cplex_scratch_comparison").glob("*"))
        if p.is_file() and p.suffix in (".py", ".txt")}}


def load_dataset(protocol):
    value = json.loads((PROJECT_ROOT/protocol.source_config).read_bytes())
    if value.pop("schema_version", None) != 1:
        raise ValueError("Source configuration schema differs")
    source = Config(**value)
    if source.sha256 != protocol.source_config_sha256:
        raise ValueError("Source training protocol changed")
    path = PROJECT_ROOT/source.directory/"dataset/selection.json"
    if not path.exists():
        raise FileNotFoundError(f"Use the existing cluster selection; do not regenerate: {path}")
    if file_hash(path) != protocol.selection_sha256:
        raise ValueError("Project selection differs")
    dataset = SelectedDataset(path)
    counts = {size: sum(dataset.rows[i]["n_jobs"] == size for i in dataset.validation_ids) for size in (32, 62)}
    if dataset.monitor_only or counts != {32: 32, 62: 32}:
        raise ValueError("Expected the original 64 validation projects")
    if file_hash(PROJECT_ROOT/REFERENCE) != protocol.reference_sha256:
        raise ValueError("Attached reference model changed")
    return source, dataset


def matrix(dataset):
    identifiers = sorted(dataset.validation_ids, key=lambda i: (dataset.rows[i]["n_jobs"], i))
    return [{"index": 2*k+o, "instance_id": identifier, "n_jobs": dataset.rows[identifier]["n_jobs"],
        "objective": objective} for k, identifier in enumerate(identifiers) for o, objective in enumerate(OBJECTIVES)]


def optimization_bank(observed, hidden, protocol):
    import numpy as np
    draw = derive_seed(protocol.seed, "cp-scratch-optimization", observed.instance_id)
    random = hidden.sample_execution(protocol.scenario_slots-1, stream="reward", draw_index=draw)
    nominal = np.array([j.get_duration() for j in observed.problem.jobs], dtype=np.int64)
    durations = np.vstack([nominal, random])
    return {"instance_id": observed.instance_id, "graph_fingerprint": observed.graph_fingerprint,
        "n_jobs": observed.problem.n_jobs, "n_workers": observed.problem.n_workers,
        "scenario_slots": protocol.scenario_slots, "stochastic_scenarios": protocol.scenario_slots-1,
        "source": "hidden_true_duration_generator", "scenario_stream": "reward", "draw_index": draw,
        "scenario_seed": derive_seed(dict(hidden.stream_seeds)["reward"], "execution-bank", draw),
        "distribution_configuration": hidden.provenance["configuration"],
        "durations": durations.tolist(), "duration_bank_sha256": scenario_fingerprint(durations)}


def prepare(protocol, dataset, directory=None):
    directory = Path(directory) if directory else PROJECT_ROOT/protocol.directory
    proof = {"protocol": protocol.to_dict(), "dataset": dataset.metadata(),
        "reference_sha256": file_hash(PROJECT_ROOT/REFERENCE), "code": implementations(),
        "test_scenarios_opened": False}
    publish_json(directory/"protocol.json", proof)
    tasks = matrix(dataset)
    publish_json(directory/"matrix.json", tasks)
    for identifier in sorted(dataset.validation_ids):
        observed, hidden = dataset.load(identifier, role="validation")
        publish_json(directory/f"banks/{identifier}.json", optimization_bank(observed, hidden, protocol))
    return proof, tasks


def verify_prepared(protocol, dataset):
    base = PROJECT_ROOT/protocol.directory
    proof = json.loads((base/"protocol.json").read_bytes())
    if (proof["protocol"] != protocol.to_dict() or proof["dataset"] != dataset.metadata() or
            proof["code"] != implementations()):
        raise ValueError("Prepared comparison source/data/config identities changed")
    tasks = json.loads((base/"matrix.json").read_bytes())
    if tasks != matrix(dataset) or len(tasks) != 128:
        raise ValueError("Expected the fixed 128-task matrix")
    return base, proof, tasks


def runtime():
    import docplex
    return {**_environment(), "docplex": docplex.__version__, "slurm_job_id": os.getenv("SLURM_JOB_ID"),
        "slurm_array_task_id": os.getenv("SLURM_ARRAY_TASK_ID"), "partition": os.getenv("SLURM_JOB_PARTITION"),
        "cpus_per_task": os.getenv("SLURM_CPUS_PER_TASK"), "node": os.getenv("SLURMD_NODENAME"),
        "memory_per_node_MB": os.getenv("SLURM_MEM_PER_NODE")}


def finite(value):
    if isinstance(value, dict):
        return {str(k): finite(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [finite(v) for v in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


@contextmanager
def exclusive_lock(path, *, blocking=False):
    """OS-released lock, including after hard kills; no stale-lock deletion."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+b") as handle:
        handle.seek(0, 2)
        if not handle.tell():
            handle.write(b"0")
            handle.flush()
        handle.seek(0)
        if os.name == "nt":
            import msvcrt
            msvcrt.locking(handle.fileno(), msvcrt.LK_LOCK if blocking else msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(handle, fcntl.LOCK_EX if blocking else fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            yield
        finally:
            handle.seek(0)
            if os.name == "nt":
                msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(handle, fcntl.LOCK_UN)
