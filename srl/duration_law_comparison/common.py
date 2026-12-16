"""Configuration, immutable inputs and identities for the duration-law study."""

from dataclasses import asdict, dataclass, field
import hashlib
import json
import os
from pathlib import Path
import re
import tempfile

import numpy as np

from rl.graph_dataset import PROJECT_ROOT


DEFAULT_CONFIG = "srl/configs/duration_law_comparison/main.json"
NAMESPACE = Path("data/structured_rl/duration_law_comparison")
METHODS = ("frozen_COAML", "CP-LEX")


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def file_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_json(path):
    return json.loads(Path(path).read_bytes())


def project_path(root, name):
    root = Path(root).resolve()
    path = (root / name).resolve()
    if not path.is_relative_to(root):
        raise ValueError(f"Path escapes project: {name}")
    return path


def atomic_bytes(path, payload, *, immutable=True):
    """Publish complete files; immutable inputs may only be re-created identically.

    Callers own the experiment/case/report OS lock when replacing mutable outputs.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if immutable and path.exists():
        if path.read_bytes() != payload:
            raise FileExistsError(f"Immutable artifact differs: {path}")
        return path
    fd, temporary = tempfile.mkstemp(prefix=".publish-", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)
    return path


def write_json(path, value, *, immutable=True):
    return atomic_bytes(path, (json.dumps(value, sort_keys=True, indent=2, allow_nan=False)+"\n").encode(),
                        immutable=immutable)


@dataclass(frozen=True)
class Config:
    name: str = "uniform_bernoulli_60_v1"
    source_protocol: str = "srl/configs/cplex_scratch_comparison/main.json"
    checkpoint: str = "checkpoints/SimpleLinkValuePredictor_Coaml.pth"
    seed: int = 20261117
    instances_per_size: int = 30
    nominal_values: tuple = (6, 8, 10)
    laws: tuple = field(default_factory=lambda: (
        {"name": "uniform", "a_min": 1, "a_max": 4},
        {"name": "bernoulli", "q_min": .1, "q_max": .5,
         "disruption_multiplier": 1.5, "rounding": "ceil"}))
    calibration_samples: int = 64
    optimization_random_scenarios: int = 29
    evaluation_scenarios: int = 4096
    search_seconds: int = 7200
    solver_workers: int = 2
    partition: str = "24CPUNodes"
    memory: str = "24G"
    execfile: str = "/apps/CPLEX_Studio2211/cpoptimizer/bin/x86-64_linux/cpoptimizer"
    uniform_reference: str | None = None

    def __post_init__(self):
        if not re.fullmatch(r"[A-Za-z0-9_-]{1,80}", self.name):
            raise ValueError("Use a filename-safe experiment name")
        for key in ("seed", "instances_per_size", "calibration_samples", "optimization_random_scenarios",
                    "evaluation_scenarios", "search_seconds"):
            if type(getattr(self, key)) is not int or getattr(self, key) < (0 if key == "seed" else 1):
                raise ValueError(f"Invalid {key}")
        if self.instances_per_size > 32 or self.evaluation_scenarios < 2 or self.search_seconds > 7200:
            raise ValueError("At most 32 projects/size, at least 2 evaluation draws, at most 7200 search seconds")
        if (self.solver_workers, self.partition, self.memory) != (2, "24CPUNodes", "24G"):
            raise ValueError("Use 2 CPUs, 24G on 24CPUNodes")
        nominal = tuple(self.nominal_values)
        if not nominal or len(set(nominal)) != len(nominal) or any(type(p) is not int or p < 1 for p in nominal):
            raise ValueError("Distinct positive integer nominal values required")
        laws = tuple(json.loads(json.dumps(self.laws, allow_nan=False)))
        names = [law.get("name") for law in laws]
        if not laws or len(set(names)) != len(names):
            raise ValueError("Distinct distribution names required")
        from srl.duration_law_comparison.laws import GROUPED_BERNOULLI, make_law
        if self.uniform_reference is not None and (
            not isinstance(self.uniform_reference, str) or not self.uniform_reference
            or set(names) != {"uniform", GROUPED_BERNOULLI}
        ):
            raise ValueError("A uniform reference requires one uniform and one three-group Bernoulli law")
        for law in laws:
            if law["name"] == GROUPED_BERNOULLI:
                if self.uniform_reference is None or set(law) != {"name"}:
                    raise ValueError("The three-group Bernoulli law uses fixed settings and a uniform reference")
                continue
            for p in nominal:
                make_law(p, law, np.random.default_rng(0))
        object.__setattr__(self, "nominal_values", nominal)
        object.__setattr__(self, "laws", laws)

    def to_dict(self):
        value = asdict(self)
        if self.uniform_reference is None:
            value.pop("uniform_reference")
        return json.loads(json.dumps(value, allow_nan=False))

    @property
    def directory(self):
        return NAMESPACE / f"{self.name}_{digest(self.to_dict())[:12]}"

    @property
    def task_count(self):
        return 2 * self.instances_per_size * len(self.laws)


def load_config(path=DEFAULT_CONFIG, root=PROJECT_ROOT):
    value = read_json(project_path(root, path))
    if value.pop("schema_version", None) != 1:
        raise ValueError("Expected duration-law configuration schema 1")
    return Config(**value)


def implementations(root=PROJECT_ROOT):
    """Pin the imported project code as well as the new runner and shell scripts."""
    root = Path(root)
    folders = ("lib", "rl", "gnn_models", "experiments", "srl/large_scale_coaml",
               "srl/cplex_scratch_comparison", "srl/duration_law_comparison")
    paths = {p for folder in folders for p in (root / folder).glob("*.py")}
    paths.update(root / name for name in ("srl/__init__.py", "srl/construct_srl_schedule.py",
                 "srl/stage_b_common.py", "srl/cluster/duration_law_comparison.sh",
                 "srl/cluster/submit_duration_law_comparison.sh",
                 "srl/cplex_scratch_comparison/reference_model.txt",
                 "engines/link_value_train_coaml.py", "dataset_generators/occidata_to_schedule.py",
                 "srl/diagnose_critic_ranking.py"))
    return {p.relative_to(root).as_posix(): file_hash(p) for p in sorted(paths) if p.is_file()}


def allocation_guard():
    if os.getenv("SLURM_JOB_PARTITION") != "24CPUNodes" or os.getenv("SLURM_CPUS_PER_TASK") != "2":
        raise RuntimeError("Experiment execution requires 2 allocated CPUs on 24CPUNodes")
    if hasattr(os, "sched_getaffinity") and len(os.sched_getaffinity(0)) < 2:
        raise RuntimeError("Fewer than two CPUs in job affinity")


def cpu_runtime():
    import torch
    torch.set_num_threads(2)
    if torch.get_num_interop_threads() != 1:
        torch.set_num_interop_threads(1)
