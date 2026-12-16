"""Stage B protocol and immutable artifacts; deliberately outside old checkpoints."""

from dataclasses import asdict, dataclass
import io
import csv
import json
import os
from pathlib import Path
import sys
import tempfile

import torch

from rl.instance_dataset import _project_path
from rl.policy_comparison import file_sha256
from rl.training_checkpoint import _digest, _environment, _implementations, _tree
from srl import diagnose_critic_ranking as shared


VERSION = "stage-b-coaml-td3-vs-mc-v1"
DEFAULT_CONFIG = "srl/configs/stage_b/td3_vs_mc.json"
OUTPUT_ROOT = Path("data/structured_rl/stage_b")
PHASES = ("early", "middle", "late")
ARMS = ("TD3", "MC")


@dataclass(frozen=True)
class StageBConfig:
    source_experiment_config: str = "srl/configs/weighted_diagnosis/weighted_diagnosis_aligned_independent.json"
    checkpoint_path: str = "checkpoints/SimpleLinkValuePredictor_Coaml.pth"
    master_seed: int = 20261102
    critic_seed: int = 0
    learning_rate: float = 0.001
    max_grad_norm: float = 1.0
    polyak_rate: float = 0.005
    gamma: float = 1.0
    updates: int = 2000
    evaluate_every: int = 100
    batch_size: int = 16
    n_candidates: int = 16
    sigma: float = 0.1
    probe_sigma: float = 0.2
    probe_threshold: int = 3
    train_projects_per_size: int = 10
    heldout_projects_per_size: int = 6
    train_states_per_phase: int = 2
    heldout_states_per_phase: int = 1
    train_scenarios: int = 512
    reference_looks: tuple = (512, 1024, 2048, 4096)
    bootstrap_replicates: int = 10000
    nested_bootstrap_replicates: int = 2000
    buffer_threshold: float = 0.5
    torch_threads: int = 4
    interop_threads: int = 1
    job_counts: tuple = (32, 62)
    device: str = "cpu"

    def __post_init__(self):
        object.__setattr__(self, "job_counts", tuple(self.job_counts))
        object.__setattr__(self, "reference_looks", tuple(self.reference_looks))
        # This is a controlled diagnostic, not a configurable hyperparameter search.
        fixed = {"learning_rate": .001, "max_grad_norm": 1., "polyak_rate": .005,
                 "gamma": 1., "updates": 2000, "evaluate_every": 100, "batch_size": 16,
                 "n_candidates": 16, "sigma": .1, "probe_sigma": .2, "probe_threshold": 3,
                 "train_projects_per_size": 10, "heldout_projects_per_size": 6,
                 "train_states_per_phase": 2, "heldout_states_per_phase": 1,
                 "train_scenarios": 512, "reference_looks": (512, 1024, 2048, 4096),
                 "buffer_threshold": .5, "job_counts": (32, 62), "device": "cpu"}
        for name, expected in fixed.items():
            value = getattr(self, name)
            if isinstance(value, bool) or value != expected:
                raise ValueError(f"Stage B protocol requires {name}={expected!r}")
        for name in ("master_seed", "critic_seed", "bootstrap_replicates", "nested_bootstrap_replicates",
                     "torch_threads", "interop_threads"):
            value = getattr(self, name)
            if type(value) is not int or value < (0 if name.endswith("seed") else 1) or value >= 2**63:
                raise ValueError(f"Invalid {name}")
        for name in ("source_experiment_config", "checkpoint_path"):
            if not isinstance(getattr(self, name), str) or not getattr(self, name):
                raise ValueError(f"Invalid {name}")

    def to_dict(self):
        return json.loads(shared.canonical(asdict(self)))

    @property
    def sha256(self):
        return shared.digest_json(self.to_dict())

    def settings(self, smoke=False):
        return {"smoke": smoke, "projects_per_size": {"train": 1, "heldout": 1} if smoke else
                {"train": self.train_projects_per_size, "heldout": self.heldout_projects_per_size},
                "phases": ["middle"] if smoke else list(PHASES),
                "states_per_phase": {"train": 1, "heldout": 1} if smoke else
                {"train": self.train_states_per_phase, "heldout": self.heldout_states_per_phase},
                "n_candidates": 4 if smoke else self.n_candidates,
                "train_scenarios": 32 if smoke else self.train_scenarios,
                "reference_looks": [32] if smoke else list(self.reference_looks),
                "updates": 20 if smoke else self.updates,
                "evaluate_every": 10 if smoke else self.evaluate_every,
                "batch_size": 4 if smoke else self.batch_size,
                "bootstrap_replicates": 100 if smoke else self.bootstrap_replicates,
                "nested_bootstrap_replicates": 50 if smoke else self.nested_bootstrap_replicates,
                "probe_training": False, "forced_fraction": .5, "objective": {"kind": "weighted_sum", "alpha": 1., "reward_scale": 100.}}


def load_config(path, root):
    value = json.loads(_project_path(path, root).read_bytes())
    if not isinstance(value, dict) or value.pop("schema_version", None) != 1:
        raise ValueError("Expected Stage B configuration schema 1")
    try:
        return StageBConfig(**value)
    except TypeError as error:
        raise ValueError(f"Invalid Stage B configuration: {error}") from error


def implementations():
    root = Path(__file__).resolve().parents[1]
    names = ("srl/stage_b_common.py", "srl/stage_b_data.py", "srl/stage_b_fitting.py",
             "srl/stage_b_reporting.py", "srl/stage_b_critic_diagnostic.py",
             "srl/cluster/stage_b_critics_srl.sh")
    return {**_implementations(), **{name: file_sha256(root/name) for name in names},
            **shared.implementations()}


def run_path(path, root):
    result = _project_path(path, root)
    if not result.is_relative_to(root/OUTPUT_ROOT) or result == root/OUTPUT_ROOT:
        raise ValueError(f"Use a separate run directory below {OUTPUT_ROOT.as_posix()}")
    return result


def save_tensors(path, payload):
    payload = _tree(payload)
    path = Path(path)
    if path.exists():
        if _digest(read_tensors(path)) != _digest(payload):
            raise ValueError(f"Existing tensor artifact differs: {path}")
        return
    value = {"version": VERSION, "sha256": _digest(payload), "payload": payload}
    output = io.BytesIO()
    torch.save(value, output)
    shared.publish(path, output.getvalue())


def read_tensors(path):
    value = torch.load(path, map_location="cpu", weights_only=True)
    if value["version"] != VERSION or value["sha256"] != _digest(value["payload"]):
        raise ValueError(f"Stage B tensor artifact integrity/version mismatch: {path}")
    return value["payload"]


def file_index(directory):
    return {p.relative_to(directory).as_posix(): file_sha256(p)
            for p in sorted(directory.rglob("*")) if p.is_file() and p.name not in ("artifact_index.json", ".running")}


def verify_index(directory):
    value = shared.read_artifact(directory/"artifact_index.json")
    for name, checksum in value["files"].items():
        path = (directory/name).resolve()
        if not path.is_relative_to(directory.resolve()) or file_sha256(path) != checksum:
            raise ValueError(f"Stage B indexed artifact changed: {name}")
    return value


def save_csv(path, rows):
    """Stream large tables and atomically publish without replacing old results."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix=".csv_", dir=path.parent)
    try:
        with os.fdopen(descriptor, "w", newline="", encoding="utf-8") as handle:
            writer = None
            for row in rows:
                if writer is None:
                    writer = csv.DictWriter(handle, fieldnames=list(row))
                    writer.writeheader()
                writer.writerow({k: json.dumps(v, separators=(",", ":")) if isinstance(v, (list, dict, tuple)) else v
                                 for k, v in row.items()})
            handle.flush()
            os.fsync(handle.fileno())
        try:
            os.link(temporary, path)
        except FileExistsError:
            if file_sha256(path) != file_sha256(temporary):
                raise ValueError(f"Existing CSV differs: {path}") from None
    finally:
        os.unlink(temporary)


def peak_rss_bytes():
    if os.name != "nt":
        import resource
        return int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)*(1 if sys.platform == "darwin" else 1024)
    import ctypes
    from ctypes import wintypes
    class Counters(ctypes.Structure):
        _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD)] + [
            (name, ctypes.c_size_t) for name in ("PeakWorkingSetSize", "WorkingSetSize", "QuotaPeakPagedPoolUsage",
            "QuotaPagedPoolUsage", "QuotaPeakNonPagedPoolUsage", "QuotaNonPagedPoolUsage", "PagefileUsage", "PeakPagefileUsage")]
    value = Counters()
    value.cb = ctypes.sizeof(value)
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.GetCurrentProcess.restype = wintypes.HANDLE
    psapi = ctypes.WinDLL("psapi", use_last_error=True)
    psapi.GetProcessMemoryInfo.argtypes = (wintypes.HANDLE, ctypes.POINTER(Counters), wintypes.DWORD)
    if not psapi.GetProcessMemoryInfo(kernel.GetCurrentProcess(), ctypes.byref(value), value.cb):
        raise OSError(ctypes.get_last_error(), "GetProcessMemoryInfo failed")
    return int(value.PeakWorkingSetSize)


def runtime():
    return {**_environment(), "peak_rss_bytes": peak_rss_bytes()}
