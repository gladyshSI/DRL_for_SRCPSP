"""Empirical policy observations and independent hidden execution sources."""

from copy import deepcopy
from dataclasses import dataclass, field
import hashlib
import json
from pathlib import Path

import numpy as np

from lib.distribution import DiscreteDistribution
from lib.job import Job
from lib.problem import Problem
from rl.duration_samplers import NormalExponentialSampler, derive_seed, nonnegative_integer
from rl.graph_dataset import PROJECT_ROOT, PrecedenceSpec, load_manifest_graph


OBSERVATION_VERSION = "empirical-calibration-v2"
DEFAULT_WORKERS_BY_SIZE = {32: 4, 62: 5, 122: 8, 202: 12, 402: 15}
VALIDATION_PROFILE = (0.2, 0.3)
TEST_PROFILE = (0.3, 0.5)
TRAIN_PROFILES = tuple((s, b) for s in (0.1, 0.2, 0.3) for b in (0.1, 0.3, 0.5)
                       if (s, b) not in (VALIDATION_PROFILE, TEST_PROFILE))
PROFILES_BY_SPLIT = {"train": TRAIN_PROFILES, "validation": (VALIDATION_PROFILE,), "test": (TEST_PROFILE,)}
STREAM_NAMES = ("nominal", "profile", "calibration", "reward", "validation", "test")


@dataclass(frozen=True)
class ObservableInstance:
    """Policy-safe data only: no latent family, parameters, or execution seeds."""

    instance_id: str
    graph_fingerprint: str
    split: str
    _problem: Problem = field(repr=False, compare=False)
    _calibration: np.ndarray = field(repr=False, compare=False)

    def __post_init__(self):
        object.__setattr__(self, "_problem", deepcopy(self._problem))
        samples = self._calibration.copy()
        samples.flags.writeable = False
        object.__setattr__(self, "_calibration", samples)

    @property
    def problem(self) -> Problem:
        """Independent empirical Problem to pass to models and SchedulingEnv."""
        return deepcopy(self._problem)

    @property
    def calibration_samples(self) -> np.ndarray:
        return self._calibration.copy()

    def to_dict(self) -> dict:
        problem = self._problem.to_dict()
        problem["graph"]["edges"] = sorted(problem["graph"]["edges"])
        for job in problem["jobs"]:
            job["distribution"] = {str(value): probability for value, probability in job["distribution"].items()}
        return {"observation_version": OBSERVATION_VERSION, "instance_id": self.instance_id,
                "graph_fingerprint": self.graph_fingerprint, "split": self.split,
                "calibration_size": int(self._calibration.shape[0]), "problem": problem}


@dataclass(frozen=True)
class HiddenScenarioSource:
    """Runner-only latent law and reproducible execution streams."""

    instance_id: str
    sampler: NormalExponentialSampler
    stream_seeds: tuple[tuple[str, int], ...]
    provenance: dict = field(repr=False, compare=False)

    def sample_execution(self, n_scenarios: int = 64, *, stream: str = "reward", draw_index: int = 0) -> np.ndarray:
        if stream not in ("reward", "validation", "test"):
            raise ValueError("Execution stream must be reward, validation, or test")
        index = nonnegative_integer(draw_index, "draw_index")
        seed = derive_seed(dict(self.stream_seeds)[stream], "execution-bank", index)
        return self.sampler.sample(n_scenarios, seed=seed)

    def to_dict(self) -> dict:
        return {"instance_id": self.instance_id, "sampler": self.sampler.to_dict(),
                "stream_seeds": dict(self.stream_seeds), "provenance": deepcopy(self.provenance)}


def _empirical_observation(instance_id, spec: PrecedenceSpec, split, nominal, workers, calibration):
    if calibration.dtype != np.int64 or calibration.ndim != 2 or calibration.shape[1] != spec.n_jobs:
        raise ValueError("Calibration must be an int64 [K, n_jobs] array")
    if calibration.shape[0] < 1 or (calibration < 0).any():
        raise ValueError("Calibration requires nonnegative durations and at least one observation")
    if not (calibration[:, [0, -1]] == np.asarray(nominal)[[0, -1]]).all():
        raise ValueError("Calibration source and sink must retain their nominal durations")
    jobs = []
    for j, duration in enumerate(nominal):
        values, counts = np.unique(calibration[:, j], return_counts=True)
        empirical = DiscreteDistribution(values, counts.astype(np.float64) / calibration.shape[0])
        jobs.append(Job(j, int(duration), empirical))
    problem = Problem(workers, spec.n_jobs, spec.to_graph(), jobs)
    return ObservableInstance(instance_id, spec.fingerprint, split, problem, calibration)


def build_stochastic_instance(
    graph_record: dict,
    n_workers: int,
    *,
    seed: int = 20261019,
    calibration_size: int = 64,
    nominal_range: tuple[int, int] = (5, 10),
    dummy_durations: tuple[int, int] = (0, 0),
    variant_index: int = 0,
    profile: tuple[float, float] | None = None,
    project_root: str | Path = PROJECT_ROOT,
) -> tuple[ObservableInstance, HiddenScenarioSource]:
    """Attach durations to an approved graph, inheriting its existing split.

    Worker variants share nominal/profile/calibration seeds. True execution
    scenarios never enter the empirical Problem. Held-out profile pairs cannot
    be requested in the training split. Source/sink are deterministic at
    dummy_durations; zero nominal and realized durations are supported.
    """
    workers = nonnegative_integer(n_workers, "n_workers", minimum=1)
    seed = nonnegative_integer(seed, "seed")
    count = nonnegative_integer(calibration_size, "calibration_size", minimum=1)
    variant = nonnegative_integer(variant_index, "variant_index")
    if len(nominal_range) != 2:
        raise ValueError("nominal_range must contain two bounds")
    low, high = (nonnegative_integer(p, "nominal bound") for p in nominal_range)
    if low > high or high > 2**53 - 1:
        raise ValueError("Invalid nominal duration range")
    if len(dummy_durations) != 2:
        raise ValueError("dummy_durations must contain source and sink durations")
    dummies = tuple(nonnegative_integer(p, "dummy duration") for p in dummy_durations)
    if max(dummies) > 2**53 - 1:
        raise ValueError("Dummy durations exceed exact float64 integer representation")
    split = graph_record.get("split")
    if split not in PROFILES_BY_SPLIT:
        raise ValueError("Graph record must already belong to train, validation, or test")
    spec = load_manifest_graph(graph_record, project_root=project_root)
    streams = {name: derive_seed(seed, spec.fingerprint, variant, name) for name in STREAM_NAMES}
    profiles = PROFILES_BY_SPLIT[split]
    if profile is None:
        profile = profiles[int(np.random.default_rng(streams["profile"]).integers(len(profiles)))]
    profile = tuple(profile)
    if profile not in profiles:
        raise ValueError(f"Profile {profile} is not allowed in the {split} split")
    nominal = np.zeros(spec.n_jobs, dtype=np.int64)
    nominal[0], nominal[-1] = dummies
    nominal[1:-1] = np.random.default_rng(streams["nominal"]).integers(low, high + 1, size=spec.n_jobs - 2)
    sampler = NormalExponentialSampler(tuple(int(p) for p in nominal), *profile)
    configuration = {"observation_version": OBSERVATION_VERSION, "seed": seed, "variant_index": variant,
                     "calibration_size": count, "nominal_range": [low, high],
                     "dummy_durations": list(dummies), "n_workers": workers,
                     "graph_fingerprint": spec.fingerprint, "split": split, "profile": list(profile)}
    instance_id = hashlib.sha256(json.dumps(configuration, sort_keys=True).encode()).hexdigest()
    calibration = sampler.sample(count, seed=streams["calibration"])
    observed = _empirical_observation(instance_id, spec, split, nominal, workers, calibration)
    hidden = HiddenScenarioSource(instance_id, sampler, tuple(streams.items()),
                                  {"configuration": configuration, "graph_record": deepcopy(graph_record)})
    return observed, hidden


def restore_stochastic_instance(
    observed_data: dict, calibration: np.ndarray, hidden_data: dict, *, project_root: str | Path = PROJECT_ROOT
) -> tuple[ObservableInstance, HiddenScenarioSource]:
    """Rebuild from recorded seeds and verify calibration/proxy/latent metadata."""
    provenance = hidden_data["provenance"]
    config = provenance["configuration"]
    if config.get("observation_version") != OBSERVATION_VERSION:
        raise ValueError("Unsupported stochastic instance observation version")
    observed, source = build_stochastic_instance(
        provenance["graph_record"], config["n_workers"], seed=config["seed"],
        calibration_size=config["calibration_size"], nominal_range=tuple(config["nominal_range"]),
        dummy_durations=tuple(config["dummy_durations"]),
        variant_index=config["variant_index"], profile=tuple(config["profile"]), project_root=project_root,
    )
    # Compare JSON-normalized data because JSON turns tuples into lists.
    canonical = lambda data: json.dumps(data, sort_keys=True, separators=(",", ":"))
    if canonical(observed.to_dict()) != canonical(observed_data) or canonical(source.to_dict()) != canonical(hidden_data):
        raise ValueError("Stored stochastic instance metadata does not match its provenance")
    if not np.array_equal(observed.calibration_samples, calibration) or calibration.dtype != np.int64:
        raise ValueError("Stored calibration does not match its independent seeded stream")
    return observed, source
