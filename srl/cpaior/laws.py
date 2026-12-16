"""Generator-private, integer-valued CPAIOR duration laws."""

from fractions import Fraction
import json
from math import floor, log1p, sqrt
from pathlib import Path

import numpy as np

from rl.duration_samplers import derive_seed
from srl.cpaior.cohort import _publish_json
from srl.cpaior.protocol import fingerprint
from srl.duration_law_comparison.laws import GROUPS, uniform as historical_uniform

HISTOGRAM_DRAWS = 1_000_000
PMF_VERSION = "cpaior-pmf-v1"
WEIGHTS = (2, 5, 3)


def allocate_classes(n_jobs, seed):
    """Use exact largest remainders, with ties in GROUPS order."""
    quotas = [divmod(n_jobs * weight, 10) for weight in WEIGHTS]
    counts = [whole for whole, _ in quotas]
    for index in sorted(range(len(counts)), key=lambda i: (-quotas[i][1], i))[:n_jobs - sum(counts)]:
        counts[index] += 1
    order = np.random.default_rng(seed).permutation(n_jobs)
    classes = [None] * (n_jobs + 2)
    offset = 0
    for (name, _, _), count in zip(GROUPS, counts):
        for job in order[offset:offset + count]:
            classes[int(job) + 1] = name
        offset += count
    return classes


def _continuous_parameters(family, mean, cv):
    variance_ratio = cv ** 2
    if family == "lognormal":
        variance = log1p(variance_ratio)
        return {"log_mean": float(np.log(mean)) - variance / 2, "log_sigma": sqrt(variance)}
    return {"shape": 1 / variance_ratio, "scale": mean * variance_ratio}


def _validate_pmf(record):
    support = np.asarray(record["support"])
    masses = np.asarray(record["mass"], dtype=np.float64)
    if (support.ndim != 1 or not support.size or support.dtype.kind not in "iu" or support[0] < 0
            or np.any(support[1:] <= support[:-1]) or masses.shape != support.shape
            or not np.isfinite(masses).all() or np.any(masses <= 0)
            or not np.isclose(masses.sum(), 1, rtol=0, atol=1e-12)):
        raise ValueError("Invalid integer PMF")
    return support, masses


def _pmf(spec, support, masses, raw_mean, raw_cv, **details):
    record = {"spec": spec, "support": [int(value) for value in support],
              "mass": [float(value) for value in masses],
              "raw_mean": raw_mean, "raw_cv": raw_cv, **details}
    values, weights = _validate_pmf(record)
    mean = float(values @ weights)
    variance = float((values - mean) ** 2 @ weights)
    record.update(implemented_mean=mean, implemented_variance=variance,
                  implemented_cv=sqrt(variance) / mean if mean else 0.0)
    return record


class PmfCache:
    def __init__(self, root, master_seed):
        self.root = Path(root)
        self.master_seed = master_seed
        self.records = {}

    def get(self, family, mean, *, group=None, width=None):
        spec = {"version": PMF_VERSION, "family": family, "mean": mean}
        if width is not None:
            spec["half_width"] = width
        if group is not None:
            name, q, k = group
            cv = float((k - 1) / (1 + q * (k - 1))) * sqrt(float(q * (1 - q)))
            spec.update(reliability=name, q=float(q), multiplier=float(k), rounding="half-up-min-one")
        if family in ("lognormal", "gamma"):
            spec.update(parameters=_continuous_parameters(family, mean, cv), draws=HISTOGRAM_DRAWS,
                        numpy_version=np.__version__)
            spec["construction_seed"] = derive_seed(self.master_seed, "cpaior-histogram", fingerprint(spec))
        key = fingerprint(spec)
        if key not in self.records:
            path = self.root / f"{key}.json"
            if path.exists():
                record = json.loads(path.read_bytes())
                if record["spec"] != spec:
                    raise ValueError(f"PMF cache descriptor mismatch: {path}")
                _validate_pmf(record)
            else:
                record = self._build(spec, group)
                _publish_json(path, record)
            self.records[key] = record
        return key, self.records[key]

    @staticmethod
    def _build(spec, group):
        family, mean = spec["family"], spec["mean"]
        if family == "dummy":
            return _pmf(spec, [0], [1.0], 0, 0)
        if family == "uniform":
            width = spec["half_width"]
            support = np.arange(mean - width, mean + width + 1)
            return _pmf(spec, support, np.full(len(support), 1 / len(support)), mean,
                        sqrt(width * (width + 1) / 3) / mean)
        _, q, k = group
        cv = float((k - 1) / (1 + q * (k - 1))) * sqrt(float(q * (1 - q)))
        if family == "two_point":
            low = Fraction(mean) / (1 + q * (k - 1))
            high = k * low
            rounded = [max(1, floor(value + Fraction(1, 2))) for value in (low, high)]
            masses = {}
            for duration, mass in zip(rounded, (1 - q, q)):
                masses[duration] = masses.get(duration, 0) + mass
            return _pmf(spec, masses.keys(), masses.values(), mean, cv, raw_support=[float(low), float(high)],
                        merged=len(masses) == 1, extension_ratio=rounded[1] / rounded[0])
        rng = np.random.default_rng(spec["construction_seed"])
        samples = getattr(rng, family)(*spec["parameters"].values(), size=spec["draws"])
        rounded = np.maximum(1, np.floor(samples + 0.5)).astype(np.int64)
        support, counts = np.unique(rounded, return_counts=True)
        return _pmf(spec, support, counts / spec["draws"], mean, cv)


def build_case_pmfs(case, means, classes, cache):
    """Return one cached PMF reference per job in project order."""
    rng = np.random.default_rng(case.seed_for("uniform-widths"))
    groups = {group[0]: group for group in GROUPS}
    keys = []
    for job, mean in enumerate(means):
        if mean == 0:
            key, _ = cache.get("dummy", 0)
        elif case.law_id == "uniform":
            law, parameters = historical_uniform(mean, {"name": "uniform", "a_min": 1, "a_max": 4}, rng)
            key, record = cache.get("uniform", mean, width=parameters["a_i"])
            if not np.array_equal(law.values, record["support"]):
                raise ValueError("Cached support disagrees with historical uniform law")
        else:
            key, _ = cache.get(case.law_id, mean, group=groups[classes[job]])
        keys.append(key)
    return keys
