"""Hidden execution samplers, separate from actor-visible empirical PMFs."""

from dataclasses import dataclass
import hashlib
import json
from math import isfinite
from numbers import Integral

import numpy as np


def nonnegative_integer(value, name: str, minimum: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return int(value)


def derive_seed(master_seed: int, *labels) -> int:
    """Stable, independent named streams without Python's randomized hash()."""
    master_seed = nonnegative_integer(master_seed, "master_seed")
    payload = json.dumps([master_seed, *labels], separators=(",", ":"), ensure_ascii=True).encode()
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "big")


@dataclass(frozen=True)
class NormalExponentialSampler:
    """Nonnegative rounded normal-plus-exponential durations; no upper cap.

    Productive jobs: max(0, floor(p + sigma*Z + beta*(E-1) + 0.5)),
    sigma=sigma_ratio*p, beta=beta_ratio*p, Z~Normal(0,1), E~Exp(1).
    Source and sink retain their supplied deterministic nominal durations,
    including zero. Zero-nominal productive jobs also remain zero. This object
    belongs to the experiment/evaluator, never to the actor's Problem or graph.
    """

    nominal_durations: tuple[int, ...]
    sigma_ratio: float
    beta_ratio: float

    def __post_init__(self):
        nominal = tuple(nonnegative_integer(p, "nominal duration") for p in self.nominal_durations)
        if len(nominal) < 2:
            raise ValueError("Source and sink must be present (at least two jobs)")
        if max(nominal) > 2**53 - 1:
            raise ValueError("Nominal durations exceed exact float64 integer representation")
        for name, value in (("sigma_ratio", self.sigma_ratio), ("beta_ratio", self.beta_ratio)):
            if isinstance(value, bool) or not isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and nonnegative")
        if self.beta_ratio == 0:
            raise ValueError("beta_ratio must be positive for the exponential component")
        object.__setattr__(self, "nominal_durations", nominal)
        object.__setattr__(self, "sigma_ratio", float(self.sigma_ratio))
        object.__setattr__(self, "beta_ratio", float(self.beta_ratio))

    def sample(
        self, n_scenarios: int, *, seed: int | None = None, rng: np.random.Generator | None = None
    ) -> np.ndarray:
        count = nonnegative_integer(n_scenarios, "n_scenarios", minimum=1)
        if seed is not None and rng is not None:
            raise ValueError("Provide either seed or rng, not both")
        if seed is not None:
            seed = nonnegative_integer(seed, "seed")
        if rng is not None and not isinstance(rng, np.random.Generator):
            raise TypeError("rng must be a NumPy Generator")
        generator = np.random.default_rng(seed) if rng is None else rng
        nominal = np.asarray(self.nominal_durations[1:-1], dtype=np.float64)
        shape = (count, len(nominal))
        try:
            with np.errstate(over="raise", invalid="raise"):
                values = (nominal + self.sigma_ratio * nominal * generator.normal(size=shape)
                          + self.beta_ratio * nominal * (generator.exponential(size=shape) - 1.0))
                if not np.isfinite(values).all():
                    raise ValueError("Sampler produced nonfinite durations")
                rounded = np.maximum(0.0, np.floor(values + 0.5))
        except FloatingPointError as error:
            raise ValueError("Duration sampling overflowed float64") from error
        if (rounded >= float(2**63)).any():
            raise ValueError("Sampled durations exceed int64; no upper clipping is applied")
        result = np.empty((count, len(self.nominal_durations)), dtype=np.int64)
        result[:, 0] = self.nominal_durations[0]
        result[:, -1] = self.nominal_durations[-1]
        result[:, 1:-1] = rounded.astype(np.int64)
        return result

    def to_dict(self) -> dict:
        return {"family": "nonnegative-rounded-normal-plus-centered-exponential-v2",
                "nominal_durations": list(self.nominal_durations),
                "sigma_ratio": self.sigma_ratio, "beta_ratio": self.beta_ratio}

    @classmethod
    def from_dict(cls, data: dict):
        if data.get("family") != "nonnegative-rounded-normal-plus-centered-exponential-v2":
            raise ValueError("Unsupported hidden duration family")
        return cls(tuple(data["nominal_durations"]), data["sigma_ratio"], data["beta_ratio"])
