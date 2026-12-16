"""Register a per-job PMF factory; all downstream stages remain law independent.

Factories accept (positive nominal integer, JSON settings, local Generator) and
return (DiscreteDistribution, JSON parameter metadata). Never use global RNGs.
"""

from math import ceil, isfinite
from fractions import Fraction

import numpy as np

from lib.distribution import DiscreteDistribution


FACTORIES = {}
GROUPED_BERNOULLI = "three_group_bernoulli"
TICKS_PER_UNIT = 10
GROUPS = (
    ("stable", Fraction(1, 10), Fraction(6, 5)),
    ("medium", Fraction(1, 5), Fraction(3, 2)),
    ("uncertain", Fraction(2, 5), Fraction(8, 5)),
)
GROUP_COUNTS = {30: (6, 15, 9), 60: (12, 30, 18)}


def assign_groups(n_productive, rng):
    counts = GROUP_COUNTS[n_productive]
    shuffled = rng.permutation(np.arange(1, n_productive + 1))
    groups = {}
    offset = 0
    for group, count in zip(GROUPS, counts):
        groups.update((int(job), group) for job in shuffled[offset:offset + count])
        offset += count
    return groups


def grouped_bernoulli(p, group):
    """Marginal PMF of a Bernoulli draw followed by stochastic rounding."""
    if p == 0:
        return DiscreteDistribution.set_uniform(0, 0), {"deterministic": True}
    name, q, k = group
    low = p / (1 - q + q*k)
    high = k*low
    masses = {}
    for duration, mass in ((low, 1 - q), (high, q)):
        scaled = TICKS_PER_UNIT*duration
        lower = scaled.numerator // scaled.denominator
        fraction = scaled - lower
        for tick, weight in ((lower, 1 - fraction), (lower + 1, fraction)):
            if weight:
                masses[tick] = masses.get(tick, 0) + mass*weight
    ticks = sorted(masses)
    pmf = DiscreteDistribution(np.array(ticks, dtype=np.int64),
                               np.array([float(masses[tick]) for tick in ticks]))
    return pmf, {"group": name, "q_i": float(q), "k": float(k),
                 "ideal_low": str(low), "ideal_high": str(high),
                 "rounded_pmf_ticks": {str(tick): str(masses[tick]) for tick in ticks}}


def register(name):
    def decorate(factory):
        if name in FACTORIES:
            raise ValueError(f"Duration law already registered: {name}")
        FACTORIES[name] = factory
        return factory
    return decorate


@register("uniform")
def uniform(p, settings, rng):
    if set(settings) != {"name", "a_min", "a_max"}:
        raise ValueError("Uniform requires name, a_min, a_max")
    low, high = settings["a_min"], settings["a_max"]
    if type(low) is not int or type(high) is not int or not 1 <= low <= high or low >= p:
        raise ValueError("Uniform requires 1 <= a_min <= a_max and a_min < p")
    a = int(rng.integers(low, min(high, p-1)+1))
    return DiscreteDistribution.set_uniform(p-a, p+a), {"a_i": a}


@register("bernoulli")
def bernoulli(p, settings, rng):
    if set(settings) != {"name", "q_min", "q_max", "disruption_multiplier", "rounding"}:
        raise ValueError("Bernoulli requires q_min, q_max, disruption_multiplier, rounding")
    low, high, multiplier = (settings[k] for k in ("q_min", "q_max", "disruption_multiplier"))
    if any(isinstance(v, bool) or not isinstance(v, (int, float)) or not isfinite(v)
           for v in (low, high, multiplier)) or not 0 <= low <= high <= 1 or multiplier < 1:
        raise ValueError("Require 0 <= q_min <= q_max <= 1 and finite multiplier >= 1")
    if settings["rounding"] not in ("ceil", "exact"):
        raise ValueError("Rounding must be ceil or exact")
    value = p * multiplier
    if not isfinite(value) or (settings["rounding"] == "exact" and value != int(value)):
        raise ValueError("Disrupted duration is not an exact integer")
    disrupted = ceil(value)
    q = float(rng.uniform(low, high))
    probabilities = {p: 1-q}
    probabilities[disrupted] = probabilities.get(disrupted, 0.) + q
    pairs = [(v, prob) for v, prob in sorted(probabilities.items()) if prob > 0]
    pmf = DiscreteDistribution(np.array([v for v, _ in pairs], dtype=np.int64),
                               np.array([prob for _, prob in pairs], dtype=np.float64))
    return pmf, {"q_i": q, "disrupted_duration": disrupted}


def make_law(p, settings, rng):
    if type(p) is not int or p < 0:
        raise ValueError("Nominal duration must be a nonnegative integer")
    name = settings.get("name")
    if name not in FACTORIES:
        raise ValueError(f"Unknown duration law: {name}")
    if p == 0:
        return DiscreteDistribution.set_uniform(0, 0), {"deterministic": True}
    pmf, parameters = FACTORIES[name](p, settings, rng)
    if (pmf.values.dtype.kind not in "iu" or (pmf.values < 0).any()
            or not np.isfinite(pmf.probs).all() or (pmf.probs < 0).any()
            or not np.isclose(pmf.probs.sum(), 1., rtol=0, atol=1e-12)):
        raise ValueError("Factory must return a normalized nonnegative integer PMF")
    return pmf, parameters
