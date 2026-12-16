"""Prefix-only duration statistics and reproducible empirical banks."""

from collections import Counter
from dataclasses import dataclass
from math import sqrt

import numpy as np

from lib.distribution import DiscreteDistribution
from lib.graph import PrecedenceGraph
from lib.job import Job
from lib.problem import Problem
from srl.cpaior.protocol import ObservationPrefix, PublicProject, RevealedObservation, fingerprint, integer
from srl.cpaior.scoring import ExplicitBank, EMPIRICAL_PURPOSES


@dataclass(frozen=True)
class JobMarginal:
    support: tuple[int, ...]
    counts: tuple[int, ...]
    history_size: int

    @property
    def probabilities(self):
        return tuple(count / self.history_size for count in self.counts)

    @property
    def minimum(self):
        return self.support[0]

    @property
    def maximum(self):
        return self.support[-1]

    @property
    def mean(self):
        return sum(value * count for value, count in zip(self.support, self.counts)) / self.history_size

    @property
    def spread(self):
        mean = self.mean
        return sqrt(sum(count * (value - mean) ** 2 for value, count in
                        zip(self.support, self.counts)) / self.history_size)


class EmpiricalHistory:
    def __init__(self, project: PublicProject, prefix: ObservationPrefix):
        if prefix.project_hash != project.project_hash:
            raise ValueError("Prefix does not belong to the public project")
        self._project = project
        self._prefix = prefix
        self._counts = [Counter() for _ in range(project.n_jobs)]
        self._sums = [0] * project.n_jobs
        for row in prefix.rows:
            self._accumulate(project.duration_row(row))

    @classmethod
    def from_prefix(cls, project: PublicProject, prefix: ObservationPrefix):
        return cls(project, prefix)

    @property
    def prefix(self):
        return self._prefix

    @property
    def h(self):
        return self.prefix.h

    def _accumulate(self, row):
        for job, value in enumerate(row):
            self._counts[job][value] += 1
            self._sums[job] += value

    def advance(self, observation: RevealedObservation):
        prefix = self.prefix.reveal(observation)
        self._accumulate(observation.durations)
        self._prefix = prefix
        return prefix

    @property
    def marginals(self):
        marginals = []
        for counts in self._counts:
            values = tuple(sorted(counts))
            marginals.append(JobMarginal(values, tuple(counts[value] for value in values), self.h))
        return tuple(marginals)

    @property
    def nominal_durations(self):
        return tuple((2 * total + self.h) // (2 * self.h) for total in self._sums)

    def to_problem(self):
        jobs = [Job(job, nominal, DiscreteDistribution(np.asarray(marginal.support, dtype=np.int64),
                                                       np.asarray(marginal.probabilities)))
                for job, (nominal, marginal) in enumerate(zip(self.nominal_durations, self.marginals))]
        graph = PrecedenceGraph.set_from_edges_list(self._project.edges)
        return Problem(self._project.n_workers, self._project.n_jobs, graph, jobs)

    def sample_bank(self, *, seed, scenario_count, purpose="empirical_reward"):
        if purpose not in EMPIRICAL_PURPOSES:
            raise ValueError("An empirical prefix supplies only empirical banks")
        seed = integer(seed, "Empirical seed")
        count = integer(scenario_count, "Scenario count", 1)
        descriptors = [(entry.support, entry.counts) for entry in self.marginals]
        provenance = dict(purpose=purpose, source_id=self.prefix.prefix_id, seed=seed,
                          pmf_hash=fingerprint(descriptors))
        if self.h == 1:
            return ExplicitBank.from_rows(self._project, self.prefix.rows, repeat=count, **provenance)
        history = np.asarray(self.prefix.rows, dtype=np.int64)
        jobs = np.arange(1, self._project.n_jobs - 1)
        indices = np.random.default_rng(seed).integers(self.h, size=(count, len(jobs)))
        scenarios = np.zeros((count, self._project.n_jobs), dtype=np.int64)
        scenarios[:, jobs] = history[indices, jobs]
        return ExplicitBank.from_rows(self._project, scenarios, **provenance)
