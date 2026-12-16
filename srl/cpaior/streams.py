"""Prepare private physical streams and reproducible held-out bank recipes."""

import argparse
import hashlib
from io import BytesIO
import json
from pathlib import Path

import numpy as np

from srl.cpaior.cohort import _publish_bytes, _publish_json
from srl.cpaior.laws import PmfCache, _validate_pmf, allocate_classes, build_case_pmfs
from srl.cpaior.manifest import DEFAULT_MANIFEST, load_manifest
from srl.cpaior.protocol import ObservationPrefix, PublicProject, RevealedObservation, ScenarioBankRef
from srl.cpaior.protocol import fingerprint, integer

SAMPLER_VERSION = "pcg64-row-major-float64-v1"
CHUNK_ROWS = 4096


def _file_digest(data):
    return hashlib.sha256(data).hexdigest()


def _pmf_hash(keys, records):
    return fingerprint([keys, {key: records[key] for key in sorted(set(keys))}])


class DurationSampler:
    """Sample row ranges without consuming other streams or earlier rows."""

    def __init__(self, keys, records, seed):
        self.n_jobs = len(keys)
        self.seed = integer(seed, "Sampler seed")
        self.columns = []
        for job, key in enumerate(keys):
            support, mass = _validate_pmf(records[key])
            if job in (0, self.n_jobs - 1):
                if support.tolist() != [0]:
                    raise ValueError("Dummy jobs require zero-duration point masses")
                continue
            if support[0] <= 0:
                raise ValueError("Productive support must be positive")
            cdf = mass.cumsum()
            np.minimum(cdf, 1.0, out=cdf)
            cdf[-1] = 1.0
            self.columns.append((support, cdf))

    def iter_rows(self, start, stop, chunk_size=CHUNK_ROWS):
        start = integer(start, "First row")
        stop = integer(stop, "Exclusive last row", start)
        chunk_size = integer(chunk_size, "Chunk size", 1)
        bit_generator = np.random.PCG64(self.seed)
        # PCG64 consumes one raw word for each float64 uniform.
        bit_generator.advance(start * len(self.columns))
        rng = np.random.Generator(bit_generator)
        for offset in range(start, stop, chunk_size):
            count = min(stop - offset, chunk_size)
            uniforms = rng.random((count, len(self.columns)))
            rows = np.zeros((count, self.n_jobs), dtype=np.int64)
            for job, (support, cdf) in enumerate(self.columns, 1):
                rows[:, job] = support[np.searchsorted(cdf, uniforms[:, job - 1], side="right")]
            yield rows


def read_held_out_pmfs(recipe_path, pmf_root):
    """Read the exact cached PMFs without needing the sampler runtime."""
    recipe_path = Path(recipe_path)
    payload = recipe_path.read_bytes()
    recipe = json.loads(payload)
    if recipe["schema_version"] != 1:
        raise ValueError("Incompatible held-out bank recipe")
    keys = recipe["pmfs_by_job"]
    count, n_jobs = recipe["shape"]
    if n_jobs != len(keys):
        raise ValueError("Held-out bank shape disagrees with its PMFs")
    records = {}
    for key in set(keys):
        if not isinstance(key, str) or len(key) != 64 or any(c not in "0123456789abcdef" for c in key):
            raise ValueError("Invalid held-out PMF cache key")
        record = json.loads((Path(pmf_root) / f"{key}.json").read_bytes())
        if fingerprint(record["spec"]) != key:
            raise ValueError("PMF descriptor does not match its cache key")
        records[key] = record
    if recipe["pmf_hash"] != _pmf_hash(keys, records):
        raise ValueError("Held-out bank PMFs disagree with the recipe")
    ref = ScenarioBankRef(recipe["project_hash"], "held_out", recipe["case_id"], _file_digest(payload),
                          count, recipe_path.name, seed=recipe["seed"], pmf_hash=recipe["pmf_hash"])
    return recipe, ref, records


class HeldOutBank:
    """Private offline scorer input whose reference fingerprints the recipe."""

    def __init__(self, recipe_path, pmf_root):
        recipe, self.ref, records = read_held_out_pmfs(recipe_path, pmf_root)
        if recipe["sampler"] != SAMPLER_VERSION or recipe["numpy_version"] != np.__version__:
            raise ValueError("Incompatible held-out bank recipe")
        self._sampler = DurationSampler(recipe["pmfs_by_job"], records, self.ref.seed)

    def iter_rows(self, start=0, stop=None, chunk_size=CHUNK_ROWS):
        stop = self.ref.scenario_count if stop is None else stop
        if stop > self.ref.scenario_count:
            raise ValueError("Requested rows beyond the held-out bank")
        return self._sampler.iter_rows(start, stop, chunk_size)


class PhysicalStream:
    """Runner-side reader of the private physical observation file."""

    def __init__(self, project, series_path):
        series_path = Path(series_path)
        data = json.loads(series_path.read_bytes())
        if data["project_hash"] != project.project_hash or data["schema_version"] != 1:
            raise ValueError("Observation stream does not match the project")
        self._project = project
        self._series_id = data["series_id"]
        self.payload_hash = data["payload_hash"]
        payload = (series_path.parent / data["observations"]).read_bytes()
        if _file_digest(payload) != self.payload_hash:
            raise ValueError("Observation stream payload hash mismatch")
        self._rows = np.load(BytesIO(payload), allow_pickle=False)
        if self._rows.shape != (data["max_history"], project.n_jobs) or self._rows.dtype.kind not in "iu":
            raise ValueError("Observation stream must contain aligned integer duration rows")

    def observation(self, index):
        index = integer(index, "Observation index", 1)
        if index > len(self._rows):
            raise IndexError("Observation index exceeds the physical horizon")
        row = self._project.duration_row(self._rows[index - 1])
        return RevealedObservation(self._series_id, index, row)

    def initial_prefix(self):
        return ObservationPrefix.start(self._project, self.observation(1))


def _diagnostics(classes, keys, records):
    result = {}
    for quality in sorted(set(classes[1:-1])):
        rows = [records[key] for name, key in zip(classes, keys) if name == quality]
        result[quality] = {
            "jobs": len(rows),
            "merged_outcomes": sum(row.get("merged", False) for row in rows),
            "mean_of_implemented_means": sum(row["implemented_mean"] for row in rows) / len(rows),
            "mean_of_implemented_variances": sum(row["implemented_variance"] for row in rows) / len(rows),
            "mean_shift": sum(row["implemented_mean"] - row["raw_mean"] for row in rows) / len(rows),
            "jobs_with_mean_shift": sum(not np.isclose(row["implemented_mean"], row["raw_mean"], rtol=0, atol=1e-12)
                                       for row in rows),
        }
    return result


def prepare_streams(manifest, cohort_path, output, *, replicate=0, case_ids=()):
    replicate = integer(replicate, "Replicate")
    cohort_path = Path(cohort_path)
    cohort = json.loads(cohort_path.read_bytes())
    specs = {case.case_id: case for case in manifest.cases()}
    expected = {(case.case_id, case.graph.graph_id, case.law_id) for case in specs.values()}
    actual = {(row["case_id"], row["graph_id"], row["law_id"]) for row in cohort["cases"]}
    if (cohort["schema_version"] != 1 or cohort["split"] != manifest.split or actual != expected
            or len(cohort["cases"]) != len(expected)
            or cohort["checkpoints"] != list(manifest.checkpoints)
            or any(cohort[key] != getattr(manifest, key) for key in
                   ("max_history", "held_out_scenarios", "reward_scenarios"))):
        raise ValueError("Manifest and cohort index disagree")
    selected = set(case_ids) if case_ids else set(specs)
    if not selected <= specs.keys():
        raise ValueError(f"Unknown case IDs: {sorted(selected - specs.keys())}")
    graph_rows = {row["graph_id"]: row for row in cohort["graphs"]}
    if graph_rows.keys() != {spec.graph_id for spec in manifest.graphs()}:
        raise ValueError("Manifest and cohort graph inventory disagree")
    root = cohort_path.parent.parent
    output = Path(output)
    cache = PmfCache(output / "pmfs", manifest.seed)
    prepared = []
    for case_id in sorted(selected):
        case = specs[case_id]
        graph_id = case.graph.graph_id
        row = graph_rows[graph_id]
        project = PublicProject.from_dict(json.loads((root / row["public_path"]).read_bytes()))
        if (project.project_hash != row["project_hash"] or project.project_id != graph_id
                or project.productive_size != case.graph.productive_size
                or project.n_workers != case.graph.settings.n_workers):
            raise ValueError(f"Cohort project mismatch: {graph_id}")
        private = json.loads((root / row["private_path"]).read_bytes())
        if (private["project_hash"] != project.project_hash or private["graph_id"] != graph_id
                or private["split"] != manifest.split or private["settings"] != {
                    "n_workers": case.graph.settings.n_workers,
                    "start_n_node_range": list(case.graph.settings.start_n_node_range),
                    "end_n_node_range": list(case.graph.settings.end_n_node_range),
                }):
            raise ValueError(f"Private graph does not match the manifest: {graph_id}")
        means = project.duration_row(private["target_means"])
        class_seed = case.graph.seed_for("reliability-classes")
        classes = allocate_classes(project.productive_size, class_seed)
        keys = build_case_pmfs(case, means, classes, cache)
        pmf_hash = _pmf_hash(keys, cache.records)
        common = {"schema_version": 1, "case_id": case_id, "project_hash": project.project_hash,
                  "pmf_hash": pmf_hash, "sampler": SAMPLER_VERSION, "numpy_version": np.__version__}
        target = output / "cases" / case_id
        bank_seed = case.seed_for("held-out")
        _publish_json(target / "held-out.json", {**common, "seed": bank_seed, "pmfs_by_job": keys,
                                               "shape": [manifest.held_out_scenarios, project.n_jobs]})
        series_id = case.series_id(replicate)
        physical_seed = case.seed_for("physical", replicate)
        sampler = DurationSampler(keys, cache.records, physical_seed)
        observations = f"{series_id}.npy"
        payload = BytesIO()
        np.save(payload, np.concatenate(list(sampler.iter_rows(0, manifest.max_history))), allow_pickle=False)
        binary = payload.getvalue()
        _publish_bytes(target / observations, binary)
        series_path = target / f"{series_id}.json"
        _publish_json(series_path, {**common, "series_id": series_id, "replicate": replicate,
                                    "seed": physical_seed, "max_history": manifest.max_history,
                                    "observations": observations, "payload_hash": _file_digest(binary)})
        _publish_json(target / "case.json", {**common, "graph_id": graph_id, "law_id": case.law_id,
                                            "pmfs_by_job": keys, "classes": classes,
                                            "class_seed": class_seed, "held_out": "held-out.json",
                                            "uniform_width_seed": case.seed_for("uniform-widths")
                                            if case.law_id == "uniform" else None,
                                            "diagnostics": _diagnostics(classes, keys, cache.records)})
        prepared.append(series_path)
    return prepared


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--cohort", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="Private artifact directory")
    parser.add_argument("--case", action="append", default=[])
    parser.add_argument("--replicate", type=int, default=0)
    args = parser.parse_args(argv)
    for path in prepare_streams(load_manifest(args.manifest), args.cohort, args.output,
                                replicate=args.replicate, case_ids=args.case):
        print(path)


if __name__ == "__main__":
    main()
