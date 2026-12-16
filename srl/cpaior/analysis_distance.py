"""Compare revealed empirical duration marginals with archived generator PMFs."""

from collections import Counter, defaultdict
from math import fsum
from pathlib import Path

from srl.cpaior.analysis_archive import _require, locked_observations
from srl.cpaior.laws import _validate_pmf
from srl.cpaior.runner import FROZEN, read_json
from srl.cpaior.streams import read_held_out_pmfs

PREFIX_FIELDS = ("case_id", "graph_id", "law", "productive_jobs", "series_id", "replicate", "history", "prefix_id")
DISTANCE_FIELDS = (*PREFIX_FIELDS, "distance", "pmf_hash", "pmf_recipe_path", "observation_path")
SCORE_FIELDS = ("learner_seed", "method", "kind", "phase", "plan_hash", "plan_built_prefix_id",
                "external_cost", "external_bank_id", "planned_length", "time_unit", "offline_index_path")
OBJECTIVE_DISTANCE_FIELDS = (*DISTANCE_FIELDS, *SCORE_FIELDS)


def _maximum_gap(counts, pmf, h):
    true_support_gap = max(abs(counts.get(value, 0) / h - mass) for value, mass in pmf.items())
    observed_only_gap = max((count / h for value, count in counts.items() if value not in pmf), default=0.0)
    return max(true_support_gap, observed_only_gap)


def history_distances(duration_rows, pmfs, *, checkpoints=None):
    """Yield the mean maximum PMF gap after each productive-duration row."""
    counts = [Counter() for _ in pmfs]
    for h, row in enumerate(duration_rows, 1):
        for marginal, duration in zip(counts, row, strict=True):
            marginal[duration] += 1
        if checkpoints is None or h in checkpoints:
            yield fsum(_maximum_gap(marginal, pmf, h) for marginal, pmf in zip(counts, pmfs)) / len(counts)


def _timeline(entry, horizon):
    releases = [row for row in entry["links"] if row["method"] == FROZEN and row["kind"] != "reference"]
    expected = [(h, "deployment" if h < horizon else "prospective") for h in range(1, horizon + 1)]
    _require([(row["history"], row["kind"]) for row in releases] == expected,
             "Locked Frozen releases do not cover the observation histories")
    return [(row["prefix_id"], entry["files"][f'observations/{row["history"]}.json']) for row in releases]


def _check_physical_recipe(entries, path, bank, journals, horizon, *, required):
    if not required and not path.is_file():
        return
    recipe = read_json(path)
    task = entries[0]["task"]
    _require((recipe["schema_version"], recipe["case_id"], recipe["project_hash"], recipe["pmf_hash"],
              recipe["series_id"], recipe["replicate"], recipe["seed"], recipe["max_history"])
             == (1, task["case_id"], bank.project_hash, bank.pmf_hash, task["series_id"], task["replicate"],
                 journals.case.seed_for("physical", task["replicate"]), horizon),
             f"Physical stream and true PMF recipes disagree for {task['series_id']}")
    for entry in entries:
        run = read_json(Path(entry["journal"]) / "run.json")
        _require(run.get("physical_payload_hash") == recipe["payload_hash"],
                 f"Physical stream and locked observation provenance disagree for {task['series_id']}")


def read_case_distances(journals, streams_root, horizon, *, scoring_bank=None):
    case, project = journals.case, journals.project
    streams_root = Path(streams_root)
    case_root = streams_root / "cases" / case.case_id
    recipe_path = case_root / "held-out.json"
    recipe, bank, records = read_held_out_pmfs(recipe_path, streams_root / "pmfs")
    _require((bank.source_id, bank.project_hash, bank.scenario_count, bank.seed, recipe["shape"][1])
             == (case.case_id, project.project_hash, journals.scenario_count, case.seed_for("held-out"), project.n_jobs),
             "True PMF recipe disagrees with the locked project or case")
    _require(scoring_bank is None or bank.bank_id == scoring_bank.bank_id,
             "True PMF recipe disagrees with the archived scoring bank")
    validated = {key: _validate_pmf(record) for key, record in records.items()}
    marginals = [validated[key] for key in recipe["pmfs_by_job"]]
    _require(marginals[0][0].tolist() == marginals[-1][0].tolist() == [0]
             and all(support[0] > 0 for support, _ in marginals[1:-1]),
             "True PMFs have invalid productive or dummy durations")
    pmfs = [dict(zip(support.tolist(), mass.tolist())) for support, mass in marginals[1:-1]]

    streams = defaultdict(list)
    for entry in journals.entries:
        streams[entry["task"]["series_id"]].append(entry)
    for series_id, entries in streams.items():
        entry = entries[0]
        timeline = _timeline(entry, horizon)
        _require(all(_timeline(peer, horizon) == timeline for peer in entries[1:]),
                 f"Learner seeds disagree on the locked observations or prefixes for {series_id}")
        _check_physical_recipe(entries, case_root / f"{series_id}.json", bank, journals, horizon,
                               required=case.graph.split == "test" and scoring_bank is None)
        durations = (project.duration_row(row.durations)[1:-1] for row in locked_observations(entry, horizon))
        distances = history_distances(durations, pmfs)
        shared = {key: entry["task"][key] for key in ("case_id", "graph_id", "series_id", "replicate")}
        shared.update(law=case.law_id, productive_jobs=project.productive_size,
                      pmf_hash=bank.pmf_hash, pmf_recipe_path=str(recipe_path))
        for h, ((prefix_id, _), distance) in enumerate(zip(timeline, distances, strict=True), 1):
            yield {**shared, "history": h, "prefix_id": prefix_id, "distance": distance,
                   "observation_path": str(Path(entry["journal"]) / f"observations/{h}.json")}


def join_objective_distances(distances, scores):
    key_fields = ("case_id", "series_id", "history", "prefix_id")
    by_prefix = {tuple(row[key] for key in key_fields): row for row in distances}
    for score in scores:
        key = tuple(score[field] for field in key_fields)
        _require(key in by_prefix, "Archived objective has no matching observation prefix distance")
        yield {**by_prefix[key], **{field: score[field] for field in SCORE_FIELDS}}
