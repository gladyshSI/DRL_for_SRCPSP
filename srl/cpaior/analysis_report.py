"""Export the archive analysis and the results included by the manuscript."""

from collections import defaultdict
import csv
import json
from math import isfinite, sqrt
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory

from srl.cplex_scratch_comparison.common import exclusive_lock
from srl.cpaior.analysis_distance import DISTANCE_FIELDS, OBJECTIVE_DISTANCE_FIELDS
from srl.cpaior.analysis_plots import LABELS, LAW_LABELS, plot
from srl.cpaior.runner import CP_DET, CP_LEX, FIXED, METHODS

FIGURES = {
    "history.pdf": ("case_statistics", "cohort_statistics", "contrasts"),
    "history_by_law.pdf": ("case_statistics", "cohort_statistics"),
    "empirical_external.pdf": ("empirical_external",),
    "deployment.pdf": ("payoff", "endpoints"),
    "deployment_by_law.pdf": ("payoff", "endpoints"),
    "downside.pdf": ("downside", "endpoints"),
    "payback.pdf": ("endpoints", "payoff"),
    "compute_coverage.pdf": ("compute", "coverage", "offline_scores"),
    "fixed_order.pdf": ("fixed_order", "contrasts"),
    "buffer_placement.pdf": ("fixed_order",),
    "buffer_ranking.pdf": ("buffer_ranking", "pilot_coverage"),
    "distribution_distance.pdf": ("distribution_distance",),
    "objective_vs_distance.pdf": ("objective_vs_distance", "distribution_distance", "scores"),
}
CSV_FIELDS = {"distribution_distance": DISTANCE_FIELDS, "objective_vs_distance": OBJECTIVE_DISTANCE_FIELDS}


def _json_safe(value):
    if isinstance(value, float) and not isfinite(value):
        return str(value)
    if isinstance(value, dict):
        return {key: _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    return value


def _write_json(path, value):
    path.write_text(json.dumps(_json_safe(value), indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def _write_csv(path, rows, *, columns=None):
    if columns is None:
        columns = dict.fromkeys(key for row in rows for key in row if key != "row_id")
    fields = ["row_id", *columns]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: json.dumps(_json_safe(value), ensure_ascii=False)
                             if isinstance(value, (list, tuple, dict)) else value for key, value in row.items()})


def _fmt(value):
    return "--" if value is None else f"{value:.3g}"


def _tex_table(header, rows, align):
    return "\n".join([r"\begin{tabular}{" + align + "}", r"\toprule", " & ".join(header) + r" \\",
                      r"\midrule", *(" & ".join(row) + r" \\" for row in rows), r"\bottomrule", r"\end{tabular}"])


def _tex_macro(name, content):
    return "\\newcommand{\\" + name + "}{%\n" + content + "\n}\n"


def _claim(claims, label, table, rows, *, extra_tables=()):
    claims[label] = {"table": f"{table}.csv", "row_ids": [row["row_id"] for row in rows],
                     "supporting_tables": [f"{name}.csv" for name in extra_tables]}


def _tex_results(path, status, tables, claims):
    gates = "".join(("\\newif\\iffinalresults\n",
                     "\\finalresultstrue\n" if status["final_claims_ready"] else "\\finalresultsfalse\n"))
    if not status["final_claims_ready"]:
        path.write_text(gates, encoding="utf-8")
        return

    cohort = [row for row in tables["cohort_statistics"] if row["scope"] == "cohort"]
    primary, = [row for row in cohort if row["contrast"] == "primary_buffer_ppo"]
    methods = {row["method"]: row for row in tables["downside"] if row["productive_jobs"] is None}
    label = {"practically_beneficial": "practically beneficial",
             "practically_harmful": "practically harmful", "inconclusive": "inconclusive", "pending": "unresolved"}
    analysis = (f'The primary Buffer PPO gain was {_fmt(primary["estimate"])} time units '
                f'(paired Monte Carlo 95\\% interval {_fmt(primary["mc_low"])} to {_fmt(primary["mc_high"])}). '
                f'Against a practical margin of {_fmt(primary["practical_margin"])} time units, the result is '
                f'{label[primary["conclusion"]]}.')
    _claim(claims, "primary_buffer_gain", "cohort_statistics", [primary],
           extra_tables=("case_statistics", "contrasts", "scores", "offline_scores"))

    case_primary = [row for row in tables["case_statistics"] if row["contrast"] == "primary_buffer_ppo"]
    if len(case_primary) > 8:
        law_table = [row for row in tables["cohort_statistics"] if row["scope"] == "size_law"
                     and row["contrast"] == "primary_buffer_ppo"]
        grouping = "cohort_statistics"
    else:
        law_table, grouping = case_primary, "case_statistics"
    law_rows = [(str(row["productive_jobs"]), LAW_LABELS[row["law"]], _fmt(row["estimate"]),
                 _fmt(row.get("paired_mc_se", row.get("mc_se")))) for row in law_table]
    if len(law_rows) > 8:
        law_tex = r"The complete size-by-law primary comparison is available in the accompanying results table."
    else:
        law_tex = _tex_table(("Jobs", "Duration law", "Mean gain", "Paired MC SE"), law_rows, "@{}llrr@{}")
    _claim(claims, "primary_by_law", grouping, law_table, extra_tables=("case_statistics", "contrasts"))

    transfer_rows = [row for row in cohort if row["experiment"] == "A" and row["contrast"] != "frozen_reference_cost"]
    transfer = ("At the first physical observation, the headroom relative to the pre-training Frozen plan was "
                + " and ".join(f'{_fmt(row["estimate"])} for {LABELS[row["contrast"].removesuffix("_vs_reference")]}'
                               for row in transfer_rows) + " time units.")
    _claim(claims, "transfer_headroom", "cohort_statistics", transfer_rows,
           extra_tables=("case_statistics", "contrasts", "coverage"))

    checkpoints = status["checkpoints"]
    refresh_rows = [row for row in tables["contrasts"] if row["experiment"] == "B"]
    last_refresh = [row for row in refresh_rows if row["history"] == checkpoints[-1]]
    refresh = (f'At the last checkpoint, the gain from Frozen input refresh was '
               f'{_fmt(mean(row["estimate"] for row in last_refresh))} time units. '
               f'The contributions were {_fmt(mean(row["planned_length_effect"] for row in last_refresh))} '
               f'from planned length and {_fmt(mean(row["start_delay_effect"] for row in last_refresh))} from delay.')
    _claim(claims, "frozen_refresh", "contrasts", last_refresh, extra_tables=("scores", "case_statistics"))
    interactions = [row for row in cohort if row["experiment"] == "D" and row["contrast"] == "interaction"
                    and row["history"] in {checkpoints[0], checkpoints[-1]}]
    interaction = "The paired interaction was " + " and ".join(
        f'{_fmt(row["estimate"])} at $h={row["history"]}$' for row in interactions) + " time units."
    _claim(claims, "joint_interaction", "cohort_statistics", interactions, extra_tables=("case_statistics", "contrasts"))

    compute = defaultdict(list)
    for row in tables["compute"]:
        compute[row["method"]].append(row)
    payoff_table = []
    for method in METHODS[1:]:
        row, records = methods[method], compute[method]
        payback = row["expected_earliest_payback"]
        end = "cens." if payback is None else str(payback)
        if payback is not None and payback != row["expected_latest_payback"]:
            end += f'--{row["expected_latest_payback"]}'
        time = mean(result["planning_seconds"] + result["training_seconds"] for result in records)
        trials = "/" if method in (CP_DET, CP_LEX, FIXED) else ""
        native = (f'{sum(item["native_incumbents"] for item in records)}{trials}'
                  f'{sum(item["fresh"] for item in records)}') if trials else "--"
        payoff_table.append((LABELS[method], _fmt(row["expected_mean_first_gain"]), _fmt(row["expected_mean_total"]),
                             _fmt(row["realized_mean_total"]), end, str(row["expected_payback_censored_count"]),
                             _fmt(time), native))
    payoff_tex = _tex_table(("Method", "$G_1$", "Expected", "Realized", "Payback", "Cens.", "Sec.", "Native"),
                            payoff_table, "@{}lrrrrrrr@{}")
    _claim(claims, "deployment_comparison", "downside", list(methods.values()),
           extra_tables=("endpoints", "payoff", "compute", "coverage"))

    fixed = [row for row in tables["fixed_order"] if row["variant"] == "optimized" and not row["carried_forward"]]
    matched = [row for row in fixed if "native_lex_improved" in row]
    mismatch = sum(row["objective_mismatch"] for row in matched)
    fixed_result = (f'{len(matched)} of {len(fixed)} fresh relocation attempts had paired native incumbents. '
                    f'Native LEX improved while external cost worsened in {mismatch} of those comparisons.')
    _claim(claims, "buffer_relocation", "fixed_order", fixed, extra_tables=("contrasts", "offline_scores"))

    ranking = tables["buffer_ranking"]
    ranking_result = []
    for label, heading in (("small", "The exact small-graph diagnostic"),
                           ("large", "The larger development diagnostic")):
        rows = [row for row in ranking if row["fixture"] == label]
        if not rows:
            continue
        errors = [error for row in rows for error in row["errors"][1:]]
        resolved = sum(row["resolved_count"] for row in rows)
        signs = sum(row["sign_matches"] for row in rows)
        regret = mean(row["selection_regret"] for row in rows)
        rms_error = sqrt(mean(error ** 2 for error in errors)) if errors else None
        ranking_result.append(f"{heading} had paired RMS error {_fmt(rms_error)}, "
                              f"correct signs in {signs} of {resolved} resolved comparisons, "
                              f"and average selection regret {_fmt(regret)} time units.")
    _claim(claims, "buffer_ranking_diagnostic", "buffer_ranking", ranking, extra_tables=("pilot_coverage",))

    search = tables["one_plan_search"]
    search_names = {"fixed_policy": "Fixed-policy sampling", "direct": "Direct improvement", "ppo": "Buffer PPO"}
    search_rows = [(search_names[row["method"]], str(row["candidate_count"]), str(row["partial_scores"]),
                    _fmt(row["seconds"]), _fmt(row["selected_cost"])) for row in search]
    search_result = (r"\begin{center}\small" + _tex_table(
        ("Search method", "Complete", "Partial", "Sec.", "Selection cost"), search_rows, "@{}lrrrr@{}")
        + r"\end{center}") if search_rows else "The single-plan search evidence is unavailable."
    _claim(claims, "single_plan_search", "one_plan_search", search, extra_tables=("pilot_coverage",))

    mapping = {"CPAIORPrimaryResult": analysis, "CPAIORPrimaryByLaw": law_tex, "CPAIORTransferResult": transfer,
               "CPAIORInteractionResult": interaction, "CPAIORRefreshResult": refresh,
               "CPAIORDeploymentTable": payoff_tex, "CPAIORFixedResult": fixed_result,
               "CPAIORGResult": "\n\n".join(ranking_result) or "The buffer-ranking evidence is unavailable.",
               "CPAIORSearchResult": search_result}
    path.write_text(gates + "".join(_tex_macro(name, content) for name, content in mapping.items()), encoding="utf-8")


def _render(root, status, tables):
    for name, rows in tables.items():
        for i, row in enumerate(rows, 1):
            row["row_id"] = f"{name}-{i}"
        _write_csv(root / f"{name}.csv", rows, columns=CSV_FIELDS.get(name))
    plots = plot(root, status, tables)
    for i, row in enumerate(plots, 1):
        row["row_id"] = f"episode-plots-{i}"
    _write_csv(root / "episode_plots.csv", plots)
    summary_names = ("case_statistics", "cohort_statistics", "downside", "endpoints", "compute", "pilot_coverage")
    _write_json(root / "summary.json", {**status, **{name: tables[name] for name in summary_names}})
    claims = {}
    _tex_results(root / "results.tex", status, tables, claims)
    _write_json(root / "claims.json", {
        "final_claims_ready": status["final_claims_ready"], "split": status["split"],
        "manifest_hash": status["manifest_hash"], "protocol_lock": status["protocol_path"],
        "protocol_sha256": status["protocol_sha256"], "deployment_lock": status["deployment_path"],
        "deployment_sha256": status["deployment_sha256"], "offline_root": status["offline_root"],
        "claims": claims, "figures": {path: [f"{table}.csv" for table in names] for path, names in FIGURES.items()},
        "episode_figures": {"inventory": "episode_plots.csv", "data": "episodes.csv"},
        "case_coverage": status["cases"],
        "pilot_artifacts": {stage: {key: item[key] for key in ("path", "sha256", "locked")}
                            for stage, item in status["pilot_reports"].items()},
    })


def render(output, status, tables):
    root = Path(output)
    root.mkdir(parents=True, exist_ok=True)
    with exclusive_lock(root / ".writer.lock"):
        with TemporaryDirectory(prefix=".report-", dir=root) as temporary:
            stage = Path(temporary)
            _render(stage, status, tables)
            files = [path for path in stage.rglob("*") if path.is_file()]
            # Publish the manuscript fragment and its claim register after their inputs.
            for path in sorted(files, key=lambda item: item.name in ("claims.json", "results.tex")):
                destination = root / path.relative_to(stage)
                destination.parent.mkdir(parents=True, exist_ok=True)
                path.replace(destination)
