"""Figures for the CPAIOR archive report."""

from collections import defaultdict
from itertools import cycle
from pathlib import Path
from statistics import mean

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.colors import TABLEAU_COLORS
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.ticker import NullLocator

from srl.cpaior.protocol import PlanSnapshot
from srl.cpaior.runner import FIXED, FROZEN, METHODS, read_json

LABELS = dict(zip(METHODS, ("Frozen COAML", "Assignment SRL", "Buffer PPO", "Joint SRL+PPO",
                           "CP-DET", "Full CP-LEX", "Fixed-order CP-LEX")))
COLORS = dict(zip(METHODS, ("#303744", "#0072B2", "#009E73", "#CC79A7", "#E69F00", "#D55E00", "#775B9B")))
LAW_LABELS = {"uniform": "Uniform", "two_point": "Two-point", "lognormal": "Lognormal", "gamma": "Gamma"}


def _figure(layout, dimensions):
    figure = Figure(figsize=dimensions, layout="constrained")
    FigureCanvasAgg(figure)
    axes = figure.subplots(*layout, squeeze=False)
    for axis in axes.flat:
        axis.spines[["top", "right"]].set_visible(False)
        axis.grid(axis="y", alpha=0.18, linewidth=0.7)
        axis.set_axisbelow(True)
    return figure, axes


def _save(figure, path, split):
    if split == "development":
        figure.supxlabel("Development fixture", fontsize=8, color="#646d79")
    figure.savefig(path)


def _empty(message):
    figure, axes = _figure((1, 1), (6.6, 1.5))
    axes[0, 0].set_axis_off()
    axes[0, 0].text(0.5, 0.5, message, ha="center", va="center", wrap=True, transform=axes[0, 0].transAxes)
    return figure


def _history_axis(axis, histories, *, reference=False):
    axis.set_xscale("log")
    ticks = ([0.78] if reference else []) + list(histories)
    axis.set_xticks(ticks, labels=(["Pre"] if reference else []) + [str(h) for h in histories])
    axis.xaxis.set_minor_locator(NullLocator())
    axis.set_xlim(0.67 if reference else 0.83, max(histories) * 1.18)
    axis.set_xlabel("Known physical executions, $h$")


def _interval(axis, x, points, color):
    values = np.asarray([row["estimate"] for row in points])
    errors = np.asarray([row.get("mc_se") if row.get("mc_se") is not None else np.nan for row in points])
    if np.any(np.isfinite(errors)):
        axis.fill_between(x, values - 1.96 * errors, values + 1.96 * errors, color=color, alpha=0.12, linewidth=0)
        axis.errorbar(x, values, yerr=1.96 * errors, color=color, fmt="none", elinewidth=0.7, alpha=0.5)


def _history_panels(axes, records, histories, title, *, legend=True):
    for axis, experiments in zip(axes, (("quality",), ("C", "next_plan"))):
        for method in METHODS:
            rows = sorted((row for row in records if row["experiment"] in experiments and row["contrast"] == method),
                          key=lambda row: row["history"])
            if not rows:
                continue
            x = [row["history"] for row in rows]
            y = [row["estimate"] for row in rows]
            axis.plot(x, y, marker="o", markersize=3, linewidth=1.2, color=COLORS[method], label=LABELS[method])
            _interval(axis, x, rows, COLORS[method])
        _history_axis(axis, histories, reference=(axis is axes[0]))
    reference = next((row for row in records if row["contrast"] == "frozen_reference_cost"), None)
    if reference:
        axes[0].scatter([0.78], [reference["estimate"]], marker="D", facecolors="white", edgecolors=COLORS[FROZEN],
                        zorder=4, label="Pre-training Frozen ($h=1$)")
        _interval(axes[0], [0.78], [reference], COLORS[FROZEN])
    axes[0].set_ylabel("External $J_*$")
    axes[0].set_title(title, loc="left")
    axes[1].axhline(0, color="#646d79", linewidth=0.7)
    axes[1].set_ylabel("Gain vs Frozen")
    if legend:
        axes[0].legend(fontsize=7, ncol=3, loc="best", frameon=False)


def _history(root, status, tables):
    stats = tables["cohort_statistics"]
    pooled = [row for row in stats if row["scope"] == "cohort"]
    histories = status["checkpoints"]
    if pooled:
        figure, axes = _figure((2, 1), (7, 5.2))
        graphs = sum(status["graphs_by_size"].values())
        scope = "Within-project mean across laws" if graphs == 1 else "Mean across graph–law cases"
        if not all(row["complete"] for row in pooled if row["experiment"] in ("quality", "C", "next_plan")):
            scope += " with available coverage"
        _history_panels(axes[:, 0], pooled, histories, scope)
    else:
        figure = _empty("Next-plan quality and paired gains await verified offline case scores.")
    _save(figure, root / "history.pdf", status["split"])
    with PdfPages(root / "history_by_law.pdf") as pdf:
        law_groups = defaultdict(list)
        for row in stats:
            if row["scope"] == "size_law":
                law_groups[row["productive_jobs"], row["law"]].append(row)
        if not law_groups:
            pdf.savefig(_empty("Law-specific histories await verified offline case scores."))
        for (size, law), rows in sorted(law_groups.items()):
            figure, axes = _figure((2, 1), (7, 5.2))
            case_count = max(row["cases"] for row in rows)
            title = f"{LAW_LABELS[law]} law, {size} productive jobs, {case_count} graph(s)"
            _history_panels(axes[:, 0], rows, histories, title)
            if status["split"] == "development":
                figure.supxlabel("Development fixture", fontsize=8)
            pdf.savefig(figure)


def _empirical(rows, histories):
    if not rows:
        return _empty("Empirical and external costs await verified plans and observation prefixes.")
    figure, axes = _figure((1, 2), (8, 3.4))
    scatter, gap = axes[0]
    low = min(min(row["external_cost"], row["empirical_cost"]) for row in rows)
    high = max(max(row["external_cost"], row["empirical_cost"]) for row in rows)
    scatter.plot([low, high], [low, high], color="#646d79", linewidth=0.8, linestyle="--")
    for method in METHODS:
        selected = [row for row in rows if row["method"] == method and row["kind"] != "reference"]
        scatter.scatter([row["empirical_cost"] for row in selected], [row["external_cost"] for row in selected],
                        s=8, color=COLORS[method], alpha=0.45, label=LABELS[method])
        gap.scatter([row["history"] for row in selected], [row["empirical_minus_external"] for row in selected],
                    s=8, color=COLORS[method], alpha=0.45)
    scatter.set(xlabel="Empirical $J$ on monitoring bank", ylabel="External $J_*$")
    gap.set_ylabel("Empirical $J$ minus external $J_*$")
    gap.axhline(0, color="#646d79", linewidth=0.8)
    _history_axis(gap, histories)
    scatter.legend(fontsize=6.5, frameon=False)
    return figure


def _deployment(rows):
    if not rows:
        return _empty("Deployment payoff awaits verified releases and realized outcomes.")
    figure, axes = _figure((2, 2), (8, 5))
    groups = defaultdict(list)
    for row in rows:
        groups[row["case_id"], row["method"], row["history"]].append(row)
    for axis, metric, title in zip(axes.flat, ("expected_gain", "realized_gain", "expected_cumulative_gain",
                                             "realized_cumulative_gain"),
                                 ("Expected gain", "Realized gain", "Expected cumulative gain",
                                  "Realized cumulative gain")):
        pooled = defaultdict(list)
        for (_, method, h), records in groups.items():
            pooled[method, h].append(mean(row[metric] for row in records))
        for method in METHODS[1:]:
            points = sorted((h, mean(values)) for (name, h), values in pooled.items() if name == method)
            axis.plot([h for h, _ in points], [value for _, value in points],
                      label=LABELS[method], color=COLORS[method], linewidth=1.15)
        axis.axhline(0, color="#646d79", linewidth=0.7)
        axis.set(title=title, xlabel="Deployment index", ylabel="Gain vs Frozen")
    axes[0, 0].legend(fontsize=6, ncol=2, frameon=False)
    return figure


def _downside(rows):
    rows = [row for row in rows if row["law"] is not None and row["expected_mean_harm_rate"] is not None]
    if not rows:
        return _empty("Law-specific harm and censored payback await verified deployments.")
    figure, axes = _figure((2, 1), (8, 5))
    groups = sorted({(row["productive_jobs"], row["law"]) for row in rows})
    x = np.arange(len(groups))
    width = 0.8 / (len(METHODS) - 1)
    for axis, kind in zip(axes[:, 0], ("expected", "realized")):
        for i, method in enumerate(METHODS[1:]):
            values = {(row["productive_jobs"], row["law"]): row[f"{kind}_mean_harm_rate"]
                      for row in rows if row["method"] == method}
            axis.bar(x - 0.4 + width * (i + 0.5), [values.get(group, np.nan) for group in groups],
                     width=width, color=COLORS[method], label=LABELS[method])
        axis.set_ylabel(f"{kind.title()} release harm rate")
        axis.set_ylim(0, 1.02)
        axis.set_xticks(x, [f"{size} · {LAW_LABELS[law]}" for size, law in groups], rotation=20)
    axes[0, 0].legend(fontsize=6.5, ncol=3, frameon=False)
    return figure


def _payback(rows):
    if not rows:
        return _empty("Sustained checkpoint gains and payback await paired case and deployment scores.")
    figure, axes = _figure((1, 3), (9.8, 3.5))
    panels = (("expected_payback", "expected_payback_censored", "deployment_count", "Expected payback"),
              ("realized_payback", "realized_payback_censored", "deployment_count", "Realized payback"),
              ("first_sustained_checkpoint", "sustained_censored", "last_checkpoint", "Sustained improvement"))
    for axis, (field, censored, horizon, title) in zip(axes[0], panels):
        for y, method in enumerate(METHODS[1:]):
            candidates = [row for row in rows if row["method"] == method and row[censored] is not None]
            reached = [row[field] for row in candidates if not row[censored]]
            pending = [row[horizon] for row in candidates if row[censored]]
            axis.scatter(reached, [y] * len(reached), s=19, alpha=0.65, color=COLORS[method],
                         label="Reached" if y == 0 else None)
            axis.scatter(pending, [y] * len(pending), s=28, marker=">", facecolors="none",
                         edgecolors=COLORS[method], label="Censored" if y == 0 else None)
        axis.set_yticks(range(len(METHODS) - 1), [LABELS[method] for method in METHODS[1:]], fontsize=7)
        axis.invert_yaxis()
        axis.set(title=title, xlabel="Checkpoint history" if horizon == "last_checkpoint" else "Deployment index")
    axes[0, 2].legend(fontsize=7, frameon=False)
    return figure


def _compute(rows, coverage, offline):
    figure, axes = _figure((1, 3), (10, 3.5))
    for i, method in enumerate(METHODS):
        selected = [row for row in rows if row["method"] == method]
        planning = sum(row["planning_seconds"] for row in selected)
        training = sum(row["training_seconds"] for row in selected)
        axes[0, 0].barh(i, planning, color="#0072B2", label="Planning" if i == 0 else None)
        axes[0, 0].barh(i, training, left=planning, color="#E69F00", label="Training" if i == 0 else None)
        axes[0, 1].barh(i - 0.2, sum(row["fallbacks"] for row in selected), height=0.35, color="#D55E00",
                       label="Fallback decisions" if i == 0 else None)
        axes[0, 1].barh(i + 0.2, sum(row["timeouts"] for row in selected), height=0.35, color="#775B9B",
                       label="Fresh timeouts" if i == 0 else None)
    for axis in axes[0, :2]:
        axis.set_yticks(range(len(METHODS)), [LABELS[method] for method in METHODS], fontsize=7)
        axis.legend(fontsize=7, frameon=False)
        axis.invert_yaxis()
    axes[0, 0].set_title("Compute (seconds)")
    axes[0, 0].set_xlabel(f'{sum(row["seconds"] for row in offline):.3g} s archived offline scoring')
    axes[0, 1].set_title("Solver outcomes")
    bins = ("verified", "partial", "missing", "invalid")
    axes[0, 2].bar(bins, [sum(row["status"] == state for row in coverage) for state in bins], color="#646d79")
    axes[0, 2].tick_params(axis="x", labelrotation=30, labelsize=8)
    axes[0, 2].set_title("Analysis coverage")
    axes[0, 2].set_ylabel("Reference and method cells")
    return figure


def _fixed_order(rows):
    selected = [row for row in rows if not row["carried_forward"]]
    if not selected:
        return _empty("The fixed-order experiment awaits the exact parent and its solver variants.")
    figure, axes = _figure((1, 2), (8.4, 3.2))
    differences, native = axes[0]
    for label, comparison, color, title in (
            ("reconstructed", "gain_vs_original", "#0072B2", "Reconstruction vs parent"),
            ("optimized", "gain_vs_original", "#009E73", "Relocation vs parent"),
            ("optimized", "gain_vs_reconstructed", "#D55E00", "Relocation vs reconstruction")):
        data = [row for row in selected if row["variant"] == label and comparison in row]
        differences.scatter([row["history"] for row in data], [row[comparison] for row in data],
                            color=color, s=14, alpha=0.7, label=title)
    differences.axhline(0, linewidth=0.7, color="#646d79")
    differences.set(xlabel="Fresh solve history", ylabel="External gain")
    differences.set_xscale("log")
    differences.legend(fontsize=7, frameon=False)
    matched = [row for row in selected if "native_lex_improved" in row]
    for improved in (False, True):
        data = [row for row in matched if row["native_lex_improved"] == improved]
        native.scatter([row["history"] for row in data], [row["gain_vs_reconstructed"] for row in data],
                       s=14, label="Improved native LEX" if improved else "Native LEX tied or worsened")
    native.axhline(0, linewidth=0.7, color="#646d79")
    native.set(xlabel="Fresh solve history", ylabel="External gain vs reconstruction")
    if matched:
        native.set_xscale("log")
        native.legend(fontsize=7, frameon=False)
    return figure


def _placement(rows):
    groups = defaultdict(dict)
    for row in rows:
        if not row["carried_forward"] and row["plan_hash"]:
            groups[row["case_id"], row["series_id"], row["learner_seed"], row["history"]][row["variant"]] = row
    for variants in groups.values():
        if not {"original", "reconstructed", "optimized"} <= variants.keys():
            continue
        parent = PlanSnapshot.from_dict(read_json(variants["original"]["plan_path"]))
        optimized = PlanSnapshot.from_dict(read_json(variants["optimized"]["plan_path"]))
        changed = [i for i, (a, b) in enumerate(zip(parent.buffers, optimized.buffers)) if a != b]
        if not changed:
            continue
        figure, axes = _figure((1, 1), (6.8, 1.8))
        axis = axes[0, 0]
        for y, plan in enumerate((parent, optimized)):
            axis.scatter([i for i, job in enumerate(changed) if plan.buffers[job]], [y] * sum(
                plan.buffers[job] for job in changed), color="#0072B2" if y == 0 else "#009E73", s=38)
        axis.set_yticks([0, 1], ["Frozen parent", "Relocation"])
        axis.set_xticks(range(len(changed)), [str(job) for job in changed], fontsize=7)
        axis.set_xlabel("Jobs whose buffer bit changed")
        axis.set_ylim(-0.5, 1.5)
        axis.set_title(f'{LAW_LABELS[variants["original"]["law"]]} case at history {variants["original"]["history"]}',
                       loc="left", fontsize=10)
        return figure
    return _empty("A verified buffer relocation example is unavailable.")


def _ranking(rows):
    if not rows:
        return _empty("The buffer-ranking diagnostic awaits its archived development pilot.")
    figure, axes = _figure((1, 2), (7.8, 3))
    left, right = axes[0]
    labels = []
    for index, row in enumerate(rows):
        labels.append(f'{row["fixture"]} {row["replicate"]}')
        errors = row["errors"][1:]
        left.scatter([index] * len(errors), errors, s=12, alpha=0.55, color="#0072B2")
        right.bar(index, row["selection_regret"], width=0.6, color="#009E73")
    left.axhline(0, color="#646d79", linewidth=0.7)
    left.set_ylabel("Paired difference estimation error")
    right.set_ylabel("Reference regret of selected placement")
    for axis in axes[0]:
        axis.set_xticks(range(len(labels)), labels, rotation=35, fontsize=7)
        axis.set_xlabel("Development bank replicate")
    return figure


def _episodes(root, rows, histories, split):
    episodes = defaultdict(lambda: defaultdict(list))
    for row in rows:
        key = row["case_id"], row["series_id"], row["learner_seed"], row["method"]
        episodes[key][row["history"]].append(row)
    colors = dict(zip(histories, cycle(TABLEAU_COLORS.values())))
    inventory = []
    for (case, series, seed, method), history_rows in episodes.items():
        figure, axes = _figure((1, 1), (6.4, 3.4))
        axis = axes[0, 0]
        for h in histories:
            selected = history_rows.get(h)
            if selected:
                axis.plot([row["episode"] for row in selected], [row["monitored_cost"] for row in selected],
                          color=colors[h], label=f"{h:,}", linewidth=0.9, marker="." if len(selected) == 1 else None)
        axis.set(xlabel="Episode within training session", ylabel="Monitored empirical $J$ (time units)",
                 title=f"{LABELS[method]} · {case} · seed {seed}")
        axis.legend(title="Known executions", ncol=5, fontsize=7, frameon=False)
        path = Path("episodes") / case / series / f"seed-{seed}" / f"{method}.pdf"
        (root / path).parent.mkdir(parents=True, exist_ok=True)
        _save(figure, root / path, split)
        inventory.append({"case_id": case, "series_id": series, "learner_seed": seed, "method": method,
                          "figure": path.as_posix(), "histories": list(history_rows)})
    return inventory


def _distance_history(streams, histories, checkpoints):
    figure, axes = _figure((1, 1), (7, 3.4))
    axis = axes[0, 0]
    for rows in streams.values():
        rows = sorted(rows, key=lambda row: row["history"])
        axis.plot([row["history"] for row in rows], [row["distance"] for row in rows],
                  linewidth=1.2, marker="o" if len(rows) == 1 else None,
                  label=f'Replicate {rows[0]["replicate"]}')
    for h in checkpoints:
        axis.axvline(h, color="#646d79", alpha=0.2, linewidth=0.7, zorder=0)
    axis.set_ylabel("Mean maximum probability gap")
    axis.set_ylim(0, 1.02)
    _history_axis(axis, histories)
    axis.legend(fontsize=8, frameon=False)
    return figure


def _distance_objective(rows, histories, checkpoints):
    figure, axes = _figure((1, 2), (10, 3.7))
    left, right = axes[0]
    right.sharey(left)
    right.tick_params(axis="y", labelleft=False)
    for axis, coordinate in ((left, "history"), (right, "distance")):
        for method in METHODS:
            points = sorted((row for row in rows if row["method"] == method and row["kind"] != "reference"),
                            key=lambda row: row["history"])
            if not points:
                continue
            color = COLORS[method]
            axis.plot([row[coordinate] for row in points], [row["external_cost"] for row in points],
                      color=color, linewidth=1.05, label=LABELS[method])
            marks = [row for row in points if row["history"] in checkpoints and row["kind"] != "prospective"]
            axis.scatter([row[coordinate] for row in marks], [row["external_cost"] for row in marks],
                         color=color, s=12, zorder=3)
            prospective = points[-1]
            if prospective["kind"] == "prospective":
                axis.scatter(prospective[coordinate], prospective["external_cost"],
                             color=color, marker="s", s=20, zorder=4)
        reference = next((row for row in rows if row["kind"] == "reference"), None)
        if reference:
            axis.scatter(0.78 if coordinate == "history" else reference["distance"], reference["external_cost"],
                         marker="D", facecolors="none", edgecolors=COLORS[FROZEN], s=48, zorder=5)
    _history_axis(left, histories, reference=True)
    left.set_ylabel("External $J_*$ (time units)")
    right.set_xlabel("Mean maximum probability gap")
    left.legend(fontsize=7, ncol=2, frameon=False)
    markers = [Line2D([], [], color=COLORS[FROZEN], linestyle="none", marker=marker, markersize=4, label=label,
                      markerfacecolor="none" if marker == "D" else COLORS[FROZEN])
               for marker, label in (("D", "Pre-training Frozen"), ("o", "Checkpoint"), ("s", "Prospective plan"))]
    right.legend(handles=markers, fontsize=7, frameon=False)
    return figure


def _distribution_figures(root, status, tables):
    histories = sorted(set(status["checkpoints"]) | {status["observations"]})
    checkpoints = set(status["checkpoints"])
    by_case = defaultdict(lambda: defaultdict(list))
    for row in tables["distribution_distance"]:
        by_case[row["case_id"]][row["series_id"]].append(row)
    by_series = defaultdict(list)
    for row in tables["objective_vs_distance"]:
        by_series[row["case_id"], row["series_id"], row["learner_seed"]].append(row)
    with PdfPages(root / "distribution_distance.pdf") as pdf:
        if not by_case:
            pdf.savefig(_empty("Distribution distances await locked observations and matching true PMFs via --streams."))
        for case, streams in by_case.items():
            row = next(iter(streams.values()))[0]
            figure = _distance_history(streams, histories, checkpoints)
            figure.suptitle(f'{LAW_LABELS[row["law"]]} law, {row["productive_jobs"]} jobs, {case}', fontsize=11)
            if status["split"] == "development":
                figure.supxlabel("Development fixture", fontsize=8)
            pdf.savefig(figure)
    with PdfPages(root / "objective_vs_distance.pdf") as pdf:
        if not by_series:
            pdf.savefig(_empty("Objective trajectories await matching distribution distances and held-out scores."))
        for (case, _, seed), rows in by_series.items():
            row = rows[0]
            figure = _distance_objective(rows, histories, checkpoints)
            figure.suptitle(f'{LAW_LABELS[row["law"]]} law, {case}, replicate {row["replicate"]}, seed {seed}',
                            fontsize=11)
            if status["split"] == "development":
                figure.supxlabel("Development fixture", fontsize=8)
            pdf.savefig(figure)


def plot(root, status, tables):
    _history(root, status, tables)
    _distribution_figures(root, status, tables)
    by_law = defaultdict(list)
    for row in tables["payoff"]:
        by_law[row["productive_jobs"], row["law"]].append(row)
    with PdfPages(root / "deployment_by_law.pdf") as pdf:
        if not by_law:
            pdf.savefig(_empty("Law-specific payoff awaits verified deployments."))
        for (size, law), rows in sorted(by_law.items()):
            figure = _deployment(rows)
            figure.suptitle(f"{LAW_LABELS[law]} law, {size} productive jobs", fontsize=11)
            if status["split"] == "development":
                figure.supxlabel("Development fixture", fontsize=8)
            pdf.savefig(figure)
    figures = {
        "empirical_external": _empirical(tables["empirical_external"], status["checkpoints"]),
        "deployment": _deployment(tables["payoff"]),
        "downside": _downside(tables["downside"]),
        "payback": _payback(tables["endpoints"]),
        "compute_coverage": _compute(tables["compute"], tables["coverage"], tables["offline_scores"]),
        "fixed_order": _fixed_order(tables["fixed_order"]),
        "buffer_placement": _placement(tables["fixed_order"]),
        "buffer_ranking": _ranking(tables["buffer_ranking"]),
    }
    for name, figure in figures.items():
        _save(figure, root / f"{name}.pdf", status["split"])
    return _episodes(root, tables["episodes"], status["checkpoints"], status["split"])
