"""Paired Monte Carlo analysis for the inference-only critic diagnostic."""

import csv
import io
import math

import numpy as np
from scipy.stats import t


def paired_interval(values, *, comparisons=1, looks=4, confidence=0.95):
    """Approximate simultaneous paired-t interval; correct for planned looks too."""
    values = np.asarray(values, dtype=np.float64)
    if values.ndim != 1 or len(values) < 2 or not np.isfinite(values).all():
        raise ValueError("Paired differences need at least two finite samples")
    mean = float(values.mean())
    se = float(values.std(ddof=1) / math.sqrt(len(values)))
    critical = float(t.ppf(1 - (1-confidence)/(2*max(1, comparisons)*looks), len(values)-1))
    return {"mean": mean, "se": se, "lower": mean-critical*se, "upper": mean+critical*se}


def softmax_diagnostics(candidates, draw_ids, temperature=0.01):
    """Draw ESS and matching ESS differ when identical matchings are repeated."""
    q = np.array([candidates[i]["critic_q"] for i in draw_ids], dtype=np.float64)
    logits = (q-q.max()) / temperature
    weights = np.exp(logits)
    weights /= weights.sum()
    mass = {}
    for i, w in zip(draw_ids, weights):
        mass[i] = mass.get(i, 0.0) + float(w)
    masses = np.array(list(mass.values()))

    def entropy(p):
        positive = p[p > 0]
        return float(-(positive*np.log(positive)).sum())

    return {"temperature": temperature, "q_spread": float(np.ptp(q)),
            "q_std": float(q.std()), "q_spread_over_temperature": float(np.ptp(q)/temperature),
            "draw_entropy": entropy(weights), "draw_ess": float(1/np.square(weights).sum()),
            "matching_entropy": entropy(masses), "matching_ess": float(1/np.square(masses).sum()),
            "matching_probability": {str(k): v for k, v in mass.items()}}


def analyze_state(state, losses, *, looks=4):
    """All losses are paired scenario-wise J samples, keyed by schedule hash.

    The confidence family includes the complete union of main/probe actions.
    Every look recomputes all decisions; no early resolved label is locked in.
    """
    candidates = state["candidates"]
    count = len(candidates)
    comparisons = max(1, count*(count-1)//2)
    samples = [losses[c["schedule_sha256"]] for c in candidates]
    n = len(samples[0])
    if any(len(x) != n for x in samples):
        raise ValueError("Candidate scenario banks must have identical lengths")
    pairs, intervals = [], {}
    for i in range(count):
        for j in range(i):
            ci = paired_interval(samples[i]-samples[j], comparisons=comparisons, looks=looks)
            exact = candidates[i]["schedule_sha256"] == candidates[j]["schedule_sha256"]
            resolved = not exact and (ci["lower"] > 0 or ci["upper"] < 0)
            dq = candidates[i]["critic_q"]-candidates[j]["critic_q"]
            credit = (0.5 if dq == 0 else float(dq*ci["mean"] < 0)) if resolved else None
            row = {"left": i, "right": j, "delta_j": ci["mean"], "paired_se": ci["se"],
                   "delta_j_lower": ci["lower"], "delta_j_upper": ci["upper"],
                   "delta_q_mc": -ci["mean"]/100,
                   "delta_q_mc_lower": -ci["upper"]/100, "delta_q_mc_upper": -ci["lower"]/100,
                   "critic_delta_q": dq, "exact_tie": exact, "resolved": resolved,
                   "correct_credit": credit, "critic_tie": dq == 0}
            pairs.append(row)
            intervals[i, j] = ci

    def difference(i, j):
        if i == j:
            return {"mean": 0., "se": 0., "lower": 0., "upper": 0.}
        if i > j:
            return intervals[i, j]
        ci = intervals[j, i]
        return {"mean": -ci["mean"], "se": ci["se"], "lower": -ci["upper"], "upper": -ci["lower"]}

    rows = []
    for i, (candidate, values) in enumerate(zip(candidates, samples)):
        ci = difference(i, 0)
        mean_j = float(values.mean())
        rows.append({**candidate, "n_scenarios": n, "mc_q": -mean_j/100,
                     "C": candidate["makespan"], "D": mean_j-candidate["makespan"], "J": mean_j,
                     "mc_q_se": float(values.std(ddof=1)/math.sqrt(n)/100),
                     "delta_default_j": ci["mean"], "delta_default_j_se": ci["se"],
                     "delta_default_j_lower": ci["lower"], "delta_default_j_upper": ci["upper"],
                     "supported_improvement": ci["upper"] < 0})

    banks = {}
    for label, draws in state["draw_ids"].items():
        ids = sorted(set([0, *draws]))
        selected_pairs = [p for p in pairs if p["left"] in ids and p["right"] in ids]
        resolved = [p for p in selected_pairs if p["resolved"]]
        chosen = max(ids, key=lambda i: candidates[i]["critic_q"])
        best = min(ids, key=lambda i: rows[i]["J"])
        improvement = [difference(0, i) for i in ids]
        regret = [difference(chosen, i) for i in ids]
        q_top = [i for i in ids if candidates[i]["critic_q"] == candidates[chosen]["critic_q"]]
        unique_draws = len(set(draws))
        banks[label] = {
            "candidate_ids": ids, "n_draws": len(draws), "unique_perturbations": unique_draws,
            "distinct_alternatives": len(set(draws)-{0}), "default_reappearances": draws.count(0),
            "matching_cardinalities": [candidates[i]["cardinality"] for i in draws],
            "resolved_pairs": len(resolved), "unresolved_pairs": sum(not p["resolved"] and not p["exact_tie"] for p in selected_pairs),
            "exact_tie_pairs": sum(p["exact_tie"] for p in selected_pairs),
            "correct_pairs": sum(p["correct_credit"] for p in resolved),
            "reversed_pairs": sum(p["correct_credit"] == 0 for p in resolved),
            "critic_tie_pairs": sum(p["critic_tie"] for p in resolved),
            "pairwise_accuracy": sum(p["correct_credit"] for p in resolved)/len(resolved) if resolved else None,
            "critic_choice": chosen, "mc_best": best, "critic_top_ties": len(q_top),
            "regret_q": (rows[chosen]["J"]-rows[best]["J"])/100,
            "regret_q_lower": max(x["lower"] for x in regret)/100,
            "regret_q_upper": max(x["upper"] for x in regret)/100,
            "regret_j": rows[chosen]["J"]-rows[best]["J"],
            "tied_top_regret_j_range": [min(rows[i]["J"]-rows[best]["J"] for i in q_top),
                                        max(rows[i]["J"]-rows[best]["J"] for i in q_top)],
            "improvement_j": rows[0]["J"]-rows[best]["J"],
            "improvement_j_lower": max(x["lower"] for x in improvement),
            "improvement_j_upper": max(x["upper"] for x in improvement),
            "supported_improvement": any(rows[i]["supported_improvement"] for i in ids),
            "distinct_q_spread": float(np.ptp([candidates[i]["critic_q"] for i in ids])),
            "softmax": softmax_diagnostics(candidates, draws),
        }
    return {"state_id": state["state_id"], "episode": state["episode"], "instance_id": state["instance_id"],
            "n_jobs": state["n_jobs"], "phase": state["phase"], "progress": state["progress"],
            "n_scenarios": n, "family_comparisons": comparisons, "planned_looks": looks,
            "confidence": 0.95, "candidates": rows, "pairs": pairs, "banks": banks,
            "needs_refinement": any(not p["resolved"] and not p["exact_tie"] for p in pairs)}


def summarize(states):
    groups = {}
    for state in states:
        for bank, metrics in state["banks"].items():
            for size in ("all", str(state["n_jobs"])):
                for phase in ("all", state["phase"]):
                    key = (state["episode"], bank, size, phase)
                    groups.setdefault(key, []).append((state, metrics))
    rows = []
    for (episode, bank, size, phase), items in sorted(groups.items()):
        metrics = [x[1] for x in items]
        resolved = sum(x["resolved_pairs"] for x in metrics)
        accuracies = [x["pairwise_accuracy"] for x in metrics if x["pairwise_accuracy"] is not None]
        rows.append({"episode": episode, "bank": bank, "n_jobs": size, "phase": phase,
                     "states": len(items), "projects": len({x[0]["instance_id"] for x in items}),
                     "resolved_pairs": resolved, "unresolved_pairs": sum(x["unresolved_pairs"] for x in metrics),
                     "exact_tie_pairs": sum(x["exact_tie_pairs"] for x in metrics),
                     "pooled_pairwise_accuracy": sum(x["correct_pairs"] for x in metrics)/resolved if resolved else None,
                     "mean_state_accuracy": float(np.mean(accuracies)) if accuracies else None,
                     "supported_improvement_states": sum(x["supported_improvement"] for x in metrics),
                     "supported_regret_states": sum(x["regret_q_lower"] > 0 for x in metrics),
                     "mean_improvement_j": float(np.mean([x["improvement_j"] for x in metrics])),
                     "mean_improvement_j_upper": float(np.mean([x["improvement_j_upper"] for x in metrics])),
                     "mean_regret_q": float(np.mean([x["regret_q"] for x in metrics])),
                     "mean_unique_perturbations": float(np.mean([x["unique_perturbations"] for x in metrics])),
                     "low_diversity_states": sum(x["unique_perturbations"] <= 3 for x in metrics),
                     "mean_default_frequency": float(np.mean([x["default_reappearances"]/x["n_draws"] for x in metrics])),
                     "mean_draw_entropy": float(np.mean([x["softmax"]["draw_entropy"] for x in metrics])),
                     "mean_draw_ess": float(np.mean([x["softmax"]["draw_ess"] for x in metrics])),
                     "mean_matching_ess": float(np.mean([x["softmax"]["matching_ess"] for x in metrics]))})
    return rows


def conclusion(states):
    main = [s["banks"]["sigma_0.1"] for s in states]
    useful = sum(m["supported_improvement"] for m in main)
    missed = sum(m["supported_improvement"] and m["regret_q_lower"] > 0 for m in main)
    reversed_useful = sum(m["supported_improvement"] and m["reversed_pairs"] > 0 for m in main)
    low = sum(m["unique_perturbations"] <= 3 for m in main)
    unresolved = sum(m["unresolved_pairs"] for m in main)
    probe_useful = sum(s["banks"].get("sigma_0.2", {}).get("supported_improvement", False) for s in states)
    findings = [f"Main bank: {useful}/{len(main)} states have supported improvements; "
                f"{missed} have supported positive critic-choice regret and {reversed_useful} have resolved reversals.",
                f"{low}/{len(main)} states have at most three unique perturbations; {unresolved} pairs remain unresolved.",
                f"Separate sigma=0.2 probe: {probe_useful} states have supported improvement."]
    if missed or reversed_useful:
        findings.append("H1 has evidence in the affected states: useful actions coexist with critic ordering errors. "
                        "Next: investigate Monte Carlo critic supervision or longer frozen-actor warmup.")
    if low:
        findings.append("Candidate exploration is limited in low-diversity states. Next: inspect score/noise scale "
                        "and compare the separate larger-noise probe before changing training.")
    if useful and not (missed or reversed_useful):
        findings.append("Useful alternatives were found without resolved ranking errors on those states. "
                        "Inspect unresolved comparisons first, then actor/FY updates, shared sampling, actor LR, "
                        "encoder freezing or imitation regularization.")
    if not useful:
        findings.append("No supported improvement was found in the main bank. This is conditional on the tested "
                        "neighborhood; use improvement upper bounds and unresolved counts before concluding H2. "
                        "If bounds remain wide, the diagnosis is inconclusive; otherwise inspect other neighborhoods, "
                        "alpha or buffer adaptation.")
    findings.append("Episode comparisons use matched projects/progress strata with different states and continuation "
                    "policies. They do not establish causal critic deterioration. The default is each saved actor, "
                    "not unchanged pretrained COAML. Do not launch the full 80/10/10 study before reviewing these results.")
    return findings


def csv_text(rows):
    if not rows:
        return ""
    output = io.StringIO(newline="")
    writer = csv.DictWriter(output, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    return output.getvalue()


def markdown_report(states, summary, *, smoke=False):
    lines = ["# Critic ranking diagnostic", "", "Validation-only smoke run; not scientific evidence." if smoke else
             "Conditional diagnostic on existing training topologies; no neural-network training.", "",
             "Intervals are approximate paired-t simultaneous 95% intervals per state, corrected across "
             "all pairs and planned looks. MC values are reference estimates, not exact Q values.", ""]
    lines.extend(f"- {item}" for item in conclusion(states))
    lines += ["", "## Checkpoint comparison", "",
              "| Episode | Bank | States | Resolved pairs | Unresolved | Accuracy | Mean I | Mean R_Q |",
              "|---|---|---:|---:|---:|---:|---:|---:|"]
    for row in summary:
        if row["n_jobs"] == row["phase"] == "all":
            accuracy = row["pooled_pairwise_accuracy"]
            lines.append(f"| {row['episode']} | {row['bank']} | {row['states']} | {row['resolved_pairs']} | "
                         f"{row['unresolved_pairs']} | {accuracy if accuracy is not None else 'unresolved'} | "
                         f"{row['mean_improvement_j']:.6g} | {row['mean_regret_q']:.6g} |")
    for state in states:
        lines += ["", f"## {state['state_id']}", "",
                  f"{state['n_jobs']} jobs, {state['phase']}, progress {state['progress']:.4f}, "
                  f"{state['n_scenarios']} paired scenarios. Rank below is by MC point estimate; unresolved pairs "
                  "do not establish a strict ordering. Candidate 0 is the original actor action.", "",
                  "| Candidate | Critic Q | MC Q | C | D | J | J − default J | Paired interval |",
                  "|---|---:|---:|---:|---:|---:|---:|---|"]
        for c in sorted(state["candidates"], key=lambda x: x["J"]):
            lines.append(f"| {c['candidate_id']} | {c['critic_q']:.7g} | {c['mc_q']:.7g} | {c['C']} | "
                         f"{c['D']:.6g} | {c['J']:.6g} | {c['delta_default_j']:.6g} | "
                         f"[{c['delta_default_j_lower']:.6g}, {c['delta_default_j_upper']:.6g}] |")
        for label, m in state["banks"].items():
            lines += ["", f"{label}: unique perturbations={m['unique_perturbations']}, "
                      f"default reappearances={m['default_reappearances']}/16, "
                      f"resolved/unresolved/exact pairs={m['resolved_pairs']}/{m['unresolved_pairs']}/{m['exact_tie_pairs']}; "
                      f"I={m['improvement_j']:.6g} [{m['improvement_j_lower']:.6g}, {m['improvement_j_upper']:.6g}], "
                      f"R_Q={m['regret_q']:.6g} [{m['regret_q_lower']:.6g}, {m['regret_q_upper']:.6g}]."]
    return "\n".join(lines)+"\n"


def scatter_html(states):
    from plotly import graph_objects as go
    from plotly.subplots import make_subplots

    figure = make_subplots(rows=1, cols=2, subplot_titles=("Raw Q", "Within-state centered Q"))
    for episode in sorted({s["episode"] for s in states}):
        for probe_only in (False, True):
            x, y, centered_x, centered_y, labels = [], [], [], [], []
            for state in states:
                if state["episode"] != episode:
                    continue
                main_ids = state["banks"]["sigma_0.1"]["candidate_ids"]
                origin = state["candidates"][0]
                for c in state["candidates"]:
                    if (c["candidate_id"] not in main_ids) != probe_only:
                        continue
                    x.append(c["critic_q"])
                    y.append(c["mc_q"])
                    centered_x.append(c["critic_q"]-origin["critic_q"])
                    centered_y.append(c["mc_q"]-origin["mc_q"])
                    labels.append(f"{state['state_id']} candidate {c['candidate_id']} ({state['n_jobs']} jobs)")
            name = f"Episode {episode}" + (" probe-only" if probe_only else " main")
            for col, xs, ys in ((1, x, y), (2, centered_x, centered_y)):
                figure.add_trace(go.Scatter(x=xs, y=ys, mode="markers", text=labels, name=name,
                                           legendgroup=name, showlegend=col == 1), row=1, col=col)
    figure.update_xaxes(title_text="Critic Q (centered relative to default on right)")
    figure.update_yaxes(title_text="Monte Carlo Q")
    figure.update_layout(title="Critic ranking: shared-scenario Monte Carlo references")
    return figure.to_html(include_plotlyjs=True, full_html=True, div_id="critic-ranking-scatter")
