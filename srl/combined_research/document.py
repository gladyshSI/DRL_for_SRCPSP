"""Render the entire evidence dossier as standalone Markdown and inline CSV."""

from collections import Counter, defaultdict
import csv
import io
import json

from .inputs import digest


def _cell(value):
    if value is None:
        return ""
    if isinstance(value, (dict, list, tuple)):
        return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return value


def csv_block(rows, columns=None):
    if not rows:
        return "No recorded rows.\n"
    columns = columns or sorted({k for row in rows for k in row})
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=columns, lineterminator="\n")
    writer.writeheader()
    for row in rows:
        writer.writerow({k: _cell(row.get(k)) for k in columns})
    return "```csv\n"+stream.getvalue()+"```\n"


def json_block(value):
    return "```json\n"+json.dumps(value, sort_keys=True, indent=2, allow_nan=False)+"\n```\n"


def table(rows, columns):
    def display(value):
        if value is None:
            return "N/A"
        if isinstance(value, float):
            return f"{value:.6g}"
        return str(value).replace("|", "\\|").replace("\n", " ")
    return "\n".join(["| "+" | ".join(columns)+" |", "|"+"---|"*len(columns),
        *["| "+" | ".join(display(row.get(k)) for k in columns)+" |" for row in rows]])+"\n"


def provenance_tables(snapshot):
    explicit, progress = [], defaultdict(dict)
    for name, sha in sorted(snapshot.hashes.items()):
        if "/progress/" in name:
            progress[name.split("/progress/")[0]][name] = sha
        else:
            explicit.append({"artifact": name, "sha256": sha})
    groups = [{"trial_directory": name, "raw_progress_files": len(files), "manifest_sha256": digest(files)}
              for name, files in sorted(progress.items())]
    return explicit, groups


def render(inv, evaluated, statistics, training, solver, identity):
    cfg = inv.resolved
    explicit, progress = provenance_tables(inv.snapshot)
    codes = {}
    run_metadata = []
    for row in training["run_metadata"]:
        row = dict(row)
        code = row.pop("code")
        code_id = digest(code)
        codes[code_id] = code
        run_metadata.append({**row, "training_code_identity": code_id})
    coverage = Counter(row["status"] for row in solver)
    summary = [r for r in statistics["performance"] if r["size"] == "all" and
               ("seed_mean" in r["method"] or not r["method"].startswith("post_"))]
    cp_configuration = {k: v for k, v in inv.configs[2].items() if k != "schema_version"}
    selection_counts = Counter((r["split"], r["n_jobs"]) for r in inv.selection["records"])
    profile_counts = Counter((r["split"], r["n_jobs"], json.dumps(r.get("distribution_configuration"), sort_keys=True))
                             for r in inv.selection["records"])
    profiles = [{"split": split, "n_jobs": size, "distribution_configuration": json.loads(profile), "projects": count}
                for (split, size, profile), count in sorted(profile_counts.items())]
    # Do not duplicate large raw calibration arrays; their identities and dimensions remain explicit.
    calibration = {k: v for k, v in inv.calibration.items() if k not in
                   ("gradient_measurements", "training_bank_ids", "training_spreads")}
    calibration.update(recorded_gradient_measurements=len(inv.calibration.get("gradient_measurements", [])),
                       recorded_training_banks=len(inv.calibration.get("training_bank_ids", [])))
    observed = {"training_runs": len(inv.runs), "COAML_runs": sum(r["label"].startswith("post") for r in inv.runs),
        "scratch_runs": 1, "CP_tasks": len(solver), "CP_task_status_counts": dict(coverage),
        "post_training_runs_selected_at_episode_0": sum(r["state"]["best"]["episode"] == 0 for r in inv.runs if r["label"].startswith("post")),
        "post_training_final_J_above_own_initial": sum(r["final_minus_initial_J"] > 1e-10 for r in training["learning"] if r["run"].startswith("post")),
        "unified_replay_rows_with_J_discrepancy_above_1e_9": sum(abs(r["unified_minus_saved_J"]) > 1e-9 for r in evaluated["discrepancies"])}
    lines = ["# COAML adaptation to new duration distributions: combined experimental evidence", "",
        "This is an evidence-only dossier, not an automatic diagnosis or a claim that an algorithm works or fails. "
        "It contains the experiment definitions and numerical evidence needed for independent interpretation. "
        "All tables and data dictionaries are embedded; no linked chart, repository, or companion file is needed to read the evidence.", "",
        "## 1. Research questions and evidence boundaries", "",
        "1. How does SRL post-training change the initial COAML policy under the new duration distributions?\n"
        "2. How good is frozen initial COAML compared with the two independently optimized CP baselines?\n"
        "3. What differs between post-trained D/seed 0 and scratch D/seed 0 in absolute performance, changes from initialization, and learning diagnostics?", "",
        "The four-arm study has three seeds per arm. Scratch has only D/seed 0. A direct initialization comparison is therefore "
        "matched only for D/seed 0; it cannot identify scratch behavior in A/B/C or estimate scratch seed variability. "
        "Similar curves do not establish statistical equivalence or a shared cause. No causal hypotheses are generated here.", "",
        "### Recorded coverage and counts", json_block(observed),
        "## 2. Problem, information, and duration distributions", "",
        "Each project is a precedence DAG with 32 or 62 jobs including zero-duration source/sink, and respectively 4 or 5 scheduling workers. "
        "A policy constructs a proactive schedule of planned starts and worker assignments through structured matching decisions. "
        "At execution, planned starts are lower bounds and precedence/worker-order edges drive earliest feasible right shifts. "
        "The actor observes empirical duration PMFs from 64 calibration observations, not latent generator parameters or execution draws.", "",
        "For productive job j, the new duration law is:\n\n"
        "`duration_j = max(0, floor(p_j + sigma_ratio*p_j*Z + beta_ratio*p_j*(E-1) + 0.5))`, "
        "where `Z ~ Normal(0,1)` and `E ~ Exp(1)` independently. There is no upper clipping. "
        "Source/sink remain deterministic zero. Nominal productive durations are 5–10. "
        "Training uses seven profiles from `{0.1,0.2,0.3} × {0.1,0.3,0.5}`, excluding validation `(0.2,0.3)` and reserved test `(0.3,0.5)`.", "",
        "Historical COAML pretraining duration-law provenance is not established by the checkpoint filename or the current training code. "
        "No authenticated original pretraining-distribution manifest is supplied to this generator; that historical law and original-law performance "
        "are recorded as unavailable. This dossier characterizes adaptation on the recorded new distributions, not a measured old-versus-new forgetting benchmark.", "",
        "### Dataset counts and distribution profiles", json_block({f"{s}_{n}": c for (s, n), c in sorted(selection_counts.items())}),
        csv_block(profiles),
        json_block({"source_settings": inv.selection.get("source_settings"),
            "selection_seed": inv.selection.get("selection_seed"),
            "prior_use_exclusions": len(inv.selection.get("prior_use_exclusions", [])),
            "isomorphism_audit": inv.selection.get("isomorphism_audit"),
            "scenario_seed_rule": inv.selection.get("scenario_seed_rule"),
            "source_manifest_sha256": inv.selection.get("source_manifest_sha256"),
            "graph_manifest_sha256": inv.selection.get("graph_manifest_sha256")}),
        "The existing selection, authoritative train/validation split, exclusion ledger, graph identities, calibration observations, and source manifests "
        "are preserved. The selected set has 200 training, 64 validation, and 64 reserved-test projects. Reserved-test execution scenarios are not opened.", "",
        "### Initial actor architecture and checkpoint metadata", json_block(evaluated["policy_metadata"]),
        "## 3. Learning algorithms and budgets", "",
        "| Arm | Reward | Critic training |\n|---|---|---|\n"
        "| A | Sparse terminal `-J/100` | Current-policy three-step TD |\n"
        "| B | Dense `-(G_next-G_before)/100` | Current-policy three-step TD |\n"
        "| C | Sparse terminal `-J/100` | Three-step TD plus balanced banks |\n"
        "| D | Dense `-(G_next-G_before)/100` | Three-step TD plus balanced banks |", "",
        "All post-training actors initialize from the same COAML checkpoint; critics are fresh with the run seed. "
        "Scratch D/seed 0 uses a randomly initialized actor of the same architecture and a fresh critic. "
        "The independent pretrained buffer predictor is frozen in every learning run and uses the strict rule `prediction > 0.5`. "
        "Scratch does not mean that the buffer predictor is trained from scratch.", "",
        "The budget is 2,000 episodes (ten passes over 200 projects). The first 200 distinct projects are collected before 1,000 critic-only updates; "
        "then each episode receives 32 critic updates with an actor attempt every two critic updates. "
        "The intended budget is 58,600 critic updates and at most 28,800 actual actor updates. Flat-Q skips are counted rather than treated as updates. "
        "The normal first actor update is episode 201 after critic step 1002. Actual recorded counts are given below.", "",
        "`TD3` here means a three-step temporal-difference target, not the twin-delayed DDPG algorithm. Targets use current-actor continuation actions, "
        "a target critic, terminal-safe three-step returns, and gamma 1. For balanced banks, the loss is "
        "`TD_loss + beta*(anchor_loss + lambda*centered_gap_loss/d_global^2)`. "
        "Actor targets are softmax-weighted perturbed whole matchings scored by the critic; the actor surrogate differentiates the difference "
        "between FY mean actions and critic-weighted mean actions. Its numerical loss value is not the validation objective.", "",
        "Banks use common random numbers within candidate comparisons, remaining-return labels appropriate to the reward convention, "
        "current-actor continuations, bounded age, and project-balanced replay. Polyak updates follow each critic update. "
        "Q/TD magnitudes from sparse and dense conventions have different state-dependent meanings; their raw losses are not interchangeable quality measures.", "",
        "### Fully resolved learning configuration", json_block(cfg),
        "### Frozen training-only calibration", json_block(calibration),
        "## 4. CP Optimizer baselines", "",
        "Each of the 64 validation projects is solved independently for LEX and J (128 tasks). "
        "Both use the preserved reference constraints, optional modes `{0,1}`, padded nominal intervals `p+b`, and exact buffer sum `5*workers`. "
        "No source anchors, buffer caps, extra horizons, or recourse earliest-start equalities are added. "
        "LEX minimizes the lexicographic pair of padded sink end and summed stochastic sink-start delays. "
        "CP-J minimizes the integer expression `29*n*C_nominal + sum_s,j(T_sj-t_j)`. "
        "Both use one nominal slot plus 29 identical project-specific random optimization draws and at most 7,200 elapsed search seconds, "
        "with two CP search workers. These search workers are distinct from the 4/5 scheduling workers in the project.", "",
        "Each job chooses exactly one nominal buffer mode and exactly one worker. Nominal precedence uses padded intervals, "
        "and each worker sequence is non-overlapping. In every stochastic scenario, job duration is the corresponding sampled "
        "processing time; precedence and non-overlap are enforced, the worker assignment and sequence match the nominal schedule, "
        "and each actual start is at least its nominal planned start. The complete preserved reference text is embedded in Appendix R; "
        "the repository adapter uses current API names, and CP-J changes only the objective described above.", "",
        "CP receives hidden true duration-generator information. SRL receives only empirical observations. "
        "CP and SRL also have different buffer families: exact padded binary CP budgets versus frozen before-job SRL decisions. "
        "Identical evaluation does not make these feasible sets or information budgets identical. "
        "A CP certificate/bound concerns its finite sampled model within solver tolerances, not optimal expected validation J. "
        "LEX bounds are never converted to J optimality gaps. Native recourse dates may contain slack; raw sampled objectives "
        "and earliest physical replay values are therefore shown separately.", "",
        "### Resolved CP configuration", json_block(cp_configuration),
        "## 5. Identical final-schedule evaluation and statistical definitions", "",
        "Every final/selected policy, frozen initial COAML, scratch initialization, and exported CP incumbent is evaluated on CPU "
        "with the same `evaluate_execution_schedule` function and exactly the same 1,024 fixed joint validation draws per project "
        "(`stream=validation`, `draw_index=0`). These are independent of the 29 optimization draws. Scenario hashes, dataset identities, "
        "policy hashes, CP incumbent hashes, nominal durations, and fixed worker sequences are verified. Buffers are not added a second time. "
        "Only zero-duration CP tie ordering may be canonicalized by the checked schedule importer; starts and positive-duration job order are preserved.", "",
        "`C = max_j(planned_start_j + nominal_duration_j)`; "
        "`D = mean_s[sum_j(actual_start_sj-planned_start_j)/n_jobs]`; `J=C+D`. "
        "Source and sink are included in n_jobs. Smaller values are better. "
        "All delay quantities are time units; J is a cost measured in those same units. "
        "Sink delay is a separate metric and must not be substituted for D.", "",
        "Final episode-2000 policies are primary. Selected policies are secondary and retain their historically selected checkpoint, "
        "including episode 0. No checkpoint or CP incumbent is reselected by this report. "
        "Saved training validation and fresh unified evaluation are kept separate; the replay-discrepancy appendix exposes differences.", "",
        "Paired differences are `left J - reference J`; negative favors the left method. "
        "Percentage improvement is `-100*mean(delta J)/mean(reference J)` over the paired projects. "
        "Win/tie/loss uses tolerance 1e-10. Intervals use 10,000 fixed-seed (20261110), size-stratified project-bootstrap resamples. "
        "For arm-level comparisons, seeds are averaged within each project before resampling; seed variability is reported separately. "
        "These intervals are conditional on the observed seeds, do not remove validation-selection optimism, and are not equivalence tests. "
        "No hypothesis-test or causal conclusion is generated.", "",
        "Primary CP pairs include task status `complete` with a valid incumbent; other outcomes remain explicit and are excluded from those intervals. "
        "Feasible incumbents from error/uncertain tasks are still evaluated as supplemental rows. "
        "Method-specific coverage and the common intersection with successful CP-LEX and CP-J are both reported; there is no per-project best-of-two CP benchmark.", "",
        "## 6. Unified validation performance", "",
        table(summary, ["method", "projects", "mean_J", "median_J", "mean_C", "mean_D"]),
        "Readable tables round display values only; numerical appendices retain Python's round-trip float precision. "
        "`post_*_seed_mean_*` rows average the three seed outcomes within each project. They are summaries, not deployable ensemble policies.", "",
        "### Paired comparisons, overall", csv_block([r for r in statistics["paired"] if r["size"] == "all"]),
        "### Learning endpoints and recorded updates", csv_block(training["learning"]),
        "## 7. Learning trajectories and explanatory diagnostics", "",
        "The validation curves include all saved checkpoints from 0 through 2000, overall and separately for 32/62 jobs. "
        "Training windows cover episodes 1–100, 101–200, etc.; cumulative counters at window end distinguish actual optimizer updates "
        "from attempts. Training rollout scores are exploratory and mix projects/profiles, whereas validation policies are deterministic. "
        "The normalized area is the trapezoidal integral of validation J minus its own initial J, divided by 2000 episodes. "
        "The recent slope fits checkpoints 1500–2000 and is descriptive.", "",
        "Critic diagnostics are grouped by run, checkpoint, role, and project size. Ranking accuracy is weighted by the number "
        "of resolved pairs, and is unavailable when there are no resolved pairs. `.n` columns are observed sample counts, not assumed zeros. "
        "Other diagnostic scalar means average banks. Fixed-state probes are separated from ordinary training/validation banks; "
        "different runs' critic states/banks are not assumed to be paired. Candidate-bank MC-best estimates are optimistic diagnostic quantities, "
        "not independent policy-quality evidence. There are no invented diagnostics for unrecorded events.", "",
        "## 8. Costs, reproducibility, and scope limitations", "",
        "Training metadata below preserves recorded optimizer/simulation/evaluation counts, elapsed-time categories, and peak memory. "
        "Post-training uses the configured RTX8000Nodes profile; scratch uses RTX6000Node. Actual training GPU model/Slurm accounting "
        "is unavailable unless explicitly present in saved metadata; configured resources are not measurements. "
        "Different GPU hardware precludes a hardware-controlled wall-time comparison. Learning comparisons therefore retain episode and actual-update axes. "
        "Solver core-seconds are twice charged search elapsed seconds: an allocation estimate, not measured CPU consumption. "
        "CPU reporting uses portable inference exports, not training-checkpoint resume. Login and GPU Torch configuration hashes need not match.", "",
        "Raw per-update traces, tensor weights, complete scenario matrices, and schedules for every checkpoint are intentionally not embedded. "
        "Their omission is the chosen research-dossier detail level; this file supports numerical assessment, not an exhaustive forensic replay. "
        "Mechanical tests and smoke success are not evidence of improved schedule quality. "
        "Validation results cannot establish reserved-test generalization, global expected-objective optimality, or why optimization behaves as observed.", "",
        "### Training run metadata, costs, and runtime", json_block(run_metadata),
        "### Reporting runtime and snapshot identity", json_block({"identity": identity, "reporting_runtime": evaluated["runtime"], "test_scenarios_opened": False}),
        "## 9. Embedded numerical appendices and data dictionary", "",
        "`project` is the V001–V064 alias resolved in the project dictionary. `method` names contain initialization/arm/seed/selection. "
        "`post` means pretrained COAML initialization; `scratch` means random actor initialization with frozen pretrained buffers. "
        "`size=all` combines both sizes; 32/62 refer to total job counts including dummies. "
        "A blank CSV cell or JSON null means unavailable/not applicable, never zero. "
        "`.mean`, `.n`, `.std`, and `.max` summarize observed numeric records; std uses n−1 when n>1. "
        "Actor grad_norm and critic pre_clip_norm are before clipping; clipping means are fractions. "
        "Q/TD metrics use reward units `-J/100`; raw/weighted gap and anchor losses retain their recorded normalization. "
        "Gradient group/objective names are preserved verbatim. Entropy uses natural logarithms. Bytes and seconds are unscaled. "
        "`unified_minus_saved_*` means fresh common-evaluator value minus the historical checkpoint record. "
        "`sample_J_bound` divides only CP-J's native bound by `29*n`; it is not a bound on validation expected J. "
        "`outside_empirical_support_fraction` counts productive-job validation durations absent from their 64-observation empirical support; "
        "it is evaluator-only distribution information, never a model input.", ""]
    appendices = [
        ("A. Validation project identities, scenario hashes, and duration diagnostics", evaluated["projects"]),
        ("B. All per-project unified schedule results", evaluated["rows"]),
        ("C. All method/size summaries", statistics["performance"]),
        ("D. Performance on the common CP coverage intersection", statistics["common_coverage_performance"]),
        ("E. All paired differences and confidence intervals", statistics["paired"]),
        ("F. Post-training seed variability", statistics["seed_variability"]),
        ("G. Factorial contrasts", statistics["factorial_contrasts"]),
        ("H. Complete historical validation curves", training["validation_curves"]),
        ("I. Matched scratch/post-trained D seed-zero trajectories", training["scratch_vs_post_alignment"]),
        ("J. Optimizer, replay, drift, and reward summaries by 100-episode window", training["training_windows"]),
        ("K. Critic and fixed-state probe summaries", training["critic_diagnostics"]),
        ("L. Unified versus historical evaluation differences", evaluated["discrepancies"]),
        ("M. All 128 solver outcomes and resource records", solver),
        ("N. Input artifact provenance", explicit),
        ("O. Raw progress manifest identities (traces summarized above)", progress)]
    for title, rows in appendices:
        lines += ["### "+title, csv_block(rows)]
    lines += ["### P. Deduplicated recorded training code identities", json_block(codes),
        "### Q. Selected training-project metadata (no new training evaluation)",
        csv_block([{k: r.get(k) for k in ("instance_id", "graph_fingerprint", "n_jobs", "n_workers", "distribution_configuration")}
                   for r in inv.selection["records"] if r["split"] == "train"]),
        "### R. Preserved CP reference formulation", "",
        "The original supplied formulation and parameter notes are reproduced verbatim as documentation, not executed by this report.",
        "~~~~text\n"+inv.snapshot.path("srl/cplex_scratch_comparison/reference_model.txt").read_text(encoding="utf-8")+"\n~~~~", "",
        "End of the standalone evidence dossier. No additional file is needed to interpret its reported results.", ""]
    return "\n".join(lines)
