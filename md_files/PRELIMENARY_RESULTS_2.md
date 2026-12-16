# Preliminary results 2: independent-sampling controls for weighted SRL

Analysis date: 2026-10-30. Comparison outputs were generated on 2026-10-28.

**Main finding.** Neither independent-sampling control establishes a reliable improvement over unchanged COAML. Aligned independent sampling improves one COAML seed by only 0.078% in the weighted objective; the other seed retains its initial actor. Mismatched independent sampling retains the initial COAML actor in both seeds. Continued training substantially degrades all four COAML runs. Together with the earlier shared-sampling experiment, these results support tuning and critic diagnosis before longer training or an alpha sweep.

**Experiment settings.** These are the two remaining controls from the sampling diagnosis in [weighted_srl_study.md](weighted_srl_study.md). Each has four trials: scratch/COAML actor initialization crossed with seeds 0/1, with 200 episodes per trial. The earlier shared-sampling run is included below for context; its detailed analysis is in [PRELIMENARY_RESULTS.md](PRELIMENARY_RESULTS.md).

- **Task and policy:** stochastic resource-constrained project scheduling with a structured actor selecting graph matchings during schedule construction. The actor is an eight-layer GATv2 network with six attention heads, hidden dimension 240 and output dimension 120. COAML initialization and the frozen buffer policy come from `checkpoints/SimpleLinkValuePredictor_Coaml.pth`; scratch randomizes the actor only. Every arm, including the unchanged COAML reference, uses pretrained buffers at threshold 0.5.
- **Objective:** minimize `J = C + alpha * D`, with `alpha = 1` and terminal reward `-J / 100`. `C` is planned makespan; `D` is expected mean per-job start-time deviation under Right-Shift execution, in original time units, including source/sink jobs. It is neither the sum of job delays nor horizon-normalized delay. All reported C, D and J values are lower-is-better.
- **Data:** `stochastic_instances_v2`, with 32-job/four-worker and 62-job/five-worker projects; 16 training and 16 validation instances per size, hence 32 training and 32 validation instances. Productive jobs have nominal durations 5–10; source/sink durations are zero. Hidden durations follow a nonnegative, integer-rounded normal-plus-centered-exponential law. Policies observe empirical distributions from 64 calibration samples, while execution scenarios remain hidden. Training covers seven uncertainty profiles; validation holds out both graph topologies and the profile `(sigma/p, beta/p) = (0.2, 0.3)`.
- **Sampling controls:** both new variants use 16 critic-scored candidate matchings and a separate, independent set of 16 Fenchel–Young (FY) matchings per state. The critic-weighted target uses softmax weights proportional to `exp(Q / temperature)`. Gaussian perturbation scales are shown below; aligned versus mismatched independent changes only backward noise, apart from the experiment name.
- **Optimization:** actor learning rate `1e-5`, critic learning rate `1e-3`, temperature `0.01`, minibatch 16, gradient clipping at 1.0, target-network Polyak rate 0.005. Replay is capped at 5,000 transitions/512 MiB. Actor updates occur every two critic updates after both warmup thresholds: 20 completed episodes and 1,000 critic updates. Fully flat-Q minibatches would skip the actor optimizer.
- **Training/evaluation:** 256 hidden execution scenarios per training episode; fixed banks of 1,024 scenarios per validation instance, draw index 0, paired across policies and all three variants. Validate at episode 0 and every ten episodes: 21 checkpoints per trial. Select the lowest mean validation J, retaining the earlier checkpoint on an exact tie; save full training checkpoints every 50 episodes. CUDA training, CPU validation/comparison; reported evaluation software is PyTorch `2.8.0+cu126`, NumPy `2.2.6`.

| Variant | Target/FY candidates | Forward noise | Backward noise | FY noise |
|---|---|---:|---:|---:|
| Aligned independent | Independent sets | 0.1 | 0.1 | 0.1 |
| Mismatched independent | Independent sets | 0.1 | 0.2 | 0.1 |
| Shared samples, earlier run | Same set | 0.1 | 0.1 | 0.1 |

The copied reports have matching dataset-manifest, implementation and source-checkpoint hashes. Their 32 validation instance IDs, topology fingerprints, calibration hashes and scenario-bank hashes agree. Thus the comparisons use a common evaluation cohort. Final comparisons reuse the checkpoint-selection validation set; **these are validation results, not independent test results**. The configured 4,096 test scenarios were not used here.

**Selected-checkpoint results.** Means are over the same 32 validation instances, equally weighted. All rows use pretrained buffers. Episode 0 denotes an unchanged initial actor.

| Variant | Actor / seed | Mean C | Mean D | Mean J | Selected episode |
|---|---|---:|---:|---:|---:|
| Reference | Unchanged COAML | 86.000 | 3.670 | 89.670 | — |
| Aligned independent | COAML / 0 | 85.938 | 3.662 | 89.600 | 90 |
| Aligned independent | COAML / 1 | 86.000 | 3.670 | 89.670 | 0 |
| Aligned independent | Scratch / 0 | 163.844 | 5.831 | 169.675 | 100 |
| Aligned independent | Scratch / 1 | 99.438 | 4.692 | 104.130 | 90 |
| Mismatched independent | COAML / 0 | 86.000 | 3.670 | 89.670 | 0 |
| Mismatched independent | COAML / 1 | 86.000 | 3.670 | 89.670 | 0 |
| Mismatched independent | Scratch / 0 | 171.469 | 5.504 | 176.972 | 80 |
| Mismatched independent | Scratch / 1 | 100.000 | 4.580 | 104.580 | 80 |

Aligned COAML seed 0 selects an actor after 38 updates: J decreases by 0.078%, C by 0.073%, and D by 0.214%. The gain comes from 62-job projects: their mean J falls from 109.931 to 109.674, whereas 32-job mean J rises from 69.410 to 69.526. Seed 1 selects the unchanged actor, so the two-seed mean J improvement is only 0.039%. Both mismatched COAML selections have actor fingerprints identical to the reference.

Scratch improves over its own initial J by 8.60%/2.08% for aligned sampling and 4.67%/1.66% for mismatched sampling, for seeds 0/1 respectively. Nevertheless, its selected J remains 89.22%/16.13% above unchanged COAML for aligned sampling and 97.36%/16.63% above it for mismatched sampling. Aligned scratch loses all 64 seed-instance comparisons against COAML; mismatched scratch has one win and 63 losses. The large gap between scratch seeds is already present at initialization: J is 185.647 versus 106.347.

**Three-variant comparison and uncertainty.** The table averages selected-checkpoint scores over seeds. `Delta J` is COAML fine-tuning minus unchanged COAML; negative values favor fine-tuning. Intervals are the reports' paired topology bootstrap intervals: average seed differences within each of 32 topologies, then resample topology groups 2,000 times. W/T/L counts cover 64 seed-instance pairs.

| Variant | Scratch mean J | COAML mean J | COAML Delta J | Bootstrap 95% interval | COAML W/T/L |
|---|---:|---:|---:|---|---|
| Aligned independent | 136.903 | 89.635 | -0.035 | [-0.180, +0.117] | 11 / 46 / 7 |
| Mismatched independent | 140.776 | 89.670 | 0.000 | [0.000, 0.000] | 0 / 64 / 0 |
| Shared samples, earlier run | 137.331 | 89.584 | -0.086 | [-0.343, +0.161] | 18 / 34 / 12 |

Both nonzero COAML improvement intervals include zero. Mismatched sampling's zero-width interval reflects selection of the identical initial actor in both seeds, rather than successful or stable learning. These intervals describe topology variation conditional on two trained seeds and selected checkpoints; they do not capture training-seed uncertainty or checkpoint-selection optimism.

The protocol in `select_estimator` averages selected J over both initializations and both seeds. Its scores are **113.269 for aligned independent** and **113.457 for shared sampling**, so it selects **aligned independent** for the learning-rate/temperature screen. This is a small descriptive advantage, driven by scratch: COAML-only mean J slightly favors shared sampling. Mismatched sampling scores 115.223 and is ineligible for this selection because its noise scales differ. These results do not establish that either aligned estimator is generally superior.

**Learning behavior.** The following are the final episode-200 actors, rather than the selected actors above. Runtimes are `training_seconds_this_attempt`, including validation and runner overhead but excluding queue waiting; rounded to the nearest minute.

| Variant | Actor / seed | Initial J | Final J | Final change from initial | Total actor updates | Runtime |
|---|---|---:|---:|---:|---:|---|
| Aligned independent | COAML / 0 | 89.670 | 145.382 | +62.13% | 2,025 | 2 h 21 min |
| Aligned independent | COAML / 1 | 89.670 | 96.210 | +7.29% | 2,172 | 2 h 25 min |
| Aligned independent | Scratch / 0 | 185.647 | 178.232 | -3.99% | 2,711 | 3 h 26 min |
| Aligned independent | Scratch / 1 | 106.347 | 196.044 | +84.34% | 2,317 | 2 h 31 min |
| Mismatched independent | COAML / 0 | 89.670 | 135.487 | +51.10% | 846 | 1 h 19 min |
| Mismatched independent | COAML / 1 | 89.670 | 148.706 | +65.84% | 875 | 1 h 19 min |
| Mismatched independent | Scratch / 0 | 185.647 | 225.392 | +21.41% | 1,374 | 1 h 53 min |
| Mismatched independent | Scratch / 1 | 106.347 | 176.201 | +65.68% | 1,258 | 1 h 39 min |

For both variants, actor updates first occur at episodes 67/77 for scratch seeds 0/1 and 85/84 for COAML seeds 0/1. The critic-update threshold therefore dominates the nominal 20-episode warmup. Every new trial changes actor weights and records zero skipped flat-Q actor updates. For aligned COAML, mean candidate-weight entropy is approximately 2.70–2.71 against a maximum `ln(16) = 2.773`, so target weights remain diffuse. Non-flat Q values and optimizer activity do not demonstrate correct critic rankings.

All eight trials finish with J worse than their selected checkpoints. Mismatched COAML deteriorates progressively after updates begin; aligned COAML seed 0 also deteriorates sharply, while seed 1 remains much closer to its starting score. Shared sampling previously finished about 13% worse than initialization for both COAML seeds. Aligning perturbation scales or sharing candidates therefore does not, by itself, resolve learning degradation.

**Runtime and integrity.** Summed runner elapsed time is 10.70 hours for aligned independent and 6.15 hours for mismatched independent: **16.85 hours total**, including 2.75 hours of validation. The earlier shared run took 10.66 hours. Aligned independent shows little aggregate runtime increase here, although divergent training trajectories prevent a clean estimator-overhead benchmark. Mismatched sampling executes only 12,761 transitions and 4,353 actor updates versus 22,504 transitions and 9,225 updates for aligned sampling; its shorter runtime should not be interpreted as more efficient learning. Each new variant's final comparison takes approximately three minutes in summed schedule-construction/execution-evaluation time, excluding loading and other overhead.

All eight trials completed 200 episodes. All recorded training episodes, 168 validation rounds, and 320 final policy-instance evaluations across the two new variants are feasible. Repeated validations with identical actor fingerprints yield identical per-instance metrics, and selected-checkpoint scores agree with their comparison records. Local configurations and core source hashes match the archived runs. The folders contain JSON summaries and comparisons, but no copied training logs, policy weights, dedicated repeatability reports or critic-ranking qualification reports; those additional checks cannot be inferred from completion status alone.

**Implication for the next stage.** Follow the existing protocol with aligned independent sampling and its nine learning-rate/temperature combinations: `{1e-6, 3e-6, 1e-5}` × `{0.003, 0.01, 0.03}`, allowing separate initialization-specific selection under equal tuning budgets. Keep unchanged COAML and episode-0 selection available. Qualify critic action rankings before expanding alpha or training length. None of these pretrained-buffer-only runs demonstrates the broader target of 10–20% lower deviation for approximately 2–3% makespan growth; the stronger zero-buffer/threshold-tuned baselines and an untouched test evaluation remain necessary.

**Sources.** The two analyzed folders each contain four `*_result.json` files and one comparison JSON with per-instance records, learning curves, selected-policy provenance and paired statistics:

- Aligned independent: [configuration](../srl/configs/weighted_diagnosis/weighted_diagnosis_aligned_independent.json), [validation comparison](../data/occidata_experiments/weighted_diagnosis_aligned_independent_18a29a8b29c9/validation_20261028T124419021086Z_fa98e9d2.json); run ID `weighted_diagnosis_aligned_independent_18a29a8b29c9`.
- Mismatched independent: [configuration](../srl/configs/weighted_diagnosis/weighted_diagnosis_mismatched_independent.json), [validation comparison](../data/occidata_experiments/weighted_diagnosis_mismatched_independent_e71cbd170140/validation_20261028T030713062475Z_37a300d8.json); run ID `weighted_diagnosis_mismatched_independent_e71cbd170140`.
- Earlier shared sampling: [validation comparison](../data/occidata_experiments/weighted_diagnosis_shared_samples_8d2ff7230e8e/validation_20261027T194136763465Z_fa5d1034.json).
- Definitions and selection: [objective](../rl/objectives.py), [training loop](../rl/trainer.py), [paired statistics](../rl/policy_comparison.py), [study selection](../srl/prepare_weighted_study.py), [duration model](../rl/duration_samplers.py).
