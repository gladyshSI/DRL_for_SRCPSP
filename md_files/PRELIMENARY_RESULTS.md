# Preliminary results: weighted shared-sampling SRL

Analysis date: 2026-10-27. Experiment: `weighted_diagnosis_shared_samples_8d2ff7230e8e`.

The experiment completed successfully, but shared sampling did not produce a convincing improvement over unchanged COAML. Early checkpoint selection preserved useful policies; continued training generally degraded validation performance. Both remaining sampling controls are still needed before attributing the behavior to the estimator or expanding the study.

**Experiment setting.** We train a structured actor-critic scheduling policy for stochastic resource-constrained project scheduling. The actor selects graph matchings during schedule construction. We compare random actor initialization (scratch) with initialization from the pretrained COAML checkpoint, `checkpoints/SimpleLinkValuePredictor_Coaml.pth`. All arms use the same frozen pretrained buffer policy with threshold 0.5. The unchanged COAML actor with these buffers is the reference.

- Objective: minimize `J_alpha = C + alpha * D`, with `alpha = 1`; terminal reward is `-J_alpha / 100`. `C` is planned makespan. `D` is expected mean per-job start-time deviation under Right-Shift execution, in original time units, including source/sink jobs. It is neither total delay over jobs nor horizon-normalized delay.
- Dataset: prepared `stochastic_instances_v2`; project sizes 32 and 62 jobs; 16 training and 16 validation instances per size, giving 32 training and 32 validation instances in separate topology splits.
- Four training trials: scratch/COAML initialization crossed with seeds 0/1; 200 episodes each. Training uses 256 execution scenarios per episode. Validation uses fixed banks of 1,024 scenarios per instance, paired across policies.
- Validate at episode 0 and every 10 episodes: 21 validations per trial. Select the checkpoint with lowest mean validation J; retain the earlier checkpoint on an exact tie. Final comparison reuses these 32 validation instances; it is not an independent test evaluation.
- Actor learning rate `1e-5`; critic learning rate `1e-3`; minibatch size 16; temperature `0.01`; 16 candidate matchings per state; actor updates every two critic updates after both warmup thresholds (20 episodes and 1,000 critic updates).
- Shared-sample estimator: use the same 16 matchings for the unweighted Fenchel–Young response and the critic-weighted target, with softmax weights proportional to `exp(Q / temperature)`. Forward/backward/FY Gaussian noise scales are all `0.1`. Fully flat-Q minibatches skip the actor optimizer.
- CUDA training; CPU validation/comparison; one GPU and four CPUs requested per job. Evaluation reports PyTorch `2.8.0+cu126`. Full checkpoints are saved every 50 episodes.

**Selected-checkpoint results.** Means are over the same 32 validation instances; lower C, D, and J are better. All rows use pretrained buffers.

| Policy | Mean C | Mean D | Mean J | Selected episode |
|---|---:|---:|---:|---:|
| Unchanged COAML | 86.000 | 3.670 | 89.670 | — |
| COAML, seed 0 | 86.000 | 3.670 | 89.670 | 0 |
| COAML, seed 1 | 85.813 | 3.686 | 89.498 | 90 |
| Scratch, seed 0 | 164.219 | 5.596 | 169.815 | 140 |
| Scratch, seed 1 | 100.250 | 4.596 | 104.846 | 90 |

COAML seed 0 selected its unchanged initial actor. Seed 1 selected an updated actor after 44 actor updates: J improved by 0.192%, makespan decreased by 0.218%, and deviation increased by 0.426%. Averaging both seeds gives only 0.096% lower J. The reported paired topology bootstrap 95% interval for the mean J difference versus unchanged COAML is `[-0.343, +0.161]`, which includes zero. Across 64 seed-instance pairs, COAML has 18 wins, 34 ties, and 12 losses. These validation results do not establish a robust improvement; the interval is conditional on these two trained seeds and does not capture checkpoint-selection optimism.

Scratch's best checkpoints improved J over their own initial actors by 8.53% and 1.41%, but remain 89.38% and 16.92% worse than unchanged COAML. Scratch loses all 64 paired comparisons against that reference.

**Learning behavior and measured runtimes.** Times are runner elapsed times from `training_seconds_this_attempt`, excluding queue waiting.

| Trial | Initial J | Best J | Final J, episode 200 | Total actor updates | Runtime |
|---|---:|---:|---:|---:|---:|
| Scratch, seed 0 | 185.647 | 169.815 | 186.525 | 2,698 | 3 h 17 min |
| COAML, seed 0 | 89.670 | 89.670 | 101.202 | 2,126 | 2 h 25 min |
| Scratch, seed 1 | 106.347 | 104.846 | 225.796 | 2,315 | 2 h 34 min |
| COAML, seed 1 | 89.670 | 89.498 | 101.550 | 2,227 | 2 h 24 min |

Actor updates first occurred at episodes 67, 85, 77, and 84, respectively. Both COAML runs finish approximately 13% worse than initialization. Scratch seed 1 deteriorates sharply after episode 90 and finishes 112% worse than its initial J. Extending training at the current settings is therefore unsupported by this run.

All four actors changed weights; zero actor updates were skipped for fully flat Q. Nonzero Q differences do not establish correct critic rankings. The relative roles of critic quality, learning rate, temperature, and sampling remain unresolved.

All trials completed 200 episodes. All 160 comparison evaluations (five policies × 32 instances) were feasible and used paired scenario banks. Repeated validation of unchanged actors during warmup was identical; this is consistency evidence, not a substitute for the dedicated repeatability diagnostic. Training logs contain an optional missing-`torch-scatter` acceleration warning and no fatal errors.

Summed training time was 10.66 GPU-hours, including 85.3 minutes of validation. With two continuously available GPU slots, this corresponds to an ideal minimum of approximately 5 h 20 min for training, broadly matching the user's approximately five-hour observation. Comparison construction/evaluation totaled 2 min 42 sec, excluding loading and other overhead. Exact job wall times and queue delays require Slurm accounting.

**Next experiments and runtime estimate.** The two controls use the same objective, data, episode budget, initializations, and seeds:

| Variant | Target estimator | Backward/FY noise | Purpose |
|---|---|---|---|
| `shared_samples` — analysed here | Shared candidates | 0.1 / 0.1 | Matched-noise shared estimator |
| `aligned_independent` | Independent candidates | 0.1 / 0.1 | Isolate candidate sharing |
| `mismatched_independent` | Independent candidates | 0.2 / 0.1 | Test unequal perturbation scales |

Submitting both remaining variants creates eight training tasks, two comparisons, and two preflight jobs. With two GPU slots, the estimate is 10.7 hours at the measured shared-sampling speed. Independent sampling adds a separate set of 16 FY matchings per state during actor updates; its overhead has not been measured. Assuming 10–30% more episode time gives approximately 11.6–13.4 hours before scheduling gaps. Budget **12–14 hours plus additional queue delays**, assuming two slots remain available. A six-hour per-job limit is recommended if the partition permits it; the slowest existing trial leaves only 43 minutes under a four-hour limit.

Compare all three variants before the learning-rate/temperature screen. Larger alpha sweeps require subsequent critic qualification. The broader research target is 10–20% lower mean deviation for roughly 2–3% makespan growth versus unchanged zero-buffer COAML; this pretrained-buffer-only diagnosis does not yet evaluate that target. No test-split or critic-ranking qualification results are included here.

**Source files.** Configuration: [weighted_diagnosis_shared_samples.json](../srl/configs/weighted_diagnosis/weighted_diagnosis_shared_samples.json). Local outputs: `data/occidata_experiments/weighted_diagnosis_shared_samples_8d2ff7230e8e/`, containing four `*_result.json` files, training/comparison `.out` and `.err` logs, and [validation_20261027T194136763465Z_fa5d1034.json](../data/occidata_experiments/weighted_diagnosis_shared_samples_8d2ff7230e8e/validation_20261027T194136763465Z_fa5d1034.json). Study protocol: [weighted_srl_study.md](weighted_srl_study.md). Cluster project root: `/projects/rcpspst/SRL_models`.
