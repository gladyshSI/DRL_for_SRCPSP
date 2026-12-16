# CPAIOR checkpoint benchmark

This workflow runs independent historical prefixes with one observation at the baseline and ten post-training checkpoints through 1,024 observations. Uniform and lognormal are the first batch. Two-point and gamma are the second. Both batches use the same locked protocol. Run the commands below from the cluster login node at the project root. The launcher runs all development and final experiments on compute nodes.

## Development pilot and protocol lock

```bash
study=data/structured_rl/cpaior/checkpoint-study
benchmark() {
  venv/bin/python -m srl.cpaior.checkpoint_benchmark "$@" --root "$study"
}

benchmark prepare --pilot
benchmark dry-run --pilot
benchmark submit --pilot
benchmark status --pilot
benchmark report --pilot
```

The nine CUDA pilot jobs run 100 episodes per method at histories 2, 32, and 1,024. A CPU job compares the aggregate million-scenario scorer to the existing objective scorer and measures three NumPy chunk sizes. Review `$study/pilot/report/objective_curves.png`, `pilot_summary.csv`, and `scoring_profile.csv`. Choose a common episode budget based on the best-objective curves, wall times, and GPU memory, then lock it before submitting final jobs.

```bash
benchmark lock --episodes "$EPISODE_BUDGET"
```

## First batch

```bash
benchmark prepare
benchmark dry-run
benchmark submit
benchmark status
benchmark report
```

The defaults select uniform and lognormal. Expect 88 CPU plans and 60 GPU training sessions. Slurm determines how many jobs can run concurrently. CP uses a two-hour solver limit and 24G per job. Fixed-order CP depends on Frozen COAML from the same prefix. Scoring depends on its own completed plan and uses a common held-out bank per law. Each law also runs a CPU job for the distribution distances.

Running `submit` again reconciles existing job and artifact state, retries missing or failed tasks, and attaches dependents to a replacement parent when necessary. If a cluster submission quota rejects part of a batch, rerun `submit` when there is room for more jobs. The dry run labels future job IDs symbolically. Use `submit` to obtain actual Slurm IDs.

## Second batch and joint analysis

```bash
benchmark prepare --laws two_point gamma
benchmark dry-run --laws two_point gamma
benchmark submit --laws two_point gamma
benchmark status --laws two_point gamma

benchmark report --laws uniform lognormal two_point gamma --report "$study/reports/combined"
```

The first report is under `$study/reports/lognormal-uniform`. Each report contains per-law checkpoint scores in `results.csv`, equally weighted cross-law means in `summary.csv`, training objectives in `episodes.csv`, and PMF distances in `distribution_distance.csv`. The combined report expects 296 plan results and 44 distance rows. Cross-law means are published for each method and checkpoint after its selected laws are complete. The final scorer keeps aggregate results, and each training job publishes only its empirically winning schedule.
