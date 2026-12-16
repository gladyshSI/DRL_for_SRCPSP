#!/bin/bash
# 128 independent tasks; no added array concurrency throttle; no GPU requests.
set -euo pipefail
cd /projects/rcpspst/SRL_models
export CP_SCRATCH_CONFIG="${CP_SCRATCH_CONFIG:-srl/configs/cplex_scratch_comparison/main.json}"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
mode="${1:---dry-run}"
case "$mode" in --dry-run|--smoke|--submit|--compare|--report|--resume) ;; *)
  echo "Usage: $0 [--dry-run|--smoke|--submit|--compare|--report|--resume INDEX]" >&2; exit 2;; esac
cluster_exec() {
  singularity exec \
    --bind /projects/rcpspst/SRL_models:/projects/rcpspst/SRL_models \
    --bind /apps/CPLEX_Studio2211:/apps/CPLEX_Studio2211 \
    /apps/containerCollections/CUDA12/pytorch-NGC-25-01.sif \
    /projects/rcpspst/SRL_models/venv/bin/python -m srl.cplex_scratch_comparison \
    --config "$CP_SCRATCH_CONFIG" "$@"
}
echo "64 validation projects x LEX/J; 128 solves; 7200 search seconds each."
echo "Each job: --cpus-per-task=2 --mem=24G --partition=24CPUNodes."
echo "sbatch --array=0-127 srl/cluster/cplex_scratch_comparison.sh --stage solve --execute"
if [[ "$mode" == "--dry-run" ]]; then cluster_exec --stage plan; exit 0; fi
scontrol show partition 24CPUNodes >/dev/null
max_array=$(scontrol show config | awk '$1 == "MaxArraySize" {print $3}')
if [[ ! "$max_array" =~ ^[0-9]+$ || "$max_array" -lt 128 ]]; then
  echo "Cluster MaxArraySize does not support indices0..127; no array submitted." >&2; exit 2
fi
cluster_exec --stage preflight --execute
cluster_exec --stage prepare --execute
run=$(cluster_exec --print-directory)
case "$run" in /projects/rcpspst/SRL_models/data/structured_rl/cplex_scratch_comparison/*) ;; *)
  echo "Unexpected comparison directory: $run" >&2; exit 2;; esac
mkdir -p "$run/slurm" "$run/submission/jobs"
if [[ "$mode" == "--report" ]]; then cluster_exec --stage report --execute; exit 0; fi
if [[ "$mode" == "--smoke" ]]; then
  sbatch --wait --output="$run/slurm/smoke_%j.out" --error="$run/slurm/smoke_%j.err" \
    srl/cluster/cplex_scratch_comparison.sh --stage smoke --smoke-seconds 60 --execute
  cluster_exec --stage solve --verify-smoke --execute
  exit 0
fi
cluster_exec --stage solve --verify-smoke --execute
if [[ "$mode" == "--compare" ]]; then
  sbatch --output="$run/slurm/compare_%j.out" --error="$run/slurm/compare_%j.err" \
    srl/cluster/cplex_scratch_comparison.sh --stage compare --execute
  exit 0
fi
lock="$run/submission/submit.lock"
if ! mkdir "$lock"; then echo "Another submission is in progress." >&2; exit 2; fi
trap 'rmdir "$lock"' EXIT
shopt -s nullglob
active_jobs=$(squeue --array -h -u "$USER" -o '%i')
for previous in "$run"/submission/jobs/*.txt; do
  read -r old_id < "$previous"
  for active in $active_jobs; do
    if [[ "$mode" == "--resume" && "$active" == "${old_id}_${2:?Supply an index}" ]] ||
       [[ "$mode" != "--resume" && "${active%%_*}" == "$old_id" ]]; then
      echo "The requested comparison task/array $old_id is still queued/running." >&2; exit 2
    fi
  done
done
if [[ "$mode" == "--resume" ]]; then
  index="${2:?Supply one interrupted array index}"
  [[ "$index" =~ ^[0-9]+$ && "$index" -lt 128 ]] || { echo "Index must be 0..127" >&2; exit 2; }
  indices="$index"
else
  if [[ -e "$run/submission/first_array_id.txt" ]]; then
    echo "Array already submitted. Use --resume INDEX for an interrupted task." >&2; exit 2
  fi
  indices=0-127
fi
job=$(sbatch --parsable --array="$indices" --output="$run/slurm/solve_%A_%a.out" --error="$run/slurm/solve_%A_%a.err" \
  srl/cluster/cplex_scratch_comparison.sh --stage solve --execute)
job=${job%%;*}
[[ "$job" =~ ^[0-9]+$ ]] || { echo "Unexpected sbatch response: $job" >&2; exit 2; }
printf '%s\n' "$job" > "$run/submission/jobs/$job.txt"
if [[ ! -e "$run/submission/first_array_id.txt" ]]; then printf '%s\n' "$job" > "$run/submission/first_array_id.txt"; fi
echo "Submitted comparison array $job; no previous experiment was modified or stopped."
