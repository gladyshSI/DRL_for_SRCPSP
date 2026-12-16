#!/bin/bash
# Preparation, smoke, inference, solving and aggregation execute on compute nodes.
set -euo pipefail
root="${DURATION_LAW_ROOT:-/projects/rcpspst/SRL_models}"
container="${DURATION_LAW_CONTAINER:-/apps/containerCollections/CUDA12/pytorch-NGC-25-01.sif}"
cp_home="${DURATION_LAW_CP_HOME:-/apps/CPLEX_Studio2211}"
export DURATION_LAW_CONFIG="${DURATION_LAW_CONFIG:-srl/configs/duration_law_comparison/main.json}"
export CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
cd "$root"
mode="${1:---dry-run}"
case "$mode" in --dry-run|--prepare|--smoke|--submit|--report|--resume) ;; *)
  echo "Usage: $0 [--dry-run|--prepare|--smoke|--submit|--report|--resume INDEX]" >&2; exit 2;; esac
cluster_read() {
  singularity exec --bind "$root:$root" --bind "$cp_home:$cp_home" "$container" \
    "${DURATION_LAW_PYTHON:-$root/venv/bin/python}" -m srl.duration_law_comparison \
    --config "$DURATION_LAW_CONFIG" "$@"
}
if [[ "$mode" == "--dry-run" ]]; then cluster_read --stage plan; exit 0; fi
scontrol show partition 24CPUNodes >/dev/null
count=$(cluster_read --count-tasks)
[[ "$count" =~ ^[0-9]+$ && "$count" -gt 0 ]] || { echo "Invalid task count: $count" >&2; exit 2; }
max_array=$(scontrol show config | awk '$1 == "MaxArraySize" {print $3}')
[[ "$max_array" =~ ^[0-9]+$ && "$max_array" -ge "$count" ]] || {
  echo "Slurm MaxArraySize cannot accommodate this experiment." >&2; exit 2; }
run=$(cluster_read --print-directory)
case "$run" in "$root"/data/structured_rl/duration_law_comparison/*) ;; *)
  echo "Unexpected experiment directory: $run" >&2; exit 2;; esac
mkdir -p "$run/slurm" "$run/submission/jobs"
script=srl/cluster/duration_law_comparison.sh
if [[ "$mode" == "--prepare" || "$mode" == "--smoke" ]]; then
  stage="${mode#--}"
  sbatch --wait --time=00:30:00 --output="$run/slurm/${stage}_%j.out" --error="$run/slurm/${stage}_%j.err" \
    "$script" --stage "$stage" --execute
  if [[ "$stage" == "smoke" ]]; then cluster_read --verify-smoke; fi
  exit 0
fi
if [[ "$mode" == "--report" ]]; then
  sbatch --time=00:30:00 --output="$run/slurm/report_%j.out" --error="$run/slurm/report_%j.err" \
    "$script" --stage report --execute
  exit 0
fi
cluster_read --verify-smoke
pending=$(cluster_read --pending-indices)
[[ "$pending" =~ ^[0-9]+(,[0-9]+)*$ ]] || {
  echo "Prepared task matrix has no fresh solves or returned invalid indices." >&2; exit 2; }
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
      echo "Requested case/array $old_id is still queued or running." >&2; exit 2
    fi
  done
done
if [[ "$mode" == "--resume" ]]; then
  index="${2:?Supply an interrupted task index}"
  [[ "$index" =~ ^[0-9]+$ && "$index" -lt "$count" ]] || { echo "Invalid task index." >&2; exit 2; }
  [[ ",$pending," == *",$index,"* ]] || { echo "Both results are already imported for $index." >&2; exit 2; }
  indices="$index"
else
  [[ ! -e "$run/submission/first_array_id.txt" ]] || {
    echo "Array already submitted; use --resume INDEX for interrupted cases." >&2; exit 2; }
  indices="$pending"
fi
job=$(sbatch --parsable --array="$indices" --output="$run/slurm/case_%A_%a.out" --error="$run/slurm/case_%A_%a.err" \
  "$script" --stage solve --execute)
job="${job%%;*}"
[[ "$job" =~ ^[0-9]+$ ]] || { echo "Unexpected sbatch response: $job" >&2; exit 2; }
printf '%s\n' "$job" > "$run/submission/jobs/$job.txt"
if [[ ! -e "$run/submission/first_array_id.txt" ]]; then printf '%s\n' "$job" > "$run/submission/first_array_id.txt"; fi
report_job=$(sbatch --parsable --dependency="afterany:$job" --time=00:30:00 \
  --output="$run/slurm/report_%j.out" --error="$run/slurm/report_%j.err" "$script" --stage report --execute)
printf '%s\n' "$report_job" > "$run/submission/report_after_$job.txt"
IFS=',' read -r -a scheduled <<< "$indices"
echo "Submitted array $job (${#scheduled[@]} cases, two CPUs each); aggregation $report_job runs after completion/failure."
