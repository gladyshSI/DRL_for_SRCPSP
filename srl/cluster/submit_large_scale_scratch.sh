#!/bin/bash
# No default submission; no arrays; no updates to existing C/D files or jobs.
set -euo pipefail
cd /projects/rcpspst/SRL_models
export SCRATCH200_CONFIG="${SCRATCH200_CONFIG:-srl/configs/large_scale_scratch/seed0.json}"
export PYTHONDONTWRITEBYTECODE=1
mode="${1:---dry-run}"
case "$mode" in --dry-run|--smoke|--submit|--resume) ;; *)
  echo "Usage: $0 [--dry-run|--smoke|--submit|--resume CHECKPOINT]" >&2; exit 2;; esac
cluster_exec() {
  singularity exec \
    --bind /projects/rcpspst/SRL_models:/projects/rcpspst/SRL_models \
    /apps/containerCollections/CUDA12/pytorch-NGC-25-01.sif \
    /projects/rcpspst/SRL_models/venv/bin/python -m srl.large_scale_scratch \
    --config "$SCRATCH200_CONFIG" "$@"
}
echo "One scratch D seed0; 2000 episodes; 1 GPU, 4 CPUs; RTX6000Node."
echo "Smoke: sbatch --wait srl/cluster/large_scale_scratch.sh --stage smoke --cuda-probe --execute"
echo "Train: sbatch srl/cluster/large_scale_scratch.sh --stage train --execute"
if [[ "$mode" == "--dry-run" ]]; then
  cluster_exec --stage plan
  exit 0
fi
scontrol show partition RTX6000Node >/dev/null
cluster_exec --stage preflight --execute
run=$(cluster_exec --print-directory)
case "$run" in /projects/rcpspst/SRL_models/data/structured_rl/large_scale_scratch/*) ;; *)
  echo "Unexpected scratch output directory: $run" >&2; exit 2;; esac
mkdir -p "$run/slurm" "$run/submission/jobs"
if [[ "$mode" == "--smoke" ]]; then
  sbatch --wait --output="$run/slurm/smoke_%j.out" --error="$run/slurm/smoke_%j.err" \
    srl/cluster/large_scale_scratch.sh --stage smoke --cuda-probe --execute
  cluster_exec --stage train --verify-smoke --execute
  exit 0
fi
cluster_exec --stage train --verify-smoke --execute
lock="$run/submission/submit.lock"
if ! mkdir "$lock"; then echo "Another submission is in progress." >&2; exit 2; fi
trap 'rmdir "$lock"' EXIT
shopt -s nullglob
active_jobs=$(squeue -h -u "$USER" -o '%A')
for previous in "$run"/submission/jobs/*.txt; do
  read -r previous_id < "$previous"
  for active_id in $active_jobs; do
    if [[ "$active_id" == "$previous_id" ]]; then
      echo "Scratch job $previous_id is still queued/running." >&2; exit 2
    fi
  done
done
args=(--stage train --execute)
if [[ "$mode" == "--resume" ]]; then
  checkpoint=$(realpath -e "${2:?Supply this scratch trial checkpoint}")
  case "$checkpoint" in "$run"/trials/D_seed0/checkpoints/*.pt) ;; *)
    echo "Resume checkpoint must belong to this scratch trial." >&2; exit 2;; esac
  args+=(--resume-from "$checkpoint")
elif [[ -e "$run/submission/first_job_id.txt" ]]; then
  echo "A production job was already submitted; inspect it and use --resume when appropriate." >&2
  exit 2
fi
job=$(sbatch --parsable --output="$run/slurm/train_%j.out" --error="$run/slurm/train_%j.err" \
  srl/cluster/large_scale_scratch.sh "${args[@]}")
job=${job%%;*}
[[ "$job" =~ ^[0-9]+$ ]] || { echo "Unexpected sbatch response: $job" >&2; exit 2; }
printf '%s\n' "$job" > "$run/submission/jobs/$job.txt"
if [[ ! -e "$run/submission/first_job_id.txt" ]]; then printf '%s\n' "$job" > "$run/submission/first_job_id.txt"; fi
echo "Submitted scratch D seed0 job $job. Existing C/D jobs were not changed."
