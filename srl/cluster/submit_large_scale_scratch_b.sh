#!/bin/bash
# One B/seed0 run. Submission is explicit and never changes existing experiments.
set -euo pipefail
cd /projects/rcpspst/SRL_models
export SCRATCH_B_CONFIG="${SCRATCH_B_CONFIG:-srl/configs/large_scale_scratch_b/seed0.json}"
export PYTHONDONTWRITEBYTECODE=1
mode="${1:---dry-run}"
case "$mode" in --dry-run|--smoke|--submit|--resume) ;; *)
  echo "Usage: $0 [--dry-run|--smoke|--submit|--resume CHECKPOINT]" >&2; exit 2;; esac
if [[ "$mode" == "--resume" ]]; then
  [[ $# == 2 ]] || { echo "Supply exactly one checkpoint for --resume." >&2; exit 2; }
else
  [[ $# -le 1 ]] || { echo "Unexpected extra arguments." >&2; exit 2; }
fi
cluster_exec() {
  singularity exec \
    --bind /projects/rcpspst/SRL_models:/projects/rcpspst/SRL_models \
    /apps/containerCollections/CUDA12/pytorch-NGC-25-01.sif \
    /projects/rcpspst/SRL_models/venv/bin/python -m srl.large_scale_scratch_b \
    --config "$SCRATCH_B_CONFIG" "$@"
}
echo "Scratch B seed0: 2000 episodes; dense rewards, three-step TD only."
echo "One GPU, four CPUs, RTX8000Nodes; pretrained frozen buffers."
if [[ "$mode" == "--dry-run" ]]; then
  cluster_exec --stage plan
  exit 0
fi
scontrol show partition RTX8000Nodes >/dev/null
echo "Checking authoritative data and protocol (preflight)..."
cluster_exec --stage preflight --execute
echo "Resolving the isolated scratch B output directory..."
run=$(cluster_exec --print-directory)
case "$run" in /projects/rcpspst/SRL_models/data/structured_rl/large_scale_scratch_b/*) ;; *)
  echo "Unexpected scratch B output directory: $run" >&2; exit 2;; esac
mkdir -p "$run/slurm" "$run/submission/jobs" report
lock="$run/submission/submit.lock"
if ! mkdir "$lock"; then echo "Another scratch B submission is in progress." >&2; exit 2; fi
trap 'rmdir "$lock"' EXIT
shopt -s nullglob
active_jobs=$(squeue -h -u "$USER" -o '%A')
for previous in "$run"/submission/jobs/*.txt; do
  read -r previous_id < "$previous"
  for active_id in $active_jobs; do
    if [[ "$active_id" == "$previous_id" ]]; then
      echo "Scratch B job $previous_id is still queued/running. Inspect its Slurm log." >&2; exit 2
    fi
  done
done
if [[ "$mode" == "--smoke" ]]; then
  args=(--stage smoke --cuda-probe --execute)
  label=smoke
else
  echo "Checking completed GPU smoke proof (runtime is checked in the GPU allocation)..."
  cluster_exec --stage train --verify-smoke --execute
  args=(--stage train --execute)
  label=train
  if [[ "$mode" == "--resume" ]]; then
    checkpoint=$(realpath -e "$2")
    case "$checkpoint" in "$run"/trials/B_seed0/checkpoints/*.pt) ;; *)
      echo "Resume checkpoint must belong to this scratch B trial." >&2; exit 2;; esac
    args+=(--resume-from "$checkpoint")
  elif [[ -e "$run/submission/first_job_id.txt" ]]; then
    echo "Production was already submitted; inspect it and use --resume when appropriate." >&2; exit 2
  fi
fi
job=$(sbatch --parsable --output="$run/slurm/${label}_%j.out" --error="$run/slurm/${label}_%j.err" \
  srl/cluster/large_scale_scratch_b.sh "${args[@]}")
job=${job%%;*}
[[ "$job" =~ ^[0-9]+$ ]] || { echo "Unexpected sbatch response: $job" >&2; exit 2; }
printf '%s\n' "$job" > "$run/submission/jobs/$job.txt"
if [[ "$label" == train && ! -e "$run/submission/first_job_id.txt" ]]; then
  printf '%s\n' "$job" > "$run/submission/first_job_id.txt"
fi
echo "Submitted scratch B $label job $job. Logs: $run/slurm/${label}_${job}.{out,err}"
if [[ "$label" == smoke ]]; then
  echo "Smoke submission returns immediately. Wait for COMPLETED, then run: bash $0 --submit"
fi
