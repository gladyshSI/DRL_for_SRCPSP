#!/bin/bash
#SBATCH --job-name=scratch_B_seed0
#SBATCH --output=/projects/rcpspst/SRL_models/report/scratch_B_%j.out
#SBATCH --error=/projects/rcpspst/SRL_models/report/scratch_B_%j.err
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --partition=RTX8000Nodes
#SBATCH --gres=gpu:1
#SBATCH --gres-flags=enforce-binding
#SBATCH --signal=USR1@120

set -euo pipefail
if [[ "${SLURM_JOB_PARTITION:-}" != "RTX8000Nodes" || -n "${SLURM_ARRAY_TASK_ID:-}" ]]; then
  echo "Use one non-array allocation on RTX8000Nodes." >&2
  exit 2
fi
srun singularity exec --nv \
  --bind /projects/rcpspst/SRL_models:/projects/rcpspst/SRL_models \
  /apps/containerCollections/CUDA12/pytorch-NGC-25-01.sif \
  bash -c 'set -euo pipefail
    cd /projects/rcpspst/SRL_models
    export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
    export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
    export MKL_NUM_THREADS="$OMP_NUM_THREADS"
    exec /projects/rcpspst/SRL_models/venv/bin/python -m srl.large_scale_scratch_b "$@"' \
  bash --config "${SCRATCH_B_CONFIG:-srl/configs/large_scale_scratch_b/seed0.json}" "$@"
