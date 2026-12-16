#!/bin/bash
#SBATCH --job-name=scratch_D_seed0
#SBATCH --output=/projects/rcpspst/SRL_models/report/scratch200_%j.out
#SBATCH --error=/projects/rcpspst/SRL_models/report/scratch200_%j.err
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --partition=RTX6000Node
#SBATCH --gres=gpu:1
#SBATCH --gres-flags=enforce-binding
#SBATCH --signal=USR1@120

set -euo pipefail
if [[ "${SLURM_JOB_PARTITION:-}" != "RTX6000Node" || -n "${SLURM_ARRAY_TASK_ID:-}" ]]; then
  echo "Use one non-array allocation on RTX6000Node." >&2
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
    exec /projects/rcpspst/SRL_models/venv/bin/python -m srl.large_scale_scratch "$@"' \
  bash --config "${SCRATCH200_CONFIG:-srl/configs/large_scale_scratch/seed0.json}" "$@"
