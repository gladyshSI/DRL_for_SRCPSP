#!/bin/bash
#SBATCH --job-name=srl_critic_rank
#SBATCH --output=/projects/rcpspst/SRL_models/report/srl_critic_rank_%j.out
#SBATCH --error=/projects/rcpspst/SRL_models/report/srl_critic_rank_%j.err
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --partition=RTX8000Nodes
#SBATCH --gres=gpu:1
#SBATCH --gres-flags=enforce-binding

set -euo pipefail
srun singularity exec --nv \
  --bind /projects/rcpspst/SRL_models:/projects/rcpspst/SRL_models \
  /apps/containerCollections/CUDA12/pytorch-NGC-25-01.sif \
  bash -c 'set -euo pipefail
    cd /projects/rcpspst/SRL_models
    export PYTHONUNBUFFERED=1
    export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
    export MKL_NUM_THREADS="$OMP_NUM_THREADS"
    exec /projects/rcpspst/SRL_models/venv/bin/python -m srl.diagnose_critic_ranking "$@"' \
  bash --config "${SRL_CONFIG:-srl/configs/weighted_diagnosis/weighted_diagnosis_aligned_independent.json}" "$@"
