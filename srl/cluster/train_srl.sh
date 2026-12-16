#! /bin/bash

#SBATCH --job-name=srl_train
#SBATCH --output=/projects/rcpspst/SRL_models/report/srl_train_%A_%a.out
#SBATCH --error=/projects/rcpspst/SRL_models/report/srl_train_%A_%a.err
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --partition=RTX8000Nodes
#SBATCH --gres=gpu:1
#SBATCH --gres-flags=enforce-binding
#SBATCH --array=0-3
#SBATCH --signal=USR1@120

set -euo pipefail

srun singularity exec --nv \
  --bind /projects/rcpspst/SRL_models:/projects/rcpspst/SRL_models \
  /apps/containerCollections/CUDA12/pytorch-NGC-25-01.sif \
  bash -c 'set -euo pipefail
    cd /projects/rcpspst/SRL_models
    export PYTHONUNBUFFERED=1
    export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
    export MKL_NUM_THREADS="$OMP_NUM_THREADS"
    exec /projects/rcpspst/SRL_models/venv/bin/python -m srl.run_srl_experiment "$@"' \
  bash --config "${SRL_CONFIG:-srl/configs/cluster_pilot.json}" --stage train --execute "$@"
