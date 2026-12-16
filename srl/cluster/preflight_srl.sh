#! /bin/bash

#SBATCH --job-name=srl_preflight
#SBATCH --output=/projects/rcpspst/SRL_models/report/srl_preflight_%j.out
#SBATCH --error=/projects/rcpspst/SRL_models/report/srl_preflight_%j.err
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
    exec /projects/rcpspst/SRL_models/venv/bin/python -m srl.cluster_preflight "$@"' \
  bash --config "${SRL_CONFIG:-srl/configs/cluster_pilot.json}" "$@"
