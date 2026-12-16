#!/bin/bash
#SBATCH --job-name=combined_coaml_report
#SBATCH --output=/projects/rcpspst/SRL_models/report/combined_coaml_report_%j.out
#SBATCH --error=/projects/rcpspst/SRL_models/report/combined_coaml_report_%j.err
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=24G
#SBATCH --partition=24CPUNodes
#SBATCH --time=02:20:00

set -euo pipefail
# Reporting uses no GPU and launches neither solver search nor training.
unset SINGULARITY_NV APPTAINER_NV
srun singularity exec \
  --bind /projects/rcpspst/SRL_models:/projects/rcpspst/SRL_models \
  /apps/containerCollections/CUDA12/pytorch-NGC-25-01.sif \
  bash -c 'set -euo pipefail
    cd /projects/rcpspst/SRL_models
    export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
    export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
    exec /projects/rcpspst/SRL_models/venv/bin/python -m srl.combined_research_report "$@"' \
  bash "$@"
