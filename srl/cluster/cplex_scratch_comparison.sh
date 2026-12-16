#!/bin/bash
#SBATCH --job-name=cp_scratch_compare
#SBATCH --output=/projects/rcpspst/SRL_models/report/cp_scratch_%A_%a.out
#SBATCH --error=/projects/rcpspst/SRL_models/report/cp_scratch_%A_%a.err
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=24G
#SBATCH --partition=24CPUNodes
#SBATCH --time=02:20:00
#SBATCH --signal=USR1@120

set -euo pipefail
if [[ "${SLURM_JOB_PARTITION:-}" != "24CPUNodes" || "${SLURM_CPUS_PER_TASK:-}" != "2" ]]; then
  echo "This experiment requires 2 CPUs on 24CPUNodes." >&2
  exit 2
fi
srun singularity exec \
  --bind /projects/rcpspst/SRL_models:/projects/rcpspst/SRL_models \
  --bind /apps/CPLEX_Studio2211:/apps/CPLEX_Studio2211 \
  /apps/containerCollections/CUDA12/pytorch-NGC-25-01.sif \
  bash -c 'set -euo pipefail
    cd /projects/rcpspst/SRL_models
    export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
    export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
    exec /projects/rcpspst/SRL_models/venv/bin/python -m srl.cplex_scratch_comparison "$@"' \
  bash --config "${CP_SCRATCH_CONFIG:-srl/configs/cplex_scratch_comparison/main.json}" "$@"
