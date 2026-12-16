#!/bin/bash
#SBATCH --job-name=duration_laws
#SBATCH --output=duration_laws_%A_%a.out
#SBATCH --error=duration_laws_%A_%a.err
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=24G
#SBATCH --partition=24CPUNodes
#SBATCH --time=02:20:00
#SBATCH --signal=USR1@120

set -euo pipefail
if [[ "${SLURM_JOB_PARTITION:-}" != "24CPUNodes" || "${SLURM_CPUS_PER_TASK:-}" != "2" ]]; then
  echo "Duration-law experiments require 2 CPUs on 24CPUNodes." >&2
  exit 2
fi
root="${DURATION_LAW_ROOT:-/projects/rcpspst/SRL_models}"
container="${DURATION_LAW_CONTAINER:-/apps/containerCollections/CUDA12/pytorch-NGC-25-01.sif}"
cp_home="${DURATION_LAW_CP_HOME:-/apps/CPLEX_Studio2211}"
export CUDA_VISIBLE_DEVICES="" PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
cd "$root"
srun singularity exec --bind "$root:$root" --bind "$cp_home:$cp_home" "$container" \
  "${DURATION_LAW_PYTHON:-$root/venv/bin/python}" -m srl.duration_law_comparison \
  --config "${DURATION_LAW_CONFIG:-srl/configs/duration_law_comparison/main.json}" "$@"
