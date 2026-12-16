#!/usr/bin/env bash
set -euo pipefail

stage="$1"
shift
root="${CPAIOR_ROOT:-/projects/rcpspst/SRL_models}"
container="${CPAIOR_CONTAINER:-/apps/containerCollections/CUDA12/pytorch-NGC-25-01.sif}"
cp_home="${CPAIOR_CP_HOME:-/apps/CPLEX_Studio2211}"
runtime=(singularity exec)
case "$stage" in
    objective-cuda)
        partition=RTX8000Nodes
        device=cuda
        runtime+=(--nv)
        ;;
    timing-cuda|series-cuda|checkpoint-cuda)
        partition=RTX6000Node
        device=cuda
        runtime+=(--nv)
        ;;
    diagnostic-g|one-plan|timing-cpu|series-cpu|offline|checkpoint-cpu|checkpoint-cp|objective-cpu)
        partition=24CPUNodes
        device=cpu
        export CUDA_VISIBLE_DEVICES=""
        ;;
    *) echo "Unknown CPAIOR stage $stage" >&2; exit 2 ;;
esac
if [[ "${SLURM_JOB_PARTITION:-}" != "$partition" ]]; then
    echo "$stage requires $partition" >&2
    exit 2
fi
runtime+=(--bind "$root:$root")
case "$stage" in
    timing-cpu|series-*|checkpoint-cp)
        runtime+=(--bind "$cp_home:$cp_home")
        cp=(--execfile "${CPAIOR_CP_EXECFILE:-$cp_home/cpoptimizer/bin/x86-64_linux/cpoptimizer}")
        ;;
    *) cp=() ;;
esac
runtime+=("$container" "${CPAIOR_PYTHON:-$root/venv/bin/python}")
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"
export MKL_NUM_THREADS="$OMP_NUM_THREADS" OPENBLAS_NUM_THREADS="$OMP_NUM_THREADS"
cd "$root"
case "$stage" in
    objective-*) exec srun "${runtime[@]}" -m srl.cpaior.objective_comparison worker "$@" ;;
    checkpoint-*) exec srun "${runtime[@]}" -m srl.cpaior.checkpoint_benchmark worker "${cp[@]}" "$@" ;;
    series-*) exec srun "${runtime[@]}" -m srl.cpaior.runner run "${cp[@]}" "$@" --device "$device" ;;
    offline) exec srun "${runtime[@]}" -m srl.cpaior.offline "$@" ;;
    *) exec srun "${runtime[@]}" -m srl.cpaior.pilot "$stage" "${cp[@]}" "$@" ;;
esac
