#! /bin/bash
# Run on the cluster login node; no job is submitted by local dry runs.
set -euo pipefail

cd /projects/rcpspst/SRL_models
mkdir -p report
export SRL_CONFIG="${SRL_CONFIG:-srl/configs/cluster_pilot.json}"

task_count=$(singularity exec \
  --bind /projects/rcpspst/SRL_models:/projects/rcpspst/SRL_models \
  /apps/containerCollections/CUDA12/pytorch-NGC-25-01.sif \
  bash -c 'cd /projects/rcpspst/SRL_models && exec /projects/rcpspst/SRL_models/venv/bin/python -m srl.run_srl_experiment --config "$1" --count-tasks' \
  bash "$SRL_CONFIG")
if [[ ! "$task_count" =~ ^[1-9][0-9]*$ ]]; then
  echo "Could not determine the task count: $task_count" >&2
  exit 1
fi

preflight=$(sbatch --parsable srl/cluster/preflight_srl.sh)
preflight=${preflight%%;*}
training=$(sbatch --parsable --dependency="afterok:$preflight" --array="0-$((task_count - 1))" srl/cluster/train_srl.sh)
training=${training%%;*}
comparison=$(sbatch --parsable --dependency="afterok:$training" srl/cluster/compare_srl.sh)
echo "Preflight: $preflight; training array: $training; validation comparison: $comparison"
