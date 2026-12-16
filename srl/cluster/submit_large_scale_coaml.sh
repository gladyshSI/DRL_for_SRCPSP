#!/bin/bash
# Dry run by default. No resource/account/time/memory changes are introduced.
set -euo pipefail
cd /projects/rcpspst/SRL_models
export COAML200_CONFIG="${COAML200_CONFIG:-srl/configs/large_scale_coaml/main.json}"
mode="${1:---dry-run}"
if [[ "$mode" != "--dry-run" && "$mode" != "--submit" ]]; then
  echo "Usage: $0 [--dry-run|--submit]" >&2
  exit 2
fi
echo "A sparse TD3; B dense TD3; C sparse balanced; D dense balanced"
echo "Each arm uses seeds 0,1,2; task index = arm_index*3+seed."
echo "1 GPU, 4 CPUs, RTX8000Nodes; existing CUDA container."
echo "sbatch --array=0-11 srl/cluster/large_scale_coaml.sh --stage train --execute"
if [[ "$mode" == "--submit" ]]; then
  task_count=$(singularity exec \
    --bind /projects/rcpspst/SRL_models:/projects/rcpspst/SRL_models \
    /apps/containerCollections/CUDA12/pytorch-NGC-25-01.sif \
    /projects/rcpspst/SRL_models/venv/bin/python -m srl.large_scale_coaml \
    --config "$COAML200_CONFIG" --count-tasks)
  if [[ "$task_count" != "12" ]]; then
    echo "This helper is for the reviewed 12-run matrix; inspect --stage plan for the changed configuration." >&2
    exit 2
  fi
  mkdir -p report
  sbatch --array=0-11 srl/cluster/large_scale_coaml.sh --stage train --execute
fi
