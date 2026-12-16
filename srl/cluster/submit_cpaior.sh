#!/usr/bin/env bash
set -euo pipefail

mode="${1:---dry-run}"
stage="${2:-}"
case "$mode" in
    --dry-run|--submit) ;;
    *) echo "Use --dry-run or --submit" >&2; exit 2 ;;
esac
case "$stage" in
    diagnostic-g|one-plan|timing-cpu|series-cpu|offline|checkpoint-cpu|checkpoint-cp|objective-cpu)
        partition=24CPUNodes
        resources=()
        ;;
    objective-cuda)
        partition=RTX8000Nodes
        resources=(--gres=gpu:1)
        ;;
    timing-cuda|series-cuda|checkpoint-cuda)
        partition=RTX6000Node
        resources=(--gres=gpu:1)
        ;;
    *) echo "Unknown CPAIOR stage: $stage" >&2; exit 2 ;;
esac
shift 2
if [[ -n "${CPAIOR_JOB_TAG:-}" ]]; then
    resources+=("--comment=$CPAIOR_JOB_TAG")
fi
if [[ -n "${CPAIOR_DEPENDENCY:-}" ]]; then
    resources+=("--dependency=$CPAIOR_DEPENDENCY" --kill-on-invalid-dep=yes)
fi
memory="${CPAIOR_MEMORY:-24G}"
walltime="${CPAIOR_WALLTIME:-08:00:00}"
if [[ "$stage" == checkpoint-cp ]]; then
    memory=24G
    walltime="${CPAIOR_WALLTIME:-02:30:00}"
fi

command=(sbatch --parsable "--partition=$partition" --ntasks=1
    "--cpus-per-task=${CPAIOR_CPUS:-4}" "--mem=$memory"
    "--time=$walltime"
    "--job-name=cpaior-$stage" --output=report/cpaior_%j.out
    "${resources[@]}" srl/cluster/cpaior.sh "$stage" "$@")
if [[ "$mode" == "--dry-run" ]]; then
    printf '%q ' "${command[@]}"
    printf '\n'
    exit 0
fi

cd "${CPAIOR_ROOT:-/projects/rcpspst/SRL_models}"
mkdir -p report
"${command[@]}"
