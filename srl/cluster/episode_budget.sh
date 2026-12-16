#!/usr/bin/env bash
# Submit the CPAIOR stopping-budget study from the project root on Occidata.
set -euo pipefail

root="${CPAIOR_ROOT:-/projects/rcpspst/SRL_models}"
study="${CPAIOR_STUDY:-$root/data/structured_rl/cpaior/checkpoint-study}"
cd "$root"
script=srl/cluster/episode_budget.sh

case "${1:-}" in
    submit|dry-run)
        mode=$1
        if [[ "$mode" == submit ]]; then
            [[ -f "$study/protocol-lock.json" ]] || { echo "Missing $study/protocol-lock.json" >&2; exit 1; }
            mkdir -p report
        fi
        opts=(--parsable --ntasks=1 --cpus-per-task=4 --mem=24G --kill-on-invalid-dep=yes)
        submit_job() {
            if [[ "$mode" == dry-run ]]; then
                printf '%q ' sbatch "${opts[@]}" "$@" >&2
                printf '\n' >&2
                echo 12345
            else
                sbatch "${opts[@]}" "$@"
            fi
        }
        gpu=$(submit_job --array=0-11 --partition=RTX6000Node --gres=gpu:1 --time=03:00:00 \
            --job-name=cpaior-budget-replay --output=report/cpaior_budget_replay_%A_%a.out "$script" replay)
        cpu=$(submit_job --array=0-11 --partition=24CPUNodes --time=02:00:00 --dependency="aftercorr:${gpu%%;*}" \
            --job-name=cpaior-budget-score --output=report/cpaior_budget_score_%A_%a.out "$script" score)
        report=$(submit_job --partition=24CPUNodes --time=00:20:00 --dependency="afterok:${cpu%%;*}" \
            --job-name=cpaior-budget-report --output=report/cpaior_budget_report_%j.out "$script" report)
        printf 'Replay %s, scoring %s, report %s\n' "$gpu" "$cpu" "$report"
        ;;
    replay|score|report)
        phase=$1
        runtime=(singularity exec)
        args=("$phase" --root "$study")
        if [[ "$phase" == replay ]]; then
            runtime+=(--nv)
        else
            export CUDA_VISIBLE_DEVICES=""
        fi
        if [[ "$phase" != report ]]; then
            args+=(--task "${SLURM_ARRAY_TASK_ID:?Missing array index}")
        fi
        export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
        export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"
        export MKL_NUM_THREADS="$OMP_NUM_THREADS" OPENBLAS_NUM_THREADS="$OMP_NUM_THREADS"
        exec srun "${runtime[@]}" --bind "$root:$root" \
            "${CPAIOR_CONTAINER:-/apps/containerCollections/CUDA12/pytorch-NGC-25-01.sif}" \
            "${CPAIOR_PYTHON:-$root/venv/bin/python}" -m srl.cpaior.episode_budget "${args[@]}"
        ;;
    *) echo "Use: bash $script dry-run | submit" >&2; exit 2 ;;
esac
