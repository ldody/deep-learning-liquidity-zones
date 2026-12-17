#!/bin/bash
#SBATCH --job-name=LOB_compare
#SBATCH --partition=c6420-ib100
#SBATCH --time=24:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --output=LOB_compare_%A_%a.out

set -eo pipefail
# Submit from the repository root. Freeze the input list at submission.
if [[ ${1:-} != --worker ]]; then
    wf=0
    if [[ ${1:-} == --walk-forward ]]; then
        wf=1
        shift
    fi
    if [[ $# -lt 2 || $# -gt 3 ]]; then
        echo "Usage: bash $0 [--walk-forward] START_DATE END_DATE [minutes_per_asset]" >&2
        exit 2
    fi
    if (( wf )) && [[ ${3:-0} != 0 ]]; then
        echo "Use PER_DAY for a walk-forward pilot instead of a total minute limit" >&2
        exit 2
    fi
    shopt -s nullglob
    books=(data/processed/FOB/LOB/*_final_LOB.parquet*)
    count=${#books[@]}
    (( count > 0 )) || { echo "No final LOB files under the project root" >&2; exit 1; }
    resume=${RESUME_JOB:-new}
    if [[ $resume != new ]]; then
        [[ $resume =~ ^[0-9]+$ && ( -d results/cluster_comparison/slurm_$resume || ${WAIT_FOR_ARRAY:-0} == 1 ) ]] || {
            echo "RESUME_JOB must identify an existing clustering array directory" >&2
            exit 2
        }
    fi
    if [[ $resume != new ]]; then
        configs=(results/cluster_comparison/slurm_"$resume"/full_33/*/config.json)
        if (( ! ${#configs[@]} )) || ! grep -q '"elc_v2"' "${configs[0]}"; then
            echo "Resume requires an existing ELC run. Unset RESUME_JOB and WAIT_FOR_ARRAY for a fresh run." >&2
            exit 2
        fi
    fi
    [[ ${STRIDE:-1} =~ ^[1-9][0-9]*$ && ${REPLAY_JOB:-0} =~ ^[0-9]+$ ]] || exit 2
    echo "Stride ${STRIDE:-1} minutes, replay ${REPLAY_JOB:-0} (0 = fit)"
    echo "$count LOB files, 33 settings, dates $1 through $2, limit ${3:-0} (0 = all)"
    submit=(sbatch --parsable --array="0-$((count-1))%${MAX_PARALLEL:-10}")
    if [[ ${WAIT_FOR_ARRAY:-0} == 1 ]]; then
        [[ $resume != new ]] || { echo "WAIT_FOR_ARRAY requires RESUME_JOB" >&2; exit 2; }
        submit+=("--dependency=afterany:$resume")
    fi
    submit+=("$0" --worker "$1" "$2" "${3:-0}" "${PER_DAY:-0}" "$resume" "${books[@]}")
    if [[ ${DRY_RUN:-0} == 1 ]]; then
        printf '%q ' "${submit[@]}"
        echo
        job=ARRAY_ID
    else
        job=$("${submit[@]}")
        job=${job%%;*}
        echo "Clustering array $job"
    fi
    root_id=$resume
    if [[ $root_id == new ]]; then root_id=$job; fi
    echo "Results: results/cluster_comparison/slurm_${root_id}/full_33/"
    if (( wf )); then
        follow=(sbatch "--dependency=afterok:$job" --kill-on-invalid-dep=yes slurm/cluster_walk_forward.bash "$root_id" "$count" --full-grid)
        if [[ ${DRY_RUN:-0} == 1 ]]; then
            printf '%q ' "${follow[@]}"
            echo
        else
            "${follow[@]}"
        fi
    fi
    exit 0
fi

cd "$SLURM_SUBMIT_DIR"
start=$2 end=$3 limit=$4 per_day=$5 resume=$6
shift 6
books=("$@")
book=${books[${SLURM_ARRAY_TASK_ID:?}]}
asset=${book##*/}
if [[ $resume == new ]]; then resume=$SLURM_ARRAY_JOB_ID; fi
root="results/cluster_comparison/slurm_${resume}"
output="$root/full_33/${asset%%_*}"
echo "$book $start $end limit=$limit per_day=$per_day -> $output"
module purge
module use /easybuild/AlmaLinux/8/skylake-avx512/mlxln5.5/foss2022b/modules/all
module load Python/3.10.4-GCCcore-12.2.0
source .venv/bin/activate
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
extra=(--stride "${STRIDE:-1}")
if [[ ${REPLAY_JOB:-0} != 0 ]]; then
    extra+=(--replay "results/cluster_comparison/slurm_${REPLAY_JOB}/full_33/${asset%%_*}")
fi
exec .venv/bin/python -B -u src/models/cluster_full.py "$book" --max-ticks "${MAX_TICKS:-10}" --density "${DENSITY:-1.5}" \
    --start "$start" --end "$end" --limit "$limit" --per-day "$per_day" --output "$output" "${extra[@]}"
