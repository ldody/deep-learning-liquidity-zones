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
    echo "$count LOB files, dates $1 through $2, limit ${3:-0} (0 = all)"
    submit=(sbatch --parsable --array="0-$((count-1))%${MAX_PARALLEL:-10}" "$0" --worker "$1" "$2" "${3:-0}" "${PER_DAY:-0}" "${books[@]}")
    if [[ ${DRY_RUN:-0} == 1 ]]; then
        printf '%q ' "${submit[@]}"
        echo
        job=ARRAY_ID
    else
        job=$("${submit[@]}")
        job=${job%%;*}
        echo "Clustering array $job"
    fi
    if (( wf )); then
        follow=(sbatch "--dependency=afterok:$job" --kill-on-invalid-dep=yes slurm/cluster_walk_forward.bash "$job" "$count")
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
start=$2 end=$3 limit=$4 per_day=$5
shift 5
books=("$@")
book=${books[${SLURM_ARRAY_TASK_ID:?}]}
asset=${book##*/}
output="results/cluster_comparison/slurm_${SLURM_ARRAY_JOB_ID}/${SLURM_ARRAY_TASK_ID}_${asset%%_*}"
echo "$book $start $end limit=$limit per_day=$per_day -> $output"
module purge
module use /easybuild/AlmaLinux/8/skylake-avx512/mlxln5.5/foss2022b/modules/all
module load Python/3.10.4-GCCcore-12.2.0
source .venv/bin/activate
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
exec .venv/bin/python -u src/models/cluster_comparison.py "$book" \
    --start "$start" --end "$end" --limit "$limit" --per-day "$per_day" --output "$output"
