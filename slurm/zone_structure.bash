#!/bin/bash
#SBATCH --job-name=LOB_structure
#SBATCH --partition=c6420-ib100
#SBATCH --time=24:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --output=LOB_structure_%A_%a.out
set -eo pipefail
base=results/cluster_comparison/slurm_120621/full_33
if [[ ${1:-} != worker && ${1:-} != report ]]; then
    [[ ${1:-} =~ ^[0-9]+$ ]] || { echo "Usage: bash $0 RECOVERY_ARRAY_ID" >&2; exit 2; }
    rec=results/recovery_$1
    [[ -s "$rec/panel/usable_minutes.csv" && -s "$rec/panel/comparison.csv" ]] || {
        echo "Wait for the recovery report under $rec/panel/" >&2; exit 1; }
    mapfile -t assets < <(tail -n +2 "$rec/panel/usable_minutes.csv" | cut -d, -f1 | sort -u)
    [[ ${#assets[@]} == 39 ]] || { echo "Expected 39 assets" >&2; exit 1; }
    folders=()
    for isin in "${assets[@]}"; do
        folder="$base/$isin"
        if [[ $isin == FR0010220475 || $isin == FR0014000MR3 ]]; then folder="$rec/books/$isin"; fi
        [[ -s "$folder/complete.json" && -s "$folder/chunks/000000.parquet" ]] || {
            echo "Missing data in $folder" >&2; exit 1; }
        folders+=("$folder")
    done
    if [[ ${DRY_RUN:-0} == 1 ]]; then printf '%s\n' "${folders[@]}"; exit 0; fi
    job=$(sbatch --parsable --array="0-38%${MAX_PARALLEL:-10}" "$0" worker "${folders[@]}")
    job=${job%%;*}
    echo "Structure array $job. Results in results/structure_$job/report"
    sbatch --dependency=afterok:"$job" --kill-on-invalid-dep=yes "$0" report "$job"
    exit 0
fi
cd "$SLURM_SUBMIT_DIR"
module purge
module use /easybuild/AlmaLinux/8/skylake-avx512/mlxln5.5/foss2022b/modules/all
module load Python/3.10.4-GCCcore-12.2.0
source .venv/bin/activate
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
if [[ $1 == worker ]]; then
    shift
    folders=("$@")
    folder=${folders[${SLURM_ARRAY_TASK_ID:?}]}
    exec .venv/bin/python -B -u src/models/zone_structure.py "$folder" "results/structure_${SLURM_ARRAY_JOB_ID:?}/books/${folder##*/}"
fi
exec .venv/bin/python -B -u src/models/structure_report.py "results/structure_$2/books" "results/structure_$2/report" --expected 39
