#!/bin/bash
#SBATCH --job-name=LOB_export
#SBATCH --output=LOB_export_%A_%a.out
#SBATCH --partition=c6420-ib100
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=00:59:00
set -eo pipefail
root=results/structure_120730_grid_v1
if [[ $# == 0 ]]; then
    [[ -s "$root/report/results.md" ]] || { echo "Wait for the corrected report"; exit 1; }
    job=$(sbatch --parsable --array=0-38%6 "$0" export)
    job=${job%%;*}
    echo "Export array $job"
    sbatch --dependency=afterok:"$job" --kill-on-invalid-dep=yes "$0" pack "$job"
    exit 0
fi
cd "$SLURM_SUBMIT_DIR"
if [[ $1 == pack ]]; then
    dir=results/guarded_$2
    for name in minutes zones; do
        files=("$dir"/*/"$name.parquet")
        [[ ${#files[@]} == 39 ]] || exit 1
    done
    tar -czf "guarded_$2.tar.gz" -C "$root" report -C "$SLURM_SUBMIT_DIR/$dir" .
    exit 0
fi
module purge
module use /easybuild/AlmaLinux/8/skylake-avx512/mlxln5.5/foss2022b/modules/all
module load Python/3.10.4-GCCcore-12.2.0
source .venv/bin/activate
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
isin=$(awk -F, -v row="$((SLURM_ARRAY_TASK_ID+2))" 'NR==row {print $2}' data/assets.csv)
case "$isin" in
    FR0010220475|FR0014000MR3) folder=results/recovery_120714/books/$isin ;;
    FR0000125007|FR0000125486|FR0010908533|FR0011981968|FR0000051807) folder=$root/fits/$isin ;;
    *) folder=results/cluster_comparison/slurm_120621/full_33/$isin ;;
esac
exec .venv/bin/python -B -u src/models/guarded_export.py "$folder" "results/guarded_$SLURM_ARRAY_JOB_ID/$isin" "$root/books/$isin/daily.csv"
