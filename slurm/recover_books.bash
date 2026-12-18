#!/bin/bash
#SBATCH --job-name=LOB_recover
#SBATCH --partition=c6420-ib100
#SBATCH --time=24:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --output=LOB_recover_%j.out
set -eo pipefail
if [[ $# == 0 ]]; then
    daily=results/cluster_comparison/slurm_120621/full_33/walk_forward_20261217_231631_110256/daily.csv
    [[ -s "$daily" ]] || { echo "Missing $daily" >&2; exit 1; }
    for isin in FR0010220475 FR0014000MR3; do
        [[ -s data/processed/FOB/LOB/${isin}_final_LOB.parquet.gzip ]] || exit 1
    done
    job=$(sbatch --parsable --array=0-1 "$0" worker)
    job=${job%%;*}
    echo "Recovery array $job -> results/recovery_$job"
    sbatch --dependency=afterok:"$job" --kill-on-invalid-dep=yes "$0" report "$job" "$daily"
    exit 0
fi
cd "$SLURM_SUBMIT_DIR"
module purge
module use /easybuild/AlmaLinux/8/skylake-avx512/mlxln5.5/foss2022b/modules/all
module load Python/3.10.4-GCCcore-12.2.0
source .venv/bin/activate
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
if [[ $1 == worker ]]; then
    assets=(FR0010220475 FR0014000MR3)
    isin=${assets[${SLURM_ARRAY_TASK_ID:?}]}
    exec .venv/bin/python -B -u src/models/cluster_full.py "data/processed/FOB/LOB/${isin}_final_LOB.parquet.gzip" --start 2023-10-02 --end 2023-10-31 --band-grid --output "results/recovery_${SLURM_ARRAY_JOB_ID:?}/books/$isin"
fi
exec .venv/bin/python -B -u src/models/current_panel.py "$3" "results/recovery_$2/panel" --replace-books "results/recovery_$2/books"
