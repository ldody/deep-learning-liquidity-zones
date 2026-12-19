#!/bin/bash
#SBATCH --job-name=LOB_depth
#SBATCH --output=LOB_depth_%A_%a.out
#SBATCH --partition=c6420-ib100
#SBATCH --cpus-per-task=1
#SBATCH --mem=16G
#SBATCH --time=02:00:00
set -euo pipefail
if [[ $# == 0 ]]; then
    cap=${CAP:-4}
    [[ $cap =~ ^[1-9][0-9]*$ ]] || exit 1
    mapfile -t assets < <(cut -d, -f2 data/assets.csv | tail -n +2)
    [[ ${#assets[@]} == 39 ]] || exit 1
    for isin in "${assets[@]}"; do
        for file in "data/processed/FOB/LOB/${isin}_final_LOB.parquet.gzip" "results/guarded_120875/$isin/"{minutes,zones}.parquet; do
            [[ -s "$file" ]] || { echo "Missing $file"; exit 1; }
        done
    done
    job=$(sbatch --parsable --array="0-38%$cap" "$0" worker)
    job=${job%%;*}
    echo "Array $job. Report results/depth_$job/report/REPORT.md"
    sbatch --dependency=afterok:"$job" --kill-on-invalid-dep=yes "$0" report "$job"
    exit 0
fi
cd "$SLURM_SUBMIT_DIR"
module purge
module use /easybuild/AlmaLinux/8/skylake-avx512/mlxln5.5/foss2022b/modules/all
module load Python/3.10.4-GCCcore-12.2.0
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
run=(.venv/bin/python -B -u src/models/dynamic_depth.py)
if [[ $1 == worker ]]; then
    isin=$(awk -F, -v row="$((SLURM_ARRAY_TASK_ID+2))" 'NR==row {print $2}' data/assets.csv)
    exec "${run[@]}" "results/depth_$SLURM_ARRAY_JOB_ID" --book "data/processed/FOB/LOB/${isin}_final_LOB.parquet.gzip"
elif [[ $1 == report ]]; then
    "${run[@]}" "results/depth_$2"
    tar -czf "depth_$2.tar.gz" -C "results/depth_$2" report
else
    exit 1
fi
