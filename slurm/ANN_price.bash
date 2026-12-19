#!/bin/bash
#SBATCH --time=24:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=12G
#SBATCH --job-name=ANN_price
#SBATCH --partition=c6420-ib100
#SBATCH --output=ANN_price_%A_%a.out
#SBATCH --error=ANN_price_%A_%a.err
set -eo pipefail
models=(asset_frequency price_cnn tick_cnn tick_decoder tick_focal)
if [[ $1 == pilot || $1 == full ]]; then
    root="results/ann_study/${2:?cache ID required}"
    cap=${CAP:-5}
    [[ $cap =~ ^[1-9][0-9]*$ ]] || exit 1
    shopt -s nullglob
    files=("$root"/cache/*.npz)
    [[ ${#files[@]} == 39 ]] || { echo "Expected 39 cache files under $root/cache"; exit 1; }
    folds=10
    [[ $1 == pilot ]] && folds=1
    job=$(sbatch --parsable --array="0-$((5*folds-1))%$cap" "$0" train "$root")
    job=${job%%;*}
    echo "Training array $job, output $root/price_v1"
    sbatch --dependency=afterok:"$job" --kill-on-invalid-dep=yes "$0" report "$root" "$folds"
    exit 0
fi

cd "${SLURM_SUBMIT_DIR:?}"
module purge
module use /easybuild/AlmaLinux/8/skylake-avx512/mlxln5.5/foss2022b/modules/all
module load Python/3.10.4-GCCcore-12.2.0
source .venv/bin/activate
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export TF_NUM_INTRAOP_THREADS=${SLURM_CPUS_PER_TASK:-4} TF_NUM_INTEROP_THREADS=1
runner=(.venv/bin/python -B -u src/models/ann_study.py)
case "$1" in
    train)
        id=${SLURM_ARRAY_TASK_ID:?}
        exec "${runner[@]}" "$2" "${models[id%5]}" --fold "$((id/5))" ;;
    report)
        exec "${runner[@]}" "$2" price_report --nfolds "$3" ;;
    *) echo "bash slurm/ANN_price.bash pilot|full CACHE_ID"; exit 1 ;;
esac
