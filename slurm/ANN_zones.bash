#!/bin/bash
#SBATCH --time=24:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=12G
#SBATCH --job-name=ANN_zones
#SBATCH --partition=c6420-ib100
#SBATCH --output=ANN_zones_%A_%a.out
#SBATCH --error=ANN_zones_%A_%a.err
set -eo pipefail
models=(frequency pivot logistic linear_svm mlp cnn gru cnn_gru attention)

zone_book() {
    local asset=$1 recovery=$2
    echo "results/guarded_$recovery/$asset"
}

if [[ $1 == pilot || $1 == full || $1 == resume || $1 == continue ]]; then
    cap=${CAP:-6}
    [[ $cap =~ ^[1-9][0-9]*$ ]] || exit 1
    start=0
    folds=10
    if [[ $1 == resume ]]; then
        root="results/ann_study/${2:?cache job id}"
        folds=${3:?1 or 10}
        [[ $folds == 1 || $folds == 10 ]] && [[ -d $root/cache ]] || exit 1
        dependency=()
    elif [[ $1 == continue ]]; then
        root="results/ann_study/${2:?pilot cache job id}"
        [[ -s $root/pilot.csv ]] || { echo "Wait for pilot report"; exit 1; }
        start=9
        dependency=()
    else
        rec=${2:?recovery array id}
        setting=${3:?clustering setting}
        [[ $setting == gmm_k10_diag_guarded ]] || exit 1
        label=${4:?start or end}
        [[ $label == start || $label == end ]] || exit 1
        [[ $1 == pilot ]] && folds=1
        mapfile -t assets < <(cut -d, -f2 data/assets.csv | tail -n +2)
        [[ ${#assets[@]} == 39 ]] || exit 1
        for asset in "${assets[@]}"; do
            book=$(zone_book "$asset" "$rec" "$setting")
            [[ -s $book/zones.parquet && -s $book/minutes.parquet ]] ||
                { echo "Missing guarded export $book"; exit 1; }
        done
        prep=$(sbatch --parsable --array="0-38%$cap" "$0" cache "$rec" "$setting" "$label")
        prep=${prep%%;*}
        root=results/ann_study/$prep
        dependency=(--dependency=afterok:"$prep" --kill-on-invalid-dep=yes)
    fi
    echo "Output $root"
    job=$(sbatch --parsable "${dependency[@]}" --array="$start-$((9*folds-1))%$cap" "$0" train "$root")
    job=${job%%;*}
    echo "Training array $job"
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
    cache)
        isin=$(awk -F, -v row="$((SLURM_ARRAY_TASK_ID+2))" 'NR==row {print $2}' data/assets.csv)
        book=$(zone_book "$isin" "$2" "$3")
        exec .venv/bin/python -B -u src/models/zone_dataset.py "$book" "$3" "results/ann_study/$SLURM_ARRAY_JOB_ID/cache" --bar-label "$4" ;;
    train)
        id=${SLURM_ARRAY_TASK_ID:?}
        exec "${runner[@]}" "$2" "${models[id%9]}" --fold "$((id/9))" ;;
    report)
        "${runner[@]}" "$2" report --nfolds "$3"
        if [[ $3 == 1 ]]; then cp "$2/ranking.csv" "$2/pilot.csv"; fi ;;
    *) echo "Use bash slurm/ANN_zones.bash pilot EXPORT_OR_RECOVERY_ID SETTING start|end"; exit 1 ;;
esac
