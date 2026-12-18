#!/bin/bash
#SBATCH --time=00:59:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=12G
#SBATCH --job-name=ANN_zones
#SBATCH --partition=c6420-ib100
#SBATCH --output=ANN_zones_%A_%a.out
#SBATCH --error=ANN_zones_%A_%a.err
set -eo pipefail
models=(frequency mlp cnn gru cnn_gru attention)

zone_book() {
    local asset=$1 recovery=$2
    if [[ $3 == gmm_k10_diag_guarded ]]; then
        echo "results/guarded_$recovery/$asset"
        return
    fi
    case "$asset" in
        FR0010220475|FR0014000MR3) echo "results/recovery_${recovery}/books/$asset" ;;
        FR0000125007|FR0000125486|FR0010908533|FR0011981968|FR0000051807)
            echo "results/structure_120730_grid_v1/fits/$asset" ;;
        *) echo "results/cluster_comparison/slurm_120621/full_33/$asset" ;;
    esac
}

if [[ $1 == pilot || $1 == full || $1 == continue ]]; then
    cap=${CAP:-6}
    [[ $cap =~ ^[1-9][0-9]*$ ]] || exit 1
    start=0
    folds=10
    if [[ $1 == continue ]]; then
        root="results/ann_zones/${2:?pilot cache job id}"
        [[ -s $root/pilot.csv ]] || { echo "Wait for pilot report"; exit 1; }
        start=6
        dependency=()
    else
        rec=${2:?recovery array id}
        setting=${3:?clustering setting}
        label=${4:?start or end}
        [[ $label == start || $label == end ]] || exit 1
        [[ $1 == pilot ]] && folds=1
        mapfile -t assets < <(cut -d, -f2 data/assets.csv | tail -n +2)
        [[ ${#assets[@]} == 39 ]] || exit 1
        for asset in "${assets[@]}"; do
            book=$(zone_book "$asset" "$rec" "$setting")
            if [[ $setting == gmm_k10_diag_guarded ]]; then
                [[ -s $book/zones.parquet && -s $book/minutes.parquet ]] ||
                    { echo "Missing guarded export $book"; exit 1; }
                continue
            fi
            if [[ $book == */structure_120730_grid_v1/* ]]; then
                [[ -s results/structure_120730_grid_v1/books/$asset/verified ]] ||
                    { echo "Wait for grid recovery of $asset"; exit 1; }
            fi
            [[ -s $book/complete.json ]] && grep -Fq "\"$setting\"" "$book/config.json" ||
                { echo "Missing book or setting for $asset"; exit 1; }
        done
        prep=$(sbatch --parsable --array="0-38%$cap" "$0" cache "$rec" "$setting" "$label")
        prep=${prep%%;*}
        root=results/ann_zones/$prep
        dependency=(--dependency=afterok:"$prep" --kill-on-invalid-dep=yes)
    fi
    echo "Output $root"
    job=$(sbatch --parsable "${dependency[@]}" --array="$start-$((6*folds-1))%$cap" "$0" train "$root")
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
runner=(.venv/bin/python -B -u src/models/zone_segmentation.py)
case "$1" in
    cache)
        isin=$(awk -F, -v row="$((SLURM_ARRAY_TASK_ID+2))" 'NR==row {print $2}' data/assets.csv)
        book=$(zone_book "$isin" "$2" "$3")
        exec .venv/bin/python -B -u src/models/zone_dataset.py "$book" "$3" "results/ann_zones/$SLURM_ARRAY_JOB_ID/cache" --bar-label "$4" ;;
    train)
        id=${SLURM_ARRAY_TASK_ID:?}
        exec "${runner[@]}" "$2" "${models[id%6]}" --fold "$((id/6))" ;;
    report)
        "${runner[@]}" "$2" report --nfolds "$3"
        if [[ $3 == 1 ]]; then cp "$2/ranking.csv" "$2/pilot.csv"; fi ;;
    *) echo "Use bash slurm/ANN_zones.bash pilot EXPORT_OR_RECOVERY_ID SETTING start|end"; exit 1 ;;
esac
