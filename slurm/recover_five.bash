#!/bin/bash
#SBATCH --job-name=LOB_five
#SBATCH --partition=c6420-ib100
#SBATCH --time=00:59:00
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --output=LOB_five_%A_%a.out
set -eo pipefail
assets=(FR0000125007 FR0000125486 FR0010908533 FR0011981968 FR0000051807)
root=results/structure_120730_grid_v1
old=results/structure_120730/books
if [[ $# == 0 ]]; then
    active=$(squeue -h -u "$USER" -n LOB_five -o '%i')
    [[ -z $active ]] || { echo "Recovery already active: $active"; exit 1; }
    for isin in "${assets[@]}"; do
        [[ -s data/processed/FOB/LOB/${isin}_final_LOB.parquet.gzip ]] || { echo "Missing $isin"; exit 1; }
    done
    files=("$old"/*/daily.csv)
    [[ ${#files[@]} == 39 ]] || { echo "Expected 39 prior summaries"; exit 1; }
    # Each pass resumes from the last atomic 100-minute checkpoint.
    dep=()
    for stage in fit fit fit replay replay report; do
        array=(--array=0-4)
        if [[ $stage == report ]]; then array=(); fi
        job=$(sbatch --parsable "${array[@]}" "${dep[@]}" "$0" "$stage")
        job=${job%%;*}
        echo "$stage job $job"
        dep=(--dependency="afterany:$job")
    done
    echo "Output $root/report"
    exit 0
fi
cd "${SLURM_SUBMIT_DIR:?}"
module purge
module use /easybuild/AlmaLinux/8/skylake-avx512/mlxln5.5/foss2022b/modules/all
module load Python/3.10.4-GCCcore-12.2.0
source .venv/bin/activate
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
py=(.venv/bin/python -B -u)
if [[ $1 == report ]]; then
    for isin in "${assets[@]}"; do
        [[ -s "$root/books/$isin/daily.csv" && -s "$root/books/$isin/verified" ]] ||
            { echo "Incomplete $isin. Check logs and rerun the wrapper to resume."; exit 1; }
    done
    for file in "$old"/*/daily.csv; do
        dir=${file%/*}
        isin=${dir##*/}
        [[ " ${assets[*]} " == *" $isin "* ]] && continue
        mkdir -p "$root/books/$isin"
        cp "$file" "$root/books/$isin/daily.csv"
    done
    exec "${py[@]}" src/models/structure_report.py "$root/books" "$root/report" --expected 39
fi
isin=${assets[${SLURM_ARRAY_TASK_ID:?}]}
book=$root/fits/$isin
dest=$root/books/$isin
echo "$1 $isin"
if [[ $1 == fit ]]; then
    input="data/processed/FOB/LOB/${isin}_final_LOB.parquet.gzip"
    exec "${py[@]}" src/models/cluster_full.py "$input" --start 2023-10-02 --end 2023-10-31 --band-grid --output "$book"
fi
[[ $1 == replay && -s "$book/complete.json" ]] || { echo "Incomplete fit $isin"; exit 1; }
"${py[@]}" - "$book/complete.json" <<'PY'
import json, sys
with open(sys.argv[1]) as f:
    info=json.load(f)
if info["off_grid"] or info["settings"] != 32 or info["minutes"] + info["skipped"] != 10582:
    raise ValueError(f"Inspect recovered coverage and skipped.csv: {info}")
PY
if [[ -s "$dest/verified" && -s "$dest/daily.csv" ]]; then exit 0; fi
"${py[@]}" src/models/zone_structure.py "$book" "$dest"
"${py[@]}" - "$dest/daily.csv" "$isin" <<'PY'
import sys, pandas as pd
d=pd.read_csv(sys.argv[1])
if (set(d.asset)!={sys.argv[2]} or d.day.nunique()!=22 or d.eval_cluster.isna().any()
        or not d.groupby("day").size().eq(97).all()):
    raise ValueError("Incomplete structural recovery")
PY
echo "$isin" > "$dest/verified"
