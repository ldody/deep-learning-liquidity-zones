#!/bin/bash
#SBATCH --job-name=LOB_walk_forward
#SBATCH --partition=c6420-ib100
#SBATCH --time=02:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --output=LOB_walk_forward_%j.out

set -eo pipefail
cd "$SLURM_SUBMIT_DIR"
module purge
module use /easybuild/AlmaLinux/8/skylake-avx512/mlxln5.5/foss2022b/modules/all
module load Python/3.10.4-GCCcore-12.2.0
source .venv/bin/activate
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
exec .venv/bin/python -B -u src/models/cluster_walk_forward.py \
    "results/cluster_comparison/slurm_${1:?array job ID required}" --expected-files "${2:?file count required}" "${@:3}"
