#!/bin/bash
#SBATCH --time=24:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --array=1-3%3
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=leo.dody1@univ-lyon3.fr
#SBATCH --output=ANN_%A_%a.out
#SBATCH --job-name=ANN_walk_forward
#SBATCH --partition=c6420-ib100

set -eo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the project root or slurm directory}"
if [[ ! -f src/models/walk_forward.py && -f ../src/models/walk_forward.py ]]; then
    cd ..
fi
[[ -f src/models/walk_forward.py ]] || { echo "Cannot find walk_forward.py" >&2; exit 1; }

module purge
module use /easybuild/AlmaLinux/8/skylake-avx512/mlxln5.5/foss2022b/modules/all
module load Python/3.10.4-GCCcore-12.2.0
source .venv/bin/activate
set -u

export PYTHONUNBUFFERED=1
export TF_NUM_INTRAOP_THREADS="${SLURM_CPUS_PER_TASK:-4}"
export TF_NUM_INTEROP_THREADS=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

echo "Job $SLURM_ARRAY_JOB_ID fold $SLURM_ARRAY_TASK_ID on $(hostname)"
exec .venv/bin/python src/models/walk_forward.py --epochs 50 --patience 5 "$@" \
    --fold "$SLURM_ARRAY_TASK_ID" --array-id "$SLURM_ARRAY_JOB_ID"
