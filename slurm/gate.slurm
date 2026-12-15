#!/bin/bash --login
#SBATCH -p multicore
#SBATCH -n 4                    # same memory tier the real seed tasks get
#SBATCH -t 0-12
#SBATCH -J prmobo_gate
#SBATCH -o slurm_logs/%x.%j.out
#SBATCH -e slurm_logs/%x.%j.err

# Run the whole validation pipeline on a compute node, at the same memory
# tier the real tasks will get. Submit with:
#   sbatch slurm/gate.slurm
# then check:  python scripts/gate.py --status
set -uo pipefail
cd "${SLURM_SUBMIT_DIR}"
[[ -f scripts/run_pipeline.sh ]] || cd ..
mkdir -p slurm_logs output/_gate

module purge
module load apps/binapps/anaconda3/2023.09 || exit 3
source slurm/python_env.sh

THREADS=${PRMOBO_THREADS:-2}
export OMP_NUM_THREADS=${THREADS} MKL_NUM_THREADS=${THREADS}
export OPENBLAS_NUM_THREADS=${THREADS} MALLOC_ARENA_MAX=2
export CUDA_VISIBLE_DEVICES="" PYTHONUNBUFFERED=1

echo "== gate: validating on ${SLURM_NTASKS} cores =="
bash scripts/run_pipeline.sh
RC=$?
echo "== gate finished with exit code ${RC} =="
exit ${RC}
