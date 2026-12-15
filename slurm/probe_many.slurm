#!/bin/bash --login
#SBATCH -p multicore
#SBATCH -n 4                    # the run tier; submit_probe_many.sh sets 6 or 8 for the n_w sweep copies
#SBATCH -t 0-4                  # the 30-minute limit is inside the task; this only catches a call that never returns
#SBATCH -J probe_many
#SBATCH -o slurm_logs/%x.%A_%a.out
#SBATCH -e slurm_logs/%x.%A_%a.err
# One (config, method) pair of the many-objective probe per array task (v2.10.0). The task file
# comes from PROBE_TASKS (default many_lists/probe_tasks_c4.txt); submit with
#   bash scripts/submit_probe_many.sh
# A task that the out-of-memory killer or the wall time stops leaves a ".started" marker and no
# row; probe_many.py --collect records the pair as KILLED (ruled out, like OVER BUDGET).
set -uo pipefail
cd "${SLURM_SUBMIT_DIR}"; mkdir -p slurm_logs
module purge; module load apps/binapps/anaconda3/2023.09 || exit 3
source slurm/python_env.sh
export OMP_NUM_THREADS=${SLURM_NTASKS:-4} MKL_NUM_THREADS=${SLURM_NTASKS:-4} OPENBLAS_NUM_THREADS=${SLURM_NTASKS:-4}
export MALLOC_ARENA_MAX=2 CUDA_VISIBLE_DEVICES="" PYTHONUNBUFFERED=1
TASKS="${PROBE_TASKS:-many_lists/probe_tasks_c4.txt}"
echo "== probe_many task ${SLURM_ARRAY_TASK_ID} of ${TASKS} ($(date -Is), $(hostname), ${SLURM_NTASKS:-?} cores)"
python scripts/probe_many.py --task "${SLURM_ARRAY_TASK_ID}" --tasks "${TASKS}" --method-timeout "${PROBE_TIMEOUT:-1800}"
rc=$?
echo "== finished $(date -Is), exit $rc"
exit $rc
