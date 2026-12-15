#!/bin/bash --login
#SBATCH -p multicore
#SBATCH -n 4
#SBATCH -t 0-12
#SBATCH -a 0-69
#SBATCH -J pshi_rescore
#SBATCH -o slurm_logs/%x.%A_%a.out
#SBATCH -e slurm_logs/%x.%A_%a.err
# Score the FINAL collection of every archived run of the PSHI campaign with the
# current evaluation: the union-MVaR yardstick, VaR, joint-MVaR and the
# common-shock scores. One array task per configuration (70). Runs that already
# carry these columns (every method run with v2.5.1 or later) are skipped, so
# resubmitting is safe: finished work is left alone and no backup is replaced.
cd "${SLURM_SUBMIT_DIR}"; mkdir -p slurm_logs
module purge; module load apps/binapps/anaconda3/2023.09 || exit 3
source slurm/python_env.sh
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MALLOC_ARENA_MAX=2 CUDA_VISIBLE_DEVICES="" PYTHONUNBUFFERED=1
STEMS=($(ls configs/pshi_*.json 2>/dev/null | sed 's|configs/||;s|\.json||' | sort))
ID=${SLURM_ARRAY_TASK_ID:-0}
(( ${#STEMS[@]} > 0 )) || { echo "no configs/pshi_*.json here: submit from the campaign folder"; exit 3; }
(( ID < ${#STEMS[@]} )) || { echo "task $ID: no configuration (there are ${#STEMS[@]})"; exit 0; }
STEM=${STEMS[$ID]}
echo "task $ID: $STEM ($(date -Is))"
python scripts/recompute_metrics.py "$STEM" --final-only
rc=$?
echo "finished $(date -Is), exit $rc"
exit $rc
