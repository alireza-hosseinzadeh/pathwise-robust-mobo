#!/bin/bash --login
#SBATCH -p multicore
#SBATCH -n 4
#SBATCH -t 0-12
#SBATCH -J pshi_draws
#SBATCH -o slurm_logs/%x.%A_%a.out
#SBATCH -e slurm_logs/%x.%A_%a.err
# The yardstick draw check (v2.9.2): score the FINAL collection of every
# archived run of the listed configurations with DRAWS joint realisations
# (default 2048) and write output/<stem>/final_rescore_J<DRAWS>.csv next to
# the archive. Nothing in the archive is modified. One array task per line of
# the stem list (default rescore_list.txt, one stem per line):
#   printf '%s\n' pshi_toy pshi_gmm2 pshi_gmm2_noise4x pshi_gmm3 pshi_dtlz4 pshi_penicillin pshi_bc pshi_gmm4 > rescore_list.txt
#   sbatch -a 0-7 slurm/rescore_draws.slurm                    # DRAWS=2048 by default
#   DRAWS=4096 sbatch -a 0-7 slurm/rescore_draws.slurm
# Resubmitting is safe: runs already in the CSV are skipped.
cd "${SLURM_SUBMIT_DIR}"; mkdir -p slurm_logs
module purge; module load apps/binapps/anaconda3/2023.09 || exit 3
source slurm/python_env.sh
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MALLOC_ARENA_MAX=2 CUDA_VISIBLE_DEVICES="" PYTHONUNBUFFERED=1
LIST=${RESCORE_LIST:-rescore_list.txt}
[[ -f "$LIST" ]] || { echo "stem list $LIST not found (one config stem per line)"; exit 3; }
mapfile -t STEMS < <(grep -v '^\s*$' "$LIST")
ID=${SLURM_ARRAY_TASK_ID:-0}
(( ID < ${#STEMS[@]} )) || { echo "task $ID: no stem (the list has ${#STEMS[@]})"; exit 0; }
STEM=${STEMS[$ID]}
echo "task $ID: $STEM, ${DRAWS:-2048} draws ($(date -Is))"
python scripts/rescore_draws.py "$STEM" --draws "${DRAWS:-2048}" ${RESCORE_ARGS:-}
rc=$?
echo "finished $(date -Is), exit $rc"
exit $rc
