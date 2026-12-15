#!/bin/bash --login
#SBATCH -p multicore
#SBATCH -n 4
#SBATCH -t 2-0
#SBATCH -J pshi_rescore298
#SBATCH -o slurm_logs/%x.%A_%a.out
#SBATCH -e slurm_logs/%x.%A_%a.err
# The v2.9.8 re-score (defect (b) of the independent yardstick, CHANGELOG): score the
# FINAL collection of every archived run of the listed configurations with the v2.9.8
# evaluator at the campaign's seed and draws, check that the evaluator that wrote each
# record reproduces its stored values on init seeds 0 and 1, and write
# output/<stem>/final_summary_v298.csv and rescore_check_v298.csv next to the archive;
# with INSTALL=1 also replace final_summary.csv (the original is kept as
# final_summary_pre298.csv), only when every check passes. One array task per line of
# the stem list (RESCORE_LIST, default rescore298_list.txt):
#   for f in configs/*.json; do s=$(basename $f .json); [ -d output/$s ] && echo $s; done | grep -E '^(pshi_|abl_pshi_|reg_|het_|clamp_)' > rescore298_list.txt
#   ls -d output/pshi_*_nw*/ 2>/dev/null | sed 's|output/||; s|/$||' | grep -vE '_s[0-9]+$' >> rescore298_list.txt; sort -u -o rescore298_list.txt rescore298_list.txt
#   INSTALL=1 sbatch -a 0-$(( $(wc -l < rescore298_list.txt) - 1 ))%20 slurm/rescore_v298.slurm
#   INSTALL=1 FACTOR_SHARE=0.5 REPLACE_UNION=1 RESCORE_LIST=rescore298_pilot.txt sbatch -a 0-15 slurm/rescore_v298.slurm
# It resumes from rescore_check_v298.csv, so a task that hits the time limit is simply
# resubmitted (same command, '-a <task ids>'). Penicillin takes the longest (about 30 s a run).
cd "${SLURM_SUBMIT_DIR}"; mkdir -p slurm_logs
module purge; module load apps/binapps/anaconda3/2023.09 || exit 3
source slurm/python_env.sh
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MALLOC_ARENA_MAX=2 CUDA_VISIBLE_DEVICES="" PYTHONUNBUFFERED=1
LIST=${RESCORE_LIST:-rescore298_list.txt}
[[ -f "$LIST" ]] || { echo "stem list $LIST not found (one config stem per line)"; exit 3; }
mapfile -t STEMS < <(grep -v '^\s*$' "$LIST")
ID=${SLURM_ARRAY_TASK_ID:-0}
(( ID < ${#STEMS[@]} )) || { echo "task $ID: no stem (the list has ${#STEMS[@]})"; exit 0; }
STEM=${STEMS[$ID]}
ARGS=""
[[ -n "${INSTALL:-}" ]] && ARGS="$ARGS --install"
[[ -n "${FACTOR_SHARE:-}" ]] && ARGS="$ARGS --factor-share ${FACTOR_SHARE}"
[[ -n "${REPLACE_UNION:-}" ]] && ARGS="$ARGS --replace-union"     # the union-MVaR column on the v2.9.8 evaluator too (31 Oct 2026)
[[ -n "${TRAJECTORY:-}" ]] && ARGS="$ARGS --trajectory"
echo "task $ID: $STEM $ARGS ($(date -Is))"
python scripts/build_rescored_results.py "$STEM" $ARGS ${RESCORE_ARGS:-}
rc=$?
echo "finished $(date -Is), exit $rc"
exit $rc
