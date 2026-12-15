#!/bin/bash
# Is the acquisition optimiser what holds Rep-EHVI back?
# Paired arms per problem, Rep-EHVI vs MARS, 20 seeds x 50 iterations:
#   toy, gmm2   : L-BFGS  vs  exhaustive grid (4097 points + refinement)
#   dtlz4/7,zdt2: default L-BFGS (128 raw, 10 restarts, 80 iters)
#                 vs dense (4096 raw, 32 restarts, 200 iters, sample_around_best)
# MARS runs in every arm too: it was optimiser-insensitive at 50 seeds, so any
# arm-to-arm movement is Rep-EHVI's. 8 h per seed task, resumable
# (bash scripts/resubmit_ablation.sh handles abl_opt_* as well).
set -euo pipefail
[[ "${PRMOBO_FORCE:-0}" == "1" || -f output/_gate/GATE_PASSED.json || -f DIAG_PACKAGE ]] || {
    echo "REFUSING: gate not passed"; exit 3; }
mkdir -p slurm_logs
while read -r STEM CORES; do
    [[ -z "${STEM}" ]] && continue
    JID=$(sbatch --parsable -a 0-19%10 -n "${CORES}" -t 0-8 -J "seed_${STEM}" slurm/array_seed_cpu.slurm "configs/${STEM}.json")
    MID=$(sbatch --parsable -d afterany:${JID} -J "merge_${STEM}" slurm/merge_config.slurm "${STEM}")
    echo "${STEM}: seeds ${JID} (${CORES} cores, 8 h), merge ${MID}"
done < configs/OPT_CORES.txt
echo; echo "report:  python scripts/pilot_report.py --prefix abl_opt_"
