#!/bin/bash
# Budget / N_W / alpha ablations of Rep-EHVI vs MARS on toy and gmm2_noise4x.
# 14 configs x 10 seeds x 50 iterations, full 50-iteration BO runs.
#
#   bash scripts/submit_ablation.sh            # everything
#   bash scripts/submit_ablation.sh toy        # one problem
#
# Runtime is deliberately not a constraint here: each seed task gets eight hours
# and the cores its budget needs (configs/ABL_CORES.txt). Every method is
# checkpointed, so a task that hits the limit resumes on resubmission.
set -euo pipefail
FILTER="${1:-}"
[[ -f output/_gate/GATE_PASSED.json || "${PRMOBO_FORCE:-0}" == "1" ]] || {
    echo "REFUSING: the validation gate has not been passed (bash scripts/run_pipeline.sh)"; exit 3; }
mkdir -p slurm_logs
while read -r STEM CORES; do
    [[ -z "${STEM}" ]] && continue
    [[ -n "${FILTER}" && "${STEM}" != *"${FILTER}"* ]] && continue
    JID=$(sbatch --parsable -a 0-9%10 -n "${CORES}" -t 0-8 -J "seed_${STEM}" \
          slurm/array_seed_cpu.slurm "configs/${STEM}.json")
    MID=$(sbatch --parsable -d afterany:${JID} -J "merge_${STEM}" slurm/merge_config.slurm "${STEM}")
    echo "${STEM}: seeds job ${JID} (${CORES} cores, 8 h each), merge ${MID}"
done < configs/ABL_CORES.txt
echo; echo "when merged:  python scripts/pilot_report.py --prefix abl_"
