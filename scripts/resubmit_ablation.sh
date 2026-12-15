#!/bin/bash
# Resubmit only the unfinished ablation tasks (8 h each); they resume from
# their per-iteration checkpoints. Run repeatedly until nothing is listed.
#   bash scripts/resubmit_ablation.sh
set -euo pipefail
PYBIN="$(command -v python || command -v python3)"
mkdir -p slurm_logs
N=0
while read -r STEM CORES; do
    [[ -z "${STEM}" ]] && continue
    SPEC=$(${PYBIN} scripts/find_incomplete.py "${STEM}" --format tasks | awk '{print $2}')
    [[ -z "${SPEC}" ]] && { echo "${STEM}: complete"; continue; }
    JID=$(sbatch --parsable -a "${SPEC}%10" -n "${CORES}" -t 0-8 -J "seed_${STEM}" \
          slurm/array_seed_cpu.slurm "configs/${STEM}.json")
    MID=$(sbatch --parsable -d afterany:${JID} -J "merge_${STEM}" slurm/merge_config.slurm "${STEM}")
    echo "${STEM}: tasks ${SPEC} -> job ${JID} (merge ${MID})"; N=$((N+1))
done < <(cat configs/ABL_CORES.txt configs/OPT_CORES.txt 2>/dev/null)
echo "${N} configs resubmitted"
