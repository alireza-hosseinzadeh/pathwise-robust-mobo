#!/bin/bash
# Submit one config as a per-seed Slurm array + a dependent merge job.
#
#   bash scripts/submit_one_config.sh configs/canonical_toy.json [throttle]
#
# The array size comes from the config's N_SEEDS (or N_INIT_SEEDS for the
# two-level design). "throttle" caps concurrently running tasks (default 25).
set -euo pipefail
CONFIG="${1:?usage: bash scripts/submit_one_config.sh configs/<name>.json [throttle]}"
THROTTLE="${2:-25}"

[[ -f "${CONFIG}" ]] || { echo "config not found: ${CONFIG}"; exit 2; }
STEM="$(basename "${CONFIG}" .json)"

N=$(python -c "
import json,sys
c=json.load(open('${CONFIG}'))
print(c.get('N_INIT_SEEDS') or c.get('N_SEEDS'))")

# Per-seed wallclock by config family (generous; most tasks finish far sooner).
case "${STEM}" in
  *_q[248])                        T=4-0 ;;  # batch acquisition, heavy
  *toy_twolevel*)                  T=4-0 ;;  # 2 run-seed cells per task
  *toy*|*gmm2*|*components*)       T=4-0 ;;  # many/heavy methods per seed
  *nw64*|*nw96*|*nw128*)           T=3-0 ;;  # large perturbation sets
  *gradmodes*)                     T=2-0 ;;
  *)                               T=2-0 ;;  # 7-method configs
esac

mkdir -p slurm_logs
JID=$(sbatch --parsable -a 0-$((N-1))%${THROTTLE} -t "${T}" -J "seed_${STEM}" \
      slurm/array_seed_cpu.slurm "${CONFIG}")
MID=$(sbatch --parsable -d afterany:${JID} -J "merge_${STEM}" \
      slurm/merge_config.slurm "${STEM}")

echo "submitted: ${STEM}"
echo "  seed array : job ${JID}  (tasks 0-$((N-1)), max ${THROTTLE} concurrent, ${T} each)"
echo "  merge job  : job ${MID}  (runs after the array finishes)"
echo "  monitor    : squeue --me   |   bash scripts/status.sh"
