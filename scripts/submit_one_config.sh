#!/bin/bash
# Submit one config as a per-seed Slurm array + a dependent merge job.
#
#   bash scripts/submit_one_config.sh configs/canonical_toy.json [throttle] [tasks]
#
# The array size comes from the config's N_SEEDS (or N_INIT_SEEDS for the
# two-level design). "throttle" caps concurrently running tasks (default 25).
# "tasks" optionally restricts the array to specific task IDs, e.g. "0-3,17"
# -- scripts/find_incomplete.py emits exactly that, so resubmitting only the
# seeds that still owe work is a copy-and-paste away.
set -euo pipefail
PYBIN="$(command -v python || command -v python3)"
CONFIG="${1:?usage: bash scripts/submit_one_config.sh configs/<n>.json [throttle] [tasks]}"
THROTTLE="${2:-25}"
TASKS="${3:-}"

[[ -f "${CONFIG}" ]] || { echo "config not found: ${CONFIG}"; exit 2; }
STEM="$(basename "${CONFIG}" .json)"

N=$(${PYBIN} -c "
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
# Override the wallclock with PRMOBO_TIME (e.g. PRMOBO_TIME=4-0 for the 33-method
# stage configs and the 10-method regime configs of v2.9.2); resumed tasks
# continue from their last finished iteration, so a short limit costs a
# resubmission, never work.
T="${PRMOBO_TIME:-${T}}"

# Cores per task. On this partition memory scales with cores (~8 GB each), so
# the core count IS the memory request. v2.2.1 used 2 everywhere and lost 58%
# of its tasks to the OOM killer; the tiers below reflect where the resident
# set actually goes -- with the number of jointly sampled posterior points,
# i.e. with N_W_MODEL and the batch size.
case "${STEM}" in
  *nw96*|*nw128*)                  C=8 ;;   # ~64 GB: largest perturbation sets
  *_q[48]*|*nw64*)                 C=6 ;;   # ~48 GB
  *)                               C=4 ;;   # ~32 GB: everything else
esac
C="${PRMOBO_CORES:-${C}}"

ARRAY="${TASKS:-0-$((N-1))}"

mkdir -p slurm_logs
JID=$(sbatch --parsable -a "${ARRAY}%${THROTTLE}" -n "${C}" -t "${T}" \
      -J "seed_${STEM}" slurm/array_seed_cpu.slurm "${CONFIG}")
MID=$(sbatch --parsable -d afterany:${JID} -J "merge_${STEM}" \
      slurm/merge_config.slurm "${STEM}")

echo "submitted: ${STEM}"
echo "  seed array : job ${JID}  (tasks ${ARRAY}, max ${THROTTLE} concurrent, ${C} cores, ${T} each)"
echo "  merge job  : job ${MID}  (runs after the array finishes)"
echo "  monitor    : squeue --me   |   python scripts/run_status_report.py"
