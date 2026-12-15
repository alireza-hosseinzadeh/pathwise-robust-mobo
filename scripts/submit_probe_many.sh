#!/bin/bash
# Submit the many-objective probe (v2.10.0): one Slurm array per memory tier, one task per
# (config, method) pair of many_lists/probe_tasks_c<cores>.txt (written by probe_many.py --list).
#
#   bash scripts/submit_probe_many.sh [throttle]          # default 40 tasks at a time per array
#   PROBE_TIMEOUT=1800 bash scripts/submit_probe_many.sh   # the paper's 30 minutes (the default)
#
# Then, when squeue shows nothing left:  python scripts/probe_many.py --collect
set -euo pipefail
THROTTLE="${1:-40}"
mkdir -p slurm_logs
shopt -s nullglob
files=(many_lists/probe_tasks_c*.txt)
(( ${#files[@]} )) || { echo "no many_lists/probe_tasks_c*.txt: run  python scripts/probe_many.py --list  first"; exit 2; }
for f in "${files[@]}"; do
  cores="${f##*_c}"; cores="${cores%.txt}"
  n=$(grep -c . "$f")
  (( n > 0 )) || continue
  jid=$(sbatch --parsable -a "0-$((n - 1))%${THROTTLE}" -n "${cores}" -J "probe_many_c${cores}" \
        --export=ALL,PROBE_TASKS="$f",PROBE_TIMEOUT="${PROBE_TIMEOUT:-1800}" slurm/probe_many.slurm)
  echo "submitted ${f}: ${n} pairs, ${cores} cores each, job ${jid}"
done
echo "progress:  ls output/_gate/probe_many/*.json | wc -l      (one file per finished pair)"
echo "afterwards: python scripts/probe_many.py --collect"
