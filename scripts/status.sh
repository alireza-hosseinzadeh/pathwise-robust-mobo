#!/bin/bash
# Quick per-config progress. For the question that actually matters -- is this
# configuration usable -- run scripts/run_status_report.py instead, which also
# checks method coverage and metric health.
#
#   bash scripts/status.sh
set -u
PYBIN="$(command -v python || command -v python3)"
printf "%-30s %11s %8s %s\n" "config" "seeds done" "target" "(merged archive)"
for cfg in configs/canonical_*.json; do
  STEM="$(basename "${cfg}" .json)"
  N=$(${PYBIN} -c "
import json;c=json.load(open('${cfg}'));print(c.get('N_INIT_SEEDS') or c.get('N_SEEDS'))")
  # NOTE: the seed directories are matched with a digits-only suffix. The
  # obvious glob "${STEM}_s*" also matches "${STEM}_soft_s3", because "soft"
  # begins with an "s" -- in v2.2.1 that mixed seven *_soft configurations
  # into the archives of their unconstrained namesakes.
  DONE=$(${PYBIN} - "${STEM}" <<'PY'
import re, sys
from pathlib import Path
stem = sys.argv[1]
pat = re.compile(rf"^{re.escape(stem)}_s\d+$")
root = Path("output")
n = 0
if root.is_dir():
    for d in root.iterdir():
        if d.is_dir() and pat.match(d.name) and (d / "results_checkpoint.pkl").exists():
            n += 1
print(n)
PY
)
  MERGED="-"
  [[ -f "output/${STEM}/final_summary.csv" ]] && \
    MERGED=$(${PYBIN} -c "
import csv
try:
    with open('output/${STEM}/final_summary.csv', newline='') as fh:
        print(len({r['seed'] for r in csv.DictReader(fh)}))
except Exception: print('-')" 2>/dev/null)
  printf "%-30s %11s %8s   (%s seeds merged)\n" "${STEM}" "${DONE}" "${N}" "${MERGED}"
done
echo
echo "Method coverage and metric health: python scripts/run_status_report.py"
