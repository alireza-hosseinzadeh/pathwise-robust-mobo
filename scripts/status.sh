#!/bin/bash
# Show per-config completion: how many seed directories hold finished runs.
#   bash scripts/status.sh
set -u
printf "%-28s %10s %12s\n" "config" "seeds done" "target"
for cfg in configs/canonical_*.json; do
  STEM="$(basename "${cfg}" .json)"
  N=$(python -c "
import json;c=json.load(open('${cfg}'));print(c.get('N_INIT_SEEDS') or c.get('N_SEEDS'))")
  DONE=$(ls -d output/${STEM}_s*/ 2>/dev/null | while read -r d; do
           [[ -f "${d}/results_checkpoint.pkl" ]] && echo x; done | wc -l)
  MERGED="-"
  [[ -f "output/${STEM}/final_summary.csv" ]] && \
    MERGED=$(python -c "
import pandas as pd
try: print(pd.read_csv('output/${STEM}/final_summary.csv').seed.nunique())
except Exception: print('-')" 2>/dev/null)
  printf "%-28s %10s %12s   (merged archive: %s seeds)\n" "${STEM}" "${DONE}" "${N}" "${MERGED}"
done
