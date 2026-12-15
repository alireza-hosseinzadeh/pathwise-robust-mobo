#!/bin/bash
# Submit every configuration of a list of the many-objective study (v2.10.0), one seed array
# and one merge job each (scripts/submit_one_config.sh), skipping what has already started:
# a merged folder, per-seed folders, or a seed array in the queue. Run it again after a pass
# and it submits nothing twice.
#
#   bash scripts/submit_many.sh many_lists/main.txt [throttle]       # default 10 seeds at a time per config
#   PRMOBO_TIME=7-0 bash scripts/submit_many.sh many_lists/main.txt  # longer seed tasks (default 4-0)
#
# A seed task that hits its wall time resumes from its last finished iteration when it is
# resubmitted: python scripts/campaign_status.py $(cat many_lists/main.txt) prints the commands.
set -euo pipefail
LIST="${1:?usage: bash scripts/submit_many.sh many_lists/<family>.txt [throttle]}"
THROTTLE="${2:-10}"
export PRMOBO_TIME="${PRMOBO_TIME:-4-0}"
[[ -f "${LIST}" ]] || { echo "no such list: ${LIST} (python scripts/make_many_configs.py writes them)"; exit 2; }
queued="$(squeue --me -h -o '%j' 2>/dev/null || true)"
n=0; skipped=0
while read -r s; do
  [[ -z "${s}" || "${s}" == \#* ]] && continue
  if [[ ! -f "configs/${s}.json" ]]; then echo "missing configs/${s}.json"; continue; fi
  if [[ -d "output/${s}" ]] || compgen -G "output/${s}_s[0-9]*" > /dev/null || grep -qx "seed_${s}" <<< "${queued}"; then
    echo "skip ${s} (started already)"; skipped=$((skipped + 1)); continue
  fi
  bash scripts/submit_one_config.sh "configs/${s}.json" "${THROTTLE}" | grep -E "^submitted|seed array"
  n=$((n + 1))
done < "${LIST}"
echo "submitted ${n} configurations from ${LIST} (${skipped} skipped; seed tasks of ${PRMOBO_TIME})"
