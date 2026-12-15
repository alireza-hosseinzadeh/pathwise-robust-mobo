#!/bin/bash
# Resubmit only the seed tasks that still owe work, at the larger memory tier.
#
#   bash scripts/resubmit_incomplete.sh [throttle] [--yes]
#
# Nothing already computed is recomputed. Every completed method is skipped on
# sight (RESUME_COMPLETED), and a method that was killed midway resumes from
# its last finished iteration (ITER_CHECKPOINT). The v2.2.1 archive contains
# 1,722 such part-finished runs -- overwhelmingly rep_ehvi, the method the OOM
# killer kept landing on -- and every one of them picks up where it stopped.
#
# Run scripts/find_incomplete.py first if you want to see the list without
# submitting anything.
set -euo pipefail
PYBIN="$(command -v python || command -v python3)"
THROTTLE=25; YES=0
for arg in "$@"; do
  case "${arg}" in
    -y|--yes) YES=1 ;;
    ''|*[!0-9]*) echo "unknown argument: ${arg}"; exit 2 ;;
    *) THROTTLE="${arg}" ;;
  esac
done

[[ -f scripts/find_incomplete.py ]] || { echo "run from the package root"; exit 2; }

echo "== work still outstanding =="
${PYBIN} scripts/find_incomplete.py
echo
if [[ ${YES} -eq 0 ]]; then
    read -r -p "Submit these? [y/N] " reply
    [[ "${reply}" == "y" || "${reply}" == "Y" ]] || { echo "nothing submitted"; exit 0; }
fi
[[ -f output/_gate/GATE_PASSED.json || "${PRMOBO_FORCE:-0}" == "1" ]] || {
    echo "REFUSING: the validation gate has not been passed (bash scripts/run_pipeline.sh)."; exit 3; }
echo

${PYBIN} scripts/find_incomplete.py --format tasks | while read -r STEM SPEC; do
    [[ -z "${STEM}" ]] && continue
    bash scripts/submit_one_config.sh "configs/${STEM}.json" "${THROTTLE}" "${SPEC}"
done

echo
echo "All resubmitted. Track with:  python scripts/run_status_report.py --incomplete-only"
