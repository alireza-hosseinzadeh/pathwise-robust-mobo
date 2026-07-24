#!/bin/bash
# Submit canonical configs as per-seed arrays + dependent merges.
#
#   bash scripts/submit_all.sh            # base problems + ablations (33 configs)
#   bash scripts/submit_all.sh variants   # the 24 experiment_v1 variants
#   bash scripts/submit_all.sh all        # everything (57 configs, ~2850 tasks)
#   bash scripts/submit_all.sh all 10     # ... with per-config throttle 10
#
# Failures do NOT abort the loop; a summary is printed at the end. Re-running
# is safe: completed seed directories are skipped in seconds by the resume
# checkpoints.
set -u
GROUP="${1:-bases}"
THROTTLE="${2:-10}"
VARIANT_RE='_(q[248]|nw(8|16|64|96|128)|a0[78]|corr|hetero|mul|noise[24]x)\.json$'

ok=0; fail=0; failed=""
for cfg in configs/canonical_*.json; do
  isvar=0; [[ "${cfg}" =~ ${VARIANT_RE} ]] && isvar=1
  case "${GROUP}" in
    bases)    [[ ${isvar} -eq 1 ]] && continue ;;
    variants) [[ ${isvar} -eq 0 ]] && continue ;;
    all)      ;;
    *) echo "unknown group '${GROUP}' (bases|variants|all)"; exit 2 ;;
  esac
  if bash scripts/submit_one_config.sh "${cfg}" "${THROTTLE}"; then
    ok=$((ok+1))
  else
    fail=$((fail+1)); failed="${failed} $(basename "${cfg}")"
  fi
done
echo
echo "submitted: ${ok} configs | failed: ${fail}${failed:+ (${failed} )}"
echo "monitor: squeue --me | bash scripts/status.sh"
[ ${fail} -eq 0 ] || echo "For failures, run: bash scripts/preflight.sh"
