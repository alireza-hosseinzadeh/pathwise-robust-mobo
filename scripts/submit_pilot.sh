#!/bin/bash
# Submit the v2.4 pilot: the path-wise acquisitions against MARS and the
# strongest nominal / risk-measure baselines, on the six configurations that
# decide whether the redesign is worth a full campaign.
#
#   bash scripts/submit_pilot.sh [throttle]
#
# Six problems x 20 seeds x 8 methods = 960 runs. The five loss cases of the
# representative acquisition (dtlz4, dtlz7, zdt2, toy, gmm2_noise4x) and its
# one clear win (constr). Requires the gate token like every other submission.
set -euo pipefail
THROTTLE="${1:-20}"
[[ -f output/_gate/GATE_PASSED.json || "${PRMOBO_FORCE:-0}" == "1" ]] || {
    echo "REFUSING: the validation gate has not been passed (bash scripts/run_pipeline.sh)."; exit 3; }
for cfg in configs/pilot_*.json; do
    bash scripts/submit_one_config.sh "${cfg}" "${THROTTLE}"
done
echo
echo "Pilot submitted. When the merge jobs finish:  python scripts/pilot_report.py"
