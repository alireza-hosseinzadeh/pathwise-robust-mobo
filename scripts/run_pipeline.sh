#!/bin/bash
# The ordered path from "just unzipped" to "full campaign submitted".
#
#   bash scripts/run_pipeline.sh            # validate, then stop at the gate
#   bash scripts/run_pipeline.sh --submit   # ... and submit if the gate opens
#   bash scripts/run_pipeline.sh --redo     # ignore checkpoints, revalidate all
#
# Every stage checkpoints under output/_gate/. Re-running skips whatever
# already passed, so an interrupted session picks up where it stopped rather
# than starting over. Any stage that fails stops the script immediately and
# prints what to fix -- the expensive runs are never reached on a bad build.
set -uo pipefail

REDO=""; SUBMIT=0
for arg in "$@"; do
  case "${arg}" in
    --redo)   REDO="--redo" ;;
    --submit) SUBMIT=1 ;;
    *) echo "unknown option: ${arg}"; exit 2 ;;
  esac
done

[[ -f scripts/gate.py ]] || { echo "run from the package root"; exit 2; }
mkdir -p output/_gate

# Use whichever python can import torch: the active shell (if the conda env is
# activated) or `conda run` on the package's environment.
ENV_NAME="${PRMOBO_ENV:-prmobo}"
if python -c "import torch, botorch" >/dev/null 2>&1; then
    PY=python
elif command -v conda >/dev/null 2>&1 && conda run -n "${ENV_NAME}" python -c "import torch, botorch" >/dev/null 2>&1; then
    PY="conda run --no-capture-output -n ${ENV_NAME} python"
else
    echo "No python with torch+botorch found. Activate the environment first:"
    echo "  module load apps/binapps/anaconda3/2023.09 && source activate ${ENV_NAME}"
    echo "or create it:  bash scripts/bootstrap_env.sh"
    exit 3
fi

step() { echo; echo "############ $1 ############"; echo; }
die()  { echo; echo "STOPPED at: $1"; echo "$2"; exit 1; }

# --- 1. environment --------------------------------------------------------
step "1/7  preflight (environment, imports, configs)"
if bash scripts/preflight.sh; then
    touch output/_gate/preflight_ok
else
    rm -f output/_gate/preflight_ok
    die "preflight" "Fix the FAILed checks above. Usually: bash scripts/bootstrap_env.sh"
fi

# --- 2. reference points ---------------------------------------------------
step "2/7  reference-point audit (no optimisation, ~2 min)"
${PY} scripts/calibrate_reference_points.py --write-cache \
    --json output/_gate/reference_points.json \
  || die "reference-point audit" \
"At least one configuration would produce EHVR = 0 for every run.
 See the suggested reference points printed above, or set
 REFERENCE_POINT_MODE='auto' for the affected configs."

# --- 3. stress probe -------------------------------------------------------
step "3/7  stress probe at final-iteration size (~10-30 min)"
echo "This builds each acquisition on a design set the size a real run ENDS"
echo "with, so the OOM and Sobol-cap failures show up here in minutes rather"
echo "than after hours of cluster time."
echo
${PY} scripts/stress_probe.py --risky ${REDO} \
  || die "stress probe" \
"An acquisition failed or exceeded its memory budget at full size.
 Tracebacks are in output/_gate/stress_probe.json.
 Raise the tier (memory_tiers.py + submit_one_config.sh) or reduce
 N_W_MODEL / MC_SAMPLES_ACQ for that family."

# --- 4. smoke runs ---------------------------------------------------------
step "4/7  memory growth over real iterations (~1-3 h, checkpointed)"
echo "The v2.2.1 run-state files show rep_ehvi dying as early as iteration"
echo "1-13 on several families at N_W_MODEL = 32: memory that accumulates"
echo "across iterations. This runs the real loop for a few iterations and"
echo "projects the growth to the full horizon against the memory tier."
echo
${PY} scripts/memory_probe.py ${REDO} \
  || die "memory growth probe" \
"Projected peak memory exceeds the tier for at least one family.
 Details and per-iteration RSS in output/_gate/memory_probe.json.
 Raise the tier (memory_tiers.py + submit_one_config.sh) or reduce
 N_W_MODEL / MC_SAMPLES_ACQ for that family, then re-run."

step "5/7  short end-to-end runs (2 seeds x 3 iterations, ~20-40 min)"
${PY} scripts/smoke_run.py ${REDO} \
  || die "smoke runs" \
"A short run did not produce a live, finite metric.
 Details in output/_gate/smoke_run.json."

# --- 5. offline repair path ------------------------------------------------
step "6/7  offline metric repair (dry run against existing archives)"
${PY} - <<'PY'
import json, subprocess, sys
from pathlib import Path
gate = Path("output/_gate"); gate.mkdir(parents=True, exist_ok=True)
archives = [p for p in Path("output").glob("canonical_*/results_checkpoint.pkl")]
if not archives:
    print("no prior archives found; nothing to repair -- stage skipped")
    sys.exit(0)
r = subprocess.run([sys.executable, "scripts/recompute_metrics.py",
                    "--all", "--dry-run"], capture_output=True, text=True)
print(r.stdout[-4000:]); print(r.stderr[-2000:], file=sys.stderr)
(gate / "recompute_check.json").write_text(json.dumps({
    "status": "ok" if r.returncode == 0 else "failed",
    "n_archives": len(archives),
    "error": r.stderr[-1000:] if r.returncode else "",
}, indent=2))
sys.exit(r.returncode)
PY
[[ $? -eq 0 ]] || die "metric repair dry run" \
"The stored archives could not be replayed. Without this the zero-metric
 runs would have to be recomputed from scratch instead of re-measured."

# --- 6. gate ---------------------------------------------------------------
step "7/7  gate"
${PY} scripts/gate.py || exit 1

if [[ ${SUBMIT} -eq 1 ]]; then
    step "submitting the full campaign"
    bash scripts/submit_all.sh all 10
else
    echo
    echo "Validation complete and the gate is open."
    echo "Repair and resubmit the existing campaign:"
    echo "  python scripts/recompute_metrics.py --all --only-degenerate"
    echo "  python scripts/merge_seeds.py --all"
    echo "  bash scripts/resubmit_incomplete.sh"
    echo
    echo "Or start a fresh full campaign:"
    echo "  bash scripts/submit_all.sh all 10"
fi
