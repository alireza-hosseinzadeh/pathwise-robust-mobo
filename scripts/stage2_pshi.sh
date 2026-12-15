#!/bin/bash
# Stage 2: PSHI against the real MARS across the benchmark suite.
#
#   sbatch slurm/stage2_validate.slurm       # 8-task array: audit + stress probe of the pshi_* configs
#   bash scripts/stage2_pshi.sh --finalize   # when the array is done: checks every task, writes the token
#   bash scripts/stage2_pshi.sh --submit     # submit, once finalize passed
#   bash scripts/stage2_pshi.sh --status
#
# Note: scripts/run_pipeline.sh and scripts/submit_all.sh operate on the
# canonical_* configs, which still contain rep_ehvi and still fail the stress
# probe for the reason diagnosed in the paper. Stage 2 does not use them.
set -uo pipefail; cd "$(dirname "$0")/.."
SEEDS="${PSHI_SEEDS:-20}"; ITERS="${PSHI_ITERS:-50}"; THROTTLE="${PSHI_THROTTLE:-10}"
case "${1:---validate}" in
--validate)
    [[ -f PSHI_GATE_PASSED ]] || { echo "REFUSING: stage-1 gate not passed (sbatch slurm/gate_pshi.slurm)"; exit 3; }
    if [[ -z "${SLURM_JOB_ID:-}" && "${PRMOBO_FORCE_LOGIN:-0}" != "1" ]]; then
        echo "REFUSING: --validate must be a batch job. The stress probe allocates each"
        echo "acquisition's peak memory at final-iteration size, and a login node is both"
        echo "the wrong place for that and where the environment differs."
        echo "  sbatch slurm/stage2_validate.slurm"; exit 3; fi
    python -c "import torch, botorch" 2>/dev/null || {
        echo "FAIL: torch/botorch not importable by $(command -v python)."
        echo "On CSF3 load the module BEFORE activating:"
        echo "  module load apps/binapps/anaconda3/2023.09 && source activate prmobo"; exit 3; }
    python scripts/make_pshi_configs.py --seeds "$SEEDS" --iterations "$ITERS" || exit 1
    STEMS=$(ls configs/pshi_*.json | sed 's|configs/||;s|\.json||' | tr '\n' ' ')
    echo "== reference-point audit (pshi_* configs only)"
    python scripts/calibrate_reference_points.py $STEMS || {
        echo
        echo "The audit above lists degenerate configs. For each one, either:"
        echo "  set REFERENCE_POINT_MODE='auto' in configs/pshi_<stem>.json  (derives and records a point), or"
        echo "  rm configs/pshi_<stem>.json                                   (if its robust HV is zero whatever you choose),"
        echo "then re-run this job. Known-degenerate problems are excluded by make_pshi_configs.py."
        exit 1; }
    echo "== stress probe at final-iteration size (pshi_* configs only)"
    python scripts/stress_probe.py $STEMS || {
        echo "FAILED: see output/_gate/stress_probe.json. PSHI holds no joint posterior over"
        echo "t*n_w points, so a failure here is a baseline (expectation/worstcase NEHVI) at"
        echo "its tier; drop that method from the offending config or raise its tier."; exit 1; }
    date -Is > PSHI_STAGE2_VALIDATED; echo "STAGE 2 VALIDATED ($(cat PSHI_STAGE2_VALIDATED))"
    echo "next: bash scripts/stage2_pshi.sh --submit" ;;
--finalize)
    python3 - <<'EOF' || exit 1
import glob, json, os, sys
files = sorted(glob.glob("output/_gate/stress_probe_task*.json"))
if len(files) < 8: sys.exit(f"only {len(files)}/8 task files present; wait for the array or check slurm_logs/pshi_stage2_val.*.err")
bad, n_cfg, n_pairs = [], 0, 0
present = {os.path.basename(p)[:-5] for p in glob.glob("configs/pshi_*.json")}   # only configs still in play
for f in files:
    for stem, rows in json.load(open(f))["configs"].items():
        if stem not in present:
            continue
        n_cfg += 1
        for r in rows:
            n_pairs += 1
            if r["status"] not in ("ok", "skipped"): bad.append((stem, r["method"], r["status"], str(r.get("error",""))[:140]))
audit = open("output/_gate/refpoint_audit.txt").read() if os.path.exists("output/_gate/refpoint_audit.txt") else ""
audit_ok = "audit exit 0" in audit
n_expected = len(glob.glob("configs/pshi_*.json"))
print(f"configs probed {n_cfg}/{n_expected}, (config, method) pairs {n_pairs}, failures {len(bad)}, reference-point audit {'OK' if audit_ok else 'FAILED or missing'}")
for b in bad: print("  FAILED:", *b)
if n_cfg < n_expected: print(f"  {n_expected - n_cfg} configs not probed yet (a task may have hit its time limit: re-submit the array; probed configs are skipped)")
sys.exit(0 if (audit_ok and not bad and n_cfg == n_expected) else 1)
EOF
    date -Is > PSHI_STAGE2_VALIDATED; echo "STAGE 2 VALIDATED ($(cat PSHI_STAGE2_VALIDATED))"; echo "next: bash scripts/stage2_pshi.sh --submit" ;;
--submit)
    [[ -f PSHI_STAGE2_VALIDATED ]] || { echo "REFUSING: run --validate first"; exit 3; }
    mkdir -p slurm_logs; N=0
    for cfg in configs/pshi_*.json; do bash scripts/submit_one_config.sh "$cfg" "$THROTTLE" && N=$((N+1)); done
    echo "$N configs submitted; watch with: bash scripts/stage2_pshi.sh --status" ;;
--status)
    squeue --me | head -30
    python scripts/run_status_report.py --incomplete-only 2>/dev/null | grep -E "pshi_|^Total" | head -30
    echo; echo "when merged:  python scripts/pilot_report.py --prefix pshi_ --baseline mars" ;;
*) echo "usage: $0 [--validate|--finalize|--submit|--status]"; exit 2 ;;
esac
