#!/bin/bash
# Gate for the PSHI port: unit tests (incl. every registered acquisition built and
# called, with the real BoTorch MARS), then a tiny end-to-end smoke run with the
# real benchmark loop on toy and gmm2, then checks on its output. Run as a batch
# job (slurm/gate_pshi.slurm). Nothing is submitted until PSHI_GATE_PASSED exists.
set -uo pipefail; cd "$(dirname "$0")/.."
rm -f PSHI_GATE_PASSED
echo "== 1/3 unit tests"
python -m pytest tests/test_pshi.py tests/test_acq_smoke.py tests/test_config_invariants.py tests/test_path_ehvi.py tests/test_problem_factory.py -q -x || { echo "FAIL: tests"; exit 1; }
echo "== 2/3 smoke runs (real loop, real MARS, every PSHI form, every ablation switch; 2 seeds x 3 iterations)"
for C in configs/smoke_pshi_toy.json configs/smoke_pshi_gmm2.json configs/smoke_pshi_ablation.json; do
  python scripts/run_benchmark.py "$C" || { echo "FAIL: smoke run $C"; exit 1; }
done
echo "== 3/3 checks"
python - <<'EOF' || { echo "FAIL: checks"; exit 1; }
import pandas as pd, numpy as np, json, os
bad = 0
for stem in ["smoke_pshi_toy", "smoke_pshi_gmm2", "smoke_pshi_ablation"]:
    fs = f"output/{stem}/final_summary.csv"
    if not os.path.isfile(fs): print("missing", fs); bad += 1; continue
    f = pd.read_csv(fs); tr = pd.read_csv(f"output/{stem}/trajectories.csv")
    for m in (["pshi_jcvar"] if stem == "smoke_pshi_ablation" else ["pshi_e", "pshi_cvar", "pshi_mvar", "pshi_jcvar", "pshi_jvar", "pshi_union", "mars", "mars_multi", "mars_hv_multi", "sparego", "rmobo_iu", "ergo2_mv", "ergo_mv", "mv_parego", "bbox_inatsu", "path_ehvi", "nsga2", "cma_es", "nehvi_1path", "expectation_nehvi_1path", "mvar_nehvi_1path", "nsga2_nominal", "mars_ts", "mars_ucb", "qnehvi_nominal"]):
        sub = f[f.method == m]
        if len(sub) != 2: print(stem, m, "expected 2 seeds, got", len(sub)); bad += 1; continue
        if not np.isfinite(sub.final_ehvr).all(): print(stem, m, "non-finite final_ehvr"); bad += 1
        if "final_ehvr_realized_mean" not in f.columns or not np.isfinite(sub.final_ehvr_realized_mean).all():
            print(stem, m, "realised-front metric missing or non-finite"); bad += 1
        for col in ("final_ehvr_realized_cvar", "final_ehvr_realized_var", "final_ehvr_joint_mvar_hv", "final_ehvr_union_mvar_hv",
                    "final_ehvr_realized_mean_common", "final_ehvr_realized_cvar_common"):
            if col not in f.columns or not np.isfinite(sub[col]).all():
                print(stem, m, col, "missing or non-finite"); bad += 1
        if "final_ehvr_union_mvar_hv" in f.columns and "final_ehvr_joint_mvar_hv" in f.columns:
            # U <= Q holds exactly in the population; here U is exact (M = 2) while Q uses
            # EVAL_MVAR_DIRECTIONS random directions, so allow that estimator's error.
            if (sub.final_ehvr_union_mvar_hv > sub.final_ehvr_joint_mvar_hv * 1.05 + 1e-9).any():
                print(stem, m, "union-MVaR HV exceeds joint-MVaR HV (Theorem: U <= Q must hold)"); bad += 1
        for seed, g in tr[tr.method == m].groupby("seed"):
            r = g.sort_values("iteration").ehvr_realized_mean.values
            if np.any(np.diff(r) < -1e-9): print(stem, m, "seed", seed, "realised mean HV decreased (must be monotone)"); bad += 1
    print(stem, "OK" if bad == 0 else "problems")
raise SystemExit(1 if bad else 0)
EOF
date -Is > PSHI_GATE_PASSED; echo "PSHI GATE PASSED"
