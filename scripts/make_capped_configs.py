#!/usr/bin/env python3
"""Configurations for PSHI-tau, the capped-expectation form with a greedy guarantee.

PSHI-tau maximises E[min(H, tau)] of the realised-front hypervolume, the
submodular surrogate of the CVaR form (supplement, Section S4): tau is a
multiple of a lower quantile of the incumbent's per-build volumes. These
configurations run it on the ablation problems, on the same shared initial
designs and seeds as the main campaign, so the rows pair with the campaign's
own pshi_jcvar (the main method) and pshi_e (the risk-neutral form).

    python scripts/make_capped_configs.py                         # 8 problems, the default cap
    python scripts/make_capped_configs.py --variants q,m2           # also the median cap and the doubled cap

Variants:
  capped    tau = VaR_alpha(H0) (PSHI_CAP_QUANTILE unset, PSHI_CAP_MULT 1)   the form of Theorem S4.1 with q = VaR
  capped_q  tau = median of H0 (PSHI_CAP_QUANTILE 0.5)                     a milder cap
  capped_m2 tau = 2 VaR_alpha(H0) (PSHI_CAP_MULT 2)                        a looser cap
Written files: ``configs/abl_pshi_capped<suffix>_<stem>.json``.
"""
import argparse, json, os
VARIANTS = {
    "capped": {},
    "capped_q": {"PSHI_CAP_QUANTILE": 0.5},
    "capped_m2": {"PSHI_CAP_MULT": 2.0},
}
DEFAULT_PROBLEMS = "toy,gmm2,gmm2_noise4x,gmm3,dtlz4,penicillin,bc,gmm4"   # the ablation problems
ap = argparse.ArgumentParser()
ap.add_argument("--problems", default=DEFAULT_PROBLEMS)
ap.add_argument("--variants", default="capped", help="comma-separated subset of: capped, capped_q, capped_m2")
ap.add_argument("--seeds", type=int, default=20); ap.add_argument("--iterations", type=int, default=50)
a = ap.parse_args(); n = 0
for stem in a.problems.split(","):
    src = f"configs/pshi_{stem}.json"
    if not os.path.isfile(src):
        print(f"skip {stem}: run make_pshi_configs.py first ({src} missing)"); continue
    base = json.load(open(src))
    for name in a.variants.split(","):
        if name not in VARIANTS:
            raise SystemExit(f"unknown variant {name!r}; choose from {sorted(VARIANTS)}")
        cfg = dict(base); cfg.update(VARIANTS[name])
        cfg.update({"CONFIG_NAME": f"abl_pshi_{name}_{stem}", "METHODS": ["pshi_capped"],
                    "N_SEEDS": a.seeds, "ITERATIONS": a.iterations})
        json.dump(dict(sorted(cfg.items())), open(f"configs/abl_pshi_{name}_{stem}.json", "w"), indent=1); n += 1
print(n, "PSHI-tau configs written (configs/abl_pshi_capped*.json)")
