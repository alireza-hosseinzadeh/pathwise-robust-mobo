#!/usr/bin/env python3
"""The controlled realizability experiment: one function, two noise ranks.

The paper's regime split (r < M against r >= M) rests on three functions and
is confounded with the function itself. This generator writes, for a problem
with d >= M, rank-deficient copies of its stage configuration that differ
from the full-rank arm in the dimension r of the noise support (and, at the
same standard deviation per spanning direction, in the total variance, which
scales as r/d).
The full-rank arm is the existing ``configs/pshi_<stem>.json`` (its results
are reused, never re-run); the deficient arms use the ``sobol-normal-rank``
law with the same standard deviation along every spanning direction, the
same reference point, the same shared initial designs and seeds, and the ten
methods of the paper's main comparison.

    python scripts/make_regime_configs.py                       # dtlz2 (r=1), dtlz2_m3 (r=1,2), vehicle_safety (r=1,2)
    python scripts/make_regime_configs.py --problems dtlz2,penicillin --seeds 20

Ranks per problem: r = 1, ..., M-1 (r < M-1 is the "always" regime of
Theorem support, r = M-1 the "almost every level" regime of Theorem generic;
r >= M is the full-rank arm).  Written files: ``configs/reg_<stem>_r<k>.json``.
Submit each with ``bash scripts/submit_one_config.sh configs/reg_<stem>_r<k>.json 10``.
"""
import argparse, json, os, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from prmobo.problems import get_problem_from_name  # noqa: E402

METHODS = ["pshi_jcvar", "pshi_cvar", "pshi_jvar", "pshi_mvar", "pshi_union", "pshi_e",
           "mars", "worstcase_nehvi", "expectation_nehvi", "qnehvi_nominal"]
DEFAULT_PROBLEMS = "dtlz2,dtlz2_m3,vehicle_safety"

ap = argparse.ArgumentParser()
ap.add_argument("--problems", default=DEFAULT_PROBLEMS)
ap.add_argument("--seeds", type=int, default=20); ap.add_argument("--iterations", type=int, default=50)
ap.add_argument("--basis", default="random", choices=["random", "axes"],
                help="support of the deficient noise: a fixed random orthonormal frame (default) or the first r coordinates")
ap.add_argument("--basis-seed", type=int, default=0)
ap.add_argument("--ranks", default="", help="comma-separated ranks; default 1..M-1")
a = ap.parse_args(); n = 0
for stem in a.problems.split(","):
    src = f"configs/pshi_{stem}.json"
    if not os.path.isfile(src):
        print(f"skip {stem}: run make_pshi_configs.py first ({src} missing)"); continue
    base = json.load(open(src))
    pert = dict(base["PERTURBATION_KWARGS"])
    if pert.get("method") != "sobol-normal":
        print(f"skip {stem}: the full-rank arm must be the sobol-normal law (found {pert.get('method')!r})"); continue
    problem = get_problem_from_name(str(base["FUNCTION_NAME"]))
    M, d = int(getattr(problem, "num_objectives", 2)), int(problem.dim)
    if d < M:
        print(f"skip {stem}: d={d} < M={M}; the full-rank arm is already rank-deficient"); continue
    ranks = [int(r) for r in a.ranks.split(",") if r] or list(range(1, M))
    for r in ranks:
        if not 1 <= r < d:
            print(f"skip {stem} r={r}: rank must be in [1, d-1] = [1, {d - 1}]"); continue
        cfg = dict(base)
        cfg["PERTURBATION_KWARGS"] = {"method": "sobol-normal-rank", "std_dev": pert["std_dev"], "rank": r,
                                      "basis": a.basis, "basis_seed": a.basis_seed}
        cfg.update({"CONFIG_NAME": f"reg_{stem}_r{r}", "METHODS": [m for m in METHODS if m in base["METHODS"]],
                    "N_SEEDS": a.seeds, "ITERATIONS": a.iterations})
        json.dump(dict(sorted(cfg.items())), open(f"configs/reg_{stem}_r{r}.json", "w"), indent=1); n += 1
        regime = "r < M-1 (Theorem support)" if r < M - 1 else "r = M-1 (Theorem generic)"
        print(f"configs/reg_{stem}_r{r}.json  d={d} M={M} r={r}: {regime}; {len(cfg['METHODS'])} methods")
print(n, "regime configs written (configs/reg_*.json); the full-rank arms are the existing pshi_<stem> results")
