#!/usr/bin/env python3
"""Ablation configurations for PSHI, one file per (problem, variant).

Every variant runs pshi_jcvar (the main method) with one switch changed, on
the same shared initial designs as the main campaign, so that seeds pair
across configs. The base row is the main campaign's own pshi_jcvar.

    python scripts/make_ablation_configs.py                    # 8 problems x 6 variants
    python scripts/make_ablation_configs.py --problems toy,gmm2 --seeds 20
    python scripts/make_ablation_configs.py --all-problems --variants common   # the common-shock form on the whole suite

Variants (the paper's ablation list):
  L1        one direction per iteration            PSHI_DIRECTIONS = 1
  cheb      Chebyshev degree-1 scalarisation       PSHI_SCALARIZATION = chebyshev
  simplex   Sobol-on-the-simplex directions        PSHI_DIRECTION_LAW = simplex_sobol
  dirichlet Dirichlet directions                   PSHI_DIRECTION_LAW = dirichlet
  common    common-shock noise in the acquisition  PSHI_NOISE_COUPLING = common
  simplex_iw weighted Sobol-on-the-simplex directions PSHI_DIRECTION_LAW = simplex_stick_iw
The expected-versus-robust and union-versus-path-wise ablations need no
separate configs: pshi_e, pshi_union and the metric columns already live in
the main campaign.

--all-problems takes every configs/pshi_*.json (the 54 distinct problems of
the third campaign) and --variants restricts the variants; with
``--all-problems --variants common`` the generator writes the full-suite run
of the common-shock form (v2.9.4). The eight configurations the ablation
already ran are rewritten identically, so resubmitting them re-runs nothing.
"""
import argparse, glob, json, os
VARIANTS = {
    "L1": {"PSHI_DIRECTIONS": 1},
    "cheb": {"PSHI_SCALARIZATION": "chebyshev"},
    "simplex": {"PSHI_DIRECTION_LAW": "simplex_sobol"},
    "dirichlet": {"PSHI_DIRECTION_LAW": "dirichlet"},
    "simplex_iw": {"PSHI_DIRECTION_LAW": "simplex_stick_iw"},
    "common": {"PSHI_NOISE_COUPLING": "common"},
}
DEFAULT_PROBLEMS = "toy,gmm2,gmm2_noise4x,gmm3,dtlz4,penicillin,bc,gmm4"  # bc: constrained; gmm4: four objectives
ap = argparse.ArgumentParser()
ap.add_argument("--problems", default=DEFAULT_PROBLEMS)
ap.add_argument("--all-problems", action="store_true", help="every configs/pshi_*.json instead of --problems")
ap.add_argument("--variants", default=",".join(VARIANTS), help="comma-separated subset of " + ",".join(VARIANTS))
ap.add_argument("--configs-dir", default="configs")
ap.add_argument("--seeds", type=int, default=20); ap.add_argument("--iterations", type=int, default=50)
a = ap.parse_args(); n = 0
unknown = [k for k in a.variants.split(",") if k and k not in VARIANTS]
if unknown:
    raise SystemExit(f"unknown variant(s): {', '.join(unknown)}; choose from {', '.join(VARIANTS)}")
variants = {k: VARIANTS[k] for k in a.variants.split(",") if k}
stems = ([os.path.basename(f)[len("pshi_"):-5] for f in sorted(glob.glob(os.path.join(a.configs_dir, "pshi_*.json")))]
         if a.all_problems else a.problems.split(","))
for stem in stems:
    src = os.path.join(a.configs_dir, f"pshi_{stem}.json")
    if not os.path.isfile(src):
        print(f"skip {stem}: run make_pshi_configs.py first ({src} missing)"); continue
    base = json.load(open(src))
    for name, overrides in variants.items():
        cfg = dict(base); cfg.update(overrides)
        cfg.update({"CONFIG_NAME": f"abl_pshi_{name}_{stem}", "METHODS": ["pshi_jcvar"],
                    "N_SEEDS": a.seeds, "ITERATIONS": a.iterations})
        json.dump(dict(sorted(cfg.items())), open(os.path.join(a.configs_dir, f"abl_pshi_{name}_{stem}.json"), "w"), indent=1); n += 1
print(n, f"ablation configs written ({a.configs_dir}/abl_pshi_*.json)")
