#!/usr/bin/env python3
"""Stage 2 (run only after gate_pshi passes): every canonical benchmark problem
with PSHI-E and PSHI-CVaR added to the method list, realised-front metrics on.

v2.9.5 appends ergo2_ehvi (ERGO-II, Wauters 2024) to the method list of every
problem that admits MARS (45; not the feasibility-weighted variants). Resumption is by method name, so regenerating
the configs and resubmitting the stage family runs that method and nothing else.

v2.9.7 (the reference review) appends seven more, on the same problems: the published
rules beside five campaign variants (sparego_norm, rmobo_iu_al, bbox_inatsu_mm, and
MARS-UCB and MARS-TS as in the released code of the MARS paper, mars_ucb_chv and
mars_ts_path), the multi-weight MARS ablation with MARS's own scalarisation
(mars_multi_norm), and the path-wise EHVI under the common shock (path_ehvi_cs, not on
CarSideImpact, like path_ehvi). It also appends the expectation and MVaR single-path
forms with one fixed set of perturbations for every design (expectation_nehvi_1path_crn,
mvar_nehvi_1path_crn; single_path.py) to all 54 problems, the feasibility-weighted ones
included, where the campaign's forms ran; they replace those forms in every table.
Again only the new methods run on resubmission.

    python scripts/make_pshi_configs.py            # writes configs/pshi_<stem>.json
    python scripts/make_pshi_configs.py --seeds 20 --iterations 50
"""
import argparse, glob, json, os, re, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from prmobo.problems import get_problem_from_name  # noqa: E402  (objective count from the problem itself)
ap = argparse.ArgumentParser(); ap.add_argument("--seeds", type=int, default=20); ap.add_argument("--iterations", type=int, default=50)
ap.add_argument("--methods", default="pshi_jcvar,pshi_jvar,pshi_cvar,pshi_mvar,pshi_e,pshi_union,mars,mars_multi,mars_hv_multi,qnehvi_nominal,expectation_nehvi,worstcase_nehvi,mvar_nehvi,ivar_nehvi,qnparego_nominal,exp_qnparego,sparego,rmobo_iu,ergo2_mv,ergo_mv,mv_parego,bbox_inatsu,path_ehvi,random,nsga2,cma_es,diff_evolution,mars_ts,mars_ucb,nehvi_1path,expectation_nehvi_1path,mvar_nehvi_1path,nsga2_nominal,ergo2_ehvi,sparego_norm,rmobo_iu_al,bbox_inatsu_mm,mars_multi_norm,path_ehvi_cs,mars_ucb_chv,mars_ts_path,expectation_nehvi_1path_crn,mvar_nehvi_1path_crn")
a = ap.parse_args(); n = 0

# gmm2_mul (the GMM of Daulton et al., 2022, under multiplicative noise) was
# excluded up to v2.8.0: its perturbation law was "sobol-normal" with a scaled
# mean of one, which the framework ADDS, so every design was shifted by one
# unit in normalised coordinates and clamped to the corner of the domain. The
# config now uses the multiplicative law x * xi (heteroscedastic_linear_normal
# with scale 0.07) and the reference point of Daulton et al.'s Table 2.
EXCLUDE = {}
# The _icm and _pca_lmc configs are surrogate-model ablations of the old
# method (coregionalised multi-output GPs behind custom adapters). Their
# posterior type is unknown to BoTorch's samplers and to pathwise sampling,
# so every method in the field fails on them, MARS and qNEHVI included. They
# are not benchmark problems and are excluded from the comparison.
for _stem in ("bc_icm", "bc_pca_lmc", "gmm2_icm", "gmm2_pca_lmc", "toy_icm", "toy_pca_lmc"):
    EXCLUDE[_stem] = "surrogate-model ablation (coregionalised GP adapter); no method can sample its posterior"
# Compute budget, the same for every method: a method runs on a problem only if
# one acquisition step at the final design size (build, fit, optimise) finished
# within 30 minutes on four cores in the pre-campaign probe (stress_probe.py).
# v2.9.0 probe on CSF3: path_ehvi on car_side_impact (M=4, d=7) gave no result in
# 1800 s; every other probed (problem, method) pair finished within the limit.
OVER_BUDGET = {"car_side_impact": {"path_ehvi", "path_ehvi_cs"}}
# Memory budget, the same for every method (v2.9.3): a seed task has 4 cores,
# about 32 GB. On CSF3 MVaR-NEHVI on the exact surrogate (BoTorch's MVaR objective,
# mean of each MVaR set; Daulton et al. (2022) improve the union) ran out of
# memory before finishing its first iteration on every two-objective problem it
# reached (125 tasks, October 2026), and it never completed on any of the 31
# two-objective configurations. Because methods run in list order, it also
# blocked every method listed after it. It is excluded everywhere (with three or
# more objectives the original is typically infeasible); its one-path form mvar_nehvi_1path
# runs on every problem.
OVER_MEMORY = {"mvar_nehvi"}
for p in sorted(glob.glob("configs/canonical_*.json")):
    stem = os.path.basename(p)[len("canonical_"):-5]
    cfg = json.load(open(p))
    if any(k in stem for k in ("ablation", "abl_", "twolevel")):
        continue
    if re.search(r"_q[248]$|_nw\d+$", stem) or stem in ("components", "gradmodes"):
        # Duplicates for the methods compared here: the batch-size variants (this
        # generator sets BATCH_SIZE = 1), the n_w sweep (the plain-surrogate PSHI
        # family does not use n_w) and two toy-based configurations. Results
        # already produced for them are left in place; they are not regenerated.
        continue
    if stem in EXCLUDE:
        print(f"skipping {stem}: {EXCLUDE[stem]}")
        continue
    known = set(cfg["METHODS"]) | {"pshi_e", "pshi_cvar", "pshi_mvar", "pshi_jcvar", "pshi_jvar", "pshi_union", "mars", "mars_multi", "mars_hv_multi", "mvar_nehvi", "ivar_nehvi", "qnparego_nominal", "exp_qnparego", "sparego", "rmobo_iu", "ergo2_mv", "ergo_mv", "mv_parego", "bbox_inatsu", "path_ehvi", "random", "nsga2", "cma_es", "diff_evolution", "mars_ts", "mars_ucb", "nehvi_1path", "expectation_nehvi_1path", "mvar_nehvi_1path", "nsga2_nominal", "qnehvi_nominal", "expectation_nehvi", "worstcase_nehvi", "ergo2_ehvi", "sparego_norm", "rmobo_iu_al", "bbox_inatsu_mm", "mars_multi_norm", "path_ehvi_cs", "mars_ucb_chv", "mars_ts_path", "expectation_nehvi_1path_crn", "mvar_nehvi_1path_crn"}
    methods = [m for m in a.methods.split(",") if m in known]
    if cfg.get("CONSTRAINT_HANDLING") == "feasibility_weighted":
        # Risk-measure objectives (MARS, expectation/worst-case NEHVI) are
        # shape-incompatible with BoTorch's feasibility weighting; PSHI and
        # the nominal qNEHVI support it. MARS is compared on the masking
        # version of every constrained problem.
        # sparego is not in this list: it fits its GP to the first M outputs and
        # ignores the constraint slacks, so the registry rejects it under
        # feasibility weighting (it failed on all 180 such tasks up to v2.9.2).
        # It runs on the masking version of every constrained problem.
        methods = [m for m in methods if m in ("pshi_e", "pshi_cvar", "pshi_mvar", "pshi_jcvar", "pshi_jvar", "pshi_union", "qnehvi_nominal", "qnparego_nominal", "random", "nsga2", "cma_es", "diff_evolution", "nehvi_1path", "expectation_nehvi_1path", "mvar_nehvi_1path", "nsga2_nominal", "expectation_nehvi_1path_crn", "mvar_nehvi_1path_crn")]
    M = int(getattr(get_problem_from_name(str(cfg["FUNCTION_NAME"])), "num_objectives", 2))
    if M > 2:
        # direct MVaR-NEHVI is typically infeasible for M >= 3 (Daulton et al., 2022, App. D)
        methods = [m for m in methods if m != "mvar_nehvi"]
    # ERGO-II (v2.9.5) optimises hypervolume over 2M mean-variance objectives, with the
    # approximate partitioning ERGO2_EHVI_ALPHA beyond four outcomes. Final-size probe
    # (stress_probe.py, two cores, 56 designs, n_w = 32): 17 s per step on GMM2, 199 to
    # 325 s on the three-objective problems, 245 s on GMM4 and 464 s on CarSideImpact,
    # all within the 30-minute budget, so it runs on every problem that admits MARS.
    methods = [m for m in methods if m not in OVER_MEMORY]
    if OVER_BUDGET.get(stem):
        print(f"{stem}: not running {', '.join(sorted(OVER_BUDGET[stem]))} (over the probe's time budget)")
        methods = [m for m in methods if m not in OVER_BUDGET[stem]]
    cfg["METHODS"] = methods
    cfg.update({"CONFIG_NAME": f"pshi_{stem}", "N_SEEDS": a.seeds, "ITERATIONS": a.iterations, "BATCH_SIZE": 1,
                "BASELINE_METHOD": "mars", "EVAL_REALIZED_RISK": True, "EVAL_REALIZED_DRAWS": 256,
                "REFERENCE_POINT_MODE": cfg.get("REFERENCE_POINT_MODE", "validate")})
    cfg.pop("N_INIT_SEEDS", None); cfg.pop("N_RUN_SEEDS", None)
    json.dump(dict(sorted(cfg.items())), open(f"configs/pshi_{stem}.json", "w"), indent=1); n += 1
print(n, "stage-2 configs written (configs/pshi_*.json); submit with scripts/submit_all.sh after the gate")
