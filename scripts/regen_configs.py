#!/usr/bin/env python3
"""Regenerate every benchmark config from one canonical spec table.

Three groups are emitted:
  1. ``canonical_<problem>``       -- 30 base problems: the seven
     robust_mobo families (settings copied verbatim from
     facebookresearch/robust_mobo, experiments/experiment_v1) plus every
     instantiable multi-objective problem in the BoTorch test-function
     catalogue. 50 seeds x 50 iterations, full-quality method parameters.
  2. ``canonical_<problem>_<variant>`` -- the 24 experiment_v1 variant
     configurations (batch sizes, perturbation-set sizes, noise levels,
     heteroscedastic / correlated / multiplicative perturbations, alpha
     grid), each with its exact robust_mobo perturbation law and MVaR
     reference point. 50 x 50, full quality.
  3. ``paper_<problem>``           -- the reduced single-CPU pilot tier
     exactly as executed for the manuscript's released archives.
"""
import copy
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "src"))
CFG = os.path.join(ROOT, "configs")

CANONICAL_METHOD_PARAMS = json.loads(r"""
{
 "BASELINE_METHOD": "mars", "CANDIDATE_SET_N": 256, "CHECKPOINT_RESULTS": true,
 "CONFIDENCE_LEVEL": 0.95, "CONTOUR_FORWARD_MAX_STEPS": 200,
 "CONTOUR_INIT_QUANTILE": 0.1, "CONTOUR_LR": 0.18, "CONTOUR_MARGIN": 0.1,
 "CONTOUR_PENALTY": 40.0, "CONTOUR_STEPS": 18, "DTYPE": "double",
 "EHVR_EXACT_ENUM_THRESHOLD": 4096, "EHVR_PATH_SAMPLES": 4096,
 "EVAL_NOISE_SAMPLES": 512, "GP_FIT_MAXITER": 100, "GRAD_MODE": "cg",
 "GRID_N": 41, "IFT_CG_ITERS": 25, "IFT_CG_TOL": 1e-08, "IFT_CG_DAMPING": 0.0001,
 "MC_SAMPLES_ACQ": 256, "N_REPRESENTATIVES": 4, "OPT_BATCH_LIMIT": 5,
 "OPT_MAXITER": 80, "OPT_NUM_RESTARTS": 10, "OPT_RAW_SAMPLES": 128,
 "PATH_CACHE_HASH_DECIMALS": 10, "PATH_CACHE_MERGE_EQUIVALENT_FRONTS": true,
 "PATH_CACHE_SCOPE": "instance", "PATH_SAMPLES_ACQ": 12, "QUICK_TEST": false,
 "RADR_CONTOUR_SCORE_WEIGHT": 1.0, "RADR_CONTOUR_TAU": 0.08,
 "RADR_DIRECTION_LR": 0.2, "RADR_DIRECTION_STEPS": 6,
 "RADR_ENTROPY_WEIGHT": 0.01, "RADR_FORWARD_MAX_STEPS": 100,
 "RADR_MATRIX_RIDGE": 1e-06, "RADR_MEAN_SCORE_WEIGHT": 0.1,
 "RADR_NOVELTY_TAU": 0.08, "RADR_ORTHOGONALITY_WEIGHT": 0.25,
 "RADR_PSI_EPS": 0.0001, "RADR_REP_DIVERSITY_BANDWIDTH": 0.15,
 "RADR_REP_DIVERSITY_WEIGHT": 0.1, "RADR_RESIDUAL_DIVERSITY_WEIGHT": 1.0,
 "RADR_SOFTMAX_TAU": 0.08, "RADR_USE_FOR_EVAL": true,
 "RADR_USE_SMOOTH_CHEBYSHEV_SELECTOR": true,
 "REPRESENTATIVE_DIRECTION_MODE": "radr", "RESUME_COMPLETED": true,
 "SAMPLE_EFFICIENCY_CENSORED_VALUE_OFFSET": 1, "SIGNIFICANCE_LEVEL": 0.05,
 "SIMPLEX_EPS": 0.0001, "SMOOTH_CHEBYSHEV_TAU": 0.03,
 "SPARSE_COMPLEXITY_PENALTY": 0.0, "SPARSE_CONTOUR_WEIGHT": 0.1,
 "SPARSE_DIRECTION_NOVELTY_WEIGHT": 0.1, "SPARSE_GATE_TAU": 0.08,
 "SPARSE_KEEP_THRESHOLD": 0.5, "SPARSE_MIN_REPRESENTATIVES": 1,
 "SPARSE_NOVELTY_WEIGHT": 0.35, "SPARSE_PRUNE_EVAL_REPS": true,
 "SPARSE_RADR_ENABLED": true, "SPARSE_SCORE_THRESHOLD": 0.35,
 "SPARSE_SUPPORT_WEIGHT": 0.45, "SUPPORT_BANDWIDTH": 0.12,
 "SUPPORT_EPS": 1e-12, "SUPPORT_GAMMA": 1.0, "SUPPORT_UNIFORM_MIX": 0.02,
 "SURVIVAL_TAU": 0.05, "USE_GRID_FOR_1D": true, "USE_OPTIMIZE_ACQF": true,
 "VERBOSE_ITERATIONS": false, "N_W_MODEL": 32
}
""")

PILOT_METHOD_PARAMS = {  # reduced single-CPU tier, exactly as executed
    "N_W_MODEL": 16, "MC_SAMPLES_ACQ": 4, "PATH_SAMPLES_ACQ": 5,
    "N_REPRESENTATIVES": 3, "EVAL_NOISE_SAMPLES": 512,
    "EHVR_PATH_SAMPLES": 512, "EHVR_EXACT_ENUM_THRESHOLD": 512,
    "IFT_CG_ITERS": 12, "CONTOUR_FORWARD_MAX_STEPS": 60,
    "RADR_FORWARD_MAX_STEPS": 40, "CONTOUR_STEPS": 10,
    "OPT_NUM_RESTARTS": 1, "OPT_RAW_SAMPLES": 32, "OPT_BATCH_LIMIT": 5,
    "RESUME_COMPLETED": True, "VERBOSE_ITERATIONS": False,
    "BASELINE_METHOD": "mars",
}

RM = {
    "toy": dict(FUNCTION_NAME="toy", ALPHA=0.9, N_INITIAL_POINTS=4,
                PERTURBATION_KWARGS={"method": "sobol-normal", "std_dev": 0.1},
                REFERENCE_POINT=[-14.1951, -3.1887]),
    "gmm2": dict(FUNCTION_NAME="gmm2", ALPHA=0.9, N_INITIAL_POINTS=6,
                 PERTURBATION_KWARGS={"method": "sobol-normal", "std_dev": 0.05},
                 REFERENCE_POINT=[0.2756, 0.2368]),
    "gmm3": dict(FUNCTION_NAME="gmm3", ALPHA=0.9, N_INITIAL_POINTS=8,
                 PERTURBATION_KWARGS={"method": "sobol-normal", "std_dev": 0.05},
                 REFERENCE_POINT=[0.2733, 0.0051, 0.1538]),
    "gmm4": dict(FUNCTION_NAME="gmm4", ALPHA=0.9, N_INITIAL_POINTS=6,
                 PERTURBATION_KWARGS={"method": "sobol-normal", "std_dev": 0.05},
                 REFERENCE_POINT=[0.0264, -0.0396, 0.0619, 0.1689]),
    "bc": dict(FUNCTION_NAME="constrained_branin_currin", ALPHA=0.7,
               N_INITIAL_POINTS=6,
               PERTURBATION_KWARGS={"method": "sobol-normal",
                                    "std_dev": [0.05, 0.05]},
               REFERENCE_POINT=[-195.4667, -12.4984]),
    "disc_brake": dict(FUNCTION_NAME="disc_brake", ALPHA=0.95,
                       N_INITIAL_POINTS=10,
                       PERTURBATION_KWARGS={"method": "uniform",
                                            "delta": [1.25, 1.75, 100.0, 0.0]},
                       REFERENCE_POINT=[-5.89, -3.27]),
    "penicillin": dict(FUNCTION_NAME="penicillin", ALPHA=0.8,
                       N_INITIAL_POINTS=16,
                       PERTURBATION_KWARGS={"method": "sobol-normal",
                                            "std_dev": [1.8, 0.5385, 0.05,
                                                        0.359, 0.0049, 2.0,
                                                        0.015]},
                       REFERENCE_POINT=[5.657, -64.1, -340.0]),
}

VARIANTS = {
    "toy_q2": ("toy", {"BATCH_SIZE": 2}),
    "toy_q4": ("toy", {"BATCH_SIZE": 4}),
    "toy_q8": ("toy", {"BATCH_SIZE": 8}),
    "bc_q2": ("bc", {"BATCH_SIZE": 2}),
    "bc_q4": ("bc", {"BATCH_SIZE": 4}),
    "bc_q8": ("bc", {"BATCH_SIZE": 8}),
    "bc_nw8": ("bc", {"N_W_MODEL": 8}),
    "bc_nw16": ("bc", {"N_W_MODEL": 16}),
    "bc_nw64": ("bc", {"N_W_MODEL": 64}),
    "bc_nw96": ("bc", {"N_W_MODEL": 96}),
    "bc_nw128": ("bc", {"N_W_MODEL": 128}),
    "bc_hetero": ("bc", {
        "PERTURBATION_KWARGS": {"method": "heteroscedastic_sigmoid_1d",
                                "scale": 0.05},
        "REFERENCE_POINT": [-194.9376, -12.2969]}),
    "disc_brake_nw8": ("disc_brake", {"N_W_MODEL": 8}),
    "disc_brake_nw16": ("disc_brake", {"N_W_MODEL": 16}),
    "disc_brake_nw64": ("disc_brake", {"N_W_MODEL": 64}),
    "disc_brake_nw96": ("disc_brake", {"N_W_MODEL": 96}),
    "disc_brake_nw128": ("disc_brake", {"N_W_MODEL": 128}),
    "gmm2_corr": ("gmm2", {
        "PERTURBATION_KWARGS": {"method": "sobol-mvn",
                                "covariance_matrix": [[0.0025, -0.002],
                                                      [-0.002, 0.0025]]},
        "REFERENCE_POINT": [0.2727, 0.2583]}),
    "gmm2_hetero": ("gmm2", {
        "ALPHA": 0.8,
        "PERTURBATION_KWARGS": {"method": "heteroscedastic_linear_normal",
                                "scale": 0.2},
        "REFERENCE_POINT": [0.3465, 0.3036]}),
    "gmm2_mul": ("gmm2", {
        "PERTURBATION_KWARGS": {"method": "sobol-normal", "std_dev": 0.07,
                                "scaled_mean": 1.0},
        "REFERENCE_POINT": [0.3752, 0.3548]}),
    "gmm2_noise2x": ("gmm2", {
        "PERTURBATION_KWARGS": {"method": "sobol-normal", "std_dev": 0.1},
        "REFERENCE_POINT": [0.1047, 0.1112]}),
    "gmm2_noise4x": ("gmm2", {
        "PERTURBATION_KWARGS": {"method": "sobol-normal", "std_dev": 0.2},
        "REFERENCE_POINT": [0.016, 0.0131]}),
    "gmm3_a07": ("gmm3", {"ALPHA": 0.7,
                          "REFERENCE_POINT": [0.0537, -0.0517, -0.0021]}),
    "gmm3_a08": ("gmm3", {"ALPHA": 0.8,
                          "REFERENCE_POINT": [0.042, 0.018, 0.1952]}),
    "gmm4_a08": ("gmm4", {"ALPHA": 0.8,
                          "REFERENCE_POINT": [0.0322, -0.0398, 0.1168,
                                              -0.0023]}),
    # ------------------------------------------------------------------
    # v2 families
    # ------------------------------------------------------------------
    # Real q-batch on the two constrained robust_mobo workhorses (sequential
    # greedy; welded_beam mirrors the constrained_batched_q templates).
    "welded_beam_q2": ("welded_beam", {"BATCH_SIZE": 2}),
    "welded_beam_q4": ("welded_beam", {"BATCH_SIZE": 4}),
    "disc_brake_q4": ("disc_brake", {"BATCH_SIZE": 4}),
    # Multi-output surrogate ablations (independent is the canonical run).
    "toy_icm": ("toy", {"SURROGATE_TYPE": "icm"}),
    "toy_pca_lmc": ("toy", {"SURROGATE_TYPE": "pca_lmc"}),
    "bc_icm": ("bc", {"SURROGATE_TYPE": "icm"}),
    "bc_pca_lmc": ("bc", {"SURROGATE_TYPE": "pca_lmc"}),
    "gmm2_icm": ("gmm2", {"SURROGATE_TYPE": "icm"}),
    "gmm2_pca_lmc": ("gmm2", {"SURROGATE_TYPE": "pca_lmc"}),
}

# Feasibility-weighted (differentiable soft-masking) protocol on every
# constrained problem, restricted to the constraint-aware method set (the
# masking-protocol canonical_<p> config is the full-method comparison).
SOFT_AWARE = ["rep_ehvi", "rep_ehvi_fixed", "rep_ehvi_si", "dir_rep_ei",
              "qnehvi_nominal", "qnparego_nominal", "random"]
CONSTRAINED = ["bc", "welded_beam", "disc_brake", "bnh", "constr", "srn",
               "osy", "mw7", "c2dtlz2"]
SOFT_EXTRA = {"CONSTRAINT_HANDLING": "feasibility_weighted",
              "FEAS_TAU": 0.05, "BASELINE_METHOD": "qnehvi_nominal"}
# Combined stressor: constrained + soft + batch.
SOFT_BATCH = {"bc_soft_q4": ("bc", 4), "welded_beam_soft_q4":
              ("welded_beam", 4)}

BOTORCH_FIXED = {
    "zdt1": dict(REFERENCE_POINT=[-11.0, -11.0],
                 PERTURBATION_KWARGS={"method": "sobol-normal", "std_dev": 0.05}),
    "dtlz2": dict(REFERENCE_POINT=[-1.4, -1.4],
                  PERTURBATION_KWARGS={"method": "sobol-normal",
                                       "std_dev": 0.05}),
    "vehicle_safety": dict(REFERENCE_POINT=[-1864.72, -11.82, -0.29],
                           PERTURBATION_KWARGS={"method": "sobol-normal",
                                                "std_dev": 0.10}),
    "car_side_impact": dict(REFERENCE_POINT=[-45.49, -4.51, -13.34, -10.39],
                            PERTURBATION_KWARGS={"method": "sobol-normal",
                                                 "std_dev": [0.05, 0.045, 0.05,
                                                             0.05, 0.0875,
                                                             0.04, 0.04]}),
}
# Problems whose upstream BoTorch reference point cannot be dominated under
# this experimental setup. Established empirically from the v2.2.1 archive:
# every run on each of these finished with EHVR = 0 at every iteration, for
# every method and every seed. They take REFERENCE_POINT_MODE="auto" instead.
BOTORCH_UNATTAINABLE_REF = {"bnh", "srn", "osy", "welded_beam",
                            "dh1", "dh2", "dh3", "dh4"}

BOTORCH_NEW = ["branin_currin", "bnh", "constr", "srn", "osy", "mw7",
               "welded_beam", "dh1", "dh2", "dh3", "dh4", "zdt2", "zdt3",
               "c2dtlz2", "dtlz1", "dtlz3", "dtlz4", "dtlz5", "dtlz7"]


def botorch_spec(name):
    try:
        from prmobo.problems import get_problem_from_name
    except Exception:  # torch-free environment: reuse the audited spec
        path = os.path.join(CFG, f"canonical_{name}.json")
        with open(path) as fh:
            prev = json.load(fh)
        return dict(FUNCTION_NAME=name, ALPHA=prev["ALPHA"],
                    N_INITIAL_POINTS=prev["N_INITIAL_POINTS"],
                    PERTURBATION_KWARGS=prev["PERTURBATION_KWARGS"],
                    REFERENCE_POINT=prev["REFERENCE_POINT"])
    p = get_problem_from_name(name)
    span = (p.bounds[1] - p.bounds[0])
    std = [round(0.05 * float(s), 6) for s in span]
    if len(set(std)) == 1:
        std = std[0]
    spec = dict(FUNCTION_NAME=name, ALPHA=0.9, N_INITIAL_POINTS=6,
                PERTURBATION_KWARGS={"method": "sobol-normal", "std_dev": std})
    if name in BOTORCH_UNATTAINABLE_REF:
        # Do NOT inherit p.ref_point for these. Several BoTorch multi-objective
        # test problems carry a reference point that upstream documents as a
        # placeholder -- BNH and SRN ship [0, 0], which under the negation used
        # here cannot be dominated by any non-negative objective, so the
        # hypervolume is identically zero by construction. Others (OSY,
        # WeldedBeam, DH1-DH4) carry values calibrated for the noise-free
        # problem that are simply not reached once input noise is applied over
        # a 50-iteration horizon. Copying them into the configs is what made
        # nine families of the v2.2.1 campaign report a flat zero for every
        # method and every seed. These derive their reference point instead.
        spec["REFERENCE_POINT"] = None
        spec["REFERENCE_POINT_MODE"] = "auto"
    else:
        spec["REFERENCE_POINT"] = [round(float(v), 4) for v in p.ref_point]
        spec["REFERENCE_POINT_MODE"] = "validate"
    return spec


NEW4 = ["mars_ucb", "mars_ts", "qnparego_nominal", "exp_qnparego"]
# Pilot tier: exactly the method subsets executed for the manuscript archives.
CORE7 = ["mars", "rep_ehvi", "qnehvi_nominal", "expectation_nehvi",
         "random", "mars_ucb", "qnparego_nominal"]
PILOT_METHODS = {
    "toy": ["mars", "rep_ehvi", "rep_ehvi_fixed", "rep_ehvi_si", "dir_rep_ei",
            "qnehvi_nominal", "expectation_nehvi", "ivar_nehvi",
            "worstcase_nehvi", "mvar_nehvi", "random", "cma_es",
            "nsga2"] + NEW4,
    "gmm2": ["mars", "rep_ehvi", "rep_ehvi_fixed", "rep_ehvi_si",
             "qnehvi_nominal", "expectation_nehvi", "ivar_nehvi",
             "worstcase_nehvi", "mvar_nehvi", "random"] + NEW4,
}
# Canonical tier: every problem compares Rep-EHVI against all three MARS
# variants, the principal literature acquisitions, two evolutionary
# meta-heuristics, and Sobol.
CANON_CORE = ["mars", "mars_ucb", "mars_ts", "rep_ehvi", "qnehvi_nominal",
              "expectation_nehvi", "qnparego_nominal", "exp_qnparego",
              "nsga2", "cma_es", "random"]
CANON_METHODS = {
    "toy": PILOT_METHODS["toy"] + ["diff_evolution"],
    "gmm2": PILOT_METHODS["gmm2"] + ["nsga2", "cma_es"],
}
PILOT = {"toy": (6, 10), "gmm2": (5, 10), "gmm3": (4, 8), "gmm4": (3, 8),
         "bc": (4, 8), "disc_brake": (4, 8), "penicillin": (4, 8),
         "zdt1": (5, 10), "dtlz2": (5, 10), "vehicle_safety": (5, 10),
         "car_side_impact": (5, 10)}

CANON_SEEDS, CANON_ITERS = 50, 50


def emit(name, spec, params, methods, seeds, iters, extra=None):
    cfg = dict(CONFIG_NAME=name)
    cfg.update(spec)
    cfg.update(params)
    cfg["METHODS"] = methods
    cfg["N_SEEDS"] = seeds
    cfg["ITERATIONS"] = iters
    if extra:
        cfg.update(extra)
    with open(os.path.join(CFG, f"{name}.json"), "w") as fh:
        json.dump(cfg, fh, indent=2, sort_keys=True)


def main():
    os.makedirs(CFG, exist_ok=True)
    specs = dict(RM)
    for k, v in BOTORCH_FIXED.items():
        specs[k] = dict(FUNCTION_NAME=k, ALPHA=0.9, N_INITIAL_POINTS=6, **v)
    for name in BOTORCH_NEW:
        specs[name] = botorch_spec(name)

    n = 0
    for key, spec in specs.items():
        emit(f"canonical_{key}", spec, CANONICAL_METHOD_PARAMS,
             CANON_METHODS.get(key, CANON_CORE), CANON_SEEDS, CANON_ITERS)
        n += 1
        if key in PILOT:
            s, t = PILOT[key]
            emit(f"paper_{key}", spec, PILOT_METHOD_PARAMS,
                 PILOT_METHODS.get(key, CORE7), s, t)
            n += 1
    for vname, (base, over) in VARIANTS.items():
        spec = copy.deepcopy(specs[base])
        params = dict(CANONICAL_METHOD_PARAMS)
        for k in list(over):
            if k in ("N_W_MODEL", "BATCH_SIZE"):
                params[k] = over[k]
            else:
                spec[k] = over[k]
        methods = CANON_METHODS.get(base, CANON_CORE)
        if params.get("BATCH_SIZE", 1) > 1:
            # zeroth-order optimisers are one-ask-per-tell (q = 1 only)
            methods = [m for m in methods
                       if m not in ("cma_es", "diff_evolution", "nsga2")]
        emit(f"canonical_{vname}", spec, params, methods,
             CANON_SEEDS, CANON_ITERS)
        n += 1

    for key in CONSTRAINED:
        emit(f"canonical_{key}_soft", specs[key], CANONICAL_METHOD_PARAMS,
             SOFT_AWARE, CANON_SEEDS, CANON_ITERS, extra=SOFT_EXTRA)
        n += 1
    for vname, (base, q) in SOFT_BATCH.items():
        emit(f"canonical_{vname}", specs[base], CANONICAL_METHOD_PARAMS,
             SOFT_AWARE, CANON_SEEDS, CANON_ITERS,
             extra={**SOFT_EXTRA, "BATCH_SIZE": q})
        n += 1

    abl_grad = {"METHODS": ["rep_ehvi", "rep_ehvi_neumann", "rep_ehvi_unroll"],
                "METHOD_OVERRIDES": {
                    "rep_ehvi_neumann": {"BASE_METHOD": "rep_ehvi",
                                         "GRAD_MODE": "neumann"},
                    "rep_ehvi_unroll": {"BASE_METHOD": "rep_ehvi",
                                        "GRAD_MODE": "unroll"}},
                "BASELINE_METHOD": "rep_ehvi"}
    abl_comp = {"METHODS": ["mars", "rep_ehvi", "rep_ehvi_nosparse",
                            "rep_ehvi_nomerge", "rep_ehvi_jointcache",
                            "rep_ehvi_L1"],
                "METHOD_OVERRIDES": {
                    "rep_ehvi_nosparse": {"BASE_METHOD": "rep_ehvi",
                                          "SPARSE_RADR_ENABLED": False},
                    "rep_ehvi_nomerge": {
                        "BASE_METHOD": "rep_ehvi",
                        "PATH_CACHE_MERGE_EQUIVALENT_FRONTS": False},
                    "rep_ehvi_jointcache": {"BASE_METHOD": "rep_ehvi",
                                            "PATH_CACHE_SCOPE": "forward"},
                    "rep_ehvi_L1": {"BASE_METHOD": "rep_ehvi",
                                    "N_REPRESENTATIVES": 1,
                                    "SPARSE_RADR_ENABLED": False}},
                "BASELINE_METHOD": "rep_ehvi"}
    for stem, extra, ps, pi in [("gradmodes", abl_grad, 4, 8),
                                ("components", abl_comp, 4, 8)]:
        emit(f"canonical_{stem}", RM["toy"], CANONICAL_METHOD_PARAMS,
             extra["METHODS"], CANON_SEEDS, CANON_ITERS, extra)
        emit(f"abl_{stem}", RM["toy"], PILOT_METHOD_PARAMS,
             extra["METHODS"], ps, pi, extra)
        n += 2
    two = ["mars", "rep_ehvi", "rep_ehvi_si", "cma_es", "nsga2"]
    for name, params, I, T in [
            ("canonical_toy_twolevel", CANONICAL_METHOD_PARAMS, 25, CANON_ITERS),
            ("paper_toy_twolevel", PILOT_METHOD_PARAMS, 3, 8)]:
        emit(name, RM["toy"], params, two, 1, T)
        p = os.path.join(CFG, f"{name}.json")
        j = json.load(open(p))
        j.pop("N_SEEDS")
        j.update({"N_INIT_SEEDS": I, "N_RUN_SEEDS": 2})
        json.dump(j, open(p, "w"), indent=2, sort_keys=True)
        n += 1
    print(f"wrote {n} configs to {CFG}")


if __name__ == "__main__":
    main()
