#!/usr/bin/env python3
"""The many-objective study (v2.10.0, extended in v2.11.0): every experiment family of the
paper on problems with five to ten objectives, from one table. JSON only (no torch), so it
runs on a login node. Run it in its own campaign folder (README_MANY.md).

    python scripts/make_many_configs.py                     # every family; lists in many_lists/
    python scripts/make_many_configs.py --probe output/_gate/probe_many_summary.json
                                                            # again, after the probe (drops what it rules out)
    python scripts/make_many_configs.py --families main,common --problems dtlz2_m5,re61n
    python scripts/make_many_configs.py --variant-methods ten     # the variants with the ten main methods only

What it writes (``configs/<stem>.json``; the prefixes are the paper's, so every tool of the
package reads the results as it reads the paper's):

  main      ``pshi_<p>``: the field on each of the 35 problems (stage 3 of the paper: 20 seeds,
            50 iterations, q = 1, realized-front yardsticks with 256 draws, BASELINE_METHOD mars)
  variants  ``pshi_dtlz2_m5_<v>`` (the paper's problem variants, on DTLZ2 at M = 5): noise2x and
            noise4x (gmm2_noise2x/4x), a07 and a08 (gmm3_a07/a08, gmm4_a08), corr (gmm2_corr), hetero
            (gmm2_hetero), mul (gmm2_mul)
  soft      ``pshi_c2dtlz2_m<M>_soft``: feasibility weighting (the paper's *_soft problems)
  nw        ``pshi_dtlz2_m5_nw<k>``, k in 8, 16, 64, 96, 128: the n_w sweep of the three
            input-perturbation comparators (analysis/nw_sweep.py); n_w = 32 is the main config
  ablation  ``abl_pshi_<v>_<p>``, v in L1, cheb, simplex, dirichlet, simplex_iw (make_ablation_configs.py)
            and L256 (new: PSHI_DIRECTIONS = 256, whether 64 directions suffice at many objectives),
            on the fourteen ablation problems
  common    ``abl_pshi_common_<p>``: PSHI-J_cs on every main, variant and soft problem
  norm      ``abl_pshi_norm_<p>`` (v2.11.0): PSHI-J with PSHI_NORMALIZE on every main problem, the
            same targets with the direction average on rescaled outcomes (config.py)
  capped    ``abl_pshi_capped[_q|_m2]_<p>``: PSHI-tau (make_capped_configs.py), ablation problems
  factor    ``pilot_factor_<v>_<p>``: PSHI-F and the moment forms (make_factor_pilot_configs.py); every
            variant on the ablation problems and f050 on the others, the paper's --suite rule
  regime    ``reg_<p>_r<k>``: the controlled realizability test (make_regime_configs.py) on
            dtlz2_m5 (r = 1..4), dtlz2_m8 (r = 1..7) and dtlz2_m10 (r = 1..9)
  clamp     ``clamp_<p>`` (optional, not in "all"): the v2.9.7 clamp check on the ablation problems

The main configs differ from the paper's stage configs in these documented keys only
(``tests/test_many.py`` checks this against make_pshi_configs.py):

* ``NEHVI_PARTITION_ALPHA = "botorch"``: every qNEHVI form uses BoTorch's default box
  decomposition for M objectives (exact up to four, as in the paper; 1e-3 at five; 1e-2 from six).
* ``EVAL_FACTOR_SHARE = 0.5``: the shared-factor yardstick is scored live for every method
  (the paper added it by re-scoring).
* ``EVAL_MVAR_DIRECTIONS = 2048`` (the paper: 256): the radial estimate of the union-MVaR and
  joint-MVaR yardsticks loses precision with M; 2048 directions keep its error at M = 8 near the
  paper's at M = 3 and 4 (MVAR_DIRECTIONS below).
* ``EVAL_MVAR_NORMALIZE = True`` (v2.11.0; the paper: raw outcomes): the same two yardsticks are
  computed on outcomes rescaled per objective and multiplied back, the same quantity with a far
  smaller Monte Carlo error where the objectives' ranges differ (MVAR_DIRECTIONS below).
* ``METHOD_OVERRIDES``: the RMOBO-IU variant runs with ``PERTURBATION_CLAMP`` (the clamp rule of
  27 October 2026 met, so its clamped runs are the reported ones), and under a law that scales
  with the design the realized-front forms draw independently per design
  (``PATH_CALLABLE_DRAWS = "independent"``, the het rule).
* The field leaves out ``expectation_nehvi_1path`` and ``mvar_nehvi_1path``, which their
  ``_crn`` forms replace in every table of the paper (and ``mvar_nehvi``, as the paper does
  beyond two objectives).

Compute budget, as in the paper: a method runs on a problem only if one acquisition step at
the final design size finishes within 30 minutes on four cores (and within the memory of the
four-core tier) in the pre-campaign probe (``scripts/probe_many.py``). ``--probe`` applies the
probe's verdicts; without it every config carries the whole field and a reminder is printed.
"""
from __future__ import annotations

import argparse
import copy
import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HERE = Path(__file__).resolve().parent

# The method parameters every BoTorch-catalogue configuration of the paper shares
# (regen_configs.py, CANONICAL_METHOD_PARAMS), taken from the paper's DTLZ2 at M = 3.
TEMPLATE = "canonical_dtlz2_m3.json"
SPEC_KEYS = ("CONFIG_NAME", "FUNCTION_NAME", "ALPHA", "N_INITIAL_POINTS", "PERTURBATION_KWARGS",
             "REFERENCE_POINT", "REFERENCE_POINT_MODE", "METHODS", "N_SEEDS", "ITERATIONS")

# The paper's field: make_pshi_configs.py's default method list (43 names).
PAPER_FIELD = ("pshi_jcvar,pshi_jvar,pshi_cvar,pshi_mvar,pshi_e,pshi_union,mars,mars_multi,mars_hv_multi,"
               "qnehvi_nominal,expectation_nehvi,worstcase_nehvi,mvar_nehvi,ivar_nehvi,qnparego_nominal,"
               "exp_qnparego,sparego,rmobo_iu,ergo2_mv,ergo_mv,mv_parego,bbox_inatsu,path_ehvi,random,nsga2,"
               "cma_es,diff_evolution,mars_ts,mars_ucb,nehvi_1path,expectation_nehvi_1path,mvar_nehvi_1path,"
               "nsga2_nominal,ergo2_ehvi,sparego_norm,rmobo_iu_al,bbox_inatsu_mm,mars_multi_norm,path_ehvi_cs,"
               "mars_ucb_chv,mars_ts_path,expectation_nehvi_1path_crn,mvar_nehvi_1path_crn").split(",")
# Left out of the many-objective field, with the reason printed in the manifest.
NOT_IN_FIELD = {
    "mvar_nehvi": "exact MVaR-NEHVI: over the memory budget on every problem of the paper, and dropped "
                  "beyond two objectives there (Daulton et al., 2022, App. D)",
    "expectation_nehvi_1path": "replaced by expectation_nehvi_1path_crn in every table of the paper (v2.9.7)",
    "mvar_nehvi_1path": "replaced by mvar_nehvi_1path_crn in every table of the paper (v2.9.7)",
}
FIELD = [m for m in PAPER_FIELD if m not in NOT_IN_FIELD]
# make_pshi_configs.py: the methods that support feasibility weighting.
SOFT_AWARE = ("pshi_e", "pshi_cvar", "pshi_mvar", "pshi_jcvar", "pshi_jvar", "pshi_union", "qnehvi_nominal",
              "qnparego_nominal", "random", "nsga2", "cma_es", "diff_evolution", "nehvi_1path",
              "expectation_nehvi_1path", "mvar_nehvi_1path", "nsga2_nominal", "expectation_nehvi_1path_crn",
              "mvar_nehvi_1path_crn")
# make_regime_configs.py: the ten methods of the paper's main comparison.
TEN = ["pshi_jcvar", "pshi_cvar", "pshi_jvar", "pshi_mvar", "pshi_union", "pshi_e",
       "mars", "worstcase_nehvi", "expectation_nehvi", "qnehvi_nominal"]
# analysis/nw_sweep.py: the input-perturbation comparators of the n_w sweep.
NW_METHODS = ["mars", "expectation_nehvi", "worstcase_nehvi"]
NW_GRID = (8, 16, 64, 96, 128)
# make_v297_checks.py: the het rule and the clamp check.
HET_METHODS = ("pshi_jcvar", "pshi_jvar", "pshi_cvar", "pshi_mvar", "pshi_e", "path_ehvi")
CALLABLE_LAWS = ("heteroscedastic_linear_normal", "heteroscedastic_sigmoid_1d")
CLAMP_METHODS = ("mars", "mars_ucb", "expectation_nehvi", "worstcase_nehvi", "ivar_nehvi", "ergo2_mv",
                 "rmobo_iu", "bbox_inatsu")
# Directions of the radial estimate of the union-MVaR and joint-MVaR yardsticks (the paper: 256).
# One evaluation of a 56-point front errs by about 3% (relative SD) with 256 directions at M = 3
# and 4, by 4% at M = 5 and 8% at M = 8; 2048 directions bring M = 8 back to about 3% (DTLZ2, a
# late-run front), and M = 10 to 3% as well. That holds where the objectives have similar ranges.
# Where they do not, the raw-scale estimate is dominated by rare directions: on a 56-point Sobol
# front the relative SD at 2048 directions is 14% on scaled DTLZ2 at M = 5, 29% on WFG1 and 81% on
# DTLZ7 at M = 5, and the estimate is about 0 on RE6-3-1 in raw units. Rescaling each objective
# by the collection's largest realised value above the reference point (EVAL_MVAR_NORMALIZE)
# brings all of these to 1 to 5% at 256 directions.
MVAR_DIRECTIONS = 2048
# Methods with the cost of another one: a probe verdict on the second applies to the first.
COST_TWINS = {"ergo2_mv_scalar": "ergo2_mv", "ergo2_mv_tail": "ergo2_mv"}

# The problems. std is 5% of each coordinate's range (regen_configs.botorch_spec), a scalar when
# the ranges are equal; ref is the family's value of the paper extended to M coordinates (a list
# where the coordinates differ) and validated at run time, or None for a reference point derived
# by the probe ("auto"). DTLZ7's family value (-15) is dominated by no probe outcome at M >= 5, so
# it is derived, the paper's rule for an unattainable value (regen_configs.BOTORCH_UNATTAINABLE_REF).
# DTLZ4 in the source's form has DTLZ2's front and takes DTLZ2's value (-1.4), so the two differ
# only in the bias; BoTorch's DTLZ4 value (-1.1) is dominated by 3% of the probe's outcomes on it,
# -1.4 by 49%. The DTLZ variants of v2.11.0 take their family's value (DTLZ1's -400, DTLZ2's -1.4,
# scaled by 2^(i-1) for scaled DTLZ2): 96 to 98%, 43 to 47% and 78 to 84% of the probe dominate
# them at M = 5 and 10, and DTLZ2's -1.4 at M = 10 by 84%. WFG takes the usual value of its suite,
# 2m + 1 for objective m (the nadir 2m of its front plus one, here also the largest value on the
# domain, so every outcome dominates it). The polygon and the RE problems have no family value and
# are derived. "added" is the version that brought the problem.
PROBLEMS = {}
for _M in (5, 8):
    for _fam, _ref in (("dtlz1", -400.0), ("dtlz2", -1.4), ("dtlz3", -10000.0), ("dtlz4c", -1.4),
                       ("dtlz5", -10.0), ("dtlz7", None), ("c2dtlz2", -1.1)):
        PROBLEMS[f"{_fam}_m{_M}"] = dict(M=_M, d=_M + 4, std=0.05, ref=_ref, constrained=_fam == "c2dtlz2",
                                          added="2.10.0")
    PROBLEMS[f"polygon_m{_M}"] = dict(M=_M, d=2, std=0.15, ref=None, constrained=False, added="2.10.0")
# RE6-3-1 runs on the unit scale since v2.11.0 (problems_many._UnitScaled); "re61" is the raw form.
PROBLEMS["re61n"] = dict(M=6, d=3, std=[0.022, 0.0045, 0.0045], ref=None, constrained=False, added="2.10.0")
# v2.11.0: more problems and up to ten objectives
PROBLEMS["re91n"] = dict(M=9, d=7, std=[0.05, 0.045, 0.05, 0.05, 0.0875, 0.04, 0.04], ref=None,
                         constrained=False, added="2.11.0")       # the car cab; the paper's CarSideImpact noise
PROBLEMS["polygon_m10"] = dict(M=10, d=2, std=0.15, ref=None, constrained=False, added="2.11.0")
PROBLEMS["dtlz2_m10"] = dict(M=10, d=14, std=0.05, ref=-1.4, constrained=False, added="2.11.0")
for _M in (5, 10):
    PROBLEMS[f"invdtlz1_m{_M}"] = dict(M=_M, d=_M + 4, std=0.05, ref=-400.0, constrained=False, added="2.11.0")
    PROBLEMS[f"cvxdtlz2_m{_M}"] = dict(M=_M, d=_M + 4, std=0.05, ref=-1.4, constrained=False, added="2.11.0")
    PROBLEMS[f"sdtlz2_m{_M}"] = dict(M=_M, d=_M + 4, std=0.05, ref=[round(-1.4 * 2 ** i, 10) for i in range(_M)],
                                     constrained=False, added="2.11.0")
for _v in range(1, 10):
    # z_i in [0, 2i]: 5% of the range is 0.1 i
    PROBLEMS[f"wfg{_v}_m5"] = dict(M=5, d=8, std=[round(0.1 * (i + 1), 10) for i in range(8)],
                                   ref=[-(2.0 * m + 1.0) for m in range(1, 6)], constrained=False, added="2.11.0")
ORDER = [f"{f}_m{M}" for M in (5, 8) for f in ("dtlz1", "dtlz2", "dtlz3", "dtlz4c", "dtlz5", "dtlz7",
                                                "c2dtlz2", "polygon")]
ORDER.insert(ORDER.index("polygon_m5") + 1, "re61n")
# v2.11.0, in the order to run them: the r < M - 1 problems and full rank at ten objectives, the
# front shapes and the scale test, then the WFG suite.
ORDER += ["re91n", "polygon_m10", "dtlz2_m10",
          "invdtlz1_m5", "cvxdtlz2_m5", "sdtlz2_m5", "invdtlz1_m10", "cvxdtlz2_m10", "sdtlz2_m10",
          *[f"wfg{v}_m5" for v in range(1, 10)]]
# The analogue of the paper's eight ablation problems: DTLZ2 at five and eight objectives,
# the biased and the disconnected front, the polygon at five and eight (noise rank 2 < M),
# the real-world problem and the constrained one. v2.11.0 adds the car cab (rank 7 < M - 1 = 8),
# the polygon and DTLZ2 at ten objectives, and the inverted, convex and scaled fronts at five.
ABLATION = ["dtlz2_m5", "dtlz2_m8", "dtlz4c_m5", "dtlz7_m5", "polygon_m5", "polygon_m8", "re61n", "c2dtlz2_m5",
            "re91n", "polygon_m10", "dtlz2_m10", "invdtlz1_m5", "cvxdtlz2_m5", "sdtlz2_m5"]
REGIME = ["dtlz2_m5", "dtlz2_m8", "dtlz2_m10"]
# The draw check at 2,048 realizations rescores every final collection; at nine and ten
# objectives one exact hypervolume of a spread front takes 0.5 to 4 s, so it stops at eight.
RESCORE_MAX_M = 8


def noise_regime(spec: dict) -> dict:
    """The realizability regime for full-dimensional Gaussian input noise (rank r = d): the split of
    the paper's tables (r < M, r >= M) and the case of its theorems (r < M - 1: Theorem support;
    r = M - 1: Theorem generic; r >= M: attainable)."""
    r, M = int(spec["d"]), int(spec["M"])
    return {"noise_rank": min(r, M), "regime": "r < M" if r < M else "r >= M",
            "rank_case": "r < M - 1" if r < M - 1 else ("r = M - 1" if r == M - 1 else "r >= M")}


def ar1_covariance(d: int, sd: float = 0.05, rho: float = -0.8):
    """sd^2 rho^|i-j|: at d = 2 the covariance of the paper's gmm2_corr exactly."""
    return [[round(sd * sd * rho ** abs(i - j), 12) for j in range(d)] for i in range(d)]


# The paper's problem variants (regen_configs.VARIANTS), on DTLZ2 at five objectives.
def variant_specs(base: str):
    d = PROBLEMS[base]["d"]
    return {
        "noise2x": {"PERTURBATION_KWARGS": {"method": "sobol-normal", "std_dev": 0.1}},
        "noise4x": {"PERTURBATION_KWARGS": {"method": "sobol-normal", "std_dev": 0.2}},
        "a07": {"ALPHA": 0.7},
        "a08": {"ALPHA": 0.8},
        "corr": {"PERTURBATION_KWARGS": {"method": "sobol-mvn", "covariance_matrix": ar1_covariance(d)}},
        "hetero": {"ALPHA": 0.8, "PERTURBATION_KWARGS": {"method": "heteroscedastic_linear_normal", "scale": 0.2}},
        "mul": {"PERTURBATION_KWARGS": {"method": "heteroscedastic_linear_normal", "scale": 0.07}},
    }


FAMILIES = ("main", "variants", "soft", "nw", "ablation", "common", "norm", "capped", "factor", "regime", "clamp")
DEFAULT_FAMILIES = tuple(f for f in FAMILIES if f != "clamp")


# ---------------------------------------------------------------------------
def load_probe(path):
    """{problem stem: {method: (status, detail)}} for the methods the probe rules out."""
    if not path:
        return {}, {}
    data = json.loads(Path(path).read_text())
    out, meta = {}, data.get("meta", {})
    if not meta.get("complete", False) and not meta.get("allow_incomplete", False):
        raise SystemExit(f"{path}: the probe is incomplete ({meta.get('counts')}); finish it, or collect it "
                         "with probe_many.py --collect --allow-incomplete to apply what there is")
    for stem, rows in data.get("configs", {}).items():
        for m, row in rows.items():
            # KILLED: started and left no row (out of memory or wall time), ruled out like OVER BUDGET.
            if row.get("status") in ("TOO SLOW", "OVER BUDGET", "FAILED", "KILLED"):
                out.setdefault(stem, {})[m] = (row.get("status"), str(row.get("error", ""))[:160])
    return out, meta


class Writer:
    def __init__(self, configs_dir: Path, seeds: int, iterations: int, probe: dict, variant_methods: str):
        self.dir = configs_dir
        self.seeds, self.iterations = int(seeds), int(iterations)
        self.probe = probe
        self.variant_methods = variant_methods
        self.lists = {f: [] for f in FAMILIES}
        self.origin = {}                        # config stem -> the problem whose probe verdicts apply
        self.dropped = {}                       # config stem -> {method: reason}
        tmpl = json.loads((configs_dir / TEMPLATE).read_text())
        self.params = {k: v for k, v in tmpl.items() if k not in SPEC_KEYS}

    def write(self, stem: str, cfg: dict, family: str, origin: str) -> None:
        (self.dir / f"{stem}.json").write_text(json.dumps(dict(sorted(cfg.items())), indent=1))
        self.register(stem, family, origin)

    def register(self, stem: str, family: str, origin: str) -> None:
        if stem not in self.lists[family]:
            self.lists[family].append(stem)
        self.origin[stem] = origin

    # -- probe verdicts ------------------------------------------------------
    def apply_probe(self) -> None:
        """Drop from every written config the methods the probe rules out on the problem it
        derives from (a cost twin shares the verdict of its twin); remove a config left empty."""
        for family in FAMILIES:
            for stem in list(self.lists[family]):
                bad = self.probe.get(self.origin[stem], {})
                if not bad:
                    continue
                path = self.dir / f"{stem}.json"
                cfg = json.loads(path.read_text())
                keep, gone = [], {}
                for m in cfg["METHODS"]:
                    key = m if m in bad else COST_TWINS.get(m)
                    if key in bad:
                        gone[m] = f"probe of pshi_{self.origin[stem]}: {bad[key][0]}" + (f" (as {key})" if key != m else "")
                    else:
                        keep.append(m)
                if not gone:
                    continue
                self.dropped[stem] = gone
                if keep:
                    cfg["METHODS"] = keep
                    path.write_text(json.dumps(dict(sorted(cfg.items())), indent=1))
                else:
                    path.unlink()
                    self.lists[family].remove(stem)

    # -- the main configuration of one problem --------------------------------
    def main_config(self, stem: str, spec: dict, extra: dict | None = None, methods=None):
        M = spec["M"]
        cfg = copy.deepcopy(self.params)
        cfg.update({"FUNCTION_NAME": spec.get("function", stem), "ALPHA": 0.9, "N_INITIAL_POINTS": 6,
                    "PERTURBATION_KWARGS": {"method": "sobol-normal", "std_dev": spec["std"]}})
        if spec["ref"] is None:
            cfg.update({"REFERENCE_POINT": None, "REFERENCE_POINT_MODE": "auto"})
        else:
            ref = spec["ref"] if isinstance(spec["ref"], (list, tuple)) else [spec["ref"]] * M
            cfg.update({"REFERENCE_POINT": [float(v) for v in ref], "REFERENCE_POINT_MODE": "validate"})
        if extra:
            cfg.update(copy.deepcopy(extra))
        # make_pshi_configs.py
        cfg.update({"CONFIG_NAME": f"pshi_{stem}", "N_SEEDS": self.seeds, "ITERATIONS": self.iterations,
                    "BATCH_SIZE": 1, "BASELINE_METHOD": "mars", "EVAL_REALIZED_RISK": True,
                    "EVAL_REALIZED_DRAWS": 256})
        # the many-objective keys (module docstring)
        cfg["NEHVI_PARTITION_ALPHA"] = "botorch"
        cfg["EVAL_FACTOR_SHARE"] = 0.5
        cfg["EVAL_MVAR_DIRECTIONS"] = MVAR_DIRECTIONS
        cfg["EVAL_MVAR_NORMALIZE"] = True
        overrides = {"rmobo_iu": {"PERTURBATION_CLAMP": True}}
        if str(cfg["PERTURBATION_KWARGS"].get("method")) in CALLABLE_LAWS:
            for m in HET_METHODS:
                overrides[m] = {"PATH_CALLABLE_DRAWS": "independent"}
        cfg["METHOD_OVERRIDES"] = overrides
        methods = list(FIELD if methods is None else methods)
        if cfg.get("CONSTRAINT_HANDLING") == "feasibility_weighted":
            methods = [m for m in methods if m in SOFT_AWARE]
            cfg["BASELINE_METHOD"] = "qnehvi_nominal"
        cfg["METHODS"] = methods
        return cfg

    # -- families --------------------------------------------------------------
    def family_main(self, problems):
        for p in problems:
            self.write(f"pshi_{p}", self.main_config(p, {**PROBLEMS[p], "function": p}), "main", p)

    def family_variants(self, base: str):
        for v, extra in variant_specs(base).items():
            stem = f"{base}_{v}"
            methods = None if self.variant_methods == "field" else TEN
            cfg = self.main_config(stem, {**PROBLEMS[base], "function": base}, extra, methods=methods)
            self.write(f"pshi_{stem}", cfg, "variants", base)      # the cost profile of the base problem

    def family_soft(self, problems):
        extra = {"CONSTRAINT_HANDLING": "feasibility_weighted", "FEAS_TAU": 0.05}
        for p in problems:
            if PROBLEMS[p]["constrained"]:
                stem = f"{p}_soft"
                self.write(f"pshi_{stem}", self.main_config(stem, {**PROBLEMS[p], "function": p}, extra), "soft", stem)

    def family_nw(self, base: str):
        for k in NW_GRID:
            stem = f"{base}_nw{k}"
            cfg = self.main_config(stem, {**PROBLEMS[base], "function": base}, {"N_W_MODEL": k}, methods=NW_METHODS)
            self.write(f"pshi_{stem}", cfg, "nw", stem)

    def run_generator(self, script: str, args) -> None:
        """One of the paper's family generators, JSON only, on configs/pshi_<stem>.json."""
        cmd = [sys.executable, str(HERE / script), *map(str, args)]
        res = subprocess.run(cmd, cwd=str(self.dir.parent), capture_output=True, text=True)
        if res.returncode != 0:
            raise SystemExit(f"{script} failed:\n{res.stdout}\n{res.stderr}")

    def family_ablation(self, problems):
        self.run_generator("make_ablation_configs.py", ["--problems", ",".join(problems), "--variants",
                                                        "L1,cheb,simplex,dirichlet,simplex_iw", "--configs-dir",
                                                        self.dir.name, "--seeds", self.seeds,
                                                        "--iterations", self.iterations])
        for p in problems:
            for v in ("L1", "cheb", "simplex", "dirichlet", "simplex_iw"):
                self.register(f"abl_pshi_{v}_{p}", "ablation", self.origin[f"pshi_{p}"])
            base = json.loads((self.dir / f"pshi_{p}.json").read_text())
            cfg = dict(base)
            cfg.update({"PSHI_DIRECTIONS": 256, "CONFIG_NAME": f"abl_pshi_L256_{p}", "METHODS": ["pshi_jcvar"],
                        "N_SEEDS": self.seeds, "ITERATIONS": self.iterations})
            self.write(f"abl_pshi_L256_{p}", cfg, "ablation", self.origin[f"pshi_{p}"])

    def family_common(self, stems):
        self.run_generator("make_ablation_configs.py", ["--problems", ",".join(stems), "--variants", "common",
                                                        "--configs-dir", self.dir.name, "--seeds", self.seeds,
                                                        "--iterations", self.iterations])
        for s_ in stems:
            self.register(f"abl_pshi_common_{s_}", "common", self.origin[f"pshi_{s_}"])

    def family_norm(self, problems):
        """PSHI-J with PSHI_NORMALIZE (v2.11.0) on each main problem."""
        for p in problems:
            base = json.loads((self.dir / f"pshi_{p}.json").read_text())
            cfg = dict(base)
            cfg.update({"PSHI_NORMALIZE": True, "CONFIG_NAME": f"abl_pshi_norm_{p}", "METHODS": ["pshi_jcvar"],
                        "N_SEEDS": self.seeds, "ITERATIONS": self.iterations})
            self.write(f"abl_pshi_norm_{p}", cfg, "norm", self.origin[f"pshi_{p}"])

    def family_capped(self, problems):
        # make_capped_configs.py reads and writes configs/ relative to the folder it runs in
        self.run_generator("make_capped_configs.py", ["--problems", ",".join(problems), "--variants",
                                                      "capped,capped_q,capped_m2", "--seeds", self.seeds,
                                                      "--iterations", self.iterations])
        for p in problems:
            for v in ("capped", "capped_q", "capped_m2"):
                self.register(f"abl_pshi_{v}_{p}", "capped", self.origin[f"pshi_{p}"])

    def family_factor(self, ablation, others):
        spec = importlib.util.spec_from_file_location("make_factor_pilot_configs", HERE / "make_factor_pilot_configs.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        common = ["--configs-dir", str(self.dir), "--seeds", str(self.seeds), "--iterations", str(self.iterations),
                  "--eval-share", "0.5"]
        plan = []
        if ablation:
            mod.main(["--problems", ",".join(ablation), "--variants", ",".join(mod.VARIANTS), *common])
            plan += [f"pilot_factor_{v}_{p}" for p in ablation for v in mod.VARIANTS]
        if others:
            mod.main(["--problems", ",".join(others), "--variants", "f050", *common])
            plan += [f"pilot_factor_f050_{p}" for p in others]
        for stem in plan:
            if (self.dir / f"{stem}.json").exists():     # else a law the factor model does not cover (printed)
                self.register(stem, "factor", self.origin["pshi_" + stem.split("_", 3)[3]])

    def family_regime(self, problems):
        """make_regime_configs.py's configurations (that script imports torch for M and d;
        the table here has them, and tests/test_many.py checks the two agree)."""
        for p in problems:
            base = json.loads((self.dir / f"pshi_{p}.json").read_text())
            pert = dict(base["PERTURBATION_KWARGS"])
            M, d = PROBLEMS[p]["M"], PROBLEMS[p]["d"]
            if pert.get("method") != "sobol-normal" or d < M:
                print(f"regime: skip {p} (law {pert.get('method')!r}, d={d}, M={M})")
                continue
            for r in range(1, M):
                cfg = dict(base)
                cfg["PERTURBATION_KWARGS"] = {"method": "sobol-normal-rank", "std_dev": pert["std_dev"], "rank": r,
                                              "basis": "random", "basis_seed": 0}
                cfg.update({"CONFIG_NAME": f"reg_{p}_r{r}", "METHODS": [m for m in TEN if m in base["METHODS"]],
                            "N_SEEDS": self.seeds, "ITERATIONS": self.iterations})
                self.write(f"reg_{p}_r{r}", cfg, "regime", self.origin[f"pshi_{p}"])

    def family_clamp(self, problems):
        for p in problems:
            base = json.loads((self.dir / f"pshi_{p}.json").read_text())
            methods = [m for m in base["METHODS"] if m in CLAMP_METHODS]
            if not methods:
                continue
            cfg = dict(base)
            cfg.update({"CONFIG_NAME": f"clamp_{p}", "METHODS": methods, "PERTURBATION_CLAMP": True})
            self.write(f"clamp_{p}", cfg, "clamp", self.origin[f"pshi_{p}"])


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--families", default="all", help="comma-separated subset of " + ",".join(FAMILIES)
                    + " ('all' = every family but clamp)")
    ap.add_argument("--problems", default=",".join(ORDER), help=f"main problems (default: all {len(ORDER)})")
    ap.add_argument("--ablation-problems", default=",".join(ABLATION))
    ap.add_argument("--regime-problems", default=",".join(REGIME))
    ap.add_argument("--variant-base", default="dtlz2_m5", help="the problem of the variants and the n_w sweep")
    ap.add_argument("--variant-methods", default="field", choices=["field", "ten"],
                    help="the variants with the whole field (as in the paper) or the ten main methods")
    ap.add_argument("--probe", default="", help="probe_many.py --collect summary; drops the methods it rules out")
    ap.add_argument("--seeds", type=int, default=20)
    ap.add_argument("--iterations", type=int, default=50)
    ap.add_argument("--configs-dir", default=str(ROOT / "configs"))
    ap.add_argument("--lists-dir", default=str(ROOT / "many_lists"))
    ap.add_argument("--manifest", default=str(ROOT / "many_manifest.json"))
    a = ap.parse_args(argv)

    fams = DEFAULT_FAMILIES if a.families == "all" else tuple(f for f in a.families.split(",") if f)
    bad = [f for f in fams if f not in FAMILIES]
    if bad:
        raise SystemExit(f"unknown families {bad}; choose from {FAMILIES}")
    problems = [p for p in a.problems.split(",") if p]
    for p in problems + [a.variant_base]:
        if p not in PROBLEMS:
            raise SystemExit(f"unknown problem {p!r}; choose from {', '.join(ORDER)}")
    ablation = [p for p in a.ablation_problems.split(",") if p in problems]
    regime = [p for p in a.regime_problems.split(",") if p in problems]
    probe, meta = load_probe(a.probe)
    w = Writer(Path(a.configs_dir), a.seeds, a.iterations, probe, a.variant_methods)

    # The main configurations come first: every other family is a copy of one of them.
    w.family_main(problems)
    if "variants" in fams or "common" in fams:
        w.family_variants(a.variant_base)
    if "soft" in fams or "common" in fams:
        w.family_soft(problems)
    if "nw" in fams:
        w.family_nw(a.variant_base)
    if "ablation" in fams:
        w.family_ablation(ablation)
    if "common" in fams:
        w.family_common(problems + [s[len("pshi_"):] for s in w.lists["variants"] + w.lists["soft"]])
    if "norm" in fams:
        w.family_norm(problems)
    if "capped" in fams:
        w.family_capped(ablation)
    if "factor" in fams:
        others = [p for p in problems if p not in ablation] + [s[len("pshi_"):] for s in w.lists["variants"] + w.lists["soft"]]
        w.family_factor(ablation, others)
    if "regime" in fams:
        w.family_regime(regime)
    if "clamp" in fams:
        w.family_clamp(ablation)
    w.apply_probe()

    lists = Path(a.lists_dir)
    lists.mkdir(parents=True, exist_ok=True)
    written = []
    for f in FAMILIES:
        if f not in fams or not w.lists[f]:
            continue
        (lists / f"{f}.txt").write_text("".join(s + "\n" for s in w.lists[f]))
        written.append(f)
    every = [s for f in written for s in w.lists[f]]
    (lists / "all.txt").write_text("".join(s + "\n" for s in every))
    # the probe covers every main-field configuration with its own cost profile
    probe_cfgs = w.lists["main"] + w.lists["soft"] + w.lists["nw"]
    (lists / "probe_configs.txt").write_text("".join(s + "\n" for s in probe_cfgs))
    # the draw check at 2,048 realisations (slurm/rescore_draws.slurm reads rescore_list.txt)
    rescore = [p for p in ablation if PROBLEMS[p]["M"] <= RESCORE_MAX_M]
    (lists / "rescore_draws.txt").write_text("".join(f"pshi_{p}\n" for p in rescore))
    # the realizability audit: the regime arms and the problems whose noise has rank d < M
    audit = sorted({f"pshi_{p}" for p in regime} | set(w.lists["regime"])
                   | {f"pshi_{p}" for p in problems if PROBLEMS[p]["d"] < PROBLEMS[p]["M"]})
    (lists / "audit.txt").write_text("".join(s + "\n" for s in audit))

    manifest = {
        "version": "2.11.1", "configurations_as_of": "2.11.0", "seeds": a.seeds, "iterations": a.iterations,
        "problems": {p: {**PROBLEMS[p], **noise_regime(PROBLEMS[p])} for p in problems},
        "ablation_problems": ablation, "regime_problems": regime, "rescore_problems": rescore,
        "variant_base": a.variant_base, "variant_methods": a.variant_methods,
        "field": FIELD, "not_in_field": NOT_IN_FIELD, "families": {f: len(w.lists[f]) for f in written},
        "probe": {"file": a.probe, "meta": meta, "dropped": w.dropped} if a.probe else None,
    }
    Path(a.manifest).write_text(json.dumps(manifest, indent=1))
    for f in written:
        print(f"{f:9s} {len(w.lists[f]):4d} configs  ({lists / (f + '.txt')})")
    print(f"{'all':9s} {len(every):4d} configs  ({lists / 'all.txt'})")
    if w.dropped:
        n = sum(len(v) for v in w.dropped.values())
        print(f"probe: {n} (config, method) pairs left out; see many_manifest.json['probe']['dropped']")
        for stem in w.lists["main"] + w.lists["soft"] + w.lists["nw"]:
            if stem in w.dropped:
                print(f"  {stem}: not running {', '.join(sorted(w.dropped[stem]))}")
    elif not a.probe:
        print("no --probe: every config carries the whole field. Run the probe (RUN_COMMANDS_MANY.txt, steps 5 and 6) "
              "and this script again with --probe before submitting.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
