#!/usr/bin/env python3
"""Configurations for the shared-factor form of PSHI-J (PSHI-F), the form robust to the
coupling, and the scalar and lower-tail forms of the shared-draw moment NEHVI (v2.9.8).

One file per (variant, problem), with the campaign's seeds and initial designs
(``configs/pshi_<stem>.json`` is the base, so seeds pair with the main campaign and with
``abl_pshi_common_<stem>``), and the factor yardstick switched on at the pilot share
(EVAL_FACTOR_SHARE), so that every run is scored on four yardsticks: path-wise CVaR under
independent draws, under the common shock and under the shared-factor model at the pilot
share, and the union-MVaR hypervolume. The campaign's comparators get the factor column
from their archived collections by ``scripts/build_rescored_results.py --factor-share
<share>`` (evaluation only). JSON only, so it runs on a login node.

    python scripts/make_factor_pilot_configs.py --suite                # the plan of 31 Oct 2026 (below)
    python scripts/make_factor_pilot_configs.py                        # 6 variants x the eight ablation problems
    python scripts/make_factor_pilot_configs.py --variants f050,robust --problems toy,gmm2
    python scripts/make_factor_pilot_configs.py --all-problems --variants f050

``--suite`` writes every variant on the eight ablation problems and PSHI-F at share 0.5
on every other problem of the paper whose perturbation law is a zero-mean Gaussian (52 of
the 54: the two DiscBrake problems have a uniform law, which the shared-factor model does
not cover), 92 configurations in all. It also writes ``factor_list.txt`` (the
configurations to submit) and ``rescore298_factor.txt`` (the folders whose collections
need the factor column: ``pshi_<stem>``, ``abl_pshi_common_<stem>`` and, where they
exist, the ``het_``, ``clamp_`` and ``clamp_iu_`` folders whose rows replace the stage
rows in the tables). ``--all-problems`` means the 54 distinct problems of the paper, not
every ``configs/pshi_*.json``: the folder also holds the second campaign's duplicate
configurations (batch-size variants, the n_w sweep), which analysis/problem_method_means.py
collapses. A problem whose law is not a zero-mean Gaussian is skipped with its reason.

Variants:
  f025, f050, f075   PSHI-F at share 0.25, 0.5, 0.75   pshi_jcvar_factor, PSHI_FACTOR_SHARE
  robust             the coupling-robust form           pshi_jcvar_robust, PSHI_ROBUST_SHARES = (0, 0.5, 1)
  mvscalar           one scalar shock, symmetric        ergo2_mv_scalar
  mvtail             one scalar shock, lower tail       ergo2_mv_tail

Rules fixed before the run (``scripts/report_factor_pilot.py`` prints the verdicts; change
them only before submitting). R1 to R3 were fixed on 26 Oct 2026 and are read on the eight
ablation problems; R4 was added on 31 Oct 2026, before any of these runs, for the suite:
  R1  PSHI-F at share 0.5 is recommended as the default form if, on at least six of the
      eight problems, its seed mean is within 2% of the better of PSHI-J and PSHI-J-cs on
      every yardstick (independent, common and factor CVaR), and if under the common shock
      it beats the shared-draw moment NEHVI on a majority of the problems with more
      Holm-significant wins than losses.
  R2  The robust form is admissible if on every yardstick it is not the worst of the three
      PSHI forms (PSHI-J, PSHI-J-cs, PSHI-F at 0.5) on at least six of the eight problems.
  R3  The lower-tail moment NEHVI replaces the symmetric shared-draw form as the strongest
      comparator under the common shock if it beats it on the common-shock CVaR on a
      majority of the problems with more Holm-significant wins than losses; the scalar
      symmetric form is the control that separates the single shock from the lower tail.
  R4  R1 read on every problem on which PSHI-F at share 0.5 ran (the suite): within 2% of
      the better of PSHI-J and PSHI-J-cs on every yardstick on at least three quarters of
      those problems, and under the common shock ahead of the shared-draw moment NEHVI on a
      majority of the problems both ran on, with more Holm-significant wins than losses.
      If R4 holds, PSHI-F at 0.5 is the recommended form when the coupling of the
      implementation noise is not known; otherwise PSHI-J and PSHI-J-cs stay the two
      recommended forms and PSHI-F is reported beside them.
Seeds are the campaign's 20; two-sided Wilcoxon per problem, paired by seed, Holm across
the problems of one comparison, 5%.
"""
import argparse
import json
import os

VARIANTS = {
    "f025": {"METHODS": ["pshi_jcvar_factor"], "PSHI_FACTOR_SHARE": 0.25},
    "f050": {"METHODS": ["pshi_jcvar_factor"], "PSHI_FACTOR_SHARE": 0.5},
    "f075": {"METHODS": ["pshi_jcvar_factor"], "PSHI_FACTOR_SHARE": 0.75},
    "robust": {"METHODS": ["pshi_jcvar_robust"], "PSHI_ROBUST_SHARES": [0.0, 0.5, 1.0]},
    "mvscalar": {"METHODS": ["ergo2_mv_scalar"]},
    "mvtail": {"METHODS": ["ergo2_mv_tail"]},
}
ABLATION_PROBLEMS = "toy,gmm2,gmm2_noise4x,gmm3,dtlz4,penicillin,bc,gmm4"   # the ablation's eight
# the 54 distinct problems of the paper (the stems of analysis/problem_method_means.py)
PAPER_PROBLEMS = ("bc,bc_hetero,bc_soft,bnh,bnh_soft,branin_currin,c2dtlz2,c2dtlz2_soft,car_side_impact,constr,"
                  "constr_soft,dh1,dh2,dh3,dh4,disc_brake,disc_brake_soft,dtlz1,dtlz1_m3,dtlz2,dtlz2_m3,dtlz3,"
                  "dtlz3_m3,dtlz4,dtlz4_m3,dtlz5,dtlz5_m3,dtlz7,dtlz7_m3,gmm2,gmm2_corr,gmm2_hetero,gmm2_mul,"
                  "gmm2_noise2x,gmm2_noise4x,gmm3,gmm3_a07,gmm3_a08,gmm4,gmm4_a08,mw7,mw7_soft,osy,osy_soft,"
                  "penicillin,srn,srn_soft,toy,vehicle_safety,welded_beam,welded_beam_soft,zdt1,zdt2,zdt3")
# The shared-factor model needs a zero-mean Gaussian perturbation law. The list is that of
# prmobo.problems.GAUSSIAN_LAWS (require_gaussian_law), copied so that this script runs
# without torch; tests/test_v298.py checks that the two agree.
GAUSSIAN_LAWS = ("sobol-normal", "sobol-mvn", "sobol-normal-rank",
                 "heteroscedastic_linear_normal", "heteroscedastic_sigmoid_1d")
# folders whose rows the tables use for a problem (analysis/stage3_tables.py, replacement rules)
RESCORE_PREFIXES = ("pshi_", "abl_pshi_common_", "het_", "clamp_", "clamp_iu_")


def law_reason(cfg: dict) -> str:
    """Empty when the configuration's perturbation law is a zero-mean Gaussian, else the reason."""
    kw = dict(cfg.get("PERTURBATION_KWARGS", {}))
    method = str(kw.get("method", ""))
    if method not in GAUSSIAN_LAWS:
        return f"the shared-factor model needs a zero-mean Gaussian law, this problem uses {method!r}"
    if any(k in kw for k in ("mean", "scaled_mean")):
        return "the shared-factor model needs a zero-mean law"
    return ""


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--suite", action="store_true",
                    help="every variant on the eight ablation problems and f050 on every other problem of the paper")
    ap.add_argument("--problems", default=ABLATION_PROBLEMS)
    ap.add_argument("--all-problems", action="store_true", help="the 54 distinct problems of the paper instead of --problems")
    ap.add_argument("--variants", default=",".join(VARIANTS), help="comma-separated subset of " + ",".join(VARIANTS))
    ap.add_argument("--eval-share", type=float, default=0.5, help="share of the factor yardstick (EVAL_FACTOR_SHARE)")
    ap.add_argument("--configs-dir", default="configs")
    ap.add_argument("--results", default="output", help="results folder, read by --suite for the re-score list")
    ap.add_argument("--seeds", type=int, default=20)
    ap.add_argument("--iterations", type=int, default=50)
    a = ap.parse_args(argv)
    unknown = [k for k in a.variants.split(",") if k and k not in VARIANTS]
    if unknown:
        raise SystemExit(f"unknown variant(s): {', '.join(unknown)}; choose from {', '.join(VARIANTS)}")
    ablation = ABLATION_PROBLEMS.split(",")
    if a.suite:
        plan = [(v, s) for s in ablation for v in VARIANTS]
        plan += [("f050", s) for s in PAPER_PROBLEMS.split(",") if s not in ablation]
    else:
        stems = PAPER_PROBLEMS.split(",") if a.all_problems else [s for s in a.problems.split(",") if s]
        plan = [(v, s) for s in stems for v in a.variants.split(",") if v]
    written, problems, skipped = [], [], {}
    for name, stem in plan:
        if stem in skipped:
            continue
        src = os.path.join(a.configs_dir, f"pshi_{stem}.json")
        if not os.path.isfile(src):
            skipped[stem] = f"{src} missing (run make_pshi_configs.py first)"
            continue
        base = json.load(open(src))
        reason = law_reason(base)
        if reason:
            skipped[stem] = reason
            continue
        cfg = dict(base)
        cfg.update(VARIANTS[name])
        stem_out = f"pilot_factor_{name}_{stem}"
        cfg.update({"CONFIG_NAME": stem_out, "N_SEEDS": a.seeds, "ITERATIONS": a.iterations,
                    "EVAL_FACTOR_SHARE": a.eval_share})
        with open(os.path.join(a.configs_dir, f"{stem_out}.json"), "w") as fh:
            json.dump(dict(sorted(cfg.items())), fh, indent=1)
        written.append(stem_out)
        if stem not in problems:
            problems.append(stem)
    for stem, reason in skipped.items():
        print(f"skip {stem}: {reason}")
    print(len(written), f"configs written ({a.configs_dir}/pilot_factor_*.json) on {len(problems)} problems")
    if a.suite:
        with open("factor_list.txt", "w") as fh:
            fh.write("\n".join(written) + "\n")
        folders = [p + s for s in problems for p in RESCORE_PREFIXES if os.path.isdir(os.path.join(a.results, p + s))]
        with open("rescore298_factor.txt", "w") as fh:
            fh.write("\n".join(folders) + "\n")
        lacking = [s for s in problems for p in RESCORE_PREFIXES[:2] if not os.path.isdir(os.path.join(a.results, p + s))]
        print(f"factor_list.txt: {len(written)} configurations to submit")
        print(f"rescore298_factor.txt: {len(folders)} folders to re-score with the factor column")
        if lacking:
            print(f"WARNING: no {a.results}/pshi_<stem> or abl_pshi_common_<stem> folder for: {', '.join(sorted(set(lacking)))}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
