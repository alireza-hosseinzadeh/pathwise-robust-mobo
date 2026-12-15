#!/usr/bin/env python3
"""The two check families of v2.9.7 (the reference review), each a copy of a stage
configuration with one switch changed, so that its runs pair seed by seed with the
stage runs (same initial designs, seeds, iterations and evaluation draws).

* ``clamp_<stem>``: ``PERTURBATION_CLAMP = true`` for eight methods on the
  input-perturbation surrogate, on eight problems that span the share of perturbed
  copies that leave the design box (from 0.08 to 0.29 for a design placed uniformly;
  up to 0.99 at a corner). Up to v2.9.6 that surrogate was queried at unclamped copies
  x + xi while the yardstick, the PSHI forms and the path-wise forms clamp.
* ``het_<stem>``: ``PATH_CALLABLE_DRAWS = "independent"`` for the realised-front
  acquisitions on the problems with a heteroscedastic noise law (gmm2_hetero,
  bc_hetero, gmm2_mul). Up to v2.9.6 those acquisitions drew the incumbents' noise
  from one base draw per sample path, scaled by the design: a common shock among the
  incumbents, while the independent yardstick draws per design.

The decision rules are fixed here, before any run (``report_v297_checks.py`` applies
them): a clamp method is rerun with the clamp on every problem, and its clamped runs
replace the reported ones, if the clamped form is better at the 5% level (one-sided
Wilcoxon signed-rank on the 20 paired seeds, Holm-corrected over the 64 method-problem
pairs) on at least two of the eight problems, on the path-wise CVaR under independent
draws; otherwise the reported runs stand and the check is reported as it came out. The
het runs replace the reported runs of those methods on the three problems in any case.

Two families follow from the clamp check read with the v2.9.8 evaluator (27 October 2026):

* ``clamp_iu_<stem>`` (``--iu-all``): the RMOBO-IU variant met the rule, so it is rerun
  with the clamp on every other stage problem that runs it (37); with the eight
  ``clamp_<stem>`` runs these replace its reported runs. Writes ``clamp_iu_list.txt``.
* ``clamp_al_<stem>`` (``--al``): the published RMOBO-IU, which shares the first stage,
  gets the same check on the eight problems, under the same rule with the Holm
  adjustment over its own eight pairs (fixed before its runs). Writes ``clamp_al_list.txt``.

Run after ``make_pshi_configs.py`` (the checks copy its configurations):

    python scripts/make_pshi_configs.py --seeds 20 --iterations 50
    python scripts/make_v297_checks.py
    python scripts/make_v297_checks.py --iu-all --al      # v2.9.8 families only
"""
import re
import argparse
import json
import subprocess
import sys
from pathlib import Path

CLAMP_PROBLEMS = "toy,gmm2,gmm2_noise4x,welded_beam,vehicle_safety,zdt1,dtlz2_m3,penicillin"
CLAMP_METHODS = ("mars", "mars_ucb", "expectation_nehvi", "worstcase_nehvi", "ivar_nehvi", "ergo2_mv",
                 "rmobo_iu", "bbox_inatsu")
HET_METHODS = ("pshi_jcvar", "pshi_jvar", "pshi_cvar", "pshi_mvar", "pshi_e", "path_ehvi")
CALLABLE_LAWS = ("heteroscedastic_linear_normal", "heteroscedastic_sigmoid_1d")

ap = argparse.ArgumentParser()
ap.add_argument("--seeds", type=int, default=20)
ap.add_argument("--iterations", type=int, default=50)
ap.add_argument("--clamp-problems", default=CLAMP_PROBLEMS)
ap.add_argument("--iu-all", action="store_true",
                help="write clamp_iu_<stem>: the RMOBO-IU variant clamped on every other stage problem that runs it")
ap.add_argument("--al", action="store_true",
                help="write clamp_al_<stem>: the clamp check of the published RMOBO-IU on the check problems")
a = ap.parse_args()


def stage(stem):
    """The stage configuration of ``stem`` (written by make_pshi_configs.py if it is missing),
    or None if the stage family has no such configuration."""
    p = Path("configs") / f"pshi_{stem}.json"
    if not p.exists():
        subprocess.run([sys.executable, str(Path(__file__).resolve().parent / "make_pshi_configs.py"),
                        "--seeds", str(a.seeds), "--iterations", str(a.iterations)],
                       check=True, stdout=subprocess.DEVNULL)
    return json.load(open(p)) if p.exists() else None


def write(name, cfg):
    json.dump(dict(sorted(cfg.items())), open(f"configs/{name}.json", "w"), indent=1)


def clamped_copy(prefix, stems, method):
    """Write <prefix>_<stem> (the stage configuration with METHODS = [method] and the
    clamp on) for every stem whose stage configuration runs the method, and the list file.
    Reads only existing stage configurations (JSON only, safe on a login node)."""
    names = []
    for stem in stems:
        p = Path("configs") / f"pshi_{stem}.json"
        cfg = json.loads(p.read_text()) if p.exists() else {}
        if method not in cfg.get("METHODS", []):
            continue
        cfg.update({"CONFIG_NAME": f"{prefix}_{stem}", "METHODS": [method], "PERTURBATION_CLAMP": True})
        write(f"{prefix}_{stem}", cfg)
        names.append(f"{prefix}_{stem}")
    Path(f"{prefix}_list.txt").write_text("".join(n + "\n" for n in names))
    print(f"{len(names)} {prefix}_* configurations written ({prefix}_list.txt)")


check = [s for s in a.clamp_problems.split(",") if s]
if a.iu_all or a.al:
    if a.iu_all:
        # every stage configuration except the check problems and the n_w sweep copies
        others = sorted(p.stem[len("pshi_"):] for p in Path("configs").glob("pshi_*.json")
                        if not re.search(r"_nw\d+$", p.stem))
        clamped_copy("clamp_iu", [s for s in others if s not in check], "rmobo_iu")
    if a.al:
        clamped_copy("clamp_al", check, "rmobo_iu_al")
    sys.exit(0)

n_clamp = n_het = 0
for stem in check:
    cfg = stage(stem)
    methods = [m for m in (cfg or {}).get("METHODS", []) if m in CLAMP_METHODS]
    if not methods:
        print(f"clamp_{stem}: no stage configuration runs the clamp methods; skipped")
        continue
    cfg.update({"CONFIG_NAME": f"clamp_{stem}", "METHODS": methods, "PERTURBATION_CLAMP": True})
    write(f"clamp_{stem}", cfg)
    n_clamp += 1

for p in sorted(Path("configs").glob("canonical_*.json")):
    stem = p.stem[len("canonical_"):]
    if str(json.load(open(p)).get("PERTURBATION_KWARGS", {}).get("method", "")) not in CALLABLE_LAWS:
        continue
    cfg = stage(stem)
    methods = [m for m in (cfg or {}).get("METHODS", []) if m in HET_METHODS]
    if not methods:
        continue
    cfg.update({"CONFIG_NAME": f"het_{stem}", "METHODS": methods, "PATH_CALLABLE_DRAWS": "independent"})
    write(f"het_{stem}", cfg)
    n_het += 1

print(f"{n_clamp} clamp_* and {n_het} het_* configurations written")
