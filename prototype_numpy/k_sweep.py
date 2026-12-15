#!/usr/bin/env python3
"""Clairvoyant K sweep for the quadrature form PSHI-Q (supplement, Section S3).

The true function replaces the surrogate, so only the estimator is tested:
for each problem and collection size, the rank correlation of PSHI-Q (and of
PSHI-CVaR-Q) with the exact one-step gain of a 48-point Sobol candidate set,
as the number K of shared Sobol quadrature nodes grows, at S = 8 sample paths.
Proposition S3.x predicts the error of the K-node rule on [0,1]^r to fall with
K at a rate that depends on r; this is the empirical counterpart on the
one-dimensional ToyRobust (r = 1) and the two-dimensional GMM_2 (r = 2).

    python k_sweep.py [--K 8,16,32,64,128] [--J 1024] [--tex k_sweep.tex]
"""
import argparse
import sys
import time

import numpy as np

sys.path.insert(0, ".")
from pshi.problems import make_problem, initial_design   # noqa: E402
from pshi.measures import true_one_step_gains            # noqa: E402
from pshi.gp import MultiGP                              # noqa: E402
from pshi.acquisitions import AcqState, PSHIQ            # noqa: E402
from pshi.bo import sobol                                # noqa: E402


def rho(a, b):
    return float(np.corrcoef(np.argsort(np.argsort(a)), np.argsort(np.argsort(b)))[0, 1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--K", default="8,16,32,64,128")
    ap.add_argument("--J", type=int, default=1024)
    ap.add_argument("--S", type=int, default=8)
    ap.add_argument("--problems", default="toy,gmm2,gmm2_noise4x")
    ap.add_argument("--tex", default="")
    a = ap.parse_args()
    Ks = [int(k) for k in a.K.split(",")]
    rows = []
    print(f"{'problem':<14}{'n':>3}  " + "  ".join(f"K={k:>3}" for k in Ks) + "   (rank correlation with the exact gain; mean / CVaR)")
    for pname in a.problems.split(","):
        prob = make_problem(pname)
        for extra in (0, 6):
            X = initial_design(prob, 0)
            if extra:
                X = np.vstack([X, sobol(extra, prob.dim, 99)])
            model = MultiGP.fit(X, prob.f(X), seed=0)
            C = sobol(48, prob.dim, 777)
            exact = true_one_step_gains(prob, X, C, J=a.J, seed=500, alpha=0.9)
            st = AcqState.build(prob, model, X, S=a.S, L=64, alpha=0.9, rng=np.random.default_rng(1), clairvoyant=True)
            cells = []
            for K in Ks:
                t0 = time.time()
                q_mean = np.concatenate([PSHIQ(st, risk="mean", K=K, seed=0)(C[i:i + 16]) for i in range(0, len(C), 16)])
                q_cvar = np.concatenate([PSHIQ(st, risk="cvar", K=K, seed=0)(C[i:i + 16]) for i in range(0, len(C), 16)])
                r_mean, r_cvar = rho(q_mean, exact["mean"]), rho(q_cvar, exact["cvar"])
                rows.append(dict(problem=pname, n=len(X), K=K, rho_mean=r_mean, rho_cvar=r_cvar, seconds=time.time() - t0))
                cells.append(f"{r_mean:.2f}/{r_cvar:.2f}")
            print(f"{pname:<14}{len(X):>3}  " + "  ".join(f"{c:>9}" for c in cells), flush=True)
    if a.tex:
        name = {"toy": "ToyRobust", "gmm2": "GMM$_2$", "gmm2_noise4x": "GMM$_2$, $4\\sigma$"}
        with open(a.tex, "w") as fh:
            fh.write("% clairvoyant K sweep: rank correlation of PSHI-Q / PSHI-CVaR-Q with the exact one-step gain, S = 8 paths\n")
            fh.write("\\begin{tabular}{llr" + "c" * len(Ks) + "}\n\\toprule\nproblem & $n$ & " + " & ".join(f"$K={k}$" for k in Ks) + " \\\\\n\\midrule\n")
            last = None
            for pname in a.problems.split(","):
                for n in sorted({r["n"] for r in rows if r["problem"] == pname}):
                    sel = {r["K"]: r for r in rows if r["problem"] == pname and r["n"] == n}
                    lab = name.get(pname, pname) if pname != last else ""
                    fh.write(f"{lab} & {n} & " + " & ".join(f"{sel[k]['rho_mean']:.2f} / {sel[k]['rho_cvar']:.2f}" for k in Ks) + " \\\\\n")
                    last = pname
            fh.write("\\bottomrule\n\\end{tabular}\n")
        print(f"LaTeX rows written to {a.tex}")


if __name__ == "__main__":
    main()
