#!/usr/bin/env python3
"""Clairvoyant check: does taking the risk per direction (Q, the current
PSHI-CVaR) rank candidates differently from taking it last (J, PSHI-J)?

The true function replaces the surrogate, so only the estimators are
compared, each against the exact gain in CVaR_alpha[H] from many builds.
Reported in the paper's discussion.

    python check_q_vs_j.py
"""
import sys
import numpy as np
sys.path.insert(0, ".")
from pshi.problems import make_problem, initial_design
from pshi.measures import true_one_step_gains
from pshi.gp import MultiGP
from pshi.acquisitions import AcqState, PSHI
from pshi.bo import sobol


def rho(a, b):
    return np.corrcoef(np.argsort(np.argsort(a)), np.argsort(np.argsort(b)))[0, 1]


print(f"{'problem':<14}{'n':>3} | rank corr with the exact gain in CVaR[H]; 'pick' = exact gain of the chosen candidate / best")
print(f"{'':<14}{'':>3} |   PSHI-CVaR (Q)            PSHI-J (J)")
for pname in ["toy", "gmm2", "gmm2_noise4x"]:
    prob = make_problem(pname)
    for extra in (0, 6):
        X = initial_design(prob, 0)
        if extra:
            X = np.vstack([X, sobol(extra, prob.dim, 99)])
        model = MultiGP.fit(X, prob.f(X), seed=0)
        C = sobol(48, prob.dim, 777)
        exact = true_one_step_gains(prob, X, C, J=1024, seed=500, alpha=0.9)["cvar"]
        st = AcqState.build(prob, model, X, S=512, L=128, alpha=0.9,
                            rng=np.random.default_rng(1), clairvoyant=True)
        q, j = PSHI(st, "cvar")(C), PSHI(st, "jcvar")(C)
        best = max(exact.max(), 1e-12)
        print(f"{pname:<14}{len(X):>3} |   {rho(q, exact):.2f}  pick {exact[np.argmax(q)] / best:.2f}"
              f"         {rho(j, exact):.2f}  pick {exact[np.argmax(j)] / best:.2f}")
