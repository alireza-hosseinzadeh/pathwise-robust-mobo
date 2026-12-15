#!/usr/bin/env python3
"""The three operator orders on one collection (supplement Figure S3, main-text Discussion).

ToyRobust at alpha = 0.9, the collections {0.35}, {0.35, 0.55} and
{0.3, 0.45, 0.6, 0.75} in the unit interval (those of tests/test_pshi.py), 3,000 realizations and 3,000
directions: the hypervolume of the union of MVaR sets (MARS's score, U_VaR),
the union certificate U_CVaR, the direction-wise certificate Q_CVaR and the
realized-front value J_CVaR, from ``pshi.measures.commutation_measures``, under
independent draws and under the common shock (one draw shared by every design;
supplement Section S4.6), with the comonotone certificate C_CVaR, which is the
same under both. Writes the CSV that ``figure_code/make_paper_figures.py`` reads
(the figure uses the independent-draw columns).

    python commutation_example.py [--out ../../figure_code/data/commutation_example.csv] [--J 3000] [--L 3000] [--seed 1]
"""
import argparse
import csv
import sys

import numpy as np

sys.path.insert(0, ".")
from pshi.problems import make_problem            # noqa: E402
from pshi.measures import commutation_measures    # noqa: E402

COLLECTIONS = [[0.35], [0.35, 0.55], [0.3, 0.45, 0.6, 0.75]]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="commutation_example.csv")
    ap.add_argument("--J", type=int, default=3000)
    ap.add_argument("--L", type=int, default=3000)
    ap.add_argument("--alpha", type=float, default=0.9)
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args()
    prob = make_problem("toy")
    rows = []
    for X in COLLECTIONS:
        m = commutation_measures(prob, np.array(X)[:, None], J=a.J, L=a.L, alpha=a.alpha, seed=a.seed)
        c = commutation_measures(prob, np.array(X)[:, None], J=a.J, L=a.L, alpha=a.alpha, seed=a.seed, coupling="common")
        rows.append({"n_designs": len(X), "designs": " ".join(str(x) for x in X),
                     "U_var_union_mvar_hv": m["U_var_union_mvar_hv"], "U_cvar": m["U_cvar"],
                     "Q_cvar": m["Q_cvar_Vdown"], "J_cvar": m["J_cvar_realised"],
                     "Q_var_joint_mvar_hv": m["Q_var_joint_mvar_hv"], "J_var": m["J_var_realised"], "J_mean": m["J_mean_realised"],
                     "C_cvar": m["C_cvar_comonotone"], "Q_cvar_common": c["Q_cvar_Vdown"], "J_cvar_common": c["J_cvar_realised"],
                     "J_mean_common": c["J_mean_realised"]})
        print(f"{len(X)} designs: union-MVaR HV {m['U_var_union_mvar_hv']:.2f}, U_CVaR {m['U_cvar']:.2f}, C_CVaR {m['C_cvar_comonotone']:.2f}, "
              f"Q_CVaR {m['Q_cvar_Vdown']:.2f} (common shock {c['Q_cvar_Vdown']:.2f}), J_CVaR {m['J_cvar_realised']:.2f} (common shock {c['J_cvar_realised']:.2f})")
    with open(a.out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
