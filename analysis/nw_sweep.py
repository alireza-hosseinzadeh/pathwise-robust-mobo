#!/usr/bin/env python3
"""Sensitivity of the input-perturbation comparators to n_w, from the n_w sweep
of the second campaign (constrained Branin--Currin and DiscBrake at
n_w in {8, 16, 32, 64, 96, 128}; the PSHI family does not use n_w, so its rows
are the base configuration's). Writes tab_nw_rows.tex for Table S7 and prints
the numbers quoted in the cost finding of Section 10.

    python nw_sweep.py --results <results_dir>

<results_dir> holds pshi_<name>/final_summary.csv, one folder per configuration.
"""
import argparse, os
import pandas as pd

ap = argparse.ArgumentParser(); ap.add_argument("--results", required=True); a = ap.parse_args()
HERE = os.path.dirname(os.path.abspath(__file__))
PROBLEMS = [("bc", "constrained Branin--Currin"), ("disc_brake", "DiscBrake")]
METHODS = [("mars", r"\MARS"), ("expectation_nehvi", "expectation NEHVI"), ("worstcase_nehvi", "worst-case NEHVI")]
NW = [8, 16, 32, 64, 96, 128]
rows, quoted = [], {}
for stem, name in PROBLEMS:
    base = pd.read_csv(f"{a.results}/pshi_{stem}/final_summary.csv")
    pj = base[base.method == "pshi_jcvar"]
    quoted[(stem, "pshi_jcvar")] = (pj.final_ehvr_realized_cvar.mean(), pj.wallclock_total_method_time.mean() / 60)
    for key, label in METHODS:
        vals, mins = [], []
        for nw in NW:
            f = base if nw == 32 else pd.read_csv(f"{a.results}/pshi_{stem}_nw{nw}/final_summary.csv")
            g = f[f.method == key]; vals.append(g.final_ehvr_realized_cvar.mean()); mins.append(g.wallclock_total_method_time.mean() / 60)
            quoted[(stem, key, nw)] = (vals[-1], mins[-1])
        ref = quoted[(stem, "pshi_jcvar")][0]
        rows.append(f"{name if key == 'mars' else ''} & {label} & " + " & ".join(f"{100 * (v / ref - 1):+.1f} / {m:.0f}" for v, m in zip(vals, mins)) + r" \\")
    v, m = quoted[(stem, "pshi_jcvar")]
    rows.append(f" & \\PSHI-J & \\multicolumn{{6}}{{c}}{{$0.0$ / {m:.0f} (does not use $n_w$)}} \\\\")
    if stem != PROBLEMS[-1][0]: rows.append(r"\midrule")
open(os.path.join(HERE, "tab_nw_rows.tex"), "w").write("\n".join(rows) + "\n")
for stem, name in PROBLEMS:
    v8, m8 = quoted[(stem, "mars", 8)]; v32, m32 = quoted[(stem, "mars", 32)]; vj, mj = quoted[(stem, "pshi_jcvar")]
    print(f"{name}: MARS n_w=8 {m8:.0f} min, n_w=32 {m32:.0f} min, PSHI-J {mj:.0f} min; MARS J_CVaR at n_w=8 vs 32: {100 * (v8 / v32 - 1):+.1f}%; cost ratio MARS(8)/PSHI-J = {m8 / mj:.1f}, MARS(32)/PSHI-J = {m32 / mj:.1f}")
print("wrote tab_nw_rows.tex")
