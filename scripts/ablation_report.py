#!/usr/bin/env python3
"""Pair every ablation variant against the main campaign's pshi_jcvar, by seed.

    python scripts/ablation_report.py                # all abl_pshi_* configs found in output/
    python scripts/ablation_report.py --metric final_ehvr_realized_cvar
"""
import argparse, glob, os, re
import numpy as np, pandas as pd
from scipy import stats
ap = argparse.ArgumentParser()
ap.add_argument("--metric", default="final_ehvr_realized_cvar")
ap.add_argument("--root", default="output")
a = ap.parse_args()
rows = []
for d in sorted(glob.glob(f"{a.root}/abl_pshi_*")):
    m = re.match(r"abl_pshi_(\w+?)_(.+)$", os.path.basename(d))
    if not m or not os.path.isfile(f"{d}/final_summary.csv"):
        continue
    variant, stem = m.group(1), m.group(2)
    base_f = f"{a.root}/pshi_{stem}/final_summary.csv"
    if not os.path.isfile(base_f):
        print(f"{stem}: base campaign missing"); continue
    abl = pd.read_csv(f"{d}/final_summary.csv"); abl = abl[abl.method == "pshi_jcvar"].set_index("seed")
    base = pd.read_csv(base_f); base = base[base.method == "pshi_jcvar"].set_index("seed")
    shared = abl.index.intersection(base.index)
    if len(shared) < 2:
        continue
    d_ = (abl.loc[shared, a.metric] - base.loc[shared, a.metric]).values
    rel = 100 * d_.mean() / max(abs(base.loc[shared, a.metric].mean()), 1e-12)
    p = stats.wilcoxon(d_).pvalue if (d_ != 0).any() else float("nan")
    rows.append((stem, variant, len(shared), rel, int((d_ > 0).sum()), p))
df = pd.DataFrame(rows, columns=["problem", "variant", "seeds", f"rel. diff to base on {a.metric} (%)", "seeds won", "Wilcoxon p"])
print(df.to_string(index=False) if len(df) else "no ablation results found")
