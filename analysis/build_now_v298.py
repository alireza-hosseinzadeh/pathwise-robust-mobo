#!/usr/bin/env python3
"""The for-now results folder: every re-scored summary (final_summary_v298.csv, the v2.9.8 evaluator)
with the runs that v2.9.8 repeats held out, so that every number computed from it involves only methods
whose runs stand. Pending: the methods of affected_v298.json for the configuration; on the three
heteroscedastic stage problems also the PSHI forms and the path-wise EHVI, whose het_* runs replace them;
in the n_w sweep copies the PSHI forms, which the sweep does not change and whose runs are repeated
in the base configuration.

    python build_now_v298.py <unzipped results folder> <affected_v298.json> <out folder>
"""
import glob, json, os, sys
import pandas as pd
src, aff_path, out = sys.argv[1:4]
A = json.load(open(aff_path))
PSHI = {"pshi_jcvar", "pshi_jvar", "pshi_cvar", "pshi_mvar", "pshi_union", "pshi_e", "pshi_capped"}
HET = {"pshi_gmm2_hetero", "pshi_gmm2_mul", "pshi_bc_hetero"}
pending = {}
n_in = n_out = 0
for f in sorted(glob.glob(os.path.join(src, "output", "*", "final_summary_v298.csv"))):
    stem = os.path.basename(os.path.dirname(f))
    hold = set(A.get(stem, []))
    if stem in HET: hold |= PSHI | {"path_ehvi"}
    if "_nw" in stem and stem.startswith("pshi_"): hold |= PSHI
    d = pd.read_csv(f)
    keep = d[~d.method.isin(hold)]
    n_in += len(d); n_out += len(keep)
    os.makedirs(os.path.join(out, stem), exist_ok=True)
    keep.to_csv(os.path.join(out, stem, "final_summary.csv"), index=False)
    if hold & set(d.method) or hold: pending[stem] = sorted(hold)
json.dump(pending, open(os.path.join(out, "pending_v298.json"), "w"), indent=1)
print(f"{n_in} re-scored rows, {n_out} kept, {n_in - n_out} held out as pending; {len(pending)} configurations with pending methods")
