#!/usr/bin/env python3
"""Paired analysis of the v2.5.0 campaign: every PSHI form against the reference
MARS (and against each other) on the realised-front measures, per configuration,
with seeds paired through the shared initial designs.

    python analyse_campaign.py <package_dir> <out_dir>
Writes campaign_pairs.csv (one row per config x method x metric), a summary to
stdout, and the figures used in the paper.
"""
import glob, os, re, sys
import numpy as np, pandas as pd
from scipy import stats
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

root, out = sys.argv[1], sys.argv[2]; os.makedirs(out, exist_ok=True)
METRICS = {"final_ehvr_realized_cvar": "J_CVaR (worst 10% of builds)",
           "final_ehvr_realized_mean": "V_E (expected realised HV)",
           "final_ehvr": "path EHVR (earlier work)"}
COST = "wallclock_total_method_time"
frames = {}
for f in sorted(glob.glob(f"{root}/output/pshi_*/final_summary.csv")):
    if re.search(r"_s\d+/final_summary\.csv$", f): continue
    stem = f.split("/")[-2].replace("pshi_", ""); frames[stem] = pd.read_csv(f)

def paired(df, a, b, metric):
    A = df[df.method == a].set_index("seed")[metric]; B = df[df.method == b].set_index("seed")[metric]
    idx = A.index.intersection(B.index); A, B = A.loc[idx], B.loc[idx]
    ok = np.isfinite(A) & np.isfinite(B); A, B = A[ok], B[ok]
    if len(A) < 3: return None
    d = (A - B).values; scale = max(abs(B.mean()), 1e-12)
    p = stats.wilcoxon(d).pvalue if (d != 0).any() else 1.0
    return dict(n=len(A), rel=100 * d.mean() / scale, wins=int((d > 0).sum()), losses=int((d < 0).sum()), p=p)

rows = []
for stem, df in frames.items():
    for metric in METRICS:
        for a in ["pshi_e", "pshi_cvar", "qnehvi_nominal", "expectation_nehvi", "worstcase_nehvi"]:
            r = paired(df, a, "mars", metric)
            if r: rows.append(dict(config=stem, method=a, baseline="mars", metric=metric, **r))
        r = paired(df, "pshi_cvar", "pshi_e", metric)
        if r: rows.append(dict(config=stem, method="pshi_cvar", baseline="pshi_e", metric=metric, **r))
    for m in df.method.unique():
        sub = df[df.method == m]
        rows.append(dict(config=stem, method=m, baseline="", metric="cost_minutes", n=len(sub), rel=float(sub[COST].mean() / 60), wins=0, losses=0, p=np.nan))
R = pd.DataFrame(rows); R.to_csv(f"{out}/campaign_pairs.csv", index=False)

def summarise(method, baseline, metric):
    S = R[(R.method == method) & (R.baseline == baseline) & (R.metric == metric)]
    sig = S[S.p < 0.05]
    return dict(configs=len(S), better=int((S.rel > 0).sum()), worse=int((S.rel < 0).sum()),
                sig_better=int((sig.rel > 0).sum()), sig_worse=int((sig.rel < 0).sum()),
                median_rel=float(S.rel.median()), mean_rel=float(S.rel.mean()))

print("=" * 96); print("Against the reference MARS (paired by seed, 20 seeds, Wilcoxon two-sided)")
for metric, name in METRICS.items():
    print(f"\n--- {name} ---")
    print(f"{'method':<18}{'configs':>8}{'better':>8}{'worse':>7}{'sig+':>6}{'sig-':>6}{'median rel%':>13}{'mean rel%':>11}")
    for m in ["pshi_cvar", "pshi_e", "qnehvi_nominal", "expectation_nehvi", "worstcase_nehvi"]:
        s = summarise(m, "mars", metric)
        print(f"{m:<18}{s['configs']:>8}{s['better']:>8}{s['worse']:>7}{s['sig_better']:>6}{s['sig_worse']:>6}{s['median_rel']:>+13.1f}{s['mean_rel']:>+11.1f}")
print("\n--- robust against expected: pshi_cvar vs pshi_e ---")
for metric, name in METRICS.items():
    s = summarise("pshi_cvar", "pshi_e", metric); print(f"{name:<34} better {s['better']:>3}  worse {s['worse']:>3}  sig+ {s['sig_better']:>2}  sig- {s['sig_worse']:>2}  median {s['median_rel']:+.1f}%")
print("\n--- cost: mean minutes per run of 50 iterations, median over configs ---")
C = R[R.metric == "cost_minutes"]; print(C.groupby("method").rel.median().round(1).to_string())

# ---------------- figures ----------------
S = R[(R.method == "pshi_cvar") & (R.baseline == "mars") & (R.metric == "final_ehvr_realized_cvar")].sort_values("rel")
fig, ax = plt.subplots(figsize=(8.5, 11))
cols = ["#27ae60" if v > 0 else "#c0392b" for v in S.rel]
ax.barh(S.config, S.rel.clip(-100, 300), color=cols, alpha=0.85)
for y, (v, p) in enumerate(zip(S.rel, S.p)):
    if p < 0.05: ax.text(min(max(v, -100), 300) + (4 if v >= 0 else -4), y, "*", va="center", ha="left" if v >= 0 else "right", fontsize=9)
ax.axvline(0, color="k", lw=0.8); ax.set_xlabel("PSHI-CVaR minus MARS, % of MARS, on the worst-10% realised-front hypervolume (clipped at 300)")
ax.set_title(f"{len(S)} configurations, 20 seeds each; * Wilcoxon p < 0.05", fontsize=10); ax.tick_params(axis="y", labelsize=7)
fig.tight_layout(); fig.savefig(f"{out}/fig_campaign_h2h.pdf"); plt.close(fig)

fig, axes = plt.subplots(1, 3, figsize=(13, 4.2))
for ax, (metric, name) in zip(axes, METRICS.items()):
    data, labels = [], []
    for m in ["pshi_cvar", "pshi_e", "qnehvi_nominal", "expectation_nehvi", "worstcase_nehvi"]:
        v = R[(R.method == m) & (R.baseline == "mars") & (R.metric == metric)].rel.clip(-100, 200); data.append(v.values); labels.append(m.replace("_", "\n"))
    ax.boxplot(data, tick_labels=labels, showfliers=True, flierprops=dict(marker=".", ms=3)); ax.axhline(0, color="k", lw=0.8)
    ax.set_title(name, fontsize=10); ax.set_ylabel("% of MARS (clipped)"); ax.tick_params(axis="x", labelsize=7.5)
fig.suptitle("Paired difference to the reference MARS across configurations", fontsize=11); fig.tight_layout()
fig.savefig(f"{out}/fig_campaign_box.pdf"); plt.close(fig)
print("\nfigures written to", out)
