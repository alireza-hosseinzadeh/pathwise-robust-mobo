#!/usr/bin/env python3
"""Generate LaTeX table fragments for the Rep-EHVI paper from benchmark outputs.

Ground truth = per-seed rows in output/<cfg>/final_summary.csv.
All paired statistics are recomputed here with scipy so that per-problem
method subsets and ablation directionality are handled uniformly:
  - one-sided paired t (H1 depends on table),
  - exact Wilcoxon signed-rank (one-sided),
  - Holm step-down correction across problem families for tab:summary.
Emits fragments into paper/gen/ and a numeric digest (digest.json) for prose.
"""
import json, math, os, sys
import numpy as np
import pandas as pd
from scipy import stats

import pathlib
ROOT = str(pathlib.Path(__file__).resolve().parent / "output")
GEN = str(pathlib.Path(__file__).resolve().parent / "paper_gen")
os.makedirs(GEN, exist_ok=True)

# ---------------------------------------------------------------- naming ----
DISP = {
    "mars": "MARS-NEI", "rep_ehvi": "Rep-EHVI",
    "rep_ehvi_fixed": "Rep-EHVI (fixed)", "rep_ehvi_si": "Rep-EHVI-SI",
    "dir_rep_ei": "Dir-Rep-EI", "qnehvi_nominal": "Nominal qNEHVI",
    "expectation_nehvi": "Exp-NEHVI", "ivar_nehvi": "IndepVaR-NEHVI",
    "worstcase_nehvi": "WC-NEHVI", "mvar_nehvi": "E-MVaR-NEHVI",
    "random": "Sobol", "cma_es": "CMA-ES (SMC)", "diff_evolution": "DE (SMC)",
    "nsga2": "NSGA-II (SMC)",
    "mars_ucb": "MARS-UCB", "mars_ts": "MARS-TS",
    "qnparego_nominal": "qNParEGO", "exp_qnparego": "Exp-qNParEGO",
    # ablation variants
    "rep_ehvi_neumann": "truncated Neumann ($K{=}20$)",
    "rep_ehvi_unroll": "unrolled (legacy)",
    "rep_ehvi_nosparse": "gate off (fixed $L$)",
    "rep_ehvi_nomerge": "path-state merging off",
    "rep_ehvi_jointcache": "per-call joint resampling",
    "rep_ehvi_L1": "single representative ($L{=}1$)",
}
PROPOSED = {"rep_ehvi", "rep_ehvi_fixed", "rep_ehvi_si", "dir_rep_ei"}

PROBLEMS = [  # (cfg dir, display row for tab:summary, row for supp tables w/ (d,M,alpha))
    ("canonical_toy",        r"Toy $(1,2)$",               r"Toy Robust $(1,2,0.9)$"),
    ("canonical_gmm2",       r"GMM $(2,2)$",               r"GMM2 $(2,2,0.9)$"),
    ("canonical_gmm3",       r"GMM $(2,3)$",               r"GMM3 $(2,3,0.9)$"),
    ("canonical_gmm4",       r"GMM $(2,4)$",               r"GMM4 $(2,4,0.9)$"),
    ("canonical_bc",         r"Constr.\ Branin--Currin",   r"Constr.\ BC $(2,2,0.7)$"),
    ("canonical_disc_brake", r"Disc brake",                r"Disc brake $(4,2,0.95)$"),
    ("canonical_penicillin", r"Penicillin",                r"Penicillin $(7,3,0.8)$"),
    ("canonical_zdt1",       r"ZDT1",                      r"ZDT1 $(6,2,0.9)$"),
    ("canonical_dtlz2",      r"DTLZ2",                     r"DTLZ2 $(6,2,0.9)$"),
    ("canonical_vehicle_safety", r"Vehicle safety",        r"Vehicle safety $(5,3,0.9)$"),
    ("canonical_car_side_impact", r"Car side impact",      r"Car side impact $(7,4,0.9)$"),
]

# ---------------------------------------------------------------- helpers ---
def fmt(v, sig=4):
    if v is None or (isinstance(v, float) and (math.isnan(v) or math.isinf(v))):
        return "---"
    a = abs(v)
    if a >= 100: return f"{v:.1f}"
    if a >= 10:  return f"{v:.2f}"
    if a >= 1:   return f"{v:.3f}"
    if a == 0:   return "0"
    return f"{v:.4f}"

def fmt_p(p):
    if p is None or math.isnan(p): return "---"
    if p < 0.001: return r"$<$0.001"
    return f"{p:.3f}"

def fmt_pair(m, se):
    """Mean +- SE with decimals chosen by the mean's magnitude, shared by both."""
    if m is None or (isinstance(m, float) and (math.isnan(m) or math.isinf(m))):
        return "---"
    a = max(abs(m), abs(se) if se is not None and not (isinstance(se, float) and math.isnan(se)) else 0)
    d = 1 if a >= 100 else 2 if a >= 10 else 3 if a >= 1 else 4
    if se is None or (isinstance(se, float) and math.isnan(se)):
        return f"{m:.{d}f}"
    return f"{m:.{d}f} \\pm {se:.{d}f}"


def mse(x):
    x = np.asarray(x, float)
    m = x.mean(); se = x.std(ddof=1)/math.sqrt(len(x)) if len(x) > 1 else float("nan")
    return m, se

def paired(x, y, alternative):
    """x, y aligned per-seed arrays; tests on d = x - y with given alternative."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    d = x - y
    out = {"n": len(d), "delta": float(d.mean()),
           "delta_se": float(d.std(ddof=1)/math.sqrt(len(d))) if len(d) > 1 else float("nan"),
           "pt": float("nan"), "pw": float("nan")}
    if len(d) >= 2 and d.std(ddof=1) > 0:
        out["pt"] = float(stats.ttest_rel(x, y, alternative=alternative).pvalue)
        try:
            out["pw"] = float(stats.wilcoxon(x, y, alternative=alternative,
                                             zero_method="wilcox").pvalue)
        except ValueError:
            pass
    elif len(d) >= 2:  # zero variance in differences
        out["pt"], out["pw"] = 1.0, 1.0
    return out

def holm(pvals):
    """Holm step-down; returns adjusted p-values in original order (NaNs passed through)."""
    idx = [i for i, p in enumerate(pvals) if not math.isnan(p)]
    m = len(idx)
    order = sorted(idx, key=lambda i: pvals[i])
    adj = [float("nan")] * len(pvals)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * pvals[i])
        adj[i] = min(1.0, running)
    return adj

DISPLAY_SCALE = {"canonical_penicillin": 1e-3}  # stats are scale-invariant


def load(cfg):
    p = os.path.join(ROOT, cfg, "final_summary.csv")
    if not os.path.exists(p): return None
    df = pd.read_csv(p)
    if not len(df): return None
    s = DISPLAY_SCALE.get(cfg)
    if s:
        for col in ("initial_ehvr", "final_ehvr", "ehvr_gain", "auc",
                    "final_union_hv_gap"):
            if col in df: df[col] = df[col] * s
    return df

def series(df, method, col):
    """Per-seed values for a method, sorted by seed for pairing."""
    sub = df[df.method == method].sort_values("seed")
    return sub["seed"].to_numpy(), sub[col].to_numpy(float)

def pair_cols(df, m, base, col, alternative):
    sa, va = series(df, m, col); sb, vb = series(df, base, col)
    common = np.intersect1d(sa, sb)
    if len(common) < 2: return None
    ia = {s: i for i, s in enumerate(sa)}; ib = {s: i for i, s in enumerate(sb)}
    x = np.array([va[ia[s]] for s in common]); y = np.array([vb[ib[s]] for s in common])
    return paired(x, y, alternative)


HEADERS = {
    "summary_main.tex": ("lcccc",
        "Problem family & Rep-EHVI & Best comparator &\n"
        "$\\bar\\Delta$ vs.\\ MARS-NEI & $p$ \\\\\n\\midrule"),
    "final_hv.tex": ("lcccc",
        "Problem $(d,M,\\alpha)$ & Rep-EHVI & MARS & paired $t$ / Wilcoxon & "
        "$\\bar\\Delta$ \\\\\n\\midrule"),
    "auc.tex": ("lccc",
        "Problem & AUC gain ($t$ / Wilcoxon) & Sample-eff. & Union-HV gap "
        "\\\\\n\\midrule"),
    "per_method.tex": ("lccccccc",
        "Method & Final $\\EHVR$ & AUC & $\\bar\\Delta$ & $p_t$ / $p_W$ &\n"
        "Hitting & Union gap & s/it \\\\"),
    "ablations.tex": ("lccc",
        "Variant & Final $\\EHVR$ & $\\bar\\Delta$ vs.\\ Rep-EHVI & $p$ "
        "\\\\\n\\midrule"),
    "bias_variance.tex": ("lcccccc",
        "Method & mean $\\pm$ SE & $\\widehat\\sigma_{\\mathrm{init}}$ &\n"
        "$\\widehat\\sigma_{\\mathrm{run}}$ & ICC & $\\bar\\Delta$ vs MARS & "
        "$p$ (clust.)\\\\\n\\midrule"),
    "runconfig.tex": ("lcccc",
        "Run & Methods & Seeds & Iter. & Canonical \\\\\n\\midrule"),
}


def write_frag(name, content):
    body = content.strip()
    with open(os.path.join(GEN, name), "w") as fh:
        if not body:
            fh.write("%\n")
            return
        colspec, header = HEADERS[name]
        pre = ("\\setlength{\\tabcolsep}{3pt}\n" if name.startswith("per_method")
               else "\\setlength{\\tabcolsep}{4pt}\n" if name == "summary_main.tex" else "")
        fh.write(pre + "\\begin{tabular}{" + colspec + "}\n\\toprule\n"
                 + header + "\n" + body
                 + "\n\\bottomrule\n\\end{tabular}\n")

SHORT = {
    "mars": "MARS-NEI", "qnehvi_nominal": "qNEHVI", "expectation_nehvi": "Exp-NEHVI",
    "ivar_nehvi": "IVaR-NEHVI", "worstcase_nehvi": "WC-NEHVI", "mvar_nehvi": "E-MVaR",
    "random": "Sobol", "cma_es": "CMA-ES", "diff_evolution": "DE", "nsga2": "NSGA-II",
    "mars_ucb": "MARS-UCB", "mars_ts": "MARS-TS",
    "qnparego_nominal": "qNParEGO", "exp_qnparego": "Exp-qNParEGO",
}

digest = {}

# ------------------------------------------------------------ per problem ---
per_problem = {}
for cfg, disp_main, disp_supp in PROBLEMS:
    df = load(cfg)
    if df is None: continue
    methods = [m for m in DISP if m in set(df.method)]
    rec = {"methods": {}, "n_iters": None}
    rc = json.load(open(os.path.join(ROOT, cfg, "resolved_config.json")))
    rec["n_iters"] = rc.get("ITERATIONS")
    rec["seeds"] = int(df.groupby("method")["seed"].count().max())
    for m in methods:
        _, fin = series(df, m, "final_ehvr")
        _, auc = series(df, m, "auc")
        _, gap = series(df, m, "final_union_hv_gap")
        _, at  = series(df, m, "total_algorithm_time")
        rec["methods"][m] = {
            "final": mse(fin), "auc": mse(auc), "gap": mse(gap),
            "iter_time": at.mean() / max(rec["n_iters"], 1), "n": len(fin),
        }
        if m != "mars" and "mars" in methods:
            rec["methods"][m]["vs_mars_final"] = pair_cols(df, m, "mars", "final_ehvr", "greater")
            rec["methods"][m]["vs_mars_auc"]   = pair_cols(df, m, "mars", "auc", "greater")
    # hitting-time summaries from the pipeline (censored-included mean, reached fraction)
    for m in methods:
        sp = os.path.join(ROOT, cfg, f"stats_{m}_vs_mars_summary.json")
        if os.path.exists(sp):
            try:
                js = json.load(open(sp))
                se_blk = js.get("sample_efficiency", {})
                rec["methods"][m]["hit_mean"] = se_blk.get(
                    "hitting_time_summary_with_censoring_value", {}).get("mean")
                rec["methods"][m]["hit_reached"] = se_blk.get("reached_fraction")
            except Exception:
                pass
    per_problem[cfg] = rec

digest["per_problem"] = {
    cfg: {m: {"final": v["final"], "auc": v["auc"], "gap": v["gap"]}
          for m, v in rec["methods"].items()} for cfg, rec in per_problem.items()
}

# ------------------------------------------------------------- tab:summary --
rows, raw_ps, meta = [], [], []
for cfg, disp_main, _ in PROBLEMS:
    rec = per_problem.get(cfg)
    if not rec or "rep_ehvi" not in rec["methods"]:
        rows.append((disp_main, None)); raw_ps.append(float("nan")); meta.append(None); continue
    rm = rec["methods"]["rep_ehvi"]
    lit = {m: v for m, v in rec["methods"].items() if m not in PROPOSED}
    best_lit = max(lit, key=lambda m: lit[m]["final"][0])
    cmp_ = rm.get("vs_mars_final")
    degenerate = (rm["final"][0] == 0 and lit[best_lit]["final"][0] == 0
                  and cmp_ is not None and cmp_["delta"] == 0)
    if degenerate:
        rows.append((disp_main, "degenerate")); raw_ps.append(float("nan"))
        meta.append(None); continue
    raw_ps.append(cmp_["pt"] if cmp_ else float("nan"))
    meta.append((rm, best_lit, lit[best_lit], cmp_))
    rows.append((disp_main, True))
adj = holm(raw_ps)
wins = ties = losses = 0
lines = []
for (disp_main, ok), a, mt, p_raw in zip(rows, adj, meta, raw_ps):
    if ok == "degenerate":
        lines.append(disp_main + r" & \multicolumn{4}{c}{no method attains "
                     r"positive $\EHVR$} \\")
        continue
    if not ok:
        lines.append(f"{disp_main} & --- & --- (---) & --- & --- \\\\"); continue
    rm, bl_name, bl, cmp_ = mt
    if cmp_ is None:  # fewer than 2 paired seeds so far
        lines.append(f"{disp_main} & ${fmt_pair(rm['final'][0], rm['final'][1])}$ & "
                     f"${fmt(bl['final'][0])}$ ({SHORT.get(bl_name, DISP[bl_name])}) & --- & --- \\\\")
        ties += 1
        continue
    d = cmp_["delta"]
    if not math.isnan(a) and a < 0.05 and d > 0: wins += 1
    elif cmp_ and d < 0:
        # mirrored one-sided test for a significant loss
        p_loss = 1.0 - p_raw if not math.isnan(p_raw) else float("nan")
        losses += 1 if (not math.isnan(p_loss) and p_loss < 0.05) else 0
        ties += 0 if (not math.isnan(p_loss) and p_loss < 0.05) else 1
    else: ties += 1
    lines.append(
        f"{disp_main} & ${fmt_pair(rm['final'][0], rm['final'][1])}$ & "
        f"${fmt(bl['final'][0])}$ ({SHORT.get(bl_name, DISP[bl_name])}) & "
        f"${fmt_pair(d, cmp_['delta_se'])}$ & {fmt_p(a)} \\\\")
lines.append(r"\midrule")
lines.append(rf"Wins / ties / losses vs.\ MARS-NEI & \multicolumn{{4}}{{c}}{{{wins} / {ties} / {losses}}} \\")
write_frag("summary_main.tex", "\n".join(lines))
digest["summary"] = {"wins": wins, "ties": ties, "losses": losses,
                     "holm": {PROBLEMS[i][0]: adj[i] for i in range(len(PROBLEMS))}}

# ------------------------------------------------------------ tab:final-hv --
lines = []
for cfg, _, disp_supp in PROBLEMS:
    rec = per_problem.get(cfg)
    if not rec or "rep_ehvi" not in rec["methods"] or "mars" not in rec["methods"]:
        continue
    rm, ma = rec["methods"]["rep_ehvi"], rec["methods"]["mars"]
    c = rm.get("vs_mars_final")
    if c is None:
        lines.append(f"{disp_supp} & ${fmt_pair(rm['final'][0], rm['final'][1])}$ & "
                     f"${fmt_pair(ma['final'][0], ma['final'][1])}$ & --- / --- & --- \\\\")
        continue
    lines.append(
        f"{disp_supp} & ${fmt_pair(rm['final'][0], rm['final'][1])}$ & "
        f"${fmt_pair(ma['final'][0], ma['final'][1])}$ & "
        f"{fmt_p(c['pt'])} / {fmt_p(c['pw'])} & ${fmt(c['delta'])}$ \\\\")
write_frag("final_hv.tex", "\n".join(lines))

# ----------------------------------------------------------------- tab:auc --
lines = []
for cfg, _, disp_supp in PROBLEMS:
    rec = per_problem.get(cfg)
    if not rec or "rep_ehvi" not in rec["methods"]: continue
    rm = rec["methods"]["rep_ehvi"]
    c = rm.get("vs_mars_auc")
    if c is None:
        c = {"delta": float("nan"), "pt": float("nan"), "pw": float("nan")}
    hit = rm.get("hit_mean"); rf = rm.get("hit_reached")
    hit_s = f"{fmt(hit)} ({int(round(100*rf))}\\% hit)" if hit is not None and rf is not None else "---"
    lines.append(
        f"{disp_supp.split(' $(')[0]} & ${fmt(c['delta'])}$ ({fmt_p(c['pt'])} / {fmt_p(c['pw'])}) & "
        f"{hit_s} & ${fmt_pair(rm['gap'][0], rm['gap'][1])}$ \\\\")
write_frag("auc.tex", "\n".join(lines))

# ---------------------------------------------------- tab:full-per-method ---
blocks = []
for cfg, _, disp_supp in PROBLEMS:
    rec = per_problem.get(cfg)
    if not rec: continue
    blk = [rf"\midrule\multicolumn{{8}}{{l}}{{\textbf{{{disp_supp}}} ({rec['seeds']} seeds, {rec['n_iters']} it.)}}\\\midrule"]
    order = [m for m in DISP if m in rec["methods"]]
    for m in order:
        v = rec["methods"][m]
        if m == "mars":
            blk.append(f"{DISP[m]} & ${fmt_pair(v['final'][0], v['final'][1])}$ & "
                       f"${fmt_pair(v['auc'][0], v['auc'][1])}$ & 0 & --- & --- & "
                       f"${fmt(v['gap'][0])}$ & {fmt(v['iter_time'])} \\\\")
            continue
        c, ca = v.get("vs_mars_final"), v.get("vs_mars_auc")
        hit = v.get("hit_mean"); rf_ = v.get("hit_reached")
        hit_s = f"{hit:.1f}" if hit is not None else "---"
        d_s = f"${fmt(c['delta'])}$" if c else "---"
        p_s = f"{fmt_p(c['pt'])} / {fmt_p(c['pw'])}" if c else "--- / ---"
        blk.append(f"{DISP[m]} & ${fmt_pair(v['final'][0], v['final'][1])}$ & "
                   f"${fmt_pair(v['auc'][0], v['auc'][1])}$ & {d_s} & {p_s} & {hit_s} & "
                   f"${fmt(v['gap'][0])}$ & {fmt(v['iter_time'])} \\\\")
    blocks.append("\n".join(blk))
write_frag("per_method.tex", "\n".join(blocks[:4]))
HEADERS["per_method_b.tex"] = HEADERS["per_method.tex"]
write_frag("per_method_b.tex", "\n".join(blocks[4:8]))
HEADERS["per_method_c.tex"] = HEADERS["per_method.tex"]
write_frag("per_method_c.tex", "\n".join(blocks[8:]))

# -------------------------------------------------------------- ablations ---
abl_lines = []
def abl_row(label, cfg, variant, base="rep_ehvi"):
    df = load(cfg)
    if df is None or variant not in set(df.method) or base not in set(df.method): return
    _, fin = series(df, variant, "final_ehvr")
    m, se = mse(fin)
    c = pair_cols(df, variant, base, "final_ehvr", "less")  # H1: variant < full
    abl_lines.append(f"{label} & ${fmt_pair(m, se)}$ & ${fmt(c['delta'])}$ & {fmt_p(c['pt'])} \\\\")

dfg = load("canonical_gradmodes")
if dfg is not None and "rep_ehvi" in set(dfg.method):
    _, fin = series(dfg, "rep_ehvi", "final_ehvr"); m, se = mse(fin)
    abl_lines.append(rf"Rep-EHVI (damped CG; full) & ${fmt_pair(m, se)}$ & 0 & --- \\")
abl_row(DISP["rep_ehvi_neumann"], "canonical_gradmodes", "rep_ehvi_neumann")
abl_row(DISP["rep_ehvi_unroll"], "canonical_gradmodes", "rep_ehvi_unroll")
abl_row(r"fixed Sobol--Dirichlet directions (Toy)", "canonical_toy", "rep_ehvi_fixed")
abl_row(r"fixed Sobol--Dirichlet directions (GMM2)", "canonical_gmm2", "rep_ehvi_fixed")
abl_row(DISP["rep_ehvi_nosparse"], "canonical_components", "rep_ehvi_nosparse")
abl_row(DISP["rep_ehvi_nomerge"], "canonical_components", "rep_ehvi_nomerge")
abl_row(DISP["rep_ehvi_jointcache"], "canonical_components", "rep_ehvi_jointcache")
abl_row(DISP["rep_ehvi_L1"], "canonical_components", "rep_ehvi_L1")
write_frag("ablations.tex", "\n".join(abl_lines))

# ---------------------------------------------------------- bias-variance ---
bv_path = os.path.join(ROOT, "canonical_toy_twolevel", "bias_variance_summary.csv")
write_frag("bias_variance.tex", "")
if os.path.exists(bv_path):
    bv = pd.read_csv(bv_path)
    metric = "final_ehvr" if "final_ehvr" in set(bv.metric) else sorted(set(bv.metric))[0]
    bv = bv[bv.metric == metric]
    lines = []
    for m in ["rep_ehvi", "rep_ehvi_si", "mars", "cma_es", "nsga2"]:
        r = bv[bv.method == m]
        if not len(r): continue
        r = r.iloc[0]
        d = r.get("bias_vs_baseline"); p = r.get("paired_t_pvalue_cluster")
        d_s = "0" if m == "mars" else f"${fmt(d)}$"
        p_s = "---" if m == "mars" else fmt_p(p)
        lines.append(f"{DISP[m]} & ${fmt_pair(r.grand_mean, r.se_cluster_robust)}$ & "
                     f"${fmt(r.sd_init)}$ & ${fmt(r.sd_run)}$ & {fmt(r.init_share_icc)} & "
                     f"{d_s} & {p_s} \\\\")
    write_frag("bias_variance.tex", "\n".join(lines))
    digest["bias_variance_metric"] = metric

# ------------------------------------------------------------- run config ---
lines = []
for cfg, disp_main, _ in PROBLEMS + [("canonical_components", "Ablation: components (Toy)", ""),
                                     ("canonical_gradmodes", "Ablation: gradient modes (Toy)", ""),
                                     ("canonical_toy_twolevel", "Two-level Toy", "")]:
    p = os.path.join(ROOT, cfg, "resolved_config.json")
    if not os.path.exists(p): continue
    rc = json.load(open(p))
    if "N_INIT_SEEDS" in rc and rc.get("N_RUN_SEEDS"):
        seeds = f"{rc['N_INIT_SEEDS']}$\\times${rc['N_RUN_SEEDS']}"
        canon = r"25$\times$2$\times$30"
    else:
        seeds = str(rc.get("N_SEEDS", "?"))
        canon = r"50$\times$30"
    lines.append(f"{disp_main} & {len(rc['METHODS'])} & {seeds} & "
                 f"{rc['ITERATIONS']} & {canon} \\\\")
write_frag("runconfig.tex", "\n".join(lines))

json.dump(digest, open(os.path.join(GEN, "digest.json"), "w"), indent=1, default=float)
done = sorted(per_problem)
print("problems with data:", done)
print("fragments written to", GEN)
