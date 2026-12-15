#!/usr/bin/env python3
"""Read out the v2.9.8 pilot and the suite run of PSHI-F: PSHI-F, the coupling-robust form and
the scalar and lower-tail moment NEHVI against PSHI-J, PSHI-J-cs, the shared-draw moment NEHVI,
the path-wise EHVI with a common shock and MARS.

Reads, under ``--results``, for every problem that has them:
  pshi_<stem>/final_summary.csv                 the campaign (PSHI-J as pshi_jcvar, ergo2_mv, ...),
                                                rebuilt with build_rescored_results.py --factor-share
  het_<stem>/final_summary.csv                  where present, its rows replace the stage rows of the
                                                realized-front forms (the rule of analysis/stage3_tables.py)
  abl_pshi_common_<stem>/final_summary.csv      PSHI-J-cs (pshi_jcvar run under the common shock)
  pilot_factor_<variant>_<stem>/final_summary.csv   the pilot methods (make_factor_pilot_configs.py)

and reports, on the four yardsticks (path-wise CVaR under independent draws, under the
common shock and under the shared-factor model, and the union-MVaR hypervolume): the seed
means per problem, the relative gap of each pilot method to the better of PSHI-J and
PSHI-J-cs, paired comparisons (two-sided Wilcoxon per problem, paired by seed, Holm across
the problems of one comparison, 5%), and the verdict of the rules fixed before the run
(docstring of make_factor_pilot_configs.py). R1 to R3 are read on the eight ablation
problems, R4 on every problem on which PSHI-F at share 0.5 ran. Every number is printed
with the count it rests on; nothing is estimated.

    python scripts/report_factor_pilot.py --results <results_dir> [--share 0.5] [--tex pilot.tex]
"""
import argparse
import glob
import os

import numpy as np
import pandas as pd
from scipy import stats

YARDS = {"indep": "final_ehvr_realized_cvar", "common": "final_ehvr_realized_cvar_common",
         "factor": "final_ehvr_realized_cvar_factor", "union": "final_ehvr_union_mvar_hv"}
PILOT = {"f025": ("pshi_jcvar_factor", "PSHI-F (0.25)"), "f050": ("pshi_jcvar_factor", "PSHI-F (0.5)"),
         "f075": ("pshi_jcvar_factor", "PSHI-F (0.75)"), "robust": ("pshi_jcvar_robust", "PSHI-J robust"),
         "mvscalar": ("ergo2_mv_scalar", "scalar-shock moment NEHVI"), "mvtail": ("ergo2_mv_tail", "lower-tail moment NEHVI")}
LABEL = {"pshi_jcvar": "PSHI-J", "pshi_jcvar_cs": "PSHI-J-cs", "ergo2_mv": "shared-draw moment NEHVI",
         "path_ehvi_cs": "path-wise EHVI, common shock", "mars": "MARS",
         **{f"pilot_{k}": v[1] for k, v in PILOT.items()}}
ABLATION = ("toy", "gmm2", "gmm2_noise4x", "gmm3", "dtlz4", "penicillin", "bc", "gmm4")   # R1 to R3
REALIZED = ("pshi_jcvar", "pshi_jvar", "pshi_cvar", "pshi_mvar", "pshi_e", "path_ehvi")    # replaced by het_<stem>
RULE_TOL = 0.02      # R1, R4: within 2% of the better of PSHI-J and PSHI-J-cs
RULE_MIN = 6         # R1, R2: on at least six of the eight problems
SUITE_SHARE = 0.75   # R4: on at least three quarters of the problems


def holm(p):
    p = np.asarray(p, float); o = np.argsort(p); m = len(p); adj = np.empty(m); run = 0.0
    for j, i in enumerate(o):
        run = max(run, (m - j) * p[i]); adj[i] = min(1.0, run)
    return adj


def load(results: str):
    """{stem: DataFrame of final_summary rows, methods renamed to the labels' keys}."""
    data = {}
    for main_f in sorted(glob.glob(os.path.join(results, "pshi_*", "final_summary.csv"))):
        stem = os.path.basename(os.path.dirname(main_f))[len("pshi_"):]
        main = pd.read_csv(main_f)
        het = os.path.join(results, f"het_{stem}", "final_summary.csv")
        if os.path.isfile(het):
            h = pd.read_csv(het); h = h[h.method.isin(REALIZED)].drop_duplicates(["method", "seed"])
            main = pd.concat([main[~main.method.isin(set(h.method))], h], ignore_index=True)
        frames = [main]
        cs = os.path.join(results, f"abl_pshi_common_{stem}", "final_summary.csv")
        if os.path.isfile(cs):
            c = pd.read_csv(cs); frames.append(c[c.method == "pshi_jcvar"].assign(method="pshi_jcvar_cs"))
        found = False
        for key, (method, _) in PILOT.items():
            f = os.path.join(results, f"pilot_factor_{key}_{stem}", "final_summary.csv")
            if os.path.isfile(f):
                p = pd.read_csv(f); frames.append(p[p.method == method].assign(method=f"pilot_{key}")); found = True
        if found:
            data[stem] = pd.concat(frames, ignore_index=True)
    return data


def paired(data, a, b, col):
    """Per-problem paired comparison of method a with method b on column col."""
    rows = []
    for stem, d in data.items():
        if a not in set(d.method) or b not in set(d.method) or col not in d: continue
        A = d[d.method == a].set_index("seed")[col]; B = d[d.method == b].set_index("seed")[col]
        i = A.index.intersection(B.index); A, B = A.loc[i].astype(float), B.loc[i].astype(float)
        if len(A) < 3 or A.isna().all() or B.isna().all() or (np.all(A == 0) and np.all(B == 0)): continue
        x = (A - B).dropna().values
        p = stats.wilcoxon(x).pvalue if np.any(x != 0) else 1.0
        rows.append(dict(problem=stem, n_seeds=len(x), better=bool(x.mean() > 0), p=p,
                         rel=100 * x.mean() / max(abs(B.mean()), 1e-12)))
    if rows:
        for r, q in zip(rows, holm([r["p"] for r in rows])): r["q"] = q
    return rows


def summarize(rows):
    return dict(n=len(rows), better=sum(r["better"] for r in rows),
                holm_plus=sum(r["better"] and r["q"] < .05 for r in rows),
                holm_minus=sum((not r["better"]) and r["q"] < .05 for r in rows),
                median_rel=float(np.median([r["rel"] for r in rows])) if rows else float("nan"))


def majority_with_more_wins(s):
    return s["n"] > 0 and s["better"] > s["n"] / 2 and s["holm_plus"] > s["holm_minus"]


def within_tolerance(d, method):
    """True when the seed mean of `method` is within RULE_TOL of the better of PSHI-J and
    PSHI-J-cs on the independent, common and factor yardsticks (R1, R4)."""
    for y in ("indep", "common", "factor"):
        col = YARDS[y]
        if col not in d: return False
        means = d.groupby("method")[col].mean()
        best = max(means.get("pshi_jcvar", -np.inf), means.get("pshi_jcvar_cs", -np.inf))
        if not np.isfinite(best) or not np.isfinite(means.get(method, np.nan)): return False
        if best > 0 and means[method] < (1 - RULE_TOL) * best: return False
    return True


def comparisons_table(data, pairs, tag):
    S = []
    for m, b in pairs:
        for y, col in YARDS.items():
            s = summarize(paired(data, m, b, col))
            if s["n"]:
                S.append(dict(set=tag, method=LABEL[m], against=LABEL[b], yardstick=y, **s))
    return pd.DataFrame(S)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--results", required=True)
    ap.add_argument("--share", type=float, default=0.5, help="the pilot share of the factor yardstick (for the labels)")
    ap.add_argument("--tex", default="")
    ap.add_argument("--json", default="", help="write the verdicts and the counts they rest on to this file")
    a = ap.parse_args()
    data = load(a.results)
    if not data:
        raise SystemExit(f"no pilot_factor_*/final_summary.csv next to a pshi_*/final_summary.csv under {a.results}")
    pd.set_option("display.width", 220)
    pilot = {k: d for k, d in data.items() if k in ABLATION}
    suite = {k: d for k, d in data.items() if "pilot_f050" in set(d.method)}
    print(f"{len(data)} problems with pilot runs; the pilot's eight: {', '.join(sorted(pilot)) or 'none'}; "
          f"PSHI-F (0.5) on {len(suite)}")
    missing_factor = [k for k, d in data.items() if YARDS["factor"] not in d or d[YARDS["factor"]].isna().all()]
    if missing_factor:
        print(f"factor yardstick missing on: {', '.join(missing_factor)} (run build_rescored_results.py --factor-share {a.share} first)")
    no_cs = [k for k, d in data.items() if "pshi_jcvar_cs" not in set(d.method)]
    if no_cs:
        print(f"no PSHI-J-cs rows (abl_pshi_common_<stem>) on: {', '.join(no_cs)}")

    # seed means per problem and method, per yardstick (the pilot's problems)
    print(f"\n=== seed means on the pilot's problems (the factor yardstick is at share {a.share}) ===")
    for y, col in YARDS.items():
        tab = {stem: d.groupby("method")[col].mean() for stem, d in pilot.items() if col in d}
        if not tab: continue
        T = pd.DataFrame(tab).rename(index=LABEL)
        T = T.loc[[m for m in LABEL.values() if m in T.index]]
        print(f"\n[{y}]"); print(T.round(4).to_string())

    # the gap to the better of PSHI-J and PSHI-J-cs, per pilot method and yardstick
    print("\n=== relative gap to the better of PSHI-J and PSHI-J-cs (%, per problem; negative = behind) ===")
    gaps = {}
    for key in PILOT:
        m = f"pilot_{key}"
        for y, col in YARDS.items():
            for stem, d in data.items():
                if m not in set(d.method) or col not in d: continue
                means = d.groupby("method")[col].mean()
                best = max(means.get("pshi_jcvar", -np.inf), means.get("pshi_jcvar_cs", -np.inf))
                if not np.isfinite(best) or best == 0 or not np.isfinite(means.get(m, np.nan)): continue
                gaps[(LABEL[m], y, stem)] = 100 * (means[m] - best) / abs(best)
    if gaps:
        G = pd.Series(gaps).unstack(level=2)
        print(G.round(1).to_string())

    # paired comparisons: the pilot on its eight problems, PSHI-F (0.5) on the suite
    print("\n=== paired comparisons: better/n (Holm +/-), median relative difference % ===")
    pilot_pairs = [(f"pilot_{k}", b) for k in PILOT for b in ("pshi_jcvar", "pshi_jcvar_cs", "ergo2_mv", "mars")]
    pilot_pairs += [("pilot_mvtail", "pilot_mvscalar"), ("pilot_robust", "pilot_f050"), ("pilot_f050", "pilot_f025"),
                    ("pilot_f050", "pilot_f075")]
    suite_pairs = [("pilot_f050", b) for b in ("pshi_jcvar", "pshi_jcvar_cs", "ergo2_mv", "path_ehvi_cs", "mars")]
    S = pd.concat([comparisons_table(pilot, pilot_pairs, "pilot"), comparisons_table(suite, suite_pairs, "suite")],
                  ignore_index=True)
    if not S.empty:
        print(S.round(1).to_string(index=False))

    # the rules
    print("\n=== rules fixed before the run ===")
    # R1 (the pilot's eight problems)
    ok1 = [stem for stem, d in pilot.items() if "pilot_f050" in set(d.method) and within_tolerance(d, "pilot_f050")]
    n1 = sum("pilot_f050" in set(d.method) for d in pilot.values())
    s_cs = summarize(paired(pilot, "pilot_f050", "ergo2_mv", YARDS["common"]))
    r1a, r1b = len(ok1) >= RULE_MIN, majority_with_more_wins(s_cs)
    verdict = {"R1": dict(within=len(ok1), of=n1, within_problems=sorted(ok1), vs_sharedraw_common=s_cs, met=bool(r1a and r1b))}
    print(f"R1  PSHI-F (0.5) within {100 * RULE_TOL:.0f}% of the better of PSHI-J and PSHI-J-cs on every yardstick: "
          f"{len(ok1)}/{n1} problems ({', '.join(ok1) or 'none'}) -> {'met' if r1a else 'not met'} (needs {RULE_MIN})")
    print(f"    ahead of the shared-draw moment NEHVI under the common shock: {s_cs['better']}/{s_cs['n']} "
          f"(Holm {s_cs['holm_plus']}/{s_cs['holm_minus']}) -> {'met' if r1b else 'not met'}")
    print(f"    R1 {'MET: PSHI-F (0.5) is the recommended default form' if r1a and r1b else 'NOT MET: PSHI-J and PSHI-J-cs stay the two reported forms'}")
    # R2
    not_worst = {y: 0 for y in YARDS}; counted = {y: 0 for y in YARDS}
    for stem, d in pilot.items():
        if "pilot_robust" not in set(d.method): continue
        for y, col in YARDS.items():
            if col not in d: continue
            means = d.groupby("method")[col].mean()
            trio = {m: means.get(m, np.nan) for m in ("pshi_jcvar", "pshi_jcvar_cs", "pilot_f050")}
            if any(not np.isfinite(v) for v in trio.values()) or not np.isfinite(means.get("pilot_robust", np.nan)): continue
            counted[y] += 1
            if means["pilot_robust"] >= min(trio.values()): not_worst[y] += 1
    r2 = all(not_worst[y] >= RULE_MIN for y in YARDS if counted[y]) and any(counted.values())
    verdict["R2"] = dict(not_worst={y: [not_worst[y], counted[y]] for y in YARDS}, met=bool(r2))
    print("R2  robust form not the worst of the three PSHI forms: " + ", ".join(f"{y} {not_worst[y]}/{counted[y]}" for y in YARDS)
          + f" -> {'MET: admissible' if r2 else 'NOT MET'}")
    # R3
    s_tail = summarize(paired(pilot, "pilot_mvtail", "ergo2_mv", YARDS["common"]))
    s_ctrl = summarize(paired(pilot, "pilot_mvtail", "pilot_mvscalar", YARDS["common"]))
    r3 = majority_with_more_wins(s_tail)
    verdict["R3"] = dict(vs_sharedraw_common=s_tail, control=s_ctrl, met=bool(r3))
    print(f"R3  lower-tail moment NEHVI ahead of the shared-draw form under the common shock: {s_tail['better']}/{s_tail['n']} "
          f"(Holm {s_tail['holm_plus']}/{s_tail['holm_minus']}) -> {'MET: it replaces the symmetric form as the strongest comparator' if r3 else 'NOT MET'}")
    print(f"    control, against the scalar symmetric form: {s_ctrl['better']}/{s_ctrl['n']} (Holm {s_ctrl['holm_plus']}/{s_ctrl['holm_minus']})")
    # R4 (the suite)
    if suite:
        ok4 = [stem for stem, d in suite.items() if within_tolerance(d, "pilot_f050")]
        s4 = summarize(paired(suite, "pilot_f050", "ergo2_mv", YARDS["common"]))
        r4a, r4b = len(ok4) >= SUITE_SHARE * len(suite), majority_with_more_wins(s4)
        verdict["R4"] = dict(within=len(ok4), of=len(suite), vs_sharedraw_common=s4, met=bool(r4a and r4b))
        print(f"R4  PSHI-F (0.5) within {100 * RULE_TOL:.0f}% of the better of PSHI-J and PSHI-J-cs on every yardstick: "
              f"{len(ok4)}/{len(suite)} problems -> {'met' if r4a else 'not met'} (needs three quarters)")
        print(f"    ahead of the shared-draw moment NEHVI under the common shock: {s4['better']}/{s4['n']} "
              f"(Holm {s4['holm_plus']}/{s4['holm_minus']}) -> {'met' if r4b else 'not met'}")
        print(f"    R4 {'MET: PSHI-F (0.5) is the recommended form when the coupling is not known' if r4a and r4b else 'NOT MET: PSHI-J and PSHI-J-cs stay the two recommended forms, PSHI-F is reported beside them'}")

    if a.json:
        import json
        suite_pairs_out = {f"{r.against}|{r.yardstick}": dict(n=int(r.n), better=int(r.better), holm_plus=int(r.holm_plus), holm_minus=int(r.holm_minus), median=round(float(r.median_rel), 1))
                           for _, r in S[S["set"] == "suite"].iterrows()} if not S.empty else {}
        json.dump(dict(rules=verdict, suite=suite_pairs_out, problems=len(data), suite_problems=len(suite)), open(a.json, "w"), indent=1, default=float)
        print(f"verdicts written to {a.json}")
    if a.tex and not S.empty:
        with open(a.tex, "w") as fh:
            fh.write("% v2.9.8 pilot and suite: better/n (Holm +/-), median relative difference; generated by report_factor_pilot.py\n")
            fh.write("\\begin{tabular}{llllrrr}\n\\toprule\nset & method & against & yardstick & better & Holm $+/-$ & median \\\\\n\\midrule\n")
            for _, r in S.iterrows():
                fh.write(f"{r['set']} & {r.method} & {r.against} & {r.yardstick} & {int(r.better)}/{int(r.n)} & "
                         f"{int(r.holm_plus)}/{int(r.holm_minus)} & ${r.median_rel:+.1f}\\%$ \\\\\n")
            fh.write("\\bottomrule\n\\end{tabular}\n")
        print(f"\nLaTeX table written to {a.tex}")


if __name__ == "__main__":
    main()
