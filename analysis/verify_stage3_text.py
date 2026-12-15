#!/usr/bin/env python3
"""Check the numbers quoted in the paper (experiments, discussion, conclusion, abstract) and in the
supplement's results prose against the outputs of the analysis scripts of the complete campaign
(31 October 2026, union-MVaR column on the v2.9.8 evaluator) and of the PSHI-F runs (2 November 2026).

    python verify_stage3_text.py --numbers <out>/text_numbers.json --now <out_now>/text_numbers_now.json \
        --means <out>/problem_method_means.csv --premium <out_prem>/premium_vs_rival.json \
        --draws-tex <out>/draws_check.tex --results <results>/output \
        --paper paper_pshi.tex --supplement supplement_pshi.tex [--factor-json <out>/factor_verdicts.json] \
        [--results-prefactor <results before the factor re-score>/output]

text_numbers.json is written by stage3_tables.py, text_numbers_now.json by report_now_v298.py --complete,
premium_vs_rival.json by premium_vs_rival.py, draws_check.tex by report_draws_check.py and factor_verdicts.json by
report_factor_pilot.py --json (the PSHI-F runs of 2 November 2026, read by stage3_tables.py too); --results (the
per-seed summaries) serves the few checks that no script summarizes (WeldedBeam, the clamp check of the
published RMOBO-IU). Each check names the claim, tests the value the results give and the string the text
must contain, and prints PASS or FAIL; the exit status is the number of failures. The fragments quote the
wording of 9 December 2026 (version v69 of the paper, with the comparison of the main methods in Tables 3
and 4 and Figure 1); after a prose edit, refresh
them before trusting a FAIL. With --results-prefactor the script also checks that the factor re-score changed
no other column of the re-scored summaries (95 checks in all).
"""
import argparse, glob, json, os, re, sys
import numpy as np, pandas as pd
from scipy import stats

ap = argparse.ArgumentParser()
ap.add_argument("--numbers", required=True); ap.add_argument("--now", required=True); ap.add_argument("--means", required=True)
ap.add_argument("--premium", required=True); ap.add_argument("--draws-tex", required=True); ap.add_argument("--results", required=True)
ap.add_argument("--paper", required=True); ap.add_argument("--supplement", required=True)
ap.add_argument("--factor-json", default="", help="the verdicts written by report_factor_pilot.py --json (cross-check of the rules)")
ap.add_argument("--results-prefactor", default="", help="the results directory before the factor re-score (checks that the re-score changed no other column)")
a = ap.parse_args()
N = json.load(open(a.numbers)); W = json.load(open(a.now)); PR = json.load(open(a.premium))
MEANS = pd.read_csv(a.means).set_index(["problem", "method"])
P = open(a.paper).read(); Q = open(a.supplement).read()
fails = 0


def check(name, cond):
    global fails
    print(("PASS " if cond else "FAIL ") + name)
    fails += (not cond)


def t(r):
    """better, n, Holm wins, Holm losses of a summary dict"""
    return (int(r["better"]), int(r["n"]), int(r["holm_plus"]), int(r["holm_minus"]))


def pos(y, m):
    """position of method m in the field under yardstick y (1 = best)"""
    return N["field_order"][y].index(m) + 1


RF, R10 = N["ranks_field"], N["ranks10"]
LOW = ["toy", "gmm3", "gmm3_a08", "gmm3_a07", "gmm4", "gmm4_a08"]
RISK_AVERSE = ["pshi_jcvar", "pshi_cvar", "pshi_jvar", "pshi_mvar", "pshi_union", "mars", "mars_ts", "mars_ts_path", "mars_ucb", "mars_ucb_chv",
               "mars_multi", "mars_multi_norm", "mars_hv_multi", "worstcase_nehvi", "ivar_nehvi", "bbox_inatsu", "bbox_inatsu_mm"]
EXPECTATION = ["pshi_e", "expectation_nehvi", "qnehvi_nominal", "path_ehvi", "path_ehvi_cs", "rmobo_iu_al", "rmobo_iu", "ergo2_mv"]
PSHI = ["pshi_jcvar", "pshi_cvar", "pshi_jvar", "pshi_mvar", "pshi_union", "pshi_e"]

# ================================================================ the paper
# --- protocol and evaluation
check("40 methods, 54 problems, 38,840 runs", N["methods"] == 40 and N["distinct"] == 54 and N["runs"] == 38840
      and "comprise $40$ methods and $54$ distinct problems, i.e., $38{,}840$ runs" in P)
D = open(a.draws_tex).read()
row = {l.split("&")[0].strip(): [c.strip() for c in l.split("&")] for l in D.split("\n") if l.count("&") >= 6 and not l.strip().startswith(("&", "yardstick"))}
check("draw check: 3 of 360 orders flip on the independent CVaR, 4 of 72 verdicts change (68 kept)",
      row["indep"][3] == "3/360" and row["indep"][6].startswith("4/72") and "only $3$ of the $360$ pairwise orders of the ten main methods changed" in P and ("$4$ of the verdicts per problem at $5\\%$" in Q))
check("draw check: union 14 of 360 flip, means move by up to 17%",
      row["union"][3] == "14/360" and round(float(row["union"][4])) == 17 and ("$14$, its means, however, diminishing by as much as $17\\%$" in Q))
# --- finding 1
ahead = N["field_order"]["cvar"][:pos("cvar", "pshi_jcvar") - 1]
check("six methods ahead of PSHI-J under independent draws, all optimizing an expectation, led by qNEHVI",
      len(ahead) == 6 and set(ahead) <= set(EXPECTATION) and ahead[0] == "qnehvi_nominal" and RF["cvar"]["qnehvi_nominal"] == 9.7 and RF["cvar"]["pshi_jcvar"] == 13.3
      and ("the six methods that are ranked above \\PSHI-J all optimize an expectation, and nominal qNEHVI obtains the best rank" in P and "robust & \\PSHI-J & 13.3 & 16.2 & 12.7" in P and "nominal qNEHVI & \\textbf{9.7} & 15.7" in P))
check("PSHI-J best-ranked risk-averse method under independent draws",
      RF["cvar"]["pshi_jcvar"] == min(RF["cvar"][m] for m in RISK_AVERSE) and "Among the risk-averse methods, \\PSHI-J has the best rank" in P)
check("indep ranks PSHI-CVaR 14.6, ivar 14.9, MARS 17.6, worst-case 19.7",
      (RF["cvar"]["pshi_cvar"], RF["cvar"]["ivar_nehvi"], RF["cvar"]["mars"], RF["cvar"]["worstcase_nehvi"]) == (14.6, 14.9, 17.6, 19.7)
      and ("Among the risk-averse methods, \\PSHI-J has the best rank" in P and "\\PSHI-CVaR & 14.6 &" in P and "independent-VaR NEHVI & 14.9 &" in P and "\\MARS & 17.6 &" in P and "worst-case NEHVI & 19.7 &" in P))
check("common shock: path-wise EHVI cs first 7.0, shared-draw second 9.0, qNEHVI seventh 15.7, PSHI-E eighteenth 19.2, PSHI-J tenth 16.2",
      N["field_order"]["cvar_c"][:2] == ["path_ehvi_cs", "ergo2_mv"] and (RF["cvar_c"]["path_ehvi_cs"], RF["cvar_c"]["ergo2_mv"]) == (7.0, 9.0)
      and pos("cvar_c", "qnehvi_nominal") == 7 and RF["cvar_c"]["qnehvi_nominal"] == 15.7 and pos("cvar_c", "pshi_e") == 18 and RF["cvar_c"]["pshi_e"] == 19.2
      and pos("cvar_c", "pshi_jcvar") == 10 and RF["cvar_c"]["pshi_jcvar"] == 16.2
      and ("in this setting the two stochastic references that share the draw obtain the best ranks, while nominal qNEHVI and \\PSHI-E are ranked much lower and \\PSHI-J is in tenth place" in P and "path-wise EHVI, common shock & 12.2 & \\textbf{7.0}" in P and "shared-draw moment NEHVI & 11.3 & 9.0" in P and "\\PSHI-E & 11.1 & 19.2" in P))
check("independent-VaR NEHVI (14.8) best-ranked method of the robust comparison under the common shock",
      RF["cvar_c"]["ivar_nehvi"] == 14.8 == min(RF["cvar_c"][m] for m in RISK_AVERSE) and "independent-VaR NEHVI & 14.9 & 14.8 &" in P)
lead_u = ["ergo2_mv", "ivar_nehvi", "ergo2_ehvi", "expectation_nehvi"]           # moment and value-at-risk NEHVI forms
check("union: the moment and value-at-risk NEHVI forms lead, the shared-draw NEHVI first (10.1)",
      N["field_order"]["union"][:4] == lead_u and RF["union"]["ergo2_mv"] == 10.1
      and ("the best ranks are obtained by the moment and value-at-risk forms of NEHVI" in P and "\\textbf{10.1} & 11.2 & 117" in P))
CD = N["nemenyi_cd_field"]
check("Friedman p < 1e-75, CD 9.6 (9.7 for the factor and union columns) on 44 to 45 problems",
      max(N["friedman_field"].values()) < 1e-75 and CD["cvar"] == CD["cvar_c"] == 9.6 and CD["union"] == CD["cvar_f"] == 9.7
      and sorted(set(N["ranks_field_problems"].values())) == [44, 45] and "The Friedman test rejects equal ranks for every yardstick ($p<10^{-75}$), but with $40$ methods the Nemenyi critical difference is as large as $9.6$ (Figure~\\ref{fig:main}a), so that under the common shock" in P
      and "In all columns, the Friedman test gives $p<10^{-75}$, and the Nemenyi critical difference is $9.6$ ($9.7$ for the factor and union columns)" in P)
FR0 = pd.read_csv(os.path.join(os.path.dirname(a.means), "field_ranks.csv")).set_index("method")["cvar_c"]
gap = lambda m1, m2: round(float(FR0[m1] - FR0[m2]), 1)
check("common shock: leaders separated from MARS (11.9, 9.8), not from PSHI-J (9.2, 7.2), unrounded ranks",
      (gap("mars", "path_ehvi_cs"), gap("mars", "ergo2_mv")) == (11.9, 9.8) and (gap("pshi_jcvar", "path_ehvi_cs"), gap("pshi_jcvar", "ergo2_mv")) == (9.2, 7.2)
      and min(11.87, 9.82) > CD["cvar_c"] > max(9.2, 7.16) and "separated from \\MARS\\ (by $11.9$ and $9.8$ on the unrounded ranks), but not from \\PSHI-J ($9.2$ and $7.2$)" in P)
o10c = sorted(R10["cvar_c"], key=R10["cvar_c"].get); o10i = sorted(R10["cvar"], key=R10["cvar"].get)
check("among ten: PSHI-J second under the common shock (4.3, behind expectation NEHVI 4.0), third under independent draws (4.6), CD 2.0",
      o10c[:2] == ["expectation_nehvi", "pshi_jcvar"] and (R10["cvar_c"]["pshi_jcvar"], R10["cvar_c"]["expectation_nehvi"]) == (4.3, 4.0)
      and o10i.index("pshi_jcvar") == 2 and R10["cvar"]["pshi_jcvar"] == 4.6 and round(N["nemenyi_cd10"]["cvar_c"], 1) == 2.0
      and "moves from the third to the second place among the ten methods of the second campaign (Table~\\extref{S-tab:ranks10}, critical difference $2.0$)" in P)
check("same winner of the field on 16 of 44, Kendall 0.72", N["same_winner_field"] == [16, 44] and N["kendall_median_field"] == 0.72
      and "the path-wise CVaR and the union yardstick have the same winner on $16$ of the $44$ problems, with a median Kendall $\\tau$ of $0.72$" in P)
# --- finding 2
V = N["vsJ"]
check("path-wise EHVI cs vs PSHI-J: common 33/44 (27/7) +3.4, indep 19/44 (12/10) -0.3, union 25/42 (11/9) +0.4",
      t(V["path_ehvi_cs|cvar_c"]) == (33, 44, 27, 7) and round(V["path_ehvi_cs|cvar_c"]["median"], 1) == 3.4
      and t(V["path_ehvi_cs|cvar"]) == (19, 44, 12, 10) and round(V["path_ehvi_cs|cvar"]["median"], 1) == -0.3
      and t(V["path_ehvi_cs|union"]) == (25, 42, 11, 9) and round(V["path_ehvi_cs|union"]["median"], 1) == 0.4
      and "each of the two methods performs better than \\PSHI-J on $33$ of the $44$ problems, with many more significant wins than losses" in P)
check("minutes: path-wise EHVI cs 10, PSHI-J 26, shared-draw 117, MARS 137",
      (N["minutes"]["path_ehvi_cs"], N["minutes"]["pshi_jcvar"], N["minutes"]["ergo2_mv"], N["minutes"]["mars"]) == (10, 26, 117, 137)
      and ("& 16.7 & 11.4 & 10 \\\\" in P and "& 19.7 & 14.3 & 26 \\\\" in P) and "\\textbf{10.1} & 11.2 & 117 \\\\" in P and "compared with $137$ minutes for \\MARS" in P)
check("shared-draw vs PSHI-J: common 33/44 (26/6) +3.5, union 31/44 (14/6) +3.3, indep 26/44 (12/8) +0.3",
      t(V["ergo2_mv|cvar_c"]) == (33, 44, 26, 6) and round(V["ergo2_mv|cvar_c"]["median"], 1) == 3.5
      and t(V["ergo2_mv|union"]) == (31, 44, 14, 6) and round(V["ergo2_mv|union"]["median"], 1) == 3.3
      and t(V["ergo2_mv|cvar"]) == (26, 44, 12, 8) and round(V["ergo2_mv|cvar"]["median"], 1) == 0.3
      and "Under independent draws the EHVI and \\PSHI-J are level and the moment NEHVI is slightly ahead, and on the union yardstick the moment NEHVI is ahead while the EHVI is again level" in P)
NV, VM = W["new_vs_mars"], W["vs_mars"]
check("both beat MARS on 37 of 43 under the common shock (24/3 and 23/1)",
      t(NV["path_ehvi_cs"]["cvar_c"]) == (37, 43, 24, 3) and t(VM["ergo2_mv"]["cvar_c"]) == (37, 43, 23, 1)
      and "Both methods are also better than \\MARS\\ under the common shock, on $37$ of the $43$ problems" in P)
PS = W["pathcs_vs_sharedraw"]
check("common-shock EHVI beats shared-draw 29/43 (14/3) +1.2, all six r<M (numbers only)",
      t(PS["all"]) == (29, 43, 14, 3) and PS["all"]["median"] == 1.2 and PS["low"]["better"] == PS["low"]["n"] == 6)
# --- finding 3
CV = N["common_variant"]; ABL5 = ["toy", "gmm3", "gmm4", "gmm2", "gmm2_noise4x"]
g = [CV[f"{k}|pshi_jcvar"]["cvar_c"] for k in ABL5]; l3 = [CV[f"{k}|pshi_jcvar"]["cvar_c"] for k in ["dtlz4", "penicillin", "bc"]]
li = [CV[f"{k}|pshi_jcvar"]["cvar"] for k in ABL5]
check("ablation: cs gains 19 to 120% on five problems (20/20 each), within 2.6% on three; loses 4 to 30% under independent draws",
      round(min(r["rel"] for r in g)) == 19 and round(max(r["rel"] for r in g)) == 120 and all(r["won"] == 20 for r in g)
      and max(abs(r["rel"]) for r in l3) <= 2.65 and round(-max(r["rel"] for r in li)) == 4 and round(-min(r["rel"] for r in li)) == 30
      and "this form is better than the main method by $19$ to $120\\%$ on ToyRobust and on the four GMM problems, and this holds on all $20$ seeds of each of these problems" in P
      and "whereas on the other three problems the two forms differ by at most $2.6\\%$" in P and "\\PSHIJcs\\ is $4$ to $30\\%$ worse than the main method on the same five problems" in P)
CS = N["cs_suite"]["pairs"]
check("rule: both conditions hold; cs vs independent form 35/52 (21/3) +0.9; vs shared-draw 24/44 (17/13) +0.6, p=0.65, r<M +42",
      N["cs_suite"]["rule"] == {"recommended_for_shared_noise": True, "replaces_main_method": True}
      and t(CS["pshi_jcvar|cvar_c|all"]) == (35, 52, 21, 3) and CS["pshi_jcvar|cvar_c|all"]["median"] == 0.9
      and t(CS["ergo2_mv|cvar_c|all"]) == (24, 44, 17, 13) and CS["ergo2_mv|cvar_c|all"]["median"] == 0.6 and round(CS["ergo2_mv|cvar_c|all"]["sign_p"], 2) == 0.65
      and round(CS["ergo2_mv|cvar_c|low"]["median"]) == 42 and CS["ergo2_mv|cvar_c|low"]["better"] == 6
      and "Both conditions were found to hold" in P and "\\PSHI-J & 9/53 (1/26), $-3.0\\%$ & 35/52 (21/3), $+0.9\\%$ &" in P
      and ("12/44 (7/29), $-4.9\\%$ & 24/44 (17/13), $+0.6\\%$" in P and "although the second one only narrowly (Table~\\ref{tab:pairs}, sign test $p=0.65$)" in P and "6/6 (5/0), $+42.2\\%$" in P))
R33 = N["cs_suite"]["rank33"]
check("cs inserted: fourth (11.8), second where r<M (2.3), 23rd under independent draws; beats MARS 28/44 (24/10) at 17 minutes",
      (R33["cvar_c"]["position"], R33["cvar_c"]["cs"]) == (4, 11.8) and (N["cs_suite"]["rank33_regime"]["cvar_c|low"]["position"], N["cs_suite"]["rank33_regime"]["cvar_c|low"]["cs"]) == (2, 2.3)
      and R33["cvar"]["position"] == 23 and t(CS["mars|cvar_c|all"]) == (28, 44, 24, 10) and round(N["cs_suite"]["minutes"]) in (16, 17)
      and set(N["cs_suite"]["order33_common"][:3]) <= set(EXPECTATION)
      and ("it is ranked fourth under the common shock, behind three stochastic-optimization references, and second on the problems with $r<M$" in P and "\\PSHIJcs & 20.8 & 11.8 & 18.0 & 20.8 & 21.0 & 22.6 & 19.1 & 17 \\\\" in P and "($2.3$ among $41$" in P and "18/44 (10/17), $-0.7\\%$ & 28/44 (24/10), $+2.3\\%$" in P)
      and "and its rank is twenty-third" in P
      and "Against \\MARS\\ it is better on $28$ of the $44$ problems under the common shock (Table~\\ref{tab:pairs})" in P)
CP = W["cs_pairs"]
check("cs vs path-wise EHVI cs: 19/44 (9/13) -0.2; cs loses indep to the independent form 44 of 53 (26 losses) -3.0",
      t(CP["path_ehvi_cs|cvar_c"]["all"]) == (19, 44, 9, 13) and CP["path_ehvi_cs|cvar_c"]["all"]["median"] == -0.2
      and CS["pshi_jcvar|cvar|all"]["n"] - CS["pshi_jcvar|cvar|all"]["better"] == 44 and CS["pshi_jcvar|cvar|all"]["n"] == 53
      and CS["pshi_jcvar|cvar|all"]["holm_minus"] == 26 and CS["pshi_jcvar|cvar|all"]["median"] == -3.0
      and round(float(stats.binomtest(19, 44).pvalue), 2) == 0.45
      and ("is ranked ahead of \\PSHIJcs, and that it is also slightly better in the pairwise comparison, although this difference is not significant (sign test $p=0.45$)" in P and "12/44 (6/26), $-5.0\\%$ & 19/44 (9/13), $-0.2\\%$" in P)
      and ("is worse than that of the independent form on $44$ of the $53$ problems" in P and "\\PSHI-J & 9/53 (1/26), $-3.0\\%$" in P))
# --- finding 4
ST, PA = N["standing"], N["pairs"]
check("standing improves on 31/51 (p=0.16) against qNEHVI and 37/52 (p=0.003) against PSHI-E",
      (ST["q"]["up"], ST["q"]["n"], round(ST["q"]["sign_p"], 2)) == (31, 51, 0.16) and (ST["e"]["up"], ST["e"]["n"], round(ST["e"]["sign_p"], 3)) == (37, 52, 0.003)
      and "improves against nominal qNEHVI on $31$ of the $51$ problems (sign test $p=0.16$) and against \\PSHI-E on $37$ of the $52$ problems ($p=0.003$" in P)
check("wins and losses against PSHI-E 8/20 -> 13/8; against qNEHVI 7/16 -> 10/16",
      t(PA["J_vs_e"]["cvar"])[2:] == (8, 20) and t(PA["J_vs_e"]["cvar_c"])[2:] == (13, 8) and t(PA["J_vs_q"]["cvar"])[2:] == (7, 16) and t(PA["J_vs_q"]["cvar_c"])[2:] == (10, 16)
      and ("16/53 (8/20), $-1.0\\%$ & 28/52 (13/8), $+0.4\\%$" in P and "16/54 (7/16), $-2.1\\%$ & 26/52 (10/16), $+0.1\\%$" in P))
others = ["pshi_cvar", "pshi_jvar", "pshi_mvar", "pshi_union", "mars", "worstcase_nehvi"]
check("prediction met only by PSHI-J: the other robust forms stay behind nominal qNEHVI among ten; PSHI-J better than PSHI-E on 28 of 52",
      all(R10["cvar_c"][m] > R10["cvar_c"]["qnehvi_nominal"] for m in others) and R10["cvar_c"]["pshi_jcvar"] < R10["cvar_c"]["qnehvi_nominal"]
      and (PA["J_vs_e"]["cvar_c"]["better"], PA["J_vs_e"]["cvar_c"]["n"]) == (28, 52)
      and "This prediction is only satisfied by \\PSHI-J, in terms of rank against these two references and, to a lesser extent, against \\PSHI-E in the pairwise comparison, where it is better on $28$ of the $52$ problems" in P)
# --- finding 5
JM = PA["J_vs_mars"]
check("PSHI-J vs MARS: indep 28/44 (12/11) +1.1, common 25/44 (10/9) +1.0",
      t(JM["cvar"]) == (28, 44, 12, 11) and round(JM["cvar"]["median"], 1) == 1.1 and t(JM["cvar_c"]) == (25, 44, 10, 9) and round(JM["cvar_c"]["median"], 1) == 1.0
      and "\\MARS & 28/44 (12/11), $+1.1\\%$ & 25/44 (10/9), $+1.0\\%$" in P)
C = N["cost_mars_over_J"]
check("a fifth of the time per run (5.2), a quarter of total compute (4.1)", round(C["ratio_of_medians"], 1) == 5.2 and round(C["total_compute"], 1) == 4.1
      and "a fifth of its time per run and a quarter of its total compute" in P)
mins = lambda stem, m: pd.read_csv(f"{a.results}/{stem}/final_summary.csv").query("method == @m").wallclock_total_method_time.mean() / 60
r_bc, r_db = mins("pshi_bc_nw8", "mars") / mins("pshi_bc_nw8", "pshi_jcvar"), mins("pshi_disc_brake_nw8", "mars") / mins("pshi_disc_brake_nw8", "pshi_jcvar")
jdb = [mins(f"pshi_disc_brake_nw{n}", "pshi_jcvar") for n in (8, 16, 64, 96, 128)] + [mins("pshi_disc_brake", "pshi_jcvar")]
check("n_w = 8 in the same runs: MARS 3.5 and 2.5 times PSHI-J; PSHI-J on DiscBrake 12.5 to 49 minutes across batches",
      (round(r_bc, 1), round(r_db, 1)) == (3.5, 2.5) and (round(min(jdb), 1), round(max(jdb))) == (12.5, 49)
      and "\\MARS\\ still needs $3.5$ and $2.5$ times as long as \\PSHI-J in the same runs" in P and "took between $12.5$ and $49$ minutes on DiscBrake" in P)
check("union: MARS fifth, every PSHI form 21st or worse; PSHI-J vs MARS 15/43 (7/20) -2.1",
      pos("union", "mars") == 5 and t(JM["union"]) == (15, 43, 7, 20) and round(JM["union"]["median"], 1) == -2.1
      and ("\\MARS\\ is ranked fifth and every \\PSHI\\ form twenty-first or worse, and \\MARS\\ is also ahead in the pairwise comparison" in P and "& -- & 15/43 (7/20), $-2.1\\%$ \\\\" in P))
forms = ["mars_ts", "mars_ts_path", "mars_multi", "mars_multi_norm", "mars_hv_multi", "mars_ucb", "mars_ucb_chv"]
check("other MARS forms worse indep and union; UCB variant 27/43 common, released 23/44, rest worse",
      all(VM[m][y]["better"] < VM[m][y]["n"] / 2 for m in forms for y in ["cvar", "union"]) and VM["mars_ucb"]["cvar_c"]["better"] == 27 and VM["mars_ucb"]["cvar_c"]["n"] == 43
      and (VM["mars_ucb_chv"]["cvar_c"]["better"], VM["mars_ucb_chv"]["cvar_c"]["n"]) == (23, 44)
      and all(VM[m]["cvar_c"]["better"] < VM[m]["cvar_c"]["n"] / 2 for m in ["mars_ts", "mars_ts_path", "mars_multi", "mars_multi_norm", "mars_hv_multi"])
      and "perform worse than \\MARS\\ under independent draws and on the union yardstick" in P and "only its upper-confidence-bound variant is better, on $27$ of $43$ problems" in P)
# --- finding 6
PM = N["premium"]
check("premium: 38,405 collections, median 0.043, below 0.10 on 40 of 54, 1 on C2-DTLZ2, MW7, SRN (54%, 92%, 99%)",
      PM["collections"] == 38405 and round(PM["median"], 3) == 0.043 and PM["below_010"] == 40 and PM["equal_one"] == ["c2dtlz2", "mw7", "srn"]
      and [round(100 * PM["tail_zero_share"][k]) for k in ["c2dtlz2", "mw7", "srn"]] == [54, 92, 99]
      and "On the $38{,}405$ final collections of the campaigns with $V_\\E>0$, the premium $\\theta$ of Theorem~\\ref{thm:premium} has a median value of $0.043$" in P and "below $0.10$ on $40$ of the $54$ problems" in P
      and "infeasible in $54\\%$, $92\\%$ and $99\\%$ of the final collections" in P)
ownE = 0; totE = 0
for k in sorted({k for k, _ in MEANS.index}):
    d = pd.read_csv(f"{a.results}/pshi_{k}/final_summary.csv"); h = f"{a.results}/het_{k}/final_summary.csv"
    if os.path.exists(h):
        hh = pd.read_csv(h); hh = hh[hh.method == "pshi_e"]
        if len(hh): d = pd.concat([d[d.method != "pshi_e"], hh])
    e = d[d.method == "pshi_e"]; th = (1 - e.final_ehvr_realized_cvar / e.final_ehvr_realized_mean.replace(0, np.nan)).clip(upper=1)
    if th.notna().any(): totE += 1; ownE += int(th.median() < 0.10)
check("premium of PSHI-E's own collections below 0.10 on 44 of 54 problems", (ownE, totE) == (44, 54) and "$44$ of the $54$ problems for the collections of \\PSHI-E itself" in P)
# --- finding 7
JC = PA["J_vs_cvar"]
check("PSHI-J vs PSHI-CVaR: common 36/52 p=0.008 +0.6 (6/1); indep 30/54 p=0.50 +0.1 (0/3)",
      t(JC["cvar_c"]) == (36, 52, 6, 1) and round(JC["cvar_c"]["sign_p"], 3) == 0.008 and round(JC["cvar_c"]["median"], 1) == 0.6
      and t(JC["cvar"]) == (30, 54, 0, 3) and round(JC["cvar"]["sign_p"], 2) == 0.50 and round(JC["cvar"]["median"], 1) == 0.1
      and ("When the common shock is used, \\PSHI-J is better on $36$ of the $52$ problems (sign test $p=0.008$), whereas under independent noise it is better on $30$ of the $54$ problems ($p=0.50$)" in P and "\\PSHI-CVaR & 30/54 (0/3), $+0.1\\%$ & 36/52 (6/1), $+0.6\\%$" in P))
# --- finding 8
check("union rule: loses to PSHI-J significantly on 37 of 53; on the union yardstick 12 wins, 17 losses",
      (PA["J_vs_u"]["cvar"]["holm_plus"], PA["J_vs_u"]["cvar"]["n"]) == (37, 53) and t(PA["U_vs_J"]["union"])[2:] == (12, 17)
      and "significantly worse than \\PSHI-J on the path-wise measure on $37$ of the $53$ problems" in P and "($12$ significant wins, $17$ losses)" in P)
# --- finding 9
RG = N["regime"]
check("r<M: 6/6 (2/0) +15.5 independent; 3/6 (1/1) +4.3 common",
      t(RG["mars|cvar|low"]) == (6, 6, 2, 0) and RG["mars|cvar|low"]["median"] == 15.5 and t(RG["mars|cvar_c|low"]) == (3, 6, 1, 1) and RG["mars|cvar_c|low"]["median"] == 4.3
      and ("\\PSHI-J is better than \\MARS\\ in all six cases under independent noise, with a median difference of $+15.5\\%$, and in three of the six under the common shock" in P and "\\MARS & 6/6 (2/0), $+15.5\\%$ & 3/6 (1/1), $+4.3\\%$" in P))
check("r>=M: 38 problems, medians +0.6/+1.0, 10/11 and 9/8",
      RG["mars|cvar|high"]["n"] == RG["mars|cvar_c|high"]["n"] == 38 and (RG["mars|cvar|high"]["median"], RG["mars|cvar_c|high"]["median"]) == (0.6, 1.0)
      and t(RG["mars|cvar|high"])[2:] == (10, 11) and t(RG["mars|cvar_c|high"])[2:] == (9, 8)
      and "On the problems with $r\\ge M$, no clear difference is found between the two methods on the path-wise measure" in P and "22/38 (10/11), $+0.6\\%$ & 22/38 (9/8), $+1.0\\%$" in P)
M3 = N["m3_full_rank"]
check("M>=3, r>=M: six within 2.5%, the other three split two to one (numbers only)",
      sum(abs(M3[k]["cvar"]) <= 2.5 for k in M3) == 6 and sum(M3[k]["cvar"] > 2.5 for k in M3) == 2 and sum(M3[k]["cvar"] < -2.5 for k in M3) == 1)
RR = N["regime_ranks_field"]
check("union by regime: MARS 7.5 vs PSHI-J 32.0 (r<M), 14.7 vs 17.7 (r>=M)",
      (RR["union|low"]["mars"], RR["union|low"]["pshi_jcvar"], RR["union|high"]["mars"], RR["union|high"]["pshi_jcvar"]) == (7.5, 32.0, 14.7, 17.7)
      and "the difference is large where $r<M$ ($7.5$ against $32.0$) and smaller where $r\\ge M$ ($14.7$ against $17.7$" in P)
lowc = RR["cvar_c|low"]
check("common shock, r<M: sixteen methods ahead of PSHI-J (20.0), the common-shock EHVI leads (1.0)",
      sum(v < lowc["pshi_jcvar"] for v in lowc.values()) == 16 and lowc["pshi_jcvar"] == 20.0 and min(lowc, key=lowc.get) == "path_ehvi_cs" and lowc["path_ehvi_cs"] == 1.0
      and "sixteen methods are ranked ahead of \\PSHI-J" in P and "behind the common-shock EHVI with $1.3$" in P)
lead2 = all(MEANS.loc[(k, m), "final_ehvr_realized_cvar_common"] > MEANS.loc[(k, "pshi_jcvar"), "final_ehvr_realized_cvar_common"] for k in LOW for m in ["path_ehvi_cs", "ergo2_mv"])
check("the two leaders of the field beat PSHI-J on all six r<M configurations under the common shock", lead2 and "the two best methods of the field perform better than \\PSHI-J on all six configurations" in P)
RL = N["cs_suite"]["rank33_regime"]["cvar_c|low"]
check("cs where r<M: second (2.3) behind the common-shock EHVI (1.3); beats shared-draw and MARS on all six (+42, +71); EHVI level (2/6, 1/0, -5.3)",
      (RL["position"], RL["cs"], RL["first"], RL["first_rank"]) == (2, 2.3, "path_ehvi_cs", 1.3)
      and CS["ergo2_mv|cvar_c|low"]["better"] == CS["mars|cvar_c|low"]["better"] == 6 and round(CS["mars|cvar_c|low"]["median"]) == 71
      and t(CP["path_ehvi_cs|cvar_c"]["low"]) == (2, 6, 1, 0) and CP["path_ehvi_cs|cvar_c"]["low"]["median"] == -5.3
      and "($2.3$ among $41$, behind the common-shock EHVI with $1.3$)" in P and ("by medians of $+71\\%$ over \\MARS, $+42\\%$ over the shared-draw NEHVI" in Q)
      and "two of six for the form, one significant win, no loss, $-5.3\\%$" in Q and "6/6 (6/0), $+70.7\\%$" in Q and "2/6 (1/0), $-5.3\\%$" in Q)
# --- finding 10
fs = pd.read_csv(f"{a.results}/pshi_welded_beam/final_summary.csv"); ss = pd.read_csv(f"{a.results}/pshi_welded_beam_soft/final_summary.csv")
mu = lambda d, m: d[d.method == m].final_ehvr_realized_cvar.mean()
ten = ["pshi_jcvar", "pshi_cvar", "pshi_jvar", "pshi_mvar", "pshi_union", "mars", "worstcase_nehvi", "pshi_e", "expectation_nehvi", "qnehvi_nominal"]
A = ss[ss.method == "pshi_jcvar"].set_index("seed").final_ehvr_realized_cvar; B = ss[ss.method == "qnehvi_nominal"].set_index("seed").final_ehvr_realized_cvar
check("WeldedBeam: PSHI-J 21% below MARS and 39% below qNEHVI; PSHI-E best of ten; risk-averse PSHI forms behind MARS",
      round(100 * (1 - mu(fs, "pshi_jcvar") / mu(fs, "mars"))) == 21 and round(100 * (1 - mu(fs, "pshi_jcvar") / mu(fs, "qnehvi_nominal"))) == 39
      and max(ten, key=lambda m: mu(fs, m)) == "pshi_e" and all(mu(fs, m) < mu(fs, "mars") for m in ["pshi_jcvar", "pshi_cvar", "pshi_jvar", "pshi_mvar", "pshi_union"])
      and ("\\PSHI-J being $21\\%$ below \\MARS\\ and $39\\%$ below the nominal qNEHVI, whereas \\PSHI-E ends up as the best of the ten methods" in Q) and "on WeldedBeam their final results were worse than those of the comparators" in P)
soft_mu = ss.groupby("method").final_ehvr_realized_cvar.mean().sort_values(ascending=False)
C_ = ss[ss.method == "qnparego_nominal"].set_index("seed").final_ehvr_realized_cvar
check("WeldedBeam soft: within 0.5% of the best; qNParEGO and qNEHVI the best two, better on 16 and 17 of 20 seeds",
      list(soft_mu.index[:2]) == ["qnparego_nominal", "qnehvi_nominal"] and 100 * (1 - A.mean() / soft_mu.iloc[0]) < 0.5
      and int((C_ > A.reindex(C_.index)).sum()) == 16 and int((B > A.reindex(B.index)).sum()) == 17
      and ("$0.5\\%$, although the nominal qNParEGO and qNEHVI, which are the best methods there, are still better on $16$ and $17$ of the $20$" in Q))
mw = pd.read_csv(f"{a.results}/pshi_mw7/final_summary.csv")
pos_i = [int((mw[mw.method == m].final_ehvr_realized_cvar > 0).sum()) for m in PSHI]; pos_c = [int((mw[mw.method == m].final_ehvr_realized_cvar_common > 0).sum()) for m in PSHI]
check("MW7: MARS and NEHVI forms zero on every seed; PSHI forms positive on 4 to 7 (indep), 3 to 7 (common)",
      all(v["zero_seeds"] == v["seeds"] == 20 for m, v in W["mw7_zero"].items() if m != "pshi_jcvar_cs")
      and (min(pos_i), max(pos_i), min(pos_c), max(pos_c)) == (4, 7, 3, 7) and ("$4$ to $7$ of the $20$ seeds under independent draws and on $3$ to $7$" in Q))
# --- ablations
AB = N["ablation"]; ABL = ["toy", "gmm3", "gmm4", "gmm2", "gmm2_noise4x", "dtlz4", "penicillin", "bc"]; AR = N["ablation_regime"]
L1 = [AB[f"L1|{k}"]["cvar"] for k in ABL]
check("one direction: loses significantly on seven, level on ToyRobust; medians -1.7/-3.2; DTLZ4 -16, Penicillin -32",
      sum(r["p"] < .05 and r["rel"] < 0 for r in L1) == 7 and AB["L1|toy"]["cvar"]["p"] >= .05
      and (round(AR["L1"]["low_median"], 1), round(AR["L1"]["high_median"], 1)) == (-1.7, -3.2)
      and (round(AB["L1|dtlz4"]["cvar"]["rel"]), round(AB["L1|penicillin"]["cvar"]["rel"])) == (-16, -32)
      and "a significant loss results on seven of the eight problems, while on ToyRobust the two are level" in Q and ("$-1.7\\%$ where $r<M$ and of $-3.2\\%$ where $r\\ge M$" in Q))
L1c = [AB[f"L1|{k}"]["cvar_c"] for k in ABL5]; sig_g = [r["rel"] for r in L1c if r["p"] < .05 and r["rel"] > 0]
check("one direction under the common shock: significant gains on three of five (+9 to +18)",
      len(sig_g) == 3 and (round(min(sig_g)), round(max(sig_g))) == (9, 18) and "the single direction gains significantly on three of the five ToyRobust and GMM problems" in P)
CH = [AB[f"cheb|{k}"]["cvar"] for k in ABL]
check("Chebyshev degree: loses on seven, significantly on two, median -0.9; -0.6 vs -2.8 by regime",
      sum(r["rel"] < 0 for r in CH) == 7 and sum(r["rel"] < 0 and r["p"] < .05 for r in CH) == 2 and round(float(np.median([r["rel"] for r in CH])), 1) == -0.9
      and (round(AR["cheb"]["low_median"], 1), round(AR["cheb"]["high_median"], 1)) == (-0.6, -2.8)
      and ("the loss is smaller (median $-0.9\\%$), and it occurs on seven problems, significantly so on two of them" in Q) and "these losses are not larger where $r<M$" in P)
DL = {v: float(np.median([AB[f"{v}|{k}"]["cvar"]["rel"] for k in ABL])) for v in ["simplex", "dirichlet", "simplex_iw"]}
nsig = sum(AB[f"{v}|{k}"]["cvar"]["p"] < .05 for v in DL for k in ABL)
check("direction laws: medians +0.2 to +0.3, 2 of 24 significant", min(round(x, 1) for x in DL.values()) == 0.2 and max(round(x, 1) for x in DL.values()) == 0.3 and nsig == 2
      and ("$+0.2\\%$ to $+0.3\\%$ of the law on the sphere, and only $2$ of the $24$" in Q))
NS = N["noise"]
prem = [round(NS[k]["premium_median"], 2) for k in ["gmm2", "gmm2_noise2x", "gmm2_noise4x"]]
jm = [NS[k]["J_vs_mars_common"]["rel"] for k in ["gmm2", "gmm2_noise2x", "gmm2_noise4x"]]
check("noise sweep: premium 0.07/0.11/0.14; PSHI-J vs MARS common -1.2/+2.3/+28",
      prem == [0.07, 0.11, 0.14] and [round(jm[0], 1), round(jm[1], 1), round(jm[2])] == [-1.2, 2.3, 28]
      and "($-1.2\\%$, $+2.3\\%$ and $+28.3\\%$, better on $13$, $13$ and $18$ of $20$ seeds" in Q and "the better does \\PSHI-J fare against \\MARS\\ under the common shock, and the narrower becomes its lead under independent draws" in Q)
ji = [NS[k]["J_vs_mars_indep"] for k in ["gmm2", "gmm2_noise2x", "gmm2_noise4x"]]
check("noise sweep, independent draws: PSHI-J's mean lead over MARS +37/+23/+1, each on 10 or 11 of 20 seeds",
      [round(r["rel"]) for r in ji] == [37, 23, 1] and all(r["won"] in (10, 11) for r in ji)
      and ("its lead over \\MARS\\ in the mean falls away ($+37\\%$, $+23\\%$ and $+1\\%$, each time on about half of the seeds)" in Q))
# --- discussion and conclusion
check("discussion: PSHI-J falls from seventh to tenth among the 40", pos("cvar", "pshi_jcvar") == 7 and pos("cvar_c", "pshi_jcvar") == 10 and "dropped from seventh to tenth among the $40$" in P)
check("discussion: premium vs rival, 44 problems, Spearman -0.05 (p=0.76), 11 of 22 (4/3), MW7 counted as the largest",
      (PR["problems"], PR["spearman"], PR["spearman_p"], PR["above_median"], PR["cs_better"], PR["holm_plus"], PR["holm_minus"]) == (44, -0.05, 0.76, 22, 11, 4, 3)
      and "over the $44$ problems on which both methods were run the relative difference between them is not related to the premium $\\theta^{\\mathrm{cs}}$ of the problem (Proposition~\\extref{S-prop:cs-transfer}, Spearman $-0.05$, $p=0.76$), and on the $22$ problems with a premium above the median \\PSHIJcs\\ was better on $11$, with $4$ significant wins and $3$ losses" in P)
check("discussion: the common-shock EHVI does at least as well as PSHI-J_cs (better on 25 of 44)", 44 - 19 == 25 and "it performed at least as well as \\PSHIJcs\\ on the common-shock CVaR" in P)
check("discussion: the yardsticks disagree about the winner of the field on 28 of 44", N["same_winner_field"][1] - N["same_winner_field"][0] == 28
      and "on $28$ of the $44$ problems the two yardsticks do not agree on the best method of the field" in P)
CM = N["commutation_M3"]; C2 = N["commutation_M2"]
check("commutation: 11,094 collections with M>=3, credit median 21%; U<=Q on all of them, Q<=J on 82% (supplement); M=2: 1,624 of 22,474, 2.5%",
      CM["runs"] == 11094 and round(CM["credit_QU_median_pct"]) == 21 and CM["U_le_Q"] == 1.0 and round(100 * CM["Q_le_J"]) == 82
      and (C2["U_gt_Q"], C2["runs"], round(100 * C2["U_gt_Q_share"]), round(C2["median_excess_pct"], 1)) == (1624, 22474, 7, 2.5)
      and "on the $11{,}094$ final collections with three or more objectives this gap amounts to a median of $21\\%$ of the union score" in P
      and ("($11{,}094$ collections with positive scores)" in Q) and ("$21\\%$ of $U_{\\VaR}$, while the inequality $Q_{\\VaR}\\le J_{\\VaR}$, the quantile not being coherent, is satisfied on no more than $82\\%$" in Q)
      and ("$1{,}624$ of the $22{,}474$ collections ($7\\%$), the median shortfall being $2.5\\%$" in Q))
agree = {"low": [0, 0], "high": [0, 0]}
for k in sorted({k for k, m in MEANS.index if m == "mars"}):
    if k == "mw7": continue
    j, m = MEANS.loc[(k, "pshi_jcvar")], MEANS.loc[(k, "mars")]
    dc, du = j.final_ehvr_realized_cvar - m.final_ehvr_realized_cvar, j.final_ehvr_union_mvar_hv - m.final_ehvr_union_mvar_hv
    if dc == 0 or du == 0: continue
    b = "low" if k in LOW else "high"; agree[b][0] += int(np.sign(dc) == np.sign(du)); agree[b][1] += 1
agree2 = {"low": [0, 0], "high": [0, 0]}
for k in sorted({k for k, m in MEANS.index if m == "mars"}):
    j, m = MEANS.loc[(k, "pshi_jcvar")], MEANS.loc[(k, "mars")]
    dc, du = j.final_ehvr_realized_cvar - m.final_ehvr_realized_cvar, j.final_ehvr_union_mvar_hv - m.final_ehvr_union_mvar_hv
    if dc == 0 or du == 0: continue
    b = "low" if k in LOW else "high"; agree2[b][0] += int(np.sign(dc) == np.sign(du)); agree2[b][1] += 1
check("yardsticks: opposite on all six r<M configurations, agree on 28 of the 37 r>=M problems where both separate the two",
      agree2["low"] == [0, 6] and agree2["high"] == [28, 37] and "lead to opposite conclusions on all six configurations" in P
      and "they agree in most of the cases where the thresholds are attainable ($28$ of the $37$ problems on which both separate the two)" in P)
check("conclusion: union scores MARS higher on all six r<M configurations",
      all(MEANS.loc[(k, "mars"), "final_ehvr_union_mvar_hv"] > MEANS.loc[(k, "pshi_jcvar"), "final_ehvr_union_mvar_hv"] for k in LOW)
      and "\\MARS\\ is scored higher by the union yardstick on all six" in P)
check("conclusion and abstract: main form by the fixed rule, ranks and comparisons in Tables 2 and 3; up to 41; 45 problems",
      "was adopted as the main form for shared implementation noise, and its ranks and its pairwise comparisons with the other methods are given in Tables~\\ref{tab:ranks} and~\\ref{tab:pairs}" in P
      and "ranked highest among the risk-averse methods of a field of up to 41" in P
      and "On 45 problems, the variant tailored to each noise coupling" in P)
check("conclusion: RMOBO-IU third among 41 under the common shock, so only the two leaders share the draw", N["cs_suite"]["order33_common"][:4] == ["path_ehvi_cs", "ergo2_mv", "rmobo_iu_al", "pshi_jcvar_cs"]
      and "Under a shared shock, the two best-performing methods, namely the path-wise EHVI with a common shock and a moment-based NEHVI that was developed for this study, both share the draw inside the acquisition" in P)
check("limitations: the rule met by 24 of 44 against the shared-draw NEHVI", "by a small margin ($24$ of $44$ problems" in P)

# ================================================================ the supplement
ji, jc, sig_i, plus_sig = [], [], [], 0
for k in ABL:
    c = pd.read_csv(f"{a.results}/abl_pshi_capped_{k}/final_summary.csv"); s_ = pd.read_csv(f"{a.results}/pshi_{k}/final_summary.csv")
    for col, out in (("final_ehvr_realized_cvar", ji), ("final_ehvr_realized_cvar_common", jc)):
        A_ = c[c.method == "pshi_capped"].set_index("seed")[col]; B_ = s_[s_.method == "pshi_jcvar"].set_index("seed")[col]
        i = A_.index.intersection(B_.index); x = (A_[i] - B_[i]).to_numpy(); pv = stats.wilcoxon(x).pvalue if np.any(x != 0) else 1.0
        out.append(100 * x.mean() / abs(B_[i].mean()))
        plus_sig += int(x.mean() > 0 and pv < .05)
        if col == "final_ehvr_realized_cvar" and pv < .05: sig_i.append((k, round(out[-1], 1)))
check("capped: behind PSHI-J on five of eight, median -1.7, significant only on DTLZ4 (-4.0); common median -0.9; never significantly better",
      sum(x < 0 for x in ji) == 5 and round(float(np.median(ji)), 1) == -1.7 and round(float(np.median(jc)), 1) == -0.9 and sig_i == [("dtlz4", -4.0)] and plus_sig == 0
      and ("$-1.7\\%$, but significantly so only on DTLZ4 ($-4.0\\%$" in Q) and "its median is $-0.9\\%$" in Q)
PC = N["premium_common"]
check("theta_cs: 38,409 collections, median 0.099 vs 0.043, exceeds theta on 84%, below 0.10 on 26 vs 40, equal 1 on five",
      PC["collections"] == 38409 and round(PC["median"], 3) == 0.099 and round(100 * PC["above_independent_defined"]) == 84 and PC["below_010"] == 26
      and PC["equal_one"] == ["c2dtlz2", "mw7", "srn", "srn_soft", "welded_beam"]
      and ("$38{,}409$ final collections with $V^{\\mathrm{cs}}_\\E>0$, $\\theta^{\\mathrm{cs}}$ has the median $0.099$, as compared with $0.043$" in Q) and "on $84\\%$ of the collections" in Q
      and ("$0.10$ on $26$ of the $54$ problems, as compared with $40$" in Q))
VA = W["variants"]
check("published forms: RMOBO-IU vs MARS 35/43 (20/4), 28/43 (7/6); sParEGO vs MARS 16/44 (7/18), 26/44 (15/11)",
      t(NV["rmobo_iu_al"]["cvar_c"]) == (35, 43, 20, 4) and t(NV["rmobo_iu_al"]["cvar"]) == (28, 43, 7, 6)
      and t(NV["sparego_norm"]["cvar"]) == (16, 44, 7, 18) and t(NV["sparego_norm"]["cvar_c"]) == (26, 44, 15, 11)
      and "($35$ of $43$, $20$ and $4$) and level under independent draws ($28$ of $43$, $7$ and $6$)" in Q and "($16$ of $44$, $7$ and $18$) and level under the common shock ($26$ of $44$, $15$ and $11$)" in Q)
check("variants: sParEGO 30/44 (17/5), 32/44 (16/2); RMOBO-IU 27/44 (13/3), 34/44 (18/5); path-wise EHVI cs 16/43 (0/8), 34/43 (18/3)",
      t(VA["sparego_norm|sparego"]["cvar"]) == (30, 44, 17, 5) and t(VA["sparego_norm|sparego"]["cvar_c"]) == (32, 44, 16, 2)
      and t(VA["rmobo_iu_al|rmobo_iu"]["cvar"]) == (27, 44, 13, 3) and t(VA["rmobo_iu_al|rmobo_iu"]["cvar_c"]) == (34, 44, 18, 5)
      and t(VA["path_ehvi_cs|path_ehvi"]["cvar"]) == (16, 43, 0, 8) and t(VA["path_ehvi_cs|path_ehvi"]["cvar_c"]) == (34, 43, 18, 3)
      and "$30$ of $44$ problems under independent draws ($17$ and $5$) and on $32$ of $44$ under the common shock ($16$ and $2$)" in Q
      and ("$27$ of $44$ problems under independent draws ($13$ and $3$) and on $34$ of $44$ under the common shock ($18$ and $5$" in Q) and ("lags behind under independent draws ($16$ of $43$, with no significant win and $8$ losses) but leads under the common shock ($34$ of $43$, $18$ and $3$)" in Q))
FR = pd.read_csv(os.path.join(os.path.dirname(a.means), "field_ranks.csv")).set_index("method")
posf = lambda y, m: int(FR[y].rank(method="min")[m])
check("derivative-free references 37th or lower of 40 under both couplings; Sobol 39th and 36th",
      min(posf(y, m) for y in ["cvar", "cvar_c"] for m in ["nsga2", "cma_es", "diff_evolution"]) == 37 and (posf("cvar", "random"), posf("cvar_c", "random")) == (39, 36)
      and ("$37$th or lower among the $40$ methods, under independent draws as well as under the common shock, i.e., they are found near Sobol search, which is ranked $39$th and $36$th" in Q))
al = []
for k in ["dtlz2_m3", "gmm2", "gmm2_noise4x", "penicillin", "toy", "vehicle_safety", "welded_beam", "zdt1"]:
    c = pd.read_csv(f"{a.results}/clamp_al_{k}/final_summary.csv"); s = pd.read_csv(f"{a.results}/pshi_{k}/final_summary.csv")
    A_ = c[c.method == "rmobo_iu_al"].set_index("seed").final_ehvr_realized_cvar; B_ = s[s.method == "rmobo_iu_al"].set_index("seed").final_ehvr_realized_cvar
    i = A_.index.intersection(B_.index); x = (A_[i] - B_[i]).to_numpy()
    al.append((k, 100 * x.mean() / abs(B_[i].mean()), int((x > 0).sum()), stats.wilcoxon(x, alternative="greater").pvalue if np.any(x != 0) else 1.0))
pv = np.array([r[3] for r in al]); o = np.argsort(pv); adj = np.empty(8); run = 0.0
for j_, i_ in enumerate(o): run = max(run, (8 - j_) * pv[i_]); adj[i_] = min(1.0, run)
best = max(al, key=lambda r: r[1])
check("clamp check of the published RMOBO-IU: better on none; largest +6.4% on Penicillin, 17 of 20, adjusted p=0.14",
      int((adj < .05).sum()) == 0 and best[0] == "penicillin" and round(best[1], 1) == 6.4 and best[2] == 17 and round(float(adj[[r[0] for r in al].index("penicillin")]), 2) == 0.14
      and ("$+6.4\\%$ on Penicillin with $17$ of $20$ seeds and an adjusted value $p=0.14$" in Q))
SC, RC = W["settings_check"], W["rescore_change"]
check("re-score: 4,858 runs of 227 configurations (3,498 + 1,360); 32,543 collections, 0.38%, 3.6%",
      (SC["checked"], SC["reproduced"], SC["configurations"], SC["by_evaluator"]["v297"], SC["by_evaluator"]["v298"]) == (4858, 4858, 227, 3498, 1360)
      and (RC["collections"], RC["median_pct"], RC["p90_pct"]) == (32543, 0.38, 3.6)
      and "$4{,}858$ runs of $227$ configurations" in Q and ("$3{,}498$ with the evaluator of v2.9.7 and $1{,}360$ with that of v2.9.8" in Q)
      and "$32{,}543$ final collections" in Q and "by a median of $0.38\\%$" in Q and "$3.6\\%$ at the $90$th percentile" in Q)
check("draws (supplement): 3/360, 0.7%, 36 of 72 pairs (by at most 3), 4 verdicts; common 0 flips, 3 verdicts; union 14 flips, 6 verdicts",
      row["indep"][4] == "0.7" and row["indep"][5].startswith("36/72 (3)") and row["common"][3] == "0/360" and row["common"][6].startswith("3/72")
      and row["union"][6].startswith("6/72")
      and ("$36$ of the $72$ pairs, though never by more than $3$, and $4$" in Q) and ("$14$ of its $360$ orderings being reversed and $6$" in Q))
check("regctrl: +12.4 -> +19.4 / +18.9; +3.9 / +3.8; -1.8, -2.8, -2.1", ("$+12.4\\%$ to $+19.4\\%$ at $r=1$ and to $+18.9\\%$ at $r=2$" in Q)
      and "($+3.9\\%$ and $+3.8\\%$)" in Q and "($-1.8\\%$, $-2.8\\%$ and $-2.1\\%$)" in Q
      and all(s in open(os.path.join(os.path.dirname(a.draws_tex), "regctrl.tex")).read() for s in ["$+12.4$", "$+19.4$", "$+18.9$", "$+3.9$", "$+3.8$", "$-1.8$", "$-2.8$", "$-2.1$"]))
check("figure S-shift caption: 31 of 51 and 37 of 52", ("$31$ of $51$ problems in the comparison with the nominal qNEHVI and for $37$ of $52$" in Q))
check("noise sweep (supplement): premium 0.073 to 0.140; PSHI-CVaR vs worst-case +32.6% at base, 16 of 20",
      round(NS["gmm2"]["premium_median"], 3) == 0.073 and round(NS["gmm2_noise4x"]["premium_median"], 3) == 0.140
      and round(NS["gmm2"]["cvar_vs_wc_indep"]["rel"], 1) == 32.6 and NS["gmm2"]["cvar_vs_wc_indep"]["won"] == 16 and NS["gmm2"]["cvar_vs_wc_indep"]["p"] < .05
      and ("$0.073$ to $0.140$" in Q) and ("$+32.6\\%$, with $16$ of $20$" in Q))
check("cs suite (supplement): 35/52 (21/3) +0.9; independent form +76 where r<M; union losses 30 of 43 (MARS), 35 of 44 (shared-draw); 28th on union",
      round(CS["pshi_jcvar|cvar_c|low"]["median"]) == 76 and CS["mars|union|all"]["n"] - CS["mars|union|all"]["better"] == 30 and CS["mars|union|all"]["n"] == 43
      and CS["ergo2_mv|union|all"]["n"] - CS["ergo2_mv|union|all"]["better"] == 35 and CS["ergo2_mv|union|all"]["n"] == 44 and R33["union"]["position"] == 28
      and ("$+76\\%$ over the independent form" in Q) and "it loses to \\MARS\\ on $30$ of $43$ problems and to the shared-draw NEHVI on $35$ of $44$" in Q
      and "twenty-eighth on the union yardstick" in Q)
pmc = MEANS[MEANS.final_ehvr_realized_cvar > 0]
check("coupling: common below independent on 1,784 of 1,875 pairs, median ratio 0.95",
      int((pmc.final_ehvr_realized_cvar_common < pmc.final_ehvr_realized_cvar).sum()) == 1784 and len(pmc) == 1875
      and round(float((pmc.final_ehvr_realized_cvar_common / pmc.final_ehvr_realized_cvar).median()), 2) == 0.95
      and ("$1{,}784$ of the $1{,}875$" in Q) and ("the median ratio being $0.95$" in Q))
check("supplement: union re-score ratios 1.003, 1.30, up to 1.20, 2.4, up to 3.8; draws: at most 1.5% on the other three",
      ("by a median factor of $1.003$ over the configurations" in Q) and ("$1.30$ on ToyRobust, at up to $1.20$ on the DH and GMM problems, at $2.4$ on Branin--Currin and, for the runs of the common-shock form, at as much as $3.8$" in Q)
      and "by at most $1.5\\%$ on the other three" in Q)
check("supplement: noise caption over all methods; clamp under v2.9.7 one problem short; cs vs EHVI p=0.45",
      "of the final collections of all methods and three paired" in Q and "the rule was missed by one problem" in Q and "sign test $p=0.45$" in Q)
check("supplement: n_w caption times (21 to 28, 12.5 to 16.5, against 17.5 and 49)",
      [round(mins(f"pshi_bc_nw{n}", "pshi_jcvar")) for n in (8, 16, 64, 96, 128)] == [24, 26, 26, 28, 21] and round(mins("pshi_bc", "pshi_jcvar"), 1) == 17.5
      and ("$21$ to $28$ minutes on the constrained Branin--Currin problem and $12.5$ to $16.5$ on DiscBrake, compared with $17.5$ and $49$" in Q))
# --- the shared-factor form PSHI-F (2 November 2026): the paper's finding, Table 4, the discussion and the conclusion, and the supplement's section
F = N["factor"]; FP = F["pairs"]; FV = json.load(open(a.factor_json)) if a.factor_json else None
tf = lambda r: (r["better"], r["n"], int(r["holm_plus"]), int(r["holm_minus"]))
check("PSHI-F ran on 52 problems with a Gaussian law (44 with MARS), the two DiscBrake problems left out; 1,840 seed runs",
      F["problems"] == 52 and F["problems_with_mars"] == 44 and F["left_out"] == ["disc_brake", "disc_brake_soft"]
      and "We ran \\PSHI-F with $\\lambda=1/2$ on the $52$ problems that have a Gaussian law" in P and ("on those $52$ problems whose law is Gaussian a third score is added" in Q)
      and "the two DiscBrake problems, with their uniform noise, being omitted" in Q and "before the $1{,}840$ seed runs were submitted on 1 November 2026" in Q)
check("factor yardstick: F beats PSHI-J 31/51 (9/0) +0.1 and PSHI-J_cs 41/51 (21/0) +2.3", tf(FP["pshi_jcvar|cvar_f|all"]) == (31, 51, 9, 0) and FP["pshi_jcvar|cvar_f|all"]["median"] == 0.1
      and tf(FP["pshi_jcvar_cs|cvar_f|all"]) == (41, 51, 21, 0) and FP["pshi_jcvar_cs|cvar_f|all"]["median"] == 2.3
      and ("31/51 (9/0), $+0.1\\%$" in P and "41/51 (21/0), $+2.3\\%$" in P)
      and ("$31$ of $51$ problems, with $9$ wins that are significant after the Holm adjustment, no such loss and a median of $+0.1\\%$, and ahead of \\PSHIJcs\\ on $41$ of $51$ ($21$ and none, $+2.3\\%$" in Q))
R41 = F["rank41"]
check("F inserted: fifth on the factor yardstick (12.7), fourth under the common shock (11.6), eleventh under independent draws (16.2); PSHI-J seventh, cs twenty-third",
      (R41["cvar_f"]["position"], R41["cvar_f"]["f"]) == (5, 12.7) and (R41["cvar_c"]["position"], R41["cvar_c"]["f"]) == (4, 11.6) and (R41["cvar"]["position"], R41["cvar"]["f"]) == (11, 16.2)
      and R41["cvar"]["independent_position"] == 7 and N["cs_suite"]["rank33"]["cvar"]["position"] == 23 and N["cs_suite"]["rank33"]["cvar_c"]["position"] == 4 and R41["cvar_f"]["field"] == 41
      and ("it is ranked fifth on this yardstick, behind four stochastic-optimization references. Under the common shock it is ranked fourth, as is \\PSHIJcs, and under independent draws eleventh, while \\PSHIJcs\\ is only twenty-third in this case" in P and "\\PSHI-F & 16.2 & 11.6 & 12.7 &" in P and "28/43 (21/12), $+2.1\\%$" in P)
      and ("the share-$1/2$ form takes the fifth rank among $41$ ($12.7$), with \\PSHI-J ninth ($13.3$), and \\PSHIJcs, inserted in the same manner, is fourteenth ($18.0$)" in Q)
      and R41["cvar_f"]["independent_position"] == 9 and R41["cvar_f"]["independent"] == 13.3 and F["cs_rank41_factor"] == {"cs": 18.0, "position": 14}
      and "Under the common shock it is ranked fourth, as is \\PSHIJcs" in P and ("it takes the fourth rank ($11.6$), as does \\PSHIJcs" in Q)
      and ("it is ranked eleventh ($16.2$), whereas \\PSHI-J is seventh and \\PSHIJcs\\ twenty-third" in Q))
check("the field on the factor yardstick: EHVI cs 8.6, qNEHVI 10.4, shared-draw 10.5, path-wise EHVI 11.3, PSHI-E sixth 12.5, PSHI-J eighth 12.7, MARS sixteenth 18.4; Friedman and CD 9.7",
      [RF["cvar_f"][m] for m in ["path_ehvi_cs", "qnehvi_nominal", "ergo2_mv", "path_ehvi", "pshi_e", "pshi_jcvar", "mars"]] == [8.6, 10.4, 10.5, 11.3, 12.5, 12.7, 18.4]
      and [pos("cvar_f", m) for m in ["path_ehvi_cs", "qnehvi_nominal", "ergo2_mv", "path_ehvi", "pshi_e", "pshi_jcvar", "mars"]] == [1, 2, 3, 4, 6, 8, 16]
      and N["friedman_field"]["cvar_f"] < 1e-75 and N["nemenyi_cd_field"]["cvar_f"] == 9.7 and N["ranks_field_problems"]["cvar_f"] == 44
      and ("$8.6$), with the nominal qNEHVI ($10.4$), the shared-draw NEHVI ($10.5$) and the path-wise EHVI with independent draws ($11.3$) next in order, while \\PSHI-E is sixth ($12.5$), \\PSHI-J eighth ($12.7$) and \\MARS\\ sixteenth ($18.4$" in Q)
      and "($9.7$ for the factor and union columns)" in P and "($9.7$ on the factor and union yardsticks)" in Q and "on the $44$ problems with a Gaussian law" in P)
check("F vs PSHI-J: common 37/50 (19/1) +0.9 with r<M 6/6 +50.9; indep 15/52 (1/13) -0.2, r<M -6.9, r>=M -0.2; vs cs indep 44/52 (22/0) +2.4",
      tf(FP["pshi_jcvar|cvar_c|all"]) == (37, 50, 19, 1) and FP["pshi_jcvar|cvar_c|all"]["median"] == 0.9 and tf(FP["pshi_jcvar|cvar_c|low"]) == (6, 6, 6, 0) and FP["pshi_jcvar|cvar_c|low"]["median"] == 50.9
      and tf(FP["pshi_jcvar|cvar|all"]) == (15, 52, 1, 13) and FP["pshi_jcvar|cvar|all"]["median"] == -0.2 and FP["pshi_jcvar|cvar|low"]["median"] == -6.9 and FP["pshi_jcvar|cvar|high"]["median"] == -0.2
      and tf(FP["pshi_jcvar_cs|cvar|all"]) == (44, 52, 22, 0) and FP["pshi_jcvar_cs|cvar|all"]["median"] == 2.4
      and ("$37$ of $50$ problems ($19$ and $1$, $+0.9\\%$), all six configurations with $r<M$ being among the wins ($+50.9\\%$" in Q)
      and ("it loses to \\PSHI-J on $37$ of $52$ problems ($1$ win and $13$ losses, $-0.2\\%$), with medians of $-6.9\\%$ where $r<M$ and of $-0.2\\%$ where $r\\ge M$" in Q)
      and ("$44$ of $52$ ($22$ and none, $+2.4\\%$" in Q))
check("F vs shared-draw NEHVI factor 20/43 (9/12) -0.1, common 23/43 (13/15) +0.6; vs EHVI cs factor 18/42 (7/14) -0.7 and behind on every yardstick; vs MARS factor 28/43 (21/12) +2.1, common 28/43 (23/8) +3.1, indep 24/44 (10/12) +0.3",
      tf(FP["ergo2_mv|cvar_f|all"]) == (20, 43, 9, 12) and FP["ergo2_mv|cvar_f|all"]["median"] == -0.1 and tf(FP["ergo2_mv|cvar_c|all"]) == (23, 43, 13, 15) and FP["ergo2_mv|cvar_c|all"]["median"] == 0.6
      and tf(FP["path_ehvi_cs|cvar_f|all"]) == (18, 42, 7, 14) and FP["path_ehvi_cs|cvar_f|all"]["median"] == -0.7
      and all(2 * FP[f"path_ehvi_cs|{y}|all"]["better"] < FP[f"path_ehvi_cs|{y}|all"]["n"] and FP[f"path_ehvi_cs|{y}|all"]["holm_plus"] < FP[f"path_ehvi_cs|{y}|all"]["holm_minus"] for y in ["cvar", "cvar_c", "cvar_f", "union"])
      and tf(FP["mars|cvar_f|all"]) == (28, 43, 21, 12) and FP["mars|cvar_f|all"]["median"] == 2.1 and tf(FP["mars|cvar_c|all"]) == (28, 43, 23, 8) and FP["mars|cvar_c|all"]["median"] == 3.1
      and tf(FP["mars|cvar|all"]) == (24, 44, 10, 12) and FP["mars|cvar|all"]["median"] == 0.3
      and ("$20$ of $43$, $9$ and $12$, $-0.1\\%$) or under the common shock ($23$ of $43$, $13$ and $15$, $+0.6\\%$" in Q)
      and ("$18$ of $42$, $7$ and $14$, $-0.7\\%$" in Q)
      and ("$28$ of $43$, $21$ and $12$, $+2.1\\%$) and under the common shock ($28$ of $43$, $23$ and $8$, $+3.1\\%$), while under independent draws the two are level ($24$ of $44$, $10$ and $12$, $+0.3\\%$" in Q)
      and "28/43 (21/12), $+2.1\\%$" in P)
check("minutes: F 20, PSHI-J 26, cs 17; pilot: robust 45, F 20, PSHI-J 23 (the one-decimal medians 19.9, 16.5, 45.4, 19.5 and 22.5 are rounded half up as in the tables)",
      int(F["minutes"] + 0.5) == 20 and N["minutes"]["pshi_jcvar"] == 26 and int(N["cs_suite"]["minutes"] + 0.5) == 17 and "inserted & \\PSHIJcs & 20.8 & 11.8 & 18.0 & 20.8 & 21.0 & 22.6 & 19.1 & 17" in P
      and int(F["pilot_minutes"]["robust"] + 0.5) == 45 and int(F["pilot_minutes"]["f050"] + 0.5) == 20 and int(F["pilot_minutes"]["pshi_jcvar"] + 0.5) == 23
      and ("A run requires $20$ minutes, compared with $26$ for \\PSHI-J and $17$ for \\PSHIJcs" in Q) and ("$45$ minutes per run on these problems against $20$ for \\PSHI-F and $23$" in Q))
CO = F["coupling_order"]
check("coupling order on 33,771 collections: between on 87%, below indep 91%, above common 91%, median ratios 0.98 and 0.95",
      CO["collections"] == 33771 and round(100 * CO["f_between"]) == 87 and round(100 * CO["f_below_indep"]) == 91 and round(100 * CO["f_above_common"]) == 91
      and round(CO["median_ratio_f_over_indep"], 2) == 0.98 and round(CO["median_ratio_common_over_indep"], 2) == 0.95
      and ("Of the $33{,}771$ final collections of the campaigns that have a positive value under all three couplings, the factor value lies between the independent value and the common-shock value on $87\\%$, it lies below the independent value on $91\\%$, and above the common-shock value on $91\\%$. The median ratio to the independent value equals $0.98$ for the factor value and $0.95$ for the common-shock value" in Q)
      and ("the factor value lies between the independent value and the common-shock value on $87\\%$" in Q))
RU = F["rules"]
check("rules: R1 not met (within 3/8: dtlz4, penicillin, bc; vs shared-draw 7/8 6/1), R2 met (7, 8, 7, 7 of 8), R3 not met (0/8, 0/6, -25.8; control 0/8, 0/6, -31.4), R4 not met (30/52; 23/43 13/15)",
      RU["R1"]["within"] == 3 and sorted(RU["R1"]["within_problems"]) == ["bc", "dtlz4", "penicillin"] and tf(RU["R1"]["vs_sharedraw_common"]) == (7, 8, 6, 1) and not RU["R1"]["met"]
      and [RU["R2"]["not_worst"][y] for y in ["cvar", "cvar_c", "cvar_f", "union"]] == [[7, 8], [8, 8], [7, 8], [7, 8]] and RU["R2"]["met"]
      and tf(RU["R3"]["vs_sharedraw_common"]) == (0, 8, 0, 6) and round(RU["R3"]["vs_sharedraw_common"]["median"], 1) == -25.8 and tf(RU["R3"]["control"]) == (0, 8, 0, 6) and round(RU["R3"]["control"]["median"], 1) == -31.4 and not RU["R3"]["met"]
      and (RU["R4"]["within"], RU["R4"]["of"]) == (30, 52) and tf(RU["R4"]["vs_sharedraw_common"]) == (23, 43, 13, 15) and not RU["R4"]["met"]
      and "\\PSHI-F did not satisfy the rule that had been fixed before the run for becoming the default form. This rule required its seed mean to be within $2\\%$ of the better limiting form on each of the three path-wise yardsticks on three quarters of the problems, and this was the case on only $30$ of the $52$ problems" in P
      and ("$3$ of the eight problems of the pilot (DTLZ4, Penicillin and the constrained Branin--Currin problem), and on $30$ of $52$" in Q)
      and ("$7$ of the $8$ problems ($6$ and $1$) and on $23$ of the $43$ ($13$ and $15$" in Q)
      and "not the worst of \\PSHI-J, \\PSHIJcs\\ and the share-$1/2$ form on $7$, $8$, $7$ and $7$ of the eight problems" in Q
      and ("$6$ of the losses being significant after Holm's adjustment and the median being $-25.8\\%$, and it is beaten on all eight by the scalar symmetric form as well ($6$ losses, $-31.4\\%$" in Q)
      and "but it did not satisfy the rule for becoming the default form" in P and "a coupling-robust form, which satisfied its admissibility rule" in P)
if FV is not None:
    check("report_factor_pilot.py agrees with stage3_tables.py on the four verdicts and their counts",
          [FV["rules"][k]["met"] for k in ["R1", "R2", "R3", "R4"]] == [False, True, False, False] and FV["rules"]["R1"]["within"] == 3 and FV["rules"]["R4"]["within"] == 30
          and (FV["rules"]["R4"]["vs_sharedraw_common"]["better"], FV["rules"]["R4"]["vs_sharedraw_common"]["holm_plus"], FV["rules"]["R4"]["vs_sharedraw_common"]["holm_minus"]) == (23, 13, 15)
          and all(FV["rules"]["R2"]["not_worst"][y] == [7, 8] for y in ["indep", "factor", "union"]) and FV["rules"]["R2"]["not_worst"]["common"] == [8, 8]
          and FV["rules"]["R3"]["vs_sharedraw_common"]["better"] == 0 and FV["rules"]["R3"]["vs_sharedraw_common"]["holm_minus"] == 6 and FV["rules"]["R3"]["control"]["n"] == 8 and FV["rules"]["R3"]["control"]["holm_minus"] == 6
          and (FV["suite"]["PSHI-J|factor"]["better"], FV["suite"]["PSHI-J-cs|factor"]["better"], FV["suite"]["PSHI-J|indep"]["better"], FV["suite"]["PSHI-J|common"]["better"]) == (31, 41, 15, 37))
PI = F["pilot"]
check("share sweep vs PSHI-J: common +14.3/+30.2/+42.7, indep -1.3/-2.8/-4.7; f050 vs f025 factor 6/8 (0/0) +1.0, vs f075 5/8 (3/0) +0.5",
      [round(PI[f"{v}|cvar_c"]["median"], 1) for v in ["f025", "f050", "f075"]] == [14.3, 30.2, 42.7] and [round(PI[f"{v}|cvar"]["median"], 1) for v in ["f025", "f050", "f075"]] == [-1.3, -2.8, -4.7]
      and tf(PI["f050|f025|cvar_f"]) == (6, 8, 0, 0) and round(PI["f050|f025|cvar_f"]["median"], 1) == 1.0 and tf(PI["f050|f075|cvar_f"]) == (5, 8, 3, 0) and round(PI["f050|f075|cvar_f"]["median"], 1) == 0.5
      and ("$+14.3\\%$, $+30.2\\%$ and $+42.7\\%$ at $\\lambda=1/4$, $1/2$ and $3/4$) and a larger loss under independent draws ($-1.3\\%$, $-2.8\\%$ and $-4.7\\%$" in Q)
      and ("share-$1/4$ form on $6$ of $8$ problems, without a significant difference ($+1.0\\%$), and ahead of the share-$3/4$ form on $5$ of $8$ ($3$ and none, $+0.5\\%$" in Q))
check("robust vs f050: common 7/8 (2/0) +5.3, indep 2/8 (0/3) -0.6, factor 4/8 (0/1) -0.2; scalar form vs shared-draw common 7/8 (4/0) +4.5",
      tf(PI["robust|f050|cvar_c"]) == (7, 8, 2, 0) and round(PI["robust|f050|cvar_c"]["median"], 1) == 5.3 and tf(PI["robust|f050|cvar"]) == (2, 8, 0, 3) and round(PI["robust|f050|cvar"]["median"], 1) == -0.6
      and tf(PI["robust|f050|cvar_f"]) == (4, 8, 0, 1) and round(PI["robust|f050|cvar_f"]["median"], 1) == -0.2
      and tf(PI["mvscalar|cvar_c"]) == (7, 8, 4, 0) and round(PI["mvscalar|cvar_c"]["median"], 1) == 4.5
      and ("the robust form wins under the common shock ($7$ of $8$, $2$ and none, $+5.3\\%$), loses under independent draws ($2$ of $8$, none and $3$, $-0.6\\%$), and draws on the factor yardstick ($4$ of $8$, none and $1$, $-0.2\\%$)" in Q)
      and ("$7$ of the $8$ problems ($4$ and none, $+4.5\\%$" in Q) and "GMM$_4$ pending" not in Q and "had not finished" not in Q and "where both ran" not in Q)
check("lower-tail form behind the shared-draw form on the independent and factor yardsticks too",
      all(2 * PI[f"mvtail|{y}"]["better"] < PI[f"mvtail|{y}"]["n"] and PI[f"mvtail|{y}"]["holm_minus"] > PI[f"mvtail|{y}"]["holm_plus"] for y in ["cvar", "cvar_f"])
      and "The shared-draw form is not overtaken on the independent yardstick or on the factor yardstick either" in Q)
check("Table 4 and Table S-ranksall: the factor column and the two inserted rows", "indep. & common & factor & $J_{\\VaR}$ & $Q_{\\VaR}$ & union & $V_\\E$ & min" in P
      and "inserted & \\PSHI-F & 16.2 & 11.6 & 12.7 & " in P and "inserted & \\PSHIJcs & 20.8 & 11.8 & 18.0 & " in P
      and "inserted & \\PSHI-F & 16.2 & 11.6 & 12.7 & 20.3 & 20 & 44" in Q and "inserted & \\PSHIJcs & 20.8 & 11.8 & 18.0 & 22.6 & 17 & 45" in Q)
check("Table S-cs-pilot: the two ends differ by 19 to 120% under the common shock and by 4 to 30% under independent draws on ToyRobust and the GMM problems",
      (lambda rows: [tuple(int(v) for v in re.findall(r"\$([+-]\d+)", r.split(" & ")[1])) for r in rows]) ([l for l in open(os.path.join(os.path.dirname(a.numbers), "tab_common_rows.tex")) if l.split(" & ")[0] in ("ToyRobust", "GMM$_3$", "GMM$_4$", "GMM$_2$", "GMM$_2$, $4\\sigma$")])
      == [(19, -4), (111, -22), (115, -30), (91, -19), (120, -13)]
      and ("$19$ to $120\\%$ apart under the common shock and $4$ to $30\\%$" in Q))
if a.results_prefactor:
    _worst, _n = 0.0, 0
    for _d in sorted(glob.glob(os.path.join(a.results, "*", "rescore_check_v298.csv"))):
        _k = os.path.basename(os.path.dirname(_d)); _old = os.path.join(a.results_prefactor, _k, "final_summary.csv"); _new = os.path.join(a.results, _k, "final_summary.csv")
        if not (os.path.exists(_old) and os.path.exists(_new)): continue
        _A, _B = pd.read_csv(_new), pd.read_csv(_old)
        if "final_ehvr_realized_cvar_factor" not in _A.columns or not _A["final_ehvr_realized_cvar_factor"].notna().all(): continue
        if "final_ehvr_realized_cvar_factor" in _B.columns and _B["final_ehvr_realized_cvar_factor"].notna().any(): continue  # the old summary already carried the column
        _key = ["method", "init_seed"] if "init_seed" in _A.columns else ["method", "seed"]
        _m = _A.merge(_B, on=_key, suffixes=("_n", "_o")); _n += 1
        for _c in [c for c in _B.columns if c not in _key and _B[c].dtype.kind in "fi" and not c.endswith("_factor")]:
            _x, _y = _m[_c + "_n"].to_numpy(dtype=float), _m[_c + "_o"].to_numpy(dtype=float)
            with np.errstate(invalid="ignore"):
                _r = np.where(_x == _y, 0.0, np.abs(_x - _y) / np.maximum(np.abs(_y), 1e-300))
            _r = _r[~(np.isnan(_x) & np.isnan(_y))]; _r = np.where(np.isnan(_r), np.inf, _r)  # a value against a missing one counts as a change
            _worst = max(_worst, float(np.max(_r)) if len(_r) else 0.0)
    check(f"the factor re-score left every other column of the {_n} re-scored folders unchanged (largest relative difference {_worst:.1e} < 1e-15)",
          _n == 151 and _worst < 1e-15 and ("all other columns were left unchanged by the re-scoring, the largest relative difference being below $10^{-15}$" in Q))
# --- Tables 3 and 4 of the main paper (v69): every cell, from the per-problem means and the pairwise summaries
def _cell(b, n, hp, hm, med):
    m = f"{med:+.1f}"
    m = "+0.0" if m == "-0.0" else m
    return f"{int(b)}/{int(n)} ({int(hp)}/{int(hm)}), ${m}\\%$"
_COL = {"cvar": "final_ehvr_realized_cvar", "cvar_c": "final_ehvr_realized_cvar_common", "union": "final_ehvr_union_mvar_hv"}
def _rel_j(comp, y):
    """100 (PSHI-J / comparator - 1) per problem; both zero left out, a zero comparator counts as the largest difference"""
    A = MEANS.xs("pshi_jcvar", level="method")[_COL[y]]; B = MEANS.xs(comp, level="method")[_COL[y]]
    k = A.index.intersection(B.index); A, B = A[k], B[k]
    keep = ~((A == 0) & (B == 0)); A, B = A[keep], B[keep]
    return np.where(B != 0, 100 * (A / B.where(B != 0, np.nan) - 1), np.inf)
_ok, _n = True, 0
for _comp in ["mars", "path_ehvi_cs", "ergo2_mv", "qnehvi_nominal", "pshi_e", "pshi_cvar", "pshi_union"]:
    for _y in ("cvar", "cvar_c", "union"):
        _r = _rel_j(_comp, _y); _v = N["vsJ"][f"{_comp}|{_y}"]
        _s = _cell((_r > 0).sum(), len(_r), _v["holm_minus"], _v["holm_plus"], float(np.median(_r)))
        _ok &= (len(_r) == _v["n"]) and (_s in P); _n += 1
for _comp in ["pshi_jcvar", "mars", "ergo2_mv"]:
    for _y in ("cvar", "cvar_c", "union"):
        _d = N["cs_suite"]["pairs"][f"{_comp}|{_y}|all"]
        _ok &= _cell(_d["better"], _d["n"], _d["holm_plus"], _d["holm_minus"], _d["median"]) in P; _n += 1
        for _g in ("low", "high"):
            if _y == "union": continue
            _d = N["cs_suite"]["pairs"][f"{_comp}|{_y}|{_g}"]
            _ok &= _cell(_d["better"], _d["n"], _d["holm_plus"], _d["holm_minus"], _d["median"]) in P; _n += 1
for _comp in ["pshi_jcvar", "pshi_jcvar_cs", "mars", "path_ehvi_cs", "ergo2_mv"]:
    for _y in ("cvar", "cvar_c", "cvar_f", "union"):
        _d = N["factor"]["pairs"][f"{_comp}|{_y}|all"]
        _ok &= _cell(_d["better"], _d["n"], _d["holm_plus"], _d["holm_minus"], _d["median"]) in P; _n += 1
for _comp in ["mars", "ergo2_mv", "qnehvi_nominal", "pshi_e"]:
    for _y in ("cvar", "cvar_c"):
        for _g in ("low", "high"):
            _d = N["regime"][f"{_comp}|{_y}|{_g}"]
            _ok &= _cell(_d["better"], _d["n"], _d["holm_plus"], _d["holm_minus"], _d["median"]) in P; _n += 1
# the common-shock EHVI rows of PSHI-J_cs come from report_now_v298.py --complete and appear in Table S33 as well
_ehvi = [r"12/44 (6/26), $-5.0\%$ & 19/44 (9/13), $-0.2\%$", r"0/6 (0/6), $-14.9\%$ & 2/6 (1/0), $-5.3\%$ & 12/38 (6/20), $-2.9\%$ & 17/38 (8/13), $-0.1\%$"]
_ok &= all(s in P for s in _ehvi) and r"path-wise EHVI, common shock & common & 19/44 (9/13), $-0.2\%$" in Q
check(f"Tables 3 and 4 of the paper: all {_n} computed cells and the two rows of the common-shock EHVI match", _ok and _n == 78)
for doc, name in ((P, "paper"), (Q, "supplement")):
    check(f"no placeholder left in the {name}", len(re.findall(r"\\PHn(?![a-zA-Z])|\\PHc\{|\\PH\{", doc.split("\\begin{document}", 1)[1])) == 0)
print(f"{fails} failures")
sys.exit(fails)
