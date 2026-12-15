#!/usr/bin/env python3
"""Figures of the manuscript and of the online supplement.

Each figure is drawn at its printed size (text width 6.53 in) with every label
at 8 pt or more, and saved as a vector PDF with embedded fonts.

    python make_paper_figures.py            # writes ../figs/fig_*.pdf

Requirements: Python 3.9 or later, numpy, pandas, matplotlib.

Figure and source of its data
  fig_main_comparison    Figure 1 of the main paper: (a) the ranks of data/text_numbers.json (as in Table 2),
                         (b, c) data/problem_method_means.csv, the mean over 20 seeds of every method on every
                         yardstick, per problem (problem_method_means.py --all-methods of the analysis code)
  fig_realisability      Figure S1: data/realizability_audit.csv, the summary written by
                         scripts/realizability_audit.py of the released code
  fig_fidelity           Figure S2: the values of Table S2
  fig_stall              Figure S3: data/fig_stall_data.csv, one row per iteration
  fig_commutation        Figure S4: data/commutation_example.csv, the output of
                         prototype_numpy/commutation_example.py of the released code
  fig_direction_law      Figure S5: data/direction_law_results.csv, the output of
                         scripts/direction_law_experiment.py of the released code
  fig_pilot_traj         Figure S6: data/fig_pilot_traj_data.csv, mean and standard
                         error per problem, yardstick, method and iteration
  fig_ranks_yardsticks   Figure S7: data/problem_method_means.csv
  fig_shift_common       Figure S8: the same file
"""
import json, os
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")
OUT = os.path.normpath(os.path.join(HERE, "..", "figs"))
os.makedirs(OUT, exist_ok=True)
W = 6.5                                    # inches; \textwidth is 6.53 in
plt.rcParams.update({"font.size": 9, "axes.titlesize": 9.5, "axes.labelsize": 9, "xtick.labelsize": 8.5,
                     "ytick.labelsize": 8.5, "legend.fontsize": 8.2, "figure.titlesize": 9.5,
                     "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42,
                     "axes.linewidth": 0.7, "lines.linewidth": 1.3})
BLUE, RED, GREY, GREEN, ORANGE, PURPLE = "#2b6ca3", "#c0392b", "#7f8c8d", "#27ae60", "#e67e22", "#8e44ad"
VERMILION, SKY = "#d55e00", "#0072b2"       # Okabe-Ito pair, distinguishable under colour-vision deficiency


def save(fig, name):
    fig.savefig(os.path.join(OUT, name)); plt.close(fig)


def realisability():
    """Figure S1: data/realizability_audit.csv, the output of scripts/realizability_audit.py
    of the released code (8,192 realizations, 64 vertices per design, the shared initial
    designs of seed 0): the median over MVaR vertices of the distance to the attainable set."""
    A = pd.read_csv(os.path.join(DATA, "realizability_audit.csv")).set_index("stem")
    bars = [("pshi_gmm2", "GMM$_2$\n$r{=}2$, $M{=}2$", SKY, "//"), ("pshi_dtlz2", "DTLZ2\n$r{=}6$, $M{=}2$", SKY, "//"),
            ("pshi_toy", "ToyRobust\n$r{=}1$, $M{=}2$", VERMILION, ""), ("pshi_gmm3", "GMM$_3$\n$r{=}2$, $M{=}3$", VERMILION, ""),
            ("reg_dtlz2_r1", "DTLZ2, rank 1\n$r{=}1$, $M{=}2$", VERMILION, ""), ("pshi_gmm4", "GMM$_4$\n$r{=}2$, $M{=}4$", "#8c1d04", "")]
    fig, ax = plt.subplots(figsize=(0.74 * W, 1.8))
    xs = np.arange(len(bars)); vals = [float(A.loc[k, "optimised_distance"]) for k, *_ in bars]
    b = ax.bar(xs, vals, color=[c for _, _, c, _ in bars], width=0.64, hatch=[h for *_, h in bars], edgecolor="white", linewidth=0)
    for r, v, (k, *_) in zip(b, vals, bars):
        ax.text(r.get_x() + r.get_width() / 2, v + 0.006, f"{v:.4f}" if v < 0.001 else f"{v:.3f}", ha="center", va="bottom", fontsize=7.8)
    ax.set_xticks(xs); ax.set_xticklabels([l for _, l, _, _ in bars], fontsize=7.2)
    ax.set_ylim(0, 0.40); ax.set_yticks([0, 0.1, 0.2, 0.3, 0.4])
    ax.set_ylabel("distance of the MVaR vertices\nto the attainable set\n(fraction of range)", fontsize=8)
    for x0, x1, lab in ((-0.4, 1.4, "$r\\geq M$"), (1.6, 4.4, "$r=M-1$"), (4.6, 5.4, "$r<M-1$")):
        ax.plot([x0, x1], [0.375, 0.375], color="black", lw=0.6); ax.text((x0 + x1) / 2, 0.385, lab, ha="center", va="bottom", fontsize=7.8)
    fig.tight_layout(pad=0.4); save(fig, "fig_realisability.pdf")


def ranks_and_shift():
    """Figures S7 and S8: data/problem_method_means.csv (every method's mean over 20 seeds
    on every yardstick, per distinct problem; problem_method_means.py --all-methods). Ranks are
    taken within the whole field of 32 methods on the problems that admit MARS, as in Table 4
    (stage3_tables.py), and fifteen methods are drawn: the ten of the second campaign and the
    five strongest of the comparators added in the third."""
    P = pd.read_csv(os.path.join(DATA, "problem_method_means.csv"))
    # the five added methods are those Table 4 shows (stage3_tables.py, "added_shown" of text_numbers.json: the five best
    # of the added comparators under the common shock); the file is copied next to the data when the tables are made
    added_five = ["ergo2_mv", "ivar_nehvi", "mars_ucb", "rmobo_iu", "path_ehvi"]
    tn = os.path.join(DATA, "text_numbers.json")
    if os.path.exists(tn):
        added_five = json.load(open(tn))["added_shown"]
    methods = ["pshi_jcvar", "pshi_cvar", "pshi_jvar", "pshi_mvar", "pshi_union", "mars", "worstcase_nehvi", "pshi_e",
               "expectation_nehvi", "qnehvi_nominal"] + list(added_five)
    label = {"pshi_jcvar": "PSHI-J", "pshi_cvar": "PSHI-CVaR", "pshi_jvar": "PSHI-J (VaR)", "pshi_mvar": "PSHI-MVaR",
             "pshi_union": "PSHI-U (union rule)", "mars": "MARS", "worstcase_nehvi": "worst-case NEHVI", "pshi_e": "PSHI-E",
             "expectation_nehvi": "expectation NEHVI", "qnehvi_nominal": "nominal qNEHVI", "ergo2_mv": "shared-draw moment NEHVI",
             "ivar_nehvi": "indep.-VaR NEHVI", "mars_ucb": "MARS-UCB variant", "rmobo_iu": "RMOBO-IU variant", "path_ehvi": "path-wise EHVI",
             "path_ehvi_cs": "path-wise EHVI, common shock", "rmobo_iu_al": "RMOBO-IU", "ergo2_ehvi": "ERGO-II",
             "bbox_inatsu_mm": "bounding box", "sparego_norm": "sParEGO", "mars_ucb_chv": "MARS-UCB", "mars_ts_path": "MARS-TS",
             "mars_multi_norm": "MARS, L=4", "bbox_inatsu": "bounding-box variant", "sparego": "sParEGO variant"}
    robust = {"pshi_jcvar", "pshi_cvar", "pshi_jvar", "pshi_mvar", "pshi_union", "worstcase_nehvi"}
    added = set(added_five)
    yard = [("final_ehvr_realized_cvar", "path-wise CVaR,\nindependent noise"),
            ("final_ehvr_realized_cvar_common", "path-wise CVaR,\ncommon shock"),
            ("final_ehvr_union_mvar_hv", "union-MVaR\n(Daulton et al.)")]
    withmars = P[P.method == "mars"].problem.unique(); ranks = {}; nprob = {}
    for col, _ in yard:
        T = P[P.problem.isin(withmars)].pivot(index="problem", columns="method", values=col)      # the whole field
        T = T[T.abs().sum(axis=1) > 0]; nprob[col] = len(T)
        ranks[col] = T.rank(axis=1, ascending=False).mean()                                          # ranks among the methods present
    k = P[P.problem.isin(withmars)].method.nunique()

    def spread(vals, gap=0.98):        # about one line of 8-point text at this height
        order = sorted(range(len(vals)), key=lambda i: vals[i]); pos = [0.0] * len(vals); last = -1e9
        for i in order:
            pos[i] = max(vals[i], last + gap); last = pos[i]
        shift = (sum(pos) - sum(vals)) / len(vals)
        return [q - shift for q in pos]
    # the four groups differ in colour and in marker shape (MARS also in its dashed line), and a legend keys them, so
    # they can be told apart without colour; the method names are set in a darker shade of their group's colour
    group = lambda m: "mars" if m == "mars" else ("added" if m in added else ("robust" if m in robust else "stoch"))
    style = {"robust": (BLUE, "-", "o", 4.5, "probabilistic robust"), "stoch": (ORANGE, "-", "^", 5.0, "stochastic or nominal"),
             "added": (GREEN, "-", "D", 4.0, "added in the third campaign"), "mars": ("black", "--", "s", 4.5, "MARS")}
    colour = lambda m: style[group(m)][0]
    ink = {BLUE: BLUE, ORANGE: "#a65b18", GREEN: "#1c7d45", "black": "black"}    # text at 4.5:1 or more on white
    fig, ax = plt.subplots(figsize=(W, 3.9)); xs = np.arange(len(yard))
    for m in methods:
        y = [ranks[c][m] for c, _ in yard]
        c, ls, mk, ms, _ = style[group(m)]
        lw, a, z = (2.8, 1.0, 5) if m == "pshi_jcvar" else (1.3, 0.8, 3)
        ax.plot(xs, y, ls=ls, marker=mk, color=c, lw=lw, alpha=a, zorder=z, ms=ms)
    for side, xi, ha, dx in [(0, xs[0], "right", -0.07), (-1, xs[-1], "left", 0.07)]:
        col = yard[side][0]; vals = [ranks[col][m] for m in methods]
        for m, yv, yl in zip(methods, vals, spread(vals)):
            ax.plot([xi, xi + dx * 0.8], [yv, yl], color=colour(m), lw=0.6, alpha=0.6)
            ax.text(xi + dx, yl, label[m], va="center", ha=ha, fontsize=8.0, color=ink[colour(m)],
                    fontweight="bold" if m == "pshi_jcvar" else "normal")
    # Nemenyi critical difference at the common-shock column: q_0.05 / sqrt(2) for the k methods of the field from the
    # studentized range with large df (3.780 for k = 32, 3.89 for k = 40), as stage3_tables.py computes it
    from scipy import stats as _st
    cd = float(_st.studentized_range.ppf(0.95, k, 1e5) / np.sqrt(2.0)) * np.sqrt(k * (k + 1) / (6 * nprob[yard[1][0]]))
    # the bar stands just right of the longest method name on the right, with its note right-aligned under it, and
    # the x range keeps the longest name on the left clear of the axis
    xcd = 3.715
    ax.plot([xcd, xcd], [7.0, 7.0 + cd], color="k", lw=2)
    ax.text(xcd + 0.012, 7.0 + cd + 1.0, f"critical\ndifference\n{cd:.1f}", fontsize=8.0, va="top", ha="right", multialignment="right")
    ax.set_xticks(xs); ax.set_xticklabels([n for _, n in yard]); ax.set_xlim(-1.70, 3.74)
    ax.invert_yaxis(); ax.set_ylabel(f"average rank among {k} methods (1 = best)")
    hs = [plt.Line2D([], [], color=c, ls=ls, marker=mk, ms=ms, lw=1.3, alpha=0.8, label=name) for c, ls, mk, ms, name in style.values()]
    fig.legend(handles=hs, loc="upper center", bbox_to_anchor=(0.5, 1.0), ncol=4, frameon=False, handlelength=2.6,
               columnspacing=1.5, handletextpad=0.5, borderaxespad=0.3)
    fig.tight_layout(pad=0.4, rect=(0, 0, 1, 0.93)); save(fig, "fig_ranks_yardsticks.pdf")

    fig, axes = plt.subplots(1, 2, figsize=(W, 2.62))
    for ax, base in zip(axes, ["qnehvi_nominal", "pshi_e"]):
        xs_, ys_ = [], []
        for k_, g in P.groupby("problem"):
            g = g.set_index("method")
            if "pshi_jcvar" not in g.index or base not in g.index: continue
            a, b = g.loc["pshi_jcvar"], g.loc[base]
            if b.final_ehvr_realized_cvar == 0 or b.final_ehvr_realized_cvar_common == 0: continue
            xs_.append(100 * (a.final_ehvr_realized_cvar / b.final_ehvr_realized_cvar - 1))
            ys_.append(100 * (a.final_ehvr_realized_cvar_common / b.final_ehvr_realized_cvar_common - 1))
        up = int(np.sum(np.array(ys_) > np.array(xs_)))          # counted before clipping, as stage3_tables.py counts it
        xs_, ys_ = np.clip(xs_, -40, 40), np.clip(ys_, -40, 40)
        ax.scatter(xs_, ys_, s=16, color=BLUE, alpha=0.8, linewidths=0)
        ax.axhline(0, color="k", lw=0.6); ax.axvline(0, color="k", lw=0.6); ax.plot([-40, 40], [-40, 40], ":", color="#888", lw=1)
        ax.text(40, -39, f"above the diagonal: {up}/{len(xs_)}", fontsize=8.5, ha="right")
        ax.set_xlabel(f"PSHI-J vs {label[base]},\nindependent noise (%)"); ax.set_ylabel(f"PSHI-J vs {label[base]},\ncommon shock (%)")
        ax.set_xlim(-42, 42); ax.set_ylim(-42, 42)
    fig.suptitle("One dot per problem: the robust form gains relative to the stochastic ones\nwhen the noise is shared", y=0.985)
    fig.tight_layout(pad=0.5, rect=(0, 0, 1, 0.925)); save(fig, "fig_shift_common.pdf")


def fidelity():
    # (problem, n designs, S, E-mean, Q-mean, E-cvar, Q-cvar): Table S2
    tab = [("ToyRobust", 4, 8, .57, .99, .25, .98), ("ToyRobust", 4, 64, .96, .99, .90, .98), ("ToyRobust", 10, 8, .75, .99, .54, .95),
           ("ToyRobust", 10, 64, .85, .99, .60, .95), ("GMM$_2$", 6, 8, .74, .90, .67, .91), ("GMM$_2$", 6, 64, .87, .90, .86, .91),
           ("GMM$_2$", 12, 8, .61, .90, .60, 1.0), ("GMM$_2$", 12, 64, .87, .90, .88, 1.0),
           ("GMM$_2$ at 4$\\times$ noise", 6, 8, .70, .88, .32, .95), ("GMM$_2$ at 4$\\times$ noise", 6, 64, .87, .89, .83, .95),
           ("GMM$_2$ at 4$\\times$ noise", 12, 8, .30, .85, .25, .96), ("GMM$_2$ at 4$\\times$ noise", 12, 64, .73, .86, .62, .95)]
    probs = ["ToyRobust", "GMM$_2$", "GMM$_2$ at 4$\\times$ noise"]
    fig, axes = plt.subplots(2, 3, figsize=(W, 4.5), sharey=True)
    for j, pr in enumerate(probs):
        sub = [t for t in tab if t[0] == pr]; labels = [f"$n$={t[1]}\n$S$={t[2]}" for t in sub]; x = np.arange(len(sub)); w = 0.36
        for i, (ke, kq, name) in enumerate([(3, 4, "expectation form"), (5, 6, "CVaR form")]):
            ax = axes[i, j]
            h1 = ax.bar(x - w / 2, [t[ke] for t in sub], w, color=GREY)
            h2 = ax.bar(x + w / 2, [t[kq] for t in sub], w, color=BLUE)
            ax.set_xticks(x); ax.set_xticklabels(labels); ax.set_ylim(0, 1.08); ax.axhline(1, color="k", lw=0.5, ls=":")
            ax.set_title(f"{pr}\n{name}", fontsize=8.8)
    fig.supylabel("rank correlation with the exact gain", fontsize=9, x=0.012)
    fig.supxlabel("designs so far ($n$), samples per acquisition ($S$)", fontsize=9, y=0.07)
    fig.legend([h1, h2], ["joint Monte Carlo (PSHI-E / PSHI-CVaR)", "product of CDFs + quadrature (PSHI-Q / PSHI-CVaR-Q)"],
               loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 0.0))
    fig.suptitle("Estimator accuracy with the TRUE function in place of the surrogate\n(higher is better, 1 = perfect)", y=0.99)
    fig.tight_layout(pad=0.4, rect=(0.02, 0.105, 1, 0.955)); save(fig, "fig_fidelity.pdf")


def stall():
    d = pd.read_csv(os.path.join(DATA, "fig_stall_data.csv")); it = d.iteration.to_numpy()
    fig, ax = plt.subplots(1, 2, figsize=(W, 3.75))
    ax[0].plot(it, d.ehvr_state, "-o", color="k", ms=4); ax[0].axvspan(3.5, 7.5, color=RED, alpha=0.12)
    lo, hi = d.ehvr_state.min(), d.ehvr_state.max()
    ax[0].text(5.5, lo + 0.06 * (hi - lo), "stuck for 5 iterations", ha="center", color=RED, fontsize=8.5)
    ax[0].set_xlabel("iteration (one new evaluation each)")
    ax[0].set_ylabel("robust hypervolume of the\ndesigns so far (EHVR)")
    ax[0].set_title("Rep-EHVI's progress on ToyRobust, seed 1")
    w = 0.27
    ax[1].plot(it, d.rep_ehvi_predicted_gain, "x--", color=RED, alpha=0.85, ms=5, lw=1, label="gain Rep-EHVI predicted for its pick")
    ax[1].bar(it - w, d.oracle_best_gain, w, label="best gain available among 64 random points", color=GREY)
    ax[1].bar(it, d.rep_ehvi_true_gain, w, label="true gain of Rep-EHVI's pick", color=RED)
    ax[1].bar(it + w, d.mars_true_gain, w, label="true gain of MARS's pick (same state)", color=BLUE)
    ax[1].set_xlabel("iteration"); ax[1].set_ylabel("one-step gain in EHVR\n(exact, from the true function)")
    ax[1].set_title("what was on offer vs what was taken")
    for a in ax: a.set_xticks([2, 4, 6, 8, 10])
    h, l = ax[1].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 0.0))
    fig.tight_layout(pad=0.4, rect=(0, 0.14, 1, 1)); save(fig, "fig_stall.pdf")


def commutation():
    """Figure S4: data/commutation_example.csv, written by prototype_numpy/commutation_example.py of the
    released code (ToyRobust, alpha = 0.9, 3,000 realizations, 3,000 directions, seed 1)."""
    d = pd.read_csv(os.path.join(DATA, "commutation_example.csv"))
    n = [f"{k} design" + ("s" if k > 1 else "") for k in d.n_designs]
    Umv, U, Q, J = d.U_var_union_mvar_hv.tolist(), d.U_cvar.tolist(), d.Q_cvar.tolist(), d.J_cvar.tolist()
    fig, ax = plt.subplots(figsize=(W, 3.35)); x = np.arange(3); w = 0.2
    ax.bar(x - 1.5 * w, Umv, w, label="MARS's score: hypervolume of the union of MVaR sets", color=ORANGE)
    ax.bar(x - 0.5 * w, U, w, label="$U$: union of per-design CVaR certificates", color=GREY)
    ax.bar(x + 0.5 * w, Q, w, label="$Q$: joint over designs, certified direction by direction", color=BLUE)
    ax.bar(x + 1.5 * w, J, w, label="$J$: CVaR of the realized front (our measure)", color=GREEN)
    ax.set_xticks(x); ax.set_xticklabels(n); ax.set_xlabel("designs in the collection (ToyRobust, $\\alpha = 0.9$)")
    ax.set_ylabel("hypervolume"); ax.legend(loc="upper left", frameon=True)
    ax.set_title("The same quantity computed in three orders: $U \\leq Q \\leq J$ always;\nMARS's score can be on either side")
    fig.tight_layout(pad=0.4); save(fig, "fig_commutation.pdf")


def direction_law():
    d = pd.read_csv(os.path.join(DATA, "direction_law_results.csv")); d = d[d.M == 3]
    series = [("sphere", "sphere, i.i.d.", "k", "-", "o"), ("sphere_sobol", "sphere, Sobol", "k", "--", "s"),
              ("simplex_stick", "simplex, Sobol stick-breaking", "#999999", "-", "^"),
              ("dirichlet", "simplex, i.i.d.", "#999999", ":", "v"), ("simplex_stick_iw", "simplex, Sobol, weighted", BLUE, "-", "D")]
    fronts = [("concave", "concave front ($\\sum y_m^2=1$)"), ("linear", "linear front ($\\sum y_m=1$)"),
              ("convex", "convex front ($\\sum\\sqrt{y_m}=1$)")]
    fig, axes = plt.subplots(1, 3, figsize=(W, 2.95), sharey=True); hs = []
    for ax, (fr, title) in zip(axes, fronts):
        for est, lab, c, ls, mk in series:
            s = d[(d.front == fr) & (d.estimator == est)].sort_values("L")
            h, = ax.plot(s.L, 100 * s.rmse, color=c, ls=ls, marker=mk, ms=3.8, lw=1.2, label=lab)
            if fr == "concave": hs.append(h)
        ax.set_xscale("log", base=2); ax.set_yscale("log"); ax.set_xticks([4, 16, 64, 256]); ax.set_xticklabels(["4", "16", "64", "256"])
        ax.grid(True, which="both", lw=0.4, color="#cccccc"); ax.set_title(title, fontsize=9); ax.set_xlabel("directions $L$")
    axes[0].set_ylabel("RMSE, % of hypervolume")
    fig.legend(hs, [s[1] for s in series], loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 0.0))
    fig.tight_layout(pad=0.4, rect=(0, 0.14, 1, 1)); save(fig, "fig_direction_law.pdf")


def pilot():
    d = pd.read_csv(os.path.join(DATA, "fig_pilot_traj_data.csv"))
    # each method has its own dash pattern and marker as well as its colour, so the six curves can be told apart
    # without colour (in greyscale or with a colour-vision deficiency); the markers of the six methods sit on
    # different iterations (every sixth, offset by the method's position) so that they never stack
    meth = [("pshi_e", "PSHI-E ($S$=256)", BLUE, 1.4, "-", "o", 4.0),
            ("pshi_q", "PSHI-Q ($S$=8, $K$=32)", PURPLE, 1.4, (0, (5, 1.6)), "s", 3.7),
            ("pshi_cvar_q", "PSHI-CVaR-Q", GREEN, 1.6, (0, (6, 1.5, 1.4, 1.5)), "^", 4.4),
            ("pshi_plus", "PSHI$^+$ (UCB)", ORANGE, 1.4, (0, (1.2, 1.3)), "D", 3.5),
            ("mars_lite", "MARS-lite", RED, 1.6, (0, (9, 2.5)), "v", 4.4),
            ("random", "random search", GREY, 1.4, (0, (4.5, 1.4, 1.2, 1.4, 1.2, 1.4)), "X", 4.6)]
    probs = [("toy", "ToyRobust"), ("gmm2", "GMM$_2$"), ("gmm2_noise4x", "GMM$_2$ at 4$\\times$ noise")]
    rows = [("mean", "expected HV"), ("cvar", "CVaR ($\\alpha$=0.9) of HV")]
    fig, axes = plt.subplots(2, 3, figsize=(W, 5.0)); hs = []
    for i, (meas, mname) in enumerate(rows):
        for j, (pk, pname) in enumerate(probs):
            ax = axes[i, j]
            for k, (mk, lab, c, lw, ls, marker, ms) in enumerate(meth):
                s = d[(d.problem == pk) & (d.measure == meas) & (d.method == mk)].sort_values("iteration")
                ax.fill_between(s.iteration, s.lo, s.hi, color=c, alpha=0.15, linewidth=0)
                h, = ax.plot(s.iteration, s["mean"], color=c, lw=lw, ls=ls, marker=marker, ms=ms, markevery=(k, 6),
                             mec="white", mew=0.5, label=lab)
                if i == 0 and j == 0: hs.append(h)
            ax.set_title(f"{pname}\n{mname}", fontsize=8.8); ax.set_xticks([0, 10, 20, 30])
            if i == 1: ax.set_xlabel("iteration")
            if j == 0: ax.set_ylabel("realized-front hypervolume")
    fig.legend(hs, [m[1] for m in meth], loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 0.0),
               handlelength=3.6)
    fig.suptitle("CSF3 pilot: 10 seeds $\\times$ 30 iterations, exact metric from 256 realizations (mean $\\pm$ s.e.)", y=0.99)
    fig.tight_layout(pad=0.4, rect=(0, 0.095, 1, 0.96)); save(fig, "fig_pilot_traj.pdf")


LOW_RANK = {"toy", "gmm3", "gmm3_a08", "gmm3_a07", "gmm4", "gmm4_a08"}      # the six configurations with r < M


def rel_to(P, comp, col, base="pshi_jcvar"):
    """100 (base / comp - 1) of the seed means per problem, on the problems both ran on. A problem on which
    both score zero is left out, and one on which only the comparator scores zero counts as +inf (the largest
    difference), as stage3_tables.py counts them."""
    A = P[P.method == base].set_index("problem")[col]; B = P[P.method == comp].set_index("problem")[col]
    k = A.index.intersection(B.index); A, B = A[k], B[k]
    keep = ~((A == 0) & (B == 0)); A, B = A[keep], B[keep]
    return pd.Series(np.where(B != 0, 100 * (A / B.where(B != 0, np.nan) - 1), np.inf), index=A.index)


def main_comparison():
    """Figure 1 of the main paper.
    (a) Average rank of nine main methods on four yardsticks, as in Table 2: text_numbers.json, ranks_field for
        the 40 methods of the field, and for the two forms that were each inserted as a 41st method
        cs_suite.rank33 and factor.cs_rank41_factor (PSHI-J_cs) and factor.rank41 (PSHI-F) (stage3_tables.py).
    (b, c) PSHI-J against five comparators, one dot per problem: 100 (J / comparator - 1) of the seed means in
        data/problem_method_means.csv, with the problems where both score zero left out."""
    tn = json.load(open(os.path.join(DATA, "text_numbers.json")))
    P = pd.read_csv(os.path.join(DATA, "problem_method_means.csv"))
    GREY_PT, RLOW, NOTE = "#8c8c8c", VERMILION, "#555555"
    yards = [("cvar", "independent draws", "o", "#0072B2"), ("cvar_c", "common shock", "s", "#E69F00"),
             ("cvar_f", "shared factor, $\\lambda=1/2$", "D", "#009E73"), ("union", "union-MVaR", "^", "#CC79A7")]
    rows = [("pshi_jcvar", "PSHI-J"), ("pshi_jcvar_cs", "PSHI-J$_\\mathrm{cs}$"), ("pshi_jcvar_factor", "PSHI-F"), None,
            ("mars", "MARS"), ("ivar_nehvi", "independent-VaR NEHVI"), None,
            ("path_ehvi_cs", "path-wise EHVI, common shock"), ("ergo2_mv", "shared-draw moment NEHVI"),
            ("qnehvi_nominal", "nominal qNEHVI"), ("pshi_e", "PSHI-E")]

    def rank(m, y):
        if m == "pshi_jcvar_cs":
            return tn["factor"]["cs_rank41_factor"]["cs"] if y == "cvar_f" else tn["cs_suite"]["rank33"][y]["cs"]
        if m == "pshi_jcvar_factor":
            return tn["factor"]["rank41"][y]["f"]
        return tn["ranks_field"][y][m]

    fig = plt.figure(figsize=(W, 4.45))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.12, 1.0], hspace=0.62, wspace=0.1, left=0.33, right=0.985,
                          top=0.91, bottom=0.16)
    ax = fig.add_subplot(gs[0, :])
    ys, y = [], 0.0
    for r in rows:
        if r is None:
            y += 0.45; continue
        ys.append((r, y)); y += 1.0
    for (m, lab), yy in ys:
        v = [rank(m, k) for k, *_ in yards]
        ax.plot([min(v), max(v)], [yy, yy], color="#cfcfcf", lw=1.0, zorder=1)
        for (k, name, mk, c), vv in zip(yards, v):
            ax.plot(vv, yy, mk, color=c, ms=5.4 if mk != "D" else 4.6, mec="white", mew=0.5, zorder=3)
    ax.set_yticks([yy for _, yy in ys]); ax.set_yticklabels([lab for (_, lab), _ in ys])
    ax.set_ylim(y - 0.4, -1.6)
    ax.set_xlim(24.5, 5.0); ax.set_xticks([5, 10, 15, 20]); ax.set_xlabel("average rank in the field (1 = best)")
    cd = tn["nemenyi_cd_field"]["cvar_c"]
    ax.plot([24.0, 24.0 - cd], [-1.0, -1.0], color="black", lw=2.0, solid_capstyle="butt")
    ax.text(24.0 - cd - 0.4, -1.0, f"Nemenyi critical difference {cd:.1f}", ha="left", va="center", fontsize=8.2)
    ax.text(1.0, -0.2, "better →", transform=ax.transAxes, ha="right", va="top", fontsize=8.2, color=NOTE)
    hs = [plt.Line2D([], [], marker=mk, ls="", color=c, ms=5.4 if mk != "D" else 4.6, label=name) for _, name, mk, c in yards]
    fig.legend(handles=hs, loc="lower left", bbox_to_anchor=(0.04, ax.get_position().y1 + 0.005), ncol=4, frameon=False,
               handletextpad=0.2, columnspacing=1.2, borderaxespad=0.0)

    comps = [("mars", "MARS"), ("path_ehvi_cs", "path-wise EHVI, common shock"), ("ergo2_mv", "shared-draw moment NEHVI"),
             ("qnehvi_nominal", "nominal qNEHVI"), ("pshi_e", "PSHI-E")]
    CLIP = 50.0; rng = np.random.default_rng(7)
    axb = fig.add_subplot(gs[1, 0]); axc = fig.add_subplot(gs[1, 1], sharey=axb)
    for a, (col, title) in zip((axb, axc), [("final_ehvr_realized_cvar", "Scored with independent draws"),
                                           ("final_ehvr_realized_cvar_common", "Scored under the common shock")]):
        for i, (comp, _) in enumerate(comps):
            r = rel_to(P, comp, col); y0 = len(comps) - 1 - i
            for low in (False, True):
                rr = r[[(p in LOW_RANK) == low for p in r.index]]
                if rr.empty: continue
                v = rr.to_numpy(dtype=float); j = rng.uniform(-0.1 if low else -0.17, 0.1 if low else 0.17, len(v))
                inside = np.abs(v) <= CLIP; c = RLOW if low else GREY_PT; mk = "D" if low else "o"
                a.scatter(v[inside], y0 + j[inside], s=15 if low else 9, marker=mk, color=c, alpha=1.0 if low else 0.6,
                          linewidths=0, zorder=3 if low else 2)
                a.scatter(np.clip(v[~inside], -CLIP, CLIP), y0 + j[~inside], s=17, marker=mk, facecolors="none",
                          edgecolors=c, linewidths=0.9, zorder=3)
            med = float(np.median(r))
            a.plot([med, med], [y0 - 0.32, y0 + 0.32], color="black", lw=2.2, zorder=4)
        a.axvline(0, color=NOTE, lw=0.7, zorder=1)
        a.set_xlim(-CLIP - 3, CLIP + 3); a.set_xticks([-40, -20, 0, 20, 40])
        a.set_xticklabels(["−40", "−20", "0", "+20", "+40"]); a.set_ylim(-1.0, len(comps) - 0.45)
        a.set_title(title, loc="left", fontsize=9)
        a.text(CLIP + 2, -0.97, "PSHI-J better →", ha="right", va="bottom", fontsize=8.2, color=NOTE)
    axb.set_yticks(range(len(comps))); axb.set_yticklabels([lab for _, lab in comps][::-1])
    plt.setp(axc.get_yticklabels(), visible=False)
    pb, pc = axb.get_position(), axc.get_position()
    fig.text((pb.x0 + pc.x1) / 2, pb.y0 - 0.068, "PSHI-J against the comparator (%)", ha="center", va="top")
    for a_, letter, x in ((ax, "a", 0.006), (axb, "b", 0.006), (axc, "c", axc.get_position().x0 - 0.012)):
        fig.text(x, a_.get_position().y1 + (0.016 if letter == "a" else 0.014), letter, fontsize=10, fontweight="bold",
                 ha="left" if letter != "c" else "right", va="bottom")
    h = [plt.Line2D([], [], marker="o", ls="", color=GREY_PT, ms=4, alpha=0.7, label="problems with $r\\geq M$"),
         plt.Line2D([], [], marker="D", ls="", color=RLOW, ms=4, label="the six configurations with $r<M$"),
         plt.Line2D([], [], marker="o", ls="", mfc="none", mec=GREY_PT, ms=4.5, label="beyond $\\pm50\\%$"),
         plt.Line2D([], [], marker="|", ls="", color="black", ms=9, mew=2.2, label="median")]
    fig.legend(handles=h, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.005), frameon=False, handletextpad=0.2,
               columnspacing=1.1)
    save(fig, "fig_main_comparison.pdf")


if __name__ == "__main__":
    realisability(); ranks_and_shift(); fidelity(); stall(); commutation(); direction_law(); pilot(); main_comparison()
    print("wrote", sorted(f for f in os.listdir(OUT) if f.endswith(".pdf")))
