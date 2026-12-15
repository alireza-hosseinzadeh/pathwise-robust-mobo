"""Reporting: CSV outputs and paired statistical analysis.

The paired analysis compares every non-baseline method against
``cfg.BASELINE_METHOD`` (default ``"mars"``) with the protocol of the paper:
one-sided paired t and Wilcoxon signed-rank tests on final EHVR, EHVR gain,
and AUC; iteration-wise paired tests with Holm--Bonferroni family-wise
correction; Cohen's d_z and common-language effect sizes; and the
sample-efficiency hitting-time / attainment analysis.
"""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
from scipy import stats

from ..config import Config


# ---------------------------------------------------------------------------
# Small statistical helpers
# ---------------------------------------------------------------------------

def safe_paired_ttest(diff: np.ndarray) -> Dict[str, float]:
    """One-sided paired t-test for H1: mean(method - baseline) > 0."""
    diff = np.asarray(diff, dtype=float)
    n = diff.size
    if n < 2 or np.allclose(diff, diff[0]):
        if n > 0 and np.allclose(diff, 0.0):
            return {"statistic": 0.0, "pvalue": 1.0}
        if n > 0 and np.all(diff > 0):
            return {"statistic": float("inf"), "pvalue": 0.0}
        if n > 0 and np.all(diff < 0):
            return {"statistic": float("-inf"), "pvalue": 1.0}
        return {"statistic": float("nan"), "pvalue": float("nan")}
    out = stats.ttest_1samp(diff, popmean=0.0, alternative="greater",
                            nan_policy="omit")
    return {"statistic": float(out.statistic), "pvalue": float(out.pvalue)}


def safe_wilcoxon(diff: np.ndarray) -> Dict[str, float]:
    """One-sided Wilcoxon signed-rank test for H1: median(diff) > 0."""
    diff = np.asarray(diff, dtype=float)
    diff = diff[np.isfinite(diff)]
    if diff.size == 0 or np.allclose(diff, 0.0):
        return {"statistic": 0.0, "pvalue": 1.0}
    try:
        out = stats.wilcoxon(diff, alternative="greater",
                             zero_method="wilcox", correction=False,
                             mode="auto")
        return {"statistic": float(out.statistic),
                "pvalue": float(out.pvalue)}
    except ValueError:
        return {"statistic": 0.0, "pvalue": 1.0}


def holm_bonferroni(pvalues: Sequence[float], alpha_level: float
                    ) -> Tuple[np.ndarray, np.ndarray]:
    """Holm--Bonferroni adjusted p-values and rejection decisions."""
    p = np.asarray(pvalues, dtype=float)
    m = p.size
    adjusted = np.full(m, np.nan, dtype=float)
    rejected = np.zeros(m, dtype=bool)

    valid_idx = np.where(np.isfinite(p))[0]
    if valid_idx.size == 0:
        return adjusted, rejected
    order = valid_idx[np.argsort(p[valid_idx])]
    m_valid = order.size

    running_max = 0.0
    for rank, gi in enumerate(order):
        adj = min(1.0, (m_valid - rank) * p[gi])
        running_max = max(running_max, adj)
        adjusted[gi] = running_max

    still = True
    for rank, gi in enumerate(order):
        threshold = alpha_level / (m_valid - rank)
        if still and p[gi] <= threshold:
            rejected[gi] = True
        else:
            still = False
    return adjusted, rejected


def mean_sd_se_ci(x: np.ndarray, confidence_level: float) -> Dict[str, float]:
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    n = x.size
    if n == 0:
        return {"n": 0, "mean": float("nan"), "sd": float("nan"),
                "se": float("nan"), "ci_low": float("nan"),
                "ci_high": float("nan")}
    mean = float(np.mean(x))
    sd = float(np.std(x, ddof=1)) if n > 1 else 0.0
    se = float(sd / math.sqrt(n))
    if n > 1:
        crit = float(stats.t.ppf(1.0 - (1.0 - confidence_level) / 2.0,
                                 df=n - 1))
        lo, hi = mean - crit * se, mean + crit * se
    else:
        lo = hi = mean
    return {"n": int(n), "mean": mean, "sd": sd, "se": se,
            "ci_low": float(lo), "ci_high": float(hi)}


def cohens_dz(diff: np.ndarray) -> float:
    diff = np.asarray(diff, dtype=float)
    diff = diff[np.isfinite(diff)]
    if diff.size < 2:
        return float("nan")
    sd = float(np.std(diff, ddof=1))
    if sd <= 0:
        return math.copysign(float("inf"), float(np.mean(diff))) \
            if np.mean(diff) != 0 else 0.0
    return float(np.mean(diff) / sd)


def common_language_effect_size(diff: np.ndarray) -> float:
    diff = np.asarray(diff, dtype=float)
    diff = diff[np.isfinite(diff)]
    if diff.size == 0:
        return float("nan")
    wins = np.sum(diff > 0)
    ties = np.sum(np.isclose(diff, 0.0))
    return float((wins + 0.5 * ties) / diff.size)


try:  # NumPy >= 2.0
    _np_trapezoid = np.trapezoid
except AttributeError:  # NumPy < 2.0 (e.g. CSF3 anaconda3/2023.09 ships 1.26)
    _np_trapezoid = np.trapz


def trapezoidal_auc(trajectory: Sequence[float]) -> float:
    y = np.asarray(trajectory, dtype=float)
    return float(_np_trapezoid(y, x=np.arange(y.size, dtype=float)))


def first_hitting_iteration(trajectory: Sequence[float], target: float,
                            censored_value: int) -> Tuple[int, bool]:
    y = np.asarray(trajectory, dtype=float)
    hits = np.where(y >= float(target))[0]
    if hits.size > 0:
        return int(hits[0]), False
    return int(censored_value), True


# ---------------------------------------------------------------------------
# Analysis
# ---------------------------------------------------------------------------

def _paired_by_seed(results: Sequence[Dict[str, object]],
                    method: str, baseline: str
                    ) -> Dict[tuple, Dict[str, Dict[str, object]]]:
    """Pair results on (init_seed, run_seed) cells."""
    paired: Dict[tuple, Dict[str, Dict[str, object]]] = {}
    for res in results:
        m = str(res["method"])
        if m in {method, baseline}:
            key = (int(res.get("init_seed", res["seed"])),
                   int(res.get("run_seed", 0)))
            paired.setdefault(key, {})[m] = res
    missing = [s for s, d in paired.items()
               if method not in d or baseline not in d]
    for s in missing:
        paired.pop(s)
    if not paired:
        raise ValueError(
            f"No seeds contain paired results for {method!r} vs {baseline!r}."
        )
    return paired


def _tested_block(diff: np.ndarray, confidence_level: float) -> Dict[str, object]:
    return {
        "summary_difference": mean_sd_se_ci(diff, confidence_level),
        "paired_t": safe_paired_ttest(diff),
        "wilcoxon": safe_wilcoxon(diff),
        "cohens_dz": cohens_dz(diff),
        "common_language_effect_size": common_language_effect_size(diff),
    }


def compute_comparison(results: Sequence[Dict[str, object]], method: str,
                       cfg: Config) -> Dict[str, object]:
    """Full paired analysis of ``method`` against ``cfg.BASELINE_METHOD``."""
    baseline = cfg.BASELINE_METHOD
    paired = _paired_by_seed(results, method, baseline)
    seeds = sorted(paired.keys())

    def series(m: str, key: str) -> np.ndarray:
        return np.array([paired[s][m][key] for s in seeds], dtype=float)

    final_diff = series(method, "final_ehvr") - series(baseline, "final_ehvr")
    gain_diff = series(method, "ehvr_gain") - series(baseline, "ehvr_gain")
    auc_m = np.array([trapezoidal_auc(paired[s][method]["ehvr_trajectory"])
                      for s in seeds])
    auc_b = np.array([trapezoidal_auc(paired[s][baseline]["ehvr_trajectory"])
                      for s in seeds])
    auc_diff = auc_m - auc_b

    n_steps = min(len(paired[s][m]["ehvr_trajectory"])
                  for s in seeds for m in (method, baseline))
    iteration_rows: List[Dict[str, float]] = []
    t_pvalues, w_pvalues = [], []
    for it in range(n_steps):
        m_iter = np.array(
            [paired[s][method]["ehvr_trajectory"][it] for s in seeds])
        b_iter = np.array(
            [paired[s][baseline]["ehvr_trajectory"][it] for s in seeds])
        diff = m_iter - b_iter
        t_res, w_res = safe_paired_ttest(diff), safe_wilcoxon(diff)
        summ = mean_sd_se_ci(diff, cfg.CONFIDENCE_LEVEL)
        iteration_rows.append({
            "iteration": int(it),
            f"{baseline}_mean": float(np.mean(b_iter)),
            f"{method}_mean": float(np.mean(m_iter)),
            "mean_difference": summ["mean"],
            "sd_difference": summ["sd"],
            "se_difference": summ["se"],
            "ci_low_difference": summ["ci_low"],
            "ci_high_difference": summ["ci_high"],
            "paired_t_stat": t_res["statistic"],
            "paired_t_pvalue": t_res["pvalue"],
            "wilcoxon_stat": w_res["statistic"],
            "wilcoxon_pvalue": w_res["pvalue"],
            "cohens_dz": cohens_dz(diff),
            "common_language_effect_size": common_language_effect_size(diff),
        })
        t_pvalues.append(t_res["pvalue"])
        w_pvalues.append(w_res["pvalue"])

    t_adj, t_rej = holm_bonferroni(t_pvalues, cfg.SIGNIFICANCE_LEVEL)
    w_adj, w_rej = holm_bonferroni(w_pvalues, cfg.SIGNIFICANCE_LEVEL)
    for i, row in enumerate(iteration_rows):
        row["paired_t_holm_adjusted_pvalue"] = float(t_adj[i])
        row["paired_t_holm_reject"] = bool(t_rej[i])
        row["wilcoxon_holm_adjusted_pvalue"] = float(w_adj[i])
        row["wilcoxon_holm_reject"] = bool(w_rej[i])

    censored_value = cfg.ITERATIONS + \
        cfg.SAMPLE_EFFICIENCY_CENSORED_VALUE_OFFSET
    hitting_rows, hitting_times, reached = [], [], []
    for s in seeds:
        target = float(paired[s][baseline]["final_ehvr"])
        hit, cen = first_hitting_iteration(
            paired[s][method]["ehvr_trajectory"], target, censored_value)
        hitting_rows.append({
            "init_seed": int(s[0]),
            "run_seed": int(s[1]),
            f"{baseline}_final_ehvr_target": target,
            f"{method}_hitting_iteration": int(hit),
            "reached": bool(not cen),
            "censored": bool(cen),
        })
        hitting_times.append(hit)
        reached.append(not cen)
    ht = np.asarray(hitting_times, dtype=float)
    rf = np.asarray(reached, dtype=bool)
    attainment = [{
        "iteration": int(j),
        "fraction_reached_baseline_final_ehvr": float(np.mean(ht <= j)),
        "n_reached": int(np.sum(ht <= j)),
        "n_seeds": int(len(seeds)),
    } for j in range(cfg.ITERATIONS + 1)]

    # Union-HV over-crediting diagnostic (D7): summarised per method.
    gap_m = np.array([paired[s][method].get("final_union_hv_gap", np.nan)
                      for s in seeds], dtype=float)

    return {
        "method": method,
        "baseline": baseline,
        "n_seeds": int(len(seeds)),
        "seeds": seeds,
        "final": _tested_block(final_diff, cfg.CONFIDENCE_LEVEL),
        "gain": _tested_block(gain_diff, cfg.CONFIDENCE_LEVEL),
        "auc": {**_tested_block(auc_diff, cfg.CONFIDENCE_LEVEL),
                "method_auc": auc_m, "baseline_auc": auc_b,
                "auc_difference": auc_diff},
        "iteration_wise": iteration_rows,
        "sample_efficiency": {
            "hitting_rows": hitting_rows,
            "attainment_curve": attainment,
            "reached_fraction": float(np.mean(rf)),
            "n_reached": int(np.sum(rf)),
            "n_seeds": int(len(seeds)),
            "hitting_time_summary_with_censoring_value":
                mean_sd_se_ci(ht, cfg.CONFIDENCE_LEVEL),
            "hitting_time_summary_reached_only":
                mean_sd_se_ci(ht[rf], cfg.CONFIDENCE_LEVEL),
            "censored_value": int(censored_value),
        },
        "union_hv_gap_summary": mean_sd_se_ci(gap_m, cfg.CONFIDENCE_LEVEL),
    }


def compute_statistical_analysis(results: Sequence[Dict[str, object]],
                                 cfg: Config) -> Dict[str, object]:
    methods = sorted({str(r["method"]) for r in results})
    comparisons = {}
    for m in methods:
        if m == cfg.BASELINE_METHOD:
            continue
        try:
            comparisons[m] = compute_comparison(results, m, cfg)
        except ValueError as err:
            print(f"[stats] skipping {m}: {err}")
    return {"baseline": cfg.BASELINE_METHOD, "comparisons": comparisons}


# ---------------------------------------------------------------------------
# CSV / console output
# ---------------------------------------------------------------------------

def _out(cfg: Config) -> Path:
    from .loop import output_dir  # local import to avoid a cycle

    return output_dir(cfg)


def write_trajectory_csv(results: Sequence[Dict[str, object]],
                         cfg: Config) -> None:
    path = _out(cfg) / "trajectories.csv"
    with open(path, "w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow([
            "method", "seed", "iteration", "ehvr", "ehvr_mode",
            "union_hv_gap", "contour_violation", "active_representatives",
            "algorithm_time", "evaluation_time",
            "ehvr_realized_mean", "ehvr_realized_cvar", "peak_rss_gb",
        ])
        nan = float("nan")
        for r in results:
            traj = r["ehvr_trajectory"]
            rmean = r.get("ehvr_realized_mean_trajectory") or []
            rcvar = r.get("ehvr_realized_cvar_trajectory") or []
            rss = r.get("peak_rss_trajectory") or []
            for it, ehvr in enumerate(traj):
                algo_t = (r["algorithm_time_trajectory"][it - 1]
                          if it > 0 else float("nan"))
                eval_t = (r["evaluation_time_trajectory"][it - 1]
                          if it > 0 else r["initial_evaluation_time"])
                writer.writerow([
                    r["method"], r["seed"], it, ehvr,
                    r["ehvr_modes"][it],
                    r["union_hv_gap_trajectory"][it],
                    r["contour_violation_trajectory"][it],
                    r["active_representatives_trajectory"][it],
                    algo_t, eval_t,
                    rmean[it] if it < len(rmean) else nan,
                    rcvar[it] if it < len(rcvar) else nan,
                    rss[it] if it < len(rss) else nan,
                ])


def write_final_summary_csv(results: Sequence[Dict[str, object]],
                            cfg: Config) -> None:
    path = _out(cfg) / "final_summary.csv"
    with open(path, "w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow([
            "method", "seed", "initial_ehvr", "final_ehvr", "ehvr_gain",
            "auc", "final_union_hv_gap", "total_algorithm_time",
            "total_evaluation_time", "wallclock_total_method_time",
            "final_ehvr_realized_mean", "final_ehvr_realized_cvar",
            "auc_realized_mean", "auc_realized_cvar",
            "final_ehvr_realized_var", "final_ehvr_joint_mvar_hv",
            "final_ehvr_union_mvar_hv",
            "final_ehvr_realized_mean_common", "final_ehvr_realized_cvar_common",
            "final_ehvr_realized_mean_factor", "final_ehvr_realized_cvar_factor",
        ])
        nan = float("nan")
        for r in results:
            rmean = r.get("ehvr_realized_mean_trajectory") or []
            rcvar = r.get("ehvr_realized_cvar_trajectory") or []
            writer.writerow([
                r["method"], r["seed"], r["initial_ehvr"], r["final_ehvr"],
                r["ehvr_gain"], trapezoidal_auc(r["ehvr_trajectory"]),
                r.get("final_union_hv_gap", float("nan")),
                r["total_algorithm_time"], r["total_evaluation_time"],
                r["wallclock_total_method_time"],
                r.get("final_ehvr_realized_mean", nan),
                r.get("final_ehvr_realized_cvar", nan),
                trapezoidal_auc(rmean) if rmean else nan,
                trapezoidal_auc(rcvar) if rcvar else nan,
                r.get("final_ehvr_realized_var", nan),
                r.get("final_ehvr_joint_mvar_hv", nan),
                r.get("final_ehvr_union_mvar_hv", nan),
                r.get("final_ehvr_realized_mean_common", nan),
                r.get("final_ehvr_realized_cvar_common", nan),
                r.get("final_ehvr_realized_mean_factor", nan),
                r.get("final_ehvr_realized_cvar_factor", nan),
            ])


def write_aggregate_summary_csv(results: Sequence[Dict[str, object]],
                                cfg: Config) -> None:
    path = _out(cfg) / "aggregate_summary.csv"
    methods = sorted({str(r["method"]) for r in results})
    with open(path, "w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow([
            "method", "n_seeds",
            "final_ehvr_mean", "final_ehvr_sd", "final_ehvr_se",
            "ehvr_gain_mean", "auc_mean", "auc_sd",
            "union_hv_gap_mean",
            "algorithm_time_mean", "evaluation_time_mean",
        ])
        for m in methods:
            rows = [r for r in results if str(r["method"]) == m]
            finals = np.array([r["final_ehvr"] for r in rows], dtype=float)
            gains = np.array([r["ehvr_gain"] for r in rows], dtype=float)
            aucs = np.array([trapezoidal_auc(r["ehvr_trajectory"])
                             for r in rows], dtype=float)
            gaps = np.array([r.get("final_union_hv_gap", np.nan)
                             for r in rows], dtype=float)
            algo = np.array([r["total_algorithm_time"] for r in rows],
                            dtype=float)
            evalt = np.array([r["total_evaluation_time"] for r in rows],
                             dtype=float)
            writer.writerow([
                m, len(rows),
                float(np.mean(finals)),
                float(np.std(finals, ddof=1)) if len(rows) > 1 else 0.0,
                float(np.std(finals, ddof=1) / math.sqrt(len(rows)))
                if len(rows) > 1 else 0.0,
                float(np.mean(gains)), float(np.mean(aucs)),
                float(np.std(aucs, ddof=1)) if len(rows) > 1 else 0.0,
                float(np.nanmean(gaps)),
                float(np.mean(algo)), float(np.mean(evalt)),
            ])


def write_statistical_analysis_csvs(analysis: Dict[str, object],
                                    cfg: Config) -> None:
    out = _out(cfg)
    for method, comp in analysis["comparisons"].items():
        prefix = f"stats_{method}_vs_{comp['baseline']}"
        with open(out / f"{prefix}_iterationwise.csv", "w",
                  newline="") as fh:
            rows = comp["iteration_wise"]
            writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
        with open(out / f"{prefix}_hitting_times.csv", "w",
                  newline="") as fh:
            rows = comp["sample_efficiency"]["hitting_rows"]
            writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
        with open(out / f"{prefix}_attainment.csv", "w", newline="") as fh:
            rows = comp["sample_efficiency"]["attainment_curve"]
            writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
        summary = {
            key: comp[key] for key in
            ("final", "gain", "union_hv_gap_summary")
        }
        summary["auc"] = {k: v for k, v in comp["auc"].items()
                          if not isinstance(v, np.ndarray)}
        summary["sample_efficiency"] = {
            k: v for k, v in comp["sample_efficiency"].items()
            if k not in ("hitting_rows", "attainment_curve")
        }
        with open(out / f"{prefix}_summary.json", "w") as fh:
            json.dump(summary, fh, indent=2, default=float)


def format_comparison_report(comp: Dict[str, object]) -> str:
    method, baseline = comp["method"], comp["baseline"]
    lines = [
        "",
        "=" * 68,
        f"Paired analysis: {method} vs {baseline} "
        f"(n = {comp['n_seeds']} seeds; H1: {method} > {baseline})",
        "=" * 68,
    ]
    for name, key in (("Final EHVR", "final"), ("EHVR gain", "gain"),
                      ("AUC", "auc")):
        block = comp[key]
        s = block["summary_difference"]
        lines.append(
            f"{name:<11} diff mean={s['mean']:+.4f} "
            f"[{s['ci_low']:+.4f}, {s['ci_high']:+.4f}] | "
            f"t p={block['paired_t']['pvalue']:.4g} | "
            f"Wilcoxon p={block['wilcoxon']['pvalue']:.4g} | "
            f"dz={block['cohens_dz']:.3f} | "
            f"CLES={block['common_language_effect_size']:.3f}"
        )
    se = comp["sample_efficiency"]
    lines.append(
        f"Sample-efficiency: reached baseline final EHVR in "
        f"{se['n_reached']}/{se['n_seeds']} seeds "
        f"(mean hitting iter incl. censored = "
        f"{se['hitting_time_summary_with_censoring_value']['mean']:.2f})"
    )
    gap = comp["union_hv_gap_summary"]
    lines.append(
        f"Union-HV over-crediting gap (D7), final iteration: "
        f"mean={gap['mean']:.4f} (se={gap['se']:.4f})"
    )
    n_rej = sum(1 for row in comp["iteration_wise"]
                if row["paired_t_holm_reject"])
    lines.append(
        f"Iteration-wise Holm-corrected paired-t rejections: "
        f"{n_rej}/{len(comp['iteration_wise'])} iterations"
    )
    return "\n".join(lines)


def print_statistical_analysis(analysis: Dict[str, object]) -> None:
    for comp in analysis["comparisons"].values():
        print(format_comparison_report(comp))


def print_aggregate_console_summary(results: Sequence[Dict[str, object]]
                                    ) -> None:
    methods = sorted({str(r["method"]) for r in results})
    print("\n" + "=" * 68)
    print(f"{'method':<20}{'final EHVR':>14}{'AUC':>14}{'algo time':>12}")
    print("-" * 68)
    for m in methods:
        rows = [r for r in results if str(r["method"]) == m]
        finals = np.array([r["final_ehvr"] for r in rows], dtype=float)
        aucs = np.array([trapezoidal_auc(r["ehvr_trajectory"])
                         for r in rows], dtype=float)
        algo = np.array([r["total_algorithm_time"] for r in rows],
                        dtype=float)
        print(f"{m:<20}{np.mean(finals):>14.4f}{np.mean(aucs):>14.4f}"
              f"{np.mean(algo):>11.1f}s")
    print("=" * 68)
