"""Bias--variance analysis under the two-level seeding protocol.

Design: ``N_INIT_SEEDS`` initialisation seeds index the shared initial
designs; for each, ``N_RUN_SEEDS`` run seeds index the algorithmic
randomness (GP fitting restarts, acquisition Monte Carlo, perturbation sets,
optimiser restarts, ...).  Let ``V[i, r]`` be the final EHVR of method ``m``
for init seed ``i`` and run seed ``r``.

Reported per method (for final EHVR and for AUC):

* grand mean and a cluster-robust standard error (runs within an init seed
  are dependent, so the SE uses the between-init variation of per-init
  means: ``SE = sd_i(mean_r V[i, .]) / sqrt(I)``);
* the one-way random-effects (law-of-total-variance) decomposition

      Var[V] = sigma_init^2 + sigma_run^2,

  with the unbiased ANOVA estimators ``MSW = mean_i var_r(V[i, .])``,
  ``MSB = R * var_i(mean_r V[i, .])``, ``sigma_run^2 = MSW``, and
  ``sigma_init^2 = max(0, (MSB - MSW) / R)``;
* the initialisation share ``ICC = sigma_init^2 / (sigma_init^2 +
  sigma_run^2)`` -- how much of the method's variability is inherited from
  the starting design rather than produced by the algorithm itself;
* if ``ORACLE_EHVR`` is configured: absolute bias ``= grand mean - oracle``
  and the decomposition ``MSE = bias^2 + sigma_init^2 + sigma_run^2``;
* always: the *relative* bias against ``BASELINE_METHOD`` -- the per-cell
  paired difference ``D[i, r] = V_m[i, r] - V_b[i, r]``, its grand mean,
  the same variance decomposition of ``D``, and a cluster-robust one-sided
  paired t-test on the per-init mean differences.
"""

from __future__ import annotations

import csv
import math
from typing import Dict, List, Sequence

import numpy as np
from scipy import stats

from ..config import Config
from .reporting import trapezoidal_auc


def _cells(results: Sequence[Dict[str, object]], method: str, metric: str
           ) -> Dict[int, Dict[int, float]]:
    table: Dict[int, Dict[int, float]] = {}
    for r in results:
        if str(r["method"]) != method:
            continue
        i = int(r.get("init_seed", r["seed"]))
        run = int(r.get("run_seed", 0))
        if metric == "final_ehvr":
            value = float(r["final_ehvr"])
        elif metric == "auc":
            value = trapezoidal_auc(r["ehvr_trajectory"])
        else:
            raise KeyError(metric)
        table.setdefault(i, {})[run] = value
    return table


def _matrix(table: Dict[int, Dict[int, float]]) -> np.ndarray:
    inits = sorted(table)
    runs = sorted({r for d in table.values() for r in d})
    V = np.full((len(inits), len(runs)), np.nan)
    for a, i in enumerate(inits):
        for b, r in enumerate(runs):
            if r in table[i]:
                V[a, b] = table[i][r]
    return V


def decompose(V: np.ndarray) -> Dict[str, float]:
    """Law-of-total-variance decomposition of an I x R cell matrix."""
    I, R = V.shape
    row_means = np.nanmean(V, axis=1)
    grand = float(np.nanmean(V))
    if R > 1:
        within = float(np.nanmean(np.nanvar(V, axis=1, ddof=1)))
    else:
        within = float("nan")
    between_of_means = float(np.var(row_means, ddof=1)) if I > 1 else 0.0
    if R > 1 and I > 1:
        msb = R * between_of_means
        sigma_init2 = max(0.0, (msb - within) / R)
    else:
        sigma_init2 = between_of_means
    sigma_run2 = within if R > 1 else float("nan")
    total = sigma_init2 + (sigma_run2 if R > 1 else 0.0)
    icc = sigma_init2 / total if total > 0 and R > 1 else float("nan")
    se_cluster = (math.sqrt(between_of_means / I) if I > 1
                  else float("nan"))
    return {
        "n_init_seeds": int(I),
        "n_run_seeds": int(R),
        "grand_mean": grand,
        "se_cluster_robust": se_cluster,
        "sigma2_init": float(sigma_init2),
        "sigma2_run": float(sigma_run2),
        "sigma2_total": float(total),
        "sd_init": float(math.sqrt(sigma_init2)),
        "sd_run": float(math.sqrt(sigma_run2)) if R > 1 else float("nan"),
        "init_share_icc": float(icc),
    }


def bias_variance_analysis(results: Sequence[Dict[str, object]],
                           cfg: Config) -> Dict[str, object]:
    methods = sorted({str(r["method"]) for r in results})
    baseline = cfg.BASELINE_METHOD
    out: Dict[str, object] = {"baseline": baseline, "methods": {}}

    base_tables = {metric: _cells(results, baseline, metric)
                   for metric in ("final_ehvr", "auc")}

    for m in methods:
        entry: Dict[str, object] = {}
        for metric in ("final_ehvr", "auc"):
            table = _cells(results, m, metric)
            V = _matrix(table)
            block = decompose(V)
            if cfg.ORACLE_EHVR is not None and metric == "final_ehvr":
                bias = block["grand_mean"] - float(cfg.ORACLE_EHVR)
                block["bias_vs_oracle"] = float(bias)
                block["mse_vs_oracle"] = float(
                    bias ** 2 + block["sigma2_total"]
                )
            # Relative bias against the baseline (paired per cell).
            if m != baseline and base_tables[metric]:
                bt = base_tables[metric]
                inits = sorted(set(table) & set(bt))
                diff_rows = []
                for i in inits:
                    runs = sorted(set(table[i]) & set(bt[i]))
                    if runs:
                        diff_rows.append(
                            [table[i][r] - bt[i][r] for r in runs]
                        )
                if diff_rows:
                    width = max(len(row) for row in diff_rows)
                    D = np.full((len(diff_rows), width), np.nan)
                    for a, row in enumerate(diff_rows):
                        D[a, : len(row)] = row
                    d_block = decompose(D)
                    row_means = np.nanmean(D, axis=1)
                    if row_means.size > 1:
                        t = stats.ttest_1samp(
                            row_means, popmean=0.0, alternative="greater"
                        )
                        d_block["paired_t_stat_cluster"] = float(t.statistic)
                        d_block["paired_t_pvalue_cluster"] = float(t.pvalue)
                    block["relative_to_baseline"] = {
                        "bias_mean_difference": d_block["grand_mean"],
                        **{k: v for k, v in d_block.items()
                           if k != "grand_mean"},
                    }
            entry[metric] = block
        out["methods"][m] = entry
    return out


def write_bias_variance_csvs(analysis: Dict[str, object], cfg: Config
                             ) -> None:
    from .loop import output_dir

    out = output_dir(cfg)
    with open(out / "bias_variance_summary.csv", "w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow([
            "method", "metric", "n_init_seeds", "n_run_seeds", "grand_mean",
            "se_cluster_robust", "sd_init", "sd_run", "init_share_icc",
            "bias_vs_oracle", "mse_vs_oracle",
            "bias_vs_baseline", "baseline_diff_sd_init",
            "baseline_diff_sd_run", "paired_t_pvalue_cluster",
        ])
        for m, entry in analysis["methods"].items():
            for metric, block in entry.items():
                rel = block.get("relative_to_baseline", {})
                writer.writerow([
                    m, metric, block["n_init_seeds"], block["n_run_seeds"],
                    block["grand_mean"], block["se_cluster_robust"],
                    block["sd_init"], block["sd_run"],
                    block["init_share_icc"],
                    block.get("bias_vs_oracle", float("nan")),
                    block.get("mse_vs_oracle", float("nan")),
                    rel.get("bias_mean_difference", float("nan")),
                    rel.get("sd_init", float("nan")),
                    rel.get("sd_run", float("nan")),
                    rel.get("paired_t_pvalue_cluster", float("nan")),
                ])


def format_bias_variance_report(analysis: Dict[str, object]) -> str:
    lines = ["", "=" * 76,
             "Bias--variance decomposition (final EHVR; two-level seeding)",
             "=" * 76,
             f"{'method':<20}{'mean':>10}{'sd_init':>10}{'sd_run':>10}"
             f"{'ICC':>8}{'bias_vs_base':>14}{'p (clust.)':>12}"]
    for m, entry in analysis["methods"].items():
        b = entry["final_ehvr"]
        rel = b.get("relative_to_baseline", {})
        lines.append(
            f"{m:<20}{b['grand_mean']:>10.4f}{b['sd_init']:>10.4f}"
            f"{b['sd_run']:>10.4f}{b['init_share_icc']:>8.3f}"
            f"{rel.get('bias_mean_difference', float('nan')):>14.4f}"
            f"{rel.get('paired_t_pvalue_cluster', float('nan')):>12.4g}"
        )
    lines.append("=" * 76)
    lines.append(
        "sd_init: variability inherited from initial designs; sd_run: "
        "variability produced\nby algorithmic randomness; ICC = share of "
        "total variance due to initialisation.\nbias_vs_base: grand mean of "
        "per-cell paired differences vs the baseline method\n(one-sided "
        "cluster-robust t-test over init seeds)."
    )
    return "\n".join(lines)


def print_bias_variance(analysis: Dict[str, object]) -> None:
    print(format_bias_variance_report(analysis))
