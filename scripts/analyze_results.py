#!/usr/bin/env python3
"""Standalone post-hoc analysis of a benchmark output folder.

Point this script at benchmark output and it recomputes the full statistical
comparison of all methods and renders the comparison plots, without re-running
anything. It accepts, interchangeably:

* a single run folder (containing ``results_checkpoint.pkl`` /
  ``trajectories.csv`` / ``resolved_config.json``);
* a **parent folder of parallel job folders** -- the layout produced when each
  method (and/or each seed block) runs as its own HPC job via
  ``scripts/run_<method>.py``: every immediate subfolder holding results is
  discovered and the records are merged into one exactly paired analysis;
* several folder addresses at once.

    python scripts/analyze_results.py output/toy_default
    python scripts/analyze_results.py output            # merge all job folders
    python scripts/analyze_results.py out/a out/b --baseline mars \
        --out combined_analysis --formats pdf png

Merging pairs records on ``(method, init_seed, run_seed)``; duplicate cells
(e.g. a re-submitted job) keep the first occurrence with a warning. Reporting
is read-only, so it can run while jobs are still writing (checkpoints are
written atomically).

Produces, under ``<folder>/analysis/`` by default:

Statistics
    * ``analysis_summary.txt``  -- paired tests (one-sided t + Wilcoxon,
      Holm-corrected iteration-wise), effect sizes, sample-efficiency
      hitting times, union-HV over-crediting, and -- when the folder holds
      a two-level (init seed x run seed) design -- the bias--variance
      decomposition with cluster-robust tests;
    * the same machine-readable CSV/JSON files as the benchmark writes
      (``stats_<method>_vs_<baseline>_*``, ``bias_variance_summary.csv``).

Plots
    * ``ehvr_trajectories``          mean EHVR +/- 2 SE bands per method
    * ``final_ehvr_box``             final-EHVR distribution per method
    * ``auc_box``                    trajectory-AUC distribution per method
    * ``paired_differences_forest``  mean paired difference vs baseline
                                     with 95% CI (final EHVR and AUC)
    * ``iterationwise_significance`` mean difference trajectory vs baseline
                                     with Holm-significant iterations marked
    * ``attainment_curves``          fraction of runs reaching the
                                     baseline's final EHVR by iteration
    * ``hitting_times_box``          hitting-time distributions
    * ``union_hv_gap``               union-HV over-crediting gap (D7)
    * ``bias_variance_decomposition``stacked sigma^2_init / sigma^2_run bars
                                     (two-level designs only)
    * ``timing``                     mean algorithm time per method

The script only reads the folder; it never modifies benchmark outputs.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import pickle
import sys
from collections import defaultdict
from contextlib import redirect_stdout
from pathlib import Path
from typing import Dict, List, Sequence

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from prmobo.benchmark.bias_variance import (  # noqa: E402
    bias_variance_analysis,
    format_bias_variance_report,
)
from prmobo.benchmark.reporting import (  # noqa: E402
    compute_statistical_analysis,
    format_comparison_report,
    trapezoidal_auc,
)
from prmobo.config import Config  # noqa: E402

METHOD_ORDER_HINT = [
    "rep_ehvi", "rep_ehvi_fixed", "rep_ehvi_si", "dir_rep_ei", "mars",
    "expectation_nehvi", "ivar_nehvi", "worstcase_nehvi", "qnehvi_nominal",
    "cma_es", "diff_evolution", "nsga2", "random",
]


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------

def _has_results(folder: Path) -> bool:
    return (folder / "results_checkpoint.pkl").exists() \
        or (folder / "trajectories.csv").exists()


def discover_result_folders(paths: List[Path]) -> List[Path]:
    """Resolve the given addresses to concrete run folders.

    Each address may itself be a run folder, or a parent whose immediate
    subfolders are run folders (one per parallel HPC job).
    """
    found: List[Path] = []
    for p in paths:
        if _has_results(p):
            found.append(p)
        else:
            subs = sorted(d for d in p.iterdir()
                          if d.is_dir() and _has_results(d))
            if not subs:
                raise FileNotFoundError(
                    f"No results_checkpoint.pkl / trajectories.csv in "
                    f"{p} or its immediate subfolders.")
            found.extend(subs)
    return found


def load_results_merged(folders: List[Path]) -> List[Dict[str, object]]:
    """Load and merge records from many job folders (paired dedup)."""
    merged: List[Dict[str, object]] = []
    seen = set()
    dupes = 0
    for folder in folders:
        for r in load_results(folder):
            key = (str(r["method"]),
                   int(r.get("init_seed", r["seed"])),
                   int(r.get("run_seed", 0)))
            if key in seen:
                dupes += 1
                continue
            seen.add(key)
            merged.append(r)
    if dupes:
        print(f"[merge] skipped {dupes} duplicate (method, init, run) "
              "records (kept first occurrence).")
    return merged


def load_results(folder: Path) -> List[Dict[str, object]]:
    """Load run records from the checkpoint pickle, else from the CSVs."""
    ckpt = folder / "results_checkpoint.pkl"
    if ckpt.exists():
        with open(ckpt, "rb") as fh:
            return list(pickle.load(fh))

    traj_csv = folder / "trajectories.csv"
    if not traj_csv.exists():
        raise FileNotFoundError(
            f"Neither results_checkpoint.pkl nor trajectories.csv found in "
            f"{folder}."
        )
    # Reconstruct the per-run records that the statistics need.
    rows = list(csv.DictReader(open(traj_csv)))
    grouped: Dict[tuple, List[dict]] = defaultdict(list)
    for row in rows:
        grouped[(row["method"], int(row["seed"]))].append(row)
    results = []
    for (method, seed), rws in grouped.items():
        rws.sort(key=lambda r: int(r["iteration"]))
        traj = [float(r["ehvr"]) for r in rws]
        gaps = [float(r["union_hv_gap"]) for r in rws]
        algo_t = [float(r["algorithm_time"]) for r in rws[1:]]
        results.append({
            "method": method,
            "seed": seed,
            "init_seed": seed // 1000 if seed >= 1000 else seed,
            "run_seed": seed % 1000 if seed >= 1000 else 0,
            "ehvr_trajectory": traj,
            "union_hv_gap_trajectory": gaps,
            "initial_ehvr": traj[0],
            "final_ehvr": traj[-1],
            "ehvr_gain": traj[-1] - traj[0],
            "final_union_hv_gap": gaps[-1],
            "algorithm_time_trajectory": algo_t,
            "total_algorithm_time": float(np.nansum(algo_t)),
            "total_evaluation_time": float("nan"),
        })
    return results


def load_config(folders: List[Path], baseline_override: str | None
                ) -> Config:
    cfg = Config()
    resolved = next((f / "resolved_config.json" for f in folders
                     if (f / "resolved_config.json").exists()), None)
    if resolved is not None:
        raw = json.load(open(resolved))
        for key, value in raw.items():
            if hasattr(cfg, key) and key not in ("DTYPE",):
                try:
                    setattr(cfg, key, value)
                except Exception:
                    pass
    n_steps = None
    if baseline_override:
        cfg.BASELINE_METHOD = baseline_override
    return cfg


def method_order(methods: Sequence[str]) -> List[str]:
    hint = {m: i for i, m in enumerate(METHOD_ORDER_HINT)}
    return sorted(methods, key=lambda m: (hint.get(m, 99), m))


def two_level(results: Sequence[Dict[str, object]]) -> bool:
    runs = {int(r.get("run_seed", 0)) for r in results}
    return len(runs) > 1


# ---------------------------------------------------------------------------
# Plot helpers
# ---------------------------------------------------------------------------

def _save(fig, out: Path, name: str, formats: Sequence[str]) -> None:
    for ext in formats:
        fig.savefig(out / f"{name}.{ext}", bbox_inches="tight", dpi=200)
    plt.close(fig)


def _color_map(methods: Sequence[str]):
    cmap = plt.get_cmap("tab10")
    return {m: cmap(i % 10) for i, m in enumerate(methods)}


def _cells_final(results, method, key="final_ehvr"):
    return np.array([float(r[key]) for r in results
                     if str(r["method"]) == method], dtype=float)


def _cluster_se_band(mat: np.ndarray, inits: np.ndarray) -> np.ndarray:
    """SE of the mean per iteration, clustered by init seed."""
    uniq = np.unique(inits)
    if mat.shape[0] < 2:
        return np.zeros(mat.shape[1])
    if len(uniq) < 2:
        return (np.nanstd(mat, axis=0, ddof=1)
                / np.sqrt(mat.shape[0]))
    per_init = np.stack([np.nanmean(mat[inits == i], axis=0)
                         for i in uniq])
    return np.nanstd(per_init, axis=0, ddof=1) / np.sqrt(len(uniq))


def plot_trajectories(results, methods, colors, out, formats):
    fig, ax = plt.subplots(figsize=(6.8, 4.4))
    for m in methods:
        rows = [r for r in results if str(r["method"]) == m]
        n_iter = min(len(r["ehvr_trajectory"]) for r in rows)
        mat = np.array([r["ehvr_trajectory"][:n_iter] for r in rows])
        inits = np.array([int(r.get("init_seed", r["seed"]))
                          for r in rows])
        mean = np.nanmean(mat, axis=0)
        se = _cluster_se_band(mat, inits)
        x = np.arange(n_iter)
        ax.plot(x, mean, label=m, color=colors[m], lw=1.8)
        ax.fill_between(x, mean - 2 * se, mean + 2 * se,
                        color=colors[m], alpha=0.15, lw=0)
    ax.set_xlabel("BO iteration")
    ax.set_ylabel("path-averaged robust hypervolume (EHVR)")
    ax.legend(fontsize=8, ncol=2)
    ax.grid(alpha=0.25)
    _save(fig, out, "ehvr_trajectories", formats)


def _box(ax, data, labels, colors_list):
    bp = ax.boxplot(data, tick_labels=labels, showmeans=True,
                    patch_artist=True, meanline=True)
    for patch, c in zip(bp["boxes"], colors_list):
        patch.set_facecolor(c)
        patch.set_alpha(0.45)
    for i, vals in enumerate(data):
        jitter = (np.random.default_rng(i).uniform(-0.08, 0.08, len(vals)))
        ax.plot(np.full(len(vals), i + 1) + jitter, vals, ".",
                color="black", ms=3, alpha=0.6)


def plot_final_boxes(results, methods, colors, out, formats):
    for key, name, ylabel in (
        ("final_ehvr", "final_ehvr_box", "final EHVR"),
        ("auc", "auc_box", "EHVR trajectory AUC"),
    ):
        fig, ax = plt.subplots(figsize=(0.9 * len(methods) + 2.2, 4.2))
        data = []
        for m in methods:
            rows = [r for r in results if str(r["method"]) == m]
            if key == "auc":
                data.append(np.array(
                    [trapezoidal_auc(r["ehvr_trajectory"]) for r in rows]))
            else:
                data.append(_cells_final(results, m, key))
        _box(ax, data, methods, [colors[m] for m in methods])
        ax.set_ylabel(ylabel)
        ax.tick_params(axis="x", rotation=45)
        ax.grid(alpha=0.25, axis="y")
        _save(fig, out, name, formats)


def plot_forest(analysis, methods, colors, out, formats):
    comps = analysis["comparisons"]
    plotted = [m for m in methods if m in comps]
    if not plotted:
        return
    for key, name, xlabel in (
        ("final", "paired_differences_forest",
         "mean paired difference in final EHVR vs baseline"),
        ("auc", "paired_differences_forest_auc",
         "mean paired difference in AUC vs baseline"),
    ):
        fig, ax = plt.subplots(figsize=(6.4, 0.5 * len(plotted) + 1.8))
        for k, m in enumerate(plotted):
            block = comps[m][key]
            s = block["summary_difference"]
            y = len(plotted) - 1 - k
            ax.errorbar(s["mean"], y,
                        xerr=[[s["mean"] - s["ci_low"]],
                              [s["ci_high"] - s["mean"]]],
                        fmt="o", color=colors[m], capsize=3)
            ax.annotate(f"p={block['paired_t']['pvalue']:.3g}",
                        (s["ci_high"], y), textcoords="offset points",
                        xytext=(6, -3), fontsize=7)
        ax.axvline(0.0, color="grey", lw=1, ls="--")
        ax.set_yticks(range(len(plotted)))
        ax.set_yticklabels(list(reversed(plotted)))
        ax.set_xlabel(f"{xlabel} ({analysis['baseline']}); "
                      "bars: 95% CI, one-sided t p-values")
        ax.grid(alpha=0.25, axis="x")
        _save(fig, out, name, formats)


def plot_iterationwise(analysis, methods, colors, out, formats):
    comps = analysis["comparisons"]
    plotted = [m for m in methods if m in comps]
    if not plotted:
        return
    fig, ax = plt.subplots(figsize=(6.8, 4.2))
    for m in plotted:
        rows = comps[m]["iteration_wise"]
        x = np.array([r["iteration"] for r in rows])
        mean = np.array([r["mean_difference"] for r in rows])
        lo = np.array([r["ci_low_difference"] for r in rows])
        hi = np.array([r["ci_high_difference"] for r in rows])
        sig = np.array([r["paired_t_holm_reject"] for r in rows])
        ax.plot(x, mean, color=colors[m], lw=1.6, label=m)
        ax.fill_between(x, lo, hi, color=colors[m], alpha=0.12, lw=0)
        if sig.any():
            ax.plot(x[sig], mean[sig], "o", color=colors[m], ms=4)
    ax.axhline(0.0, color="grey", lw=1, ls="--")
    ax.set_xlabel("BO iteration")
    ax.set_ylabel(f"EHVR difference vs {analysis['baseline']}")
    ax.set_title("markers: Holm-significant iterations "
                 "(one-sided paired t)", fontsize=9)
    ax.legend(fontsize=8, ncol=2)
    ax.grid(alpha=0.25)
    _save(fig, out, "iterationwise_significance", formats)


def plot_attainment(analysis, methods, colors, out, formats):
    comps = analysis["comparisons"]
    plotted = [m for m in methods if m in comps]
    if not plotted:
        return
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    for m in plotted:
        rows = comps[m]["sample_efficiency"]["attainment_curve"]
        x = [r["iteration"] for r in rows]
        y = [r["fraction_reached_baseline_final_ehvr"] for r in rows]
        ax.step(x, y, where="post", color=colors[m], label=m, lw=1.7)
    ax.set_xlabel("BO iteration")
    ax.set_ylabel(f"fraction of runs reaching {analysis['baseline']}'s "
                  "final EHVR")
    ax.set_ylim(-0.02, 1.02)
    ax.legend(fontsize=8)
    ax.grid(alpha=0.25)
    _save(fig, out, "attainment_curves", formats)


def plot_hitting_times(analysis, methods, colors, out, formats):
    comps = analysis["comparisons"]
    plotted = [m for m in methods if m in comps]
    if not plotted:
        return
    fig, ax = plt.subplots(figsize=(0.9 * len(plotted) + 2.2, 4.0))
    data, labels = [], []
    for m in plotted:
        rows = comps[m]["sample_efficiency"]["hitting_rows"]
        col = [r[f"{m}_hitting_iteration"] for r in rows]
        data.append(np.asarray(col, dtype=float))
        labels.append(m)
    _box(ax, data, labels, [colors[m] for m in plotted])
    ax.set_ylabel("iterations to reach baseline final EHVR\n"
                  "(censored runs at max+offset)")
    ax.tick_params(axis="x", rotation=45)
    ax.grid(alpha=0.25, axis="y")
    _save(fig, out, "hitting_times_box", formats)


def plot_union_gap(results, methods, colors, out, formats):
    if not any(np.isfinite(r.get("final_union_hv_gap", np.nan))
               for r in results):
        return
    fig, ax = plt.subplots(figsize=(6.8, 4.2))
    for m in methods:
        rows = [r for r in results if str(r["method"]) == m
                and "union_hv_gap_trajectory" in r]
        if not rows:
            continue
        n_iter = min(len(r["union_hv_gap_trajectory"]) for r in rows)
        mat = np.array([r["union_hv_gap_trajectory"][:n_iter]
                        for r in rows], dtype=float)
        ax.plot(np.arange(n_iter), np.nanmean(mat, axis=0),
                color=colors[m], label=m, lw=1.6)
    ax.set_xlabel("BO iteration")
    ax.set_ylabel("union-HV minus EHVR (over-crediting gap, D7)")
    ax.legend(fontsize=8, ncol=2)
    ax.grid(alpha=0.25)
    _save(fig, out, "union_hv_gap", formats)


def plot_bias_variance(bv, methods, colors, out, formats):
    entries = bv["methods"]
    plotted = [m for m in methods if m in entries]
    fig, ax = plt.subplots(figsize=(0.95 * len(plotted) + 2.4, 4.2))
    x = np.arange(len(plotted))
    init_var = np.array([entries[m]["final_ehvr"]["sigma2_init"]
                         for m in plotted])
    run_var = np.array([entries[m]["final_ehvr"]["sigma2_run"]
                        for m in plotted])
    ax.bar(x, init_var, color=[colors[m] for m in plotted], alpha=0.85,
           label=r"$\sigma^2_{\mathrm{init}}$ (initial design)")
    ax.bar(x, run_var, bottom=init_var,
           color=[colors[m] for m in plotted], alpha=0.35,
           hatch="//",
           label=r"$\sigma^2_{\mathrm{run}}$ (algorithmic)")
    for k, m in enumerate(plotted):
        icc = entries[m]["final_ehvr"]["init_share_icc"]
        ax.annotate(f"ICC={icc:.2f}", (k, init_var[k] + run_var[k]),
                    ha="center", va="bottom", fontsize=7)
    ax.set_xticks(x)
    ax.set_xticklabels(plotted, rotation=45, ha="right")
    ax.set_ylabel("variance of final EHVR")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.25, axis="y")
    _save(fig, out, "bias_variance_decomposition", formats)


def plot_timing(results, methods, colors, out, formats):
    fig, ax = plt.subplots(figsize=(0.9 * len(methods) + 2.2, 3.8))
    means = []
    for m in methods:
        vals = np.array([r.get("total_algorithm_time", np.nan)
                         for r in results if str(r["method"]) == m],
                        dtype=float)
        means.append(np.nanmean(vals))
    ax.bar(range(len(methods)), means,
           color=[colors[m] for m in methods], alpha=0.8)
    ax.set_xticks(range(len(methods)))
    ax.set_xticklabels(methods, rotation=45, ha="right")
    ax.set_ylabel("mean algorithm time per run [s]")
    ax.grid(alpha=0.25, axis="y")
    _save(fig, out, "timing", formats)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Statistical tests + comparison plots for a benchmark "
                    "output folder.")
    parser.add_argument("folders", nargs="+",
                        help="run folder(s), or parent folder(s) of "
                             "parallel per-method job folders")
    parser.add_argument("--baseline", default=None,
                        help="baseline method (default: from "
                             "resolved_config.json, else 'mars')")
    parser.add_argument("--out", default=None,
                        help="analysis output dir "
                             "(default: <folder>/analysis)")
    parser.add_argument("--formats", nargs="+", default=["pdf", "png"],
                        choices=["pdf", "png", "svg"])
    args = parser.parse_args()

    roots = [Path(f).expanduser().resolve() for f in args.folders]
    run_folders = discover_result_folders(roots)
    if args.out:
        out = Path(args.out).resolve()
    elif len(roots) == 1:
        out = roots[0] / "analysis"
    else:
        out = Path.cwd() / "analysis_combined"
    out.mkdir(parents=True, exist_ok=True)

    if len(run_folders) > 1:
        print(f"Merging {len(run_folders)} job folders:")
        for f in run_folders:
            print(f"  - {f}")
    results = load_results_merged(run_folders)
    cfg = load_config(run_folders, args.baseline)
    # Trajectory length from the data (needed for hitting-time censoring).
    cfg.ITERATIONS = max(len(r["ehvr_trajectory"]) for r in results) - 1

    methods = method_order({str(r["method"]) for r in results})
    colors = _color_map(methods)
    print(f"Loaded {len(results)} runs, methods: {', '.join(methods)}; "
          f"baseline = {cfg.BASELINE_METHOD}")

    report = io.StringIO()
    with redirect_stdout(report):
        print("Analysis of: " + "; ".join(str(f) for f in run_folders))
        print(f"Runs: {len(results)} | methods: {', '.join(methods)} | "
              f"baseline: {cfg.BASELINE_METHOD}")

    analysis = None
    if cfg.BASELINE_METHOD in methods and len(methods) >= 2:
        analysis = compute_statistical_analysis(results, cfg)
        from prmobo.benchmark.loop import output_dir  # noqa: F401
        # Write the machine-readable stats next to the plots.
        cfg_out = Config(**{**cfg.__dict__})
        cfg_out.OUTPUT_DIR = str(out.parent)
        cfg_out.CONFIG_NAME = out.name
        from prmobo.benchmark.reporting import (
            write_statistical_analysis_csvs,
        )
        write_statistical_analysis_csvs(analysis, cfg_out)
        with redirect_stdout(report):
            for comp in analysis["comparisons"].values():
                print(format_comparison_report(comp))
    else:
        with redirect_stdout(report):
            print("\nPaired statistics skipped: baseline "
                  f"{cfg.BASELINE_METHOD!r} not among the loaded methods.")

    bv = None
    if two_level(results):
        bv = bias_variance_analysis(results, cfg)
        from prmobo.benchmark.bias_variance import write_bias_variance_csvs
        cfg_out = Config(**{**cfg.__dict__})
        cfg_out.OUTPUT_DIR = str(out.parent)
        cfg_out.CONFIG_NAME = out.name
        write_bias_variance_csvs(bv, cfg_out)
        with redirect_stdout(report):
            print(format_bias_variance_report(bv))

    # ------------------------------------------------------------------
    plot_trajectories(results, methods, colors, out, args.formats)
    plot_final_boxes(results, methods, colors, out, args.formats)
    plot_union_gap(results, methods, colors, out, args.formats)
    plot_timing(results, methods, colors, out, args.formats)
    if analysis is not None:
        plot_forest(analysis, methods, colors, out, args.formats)
        plot_iterationwise(analysis, methods, colors, out, args.formats)
        plot_attainment(analysis, methods, colors, out, args.formats)
        plot_hitting_times(analysis, methods, colors, out, args.formats)
    if bv is not None:
        plot_bias_variance(bv, methods, colors, out, args.formats)

    summary_path = out / "analysis_summary.txt"
    summary_path.write_text(report.getvalue())
    print(report.getvalue())
    print(f"\nAnalysis written to: {out}")


if __name__ == "__main__":
    main()
