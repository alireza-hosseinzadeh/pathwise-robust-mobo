"""Plotting utilities for final robust-design reports."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


def _sorted_design_frame(df: pd.DataFrame, value_col: str) -> pd.DataFrame:
    return df.sort_values(value_col, ascending=False).reset_index(drop=True)


def plot_expected_hv_by_design(
    expected_hv_df: pd.DataFrame,
    out_file: str | Path,
    *,
    top_k: int | None = None,
    title: str = "Expected survival-contour hypervolume by design",
) -> None:
    """Create the first final-report chart.

    The plotted quantity is the bootstrap mean of the hypervolume of each
    design's alpha-survival contour.  Error bars are bootstrap confidence
    intervals if present in the input table.
    """

    df = _sorted_design_frame(expected_hv_df, "expected_survival_contour_hv")
    if top_k is not None:
        df = df.head(int(top_k))
    x = np.arange(len(df))
    y = df["expected_survival_contour_hv"].to_numpy(dtype=float)
    yerr = None
    lo_col = "expected_survival_contour_hv_ci_low"
    hi_col = "expected_survival_contour_hv_ci_high"
    if lo_col in df and hi_col in df:
        lo = df[lo_col].to_numpy(dtype=float)
        hi = df[hi_col].to_numpy(dtype=float)
        yerr = np.vstack([np.maximum(y - lo, 0.0), np.maximum(hi - y, 0.0)])

    fig, ax = plt.subplots(figsize=(max(6, 0.35 * len(df)), 4.5))
    ax.bar(x, y, yerr=yerr, capsize=3)
    ax.set_xticks(x)
    ax.set_xticklabels(df["design_id"].astype(str).tolist(), rotation=90)
    ax.set_xlabel("Design ID")
    ax.set_ylabel("Expected survival-contour HV")
    ax.set_title(title)
    fig.tight_layout()
    out = Path(out_file)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, bbox_inches="tight", dpi=200)
    plt.close(fig)


def plot_expected_share_by_design(
    expected_share_df: pd.DataFrame,
    out_file: str | Path,
    *,
    top_k: int | None = None,
    title: str = "Expected share of final robust nondominated contour points",
) -> None:
    """Create the second final-report chart."""

    df = _sorted_design_frame(expected_share_df, "expected_nondominated_share")
    if top_k is not None:
        df = df.head(int(top_k))
    x = np.arange(len(df))
    y = df["expected_nondominated_share"].to_numpy(dtype=float)
    yerr = None
    lo_col = "expected_nondominated_share_ci_low"
    hi_col = "expected_nondominated_share_ci_high"
    if lo_col in df and hi_col in df:
        lo = df[lo_col].to_numpy(dtype=float)
        hi = df[hi_col].to_numpy(dtype=float)
        yerr = np.vstack([np.maximum(y - lo, 0.0), np.maximum(hi - y, 0.0)])

    fig, ax = plt.subplots(figsize=(max(6, 0.35 * len(df)), 4.5))
    ax.bar(x, y, yerr=yerr, capsize=3)
    ax.set_xticks(x)
    ax.set_xticklabels(df["design_id"].astype(str).tolist(), rotation=90)
    ax.set_xlabel("Design ID")
    ax.set_ylabel("Expected nondominated-point share")
    ax.set_ylim(0.0, min(1.0, max(1e-12, y.max() * 1.2)))
    ax.set_title(title)
    fig.tight_layout()
    out = Path(out_file)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, bbox_inches="tight", dpi=200)
    plt.close(fig)


def write_default_final_report_plots(report_dir: str | Path, *, top_k: int | None = None) -> None:
    """Write the two standard final-recommendation plots from CSV outputs."""

    report_dir = Path(report_dir)
    hv_df = pd.read_csv(report_dir / "expected_hypervolume_by_design.csv")
    share_df = pd.read_csv(report_dir / "expected_share_by_design.csv")
    plot_expected_hv_by_design(
        hv_df,
        report_dir / "expected_survival_contour_hv_by_design.pdf",
        top_k=top_k,
    )
    plot_expected_share_by_design(
        share_df,
        report_dir / "expected_nondominated_share_by_design.pdf",
        top_k=top_k,
    )
