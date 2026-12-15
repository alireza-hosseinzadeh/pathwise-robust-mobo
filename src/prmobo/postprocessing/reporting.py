from __future__ import annotations

"""Final robust recommendation reports.

This module produces design-level outputs for the final decision maker.  It is
not an acquisition module.  It summarizes, for each returned design ``x``,

* the hypervolume of its alpha-survival contour;
* its share of the final robust nondominated contour points;
* expected and quantile outcomes;
* directional and marginal noisy worst-case realized outcomes.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Mapping

import numpy as np
import pandas as pd

from ._np_hypervolume import hypervolume
from prmobo.postprocessing.survival import (
    contour_hypervolume_by_design,
    nondominated_share_by_design,
    robust_front_membership,
    single_point_hv_2d,
    survival_contours_for_designs,
)

Array = np.ndarray


@dataclass(frozen=True)
class FinalRecommendationReport:
    final_designs: pd.DataFrame
    survival_contour_points: pd.DataFrame
    noisy_worst_case_points: pd.DataFrame
    expected_hypervolume_by_design: pd.DataFrame
    expected_share_by_design: pd.DataFrame


def _ci(values: Array, level: float = 0.95) -> tuple[float, float]:
    values = np.asarray(values, dtype=float)
    if values.size == 0:
        return float("nan"), float("nan")
    lower = (1.0 - level) / 2.0
    upper = 1.0 - lower
    return float(np.quantile(values, lower)), float(np.quantile(values, upper))


def _x_columns(X: Array) -> dict[str, Array]:
    return {f"x_{j}": X[:, j] for j in range(X.shape[1])}


def _objective_summary_columns(Y_samples: Array) -> dict[str, Array]:
    cols: dict[str, Array] = {}
    for m in range(Y_samples.shape[2]):
        vals = Y_samples[:, :, m]
        cols[f"mean_obj_{m}"] = vals.mean(axis=1)
        cols[f"q05_obj_{m}"] = np.quantile(vals, 0.05, axis=1)
        cols[f"q50_obj_{m}"] = np.quantile(vals, 0.50, axis=1)
        cols[f"q95_obj_{m}"] = np.quantile(vals, 0.95, axis=1)
        cols[f"marginal_worst_obj_{m}"] = vals.min(axis=1)
    return cols


def _bootstrap_indices(n_samples: int, n_bootstrap: int, seed: int | None) -> Array:
    rng = np.random.default_rng(seed)
    return rng.integers(0, n_samples, size=(n_bootstrap, n_samples))


def _nominal_summary(
    Y_samples: Array,
    ref_point: Array,
    directions: Array,
    *,
    alpha: float,
    hv_mc_samples: int,
    seed: int | None,
    discard_below_reference: bool,
) -> tuple[Array, Array, Array, Array, Array]:
    contour_result = survival_contours_for_designs(Y_samples, ref_point, directions, alpha=alpha)
    front_mask = robust_front_membership(
        contour_result.contours,
        ref_point,
        discard_below_reference=discard_below_reference,
    )
    share = nondominated_share_by_design(front_mask)
    hv = contour_hypervolume_by_design(
        contour_result.contours,
        ref_point,
        mc_samples=hv_mc_samples,
        seed=seed,
    )
    return contour_result.contours, contour_result.probabilities, front_mask, hv, share


def bootstrap_design_statistics(
    Y_samples: Array,
    ref_point: Array,
    directions: Array,
    *,
    alpha: float = 0.9,
    n_bootstrap: int = 500,
    ci_level: float = 0.95,
    hv_mc_samples: int = 20000,
    seed: int | None = 0,
    discard_below_reference: bool = True,
) -> Mapping[str, Array]:
    """Bootstrap design-level HV and robust-front-share statistics.

    The bootstrap resamples outcome/noise realizations.  The same bootstrap
    indices are used for every design, preserving any sample-index pairing if the
    samples were generated from common perturbation/noise paths.
    """

    Y = np.asarray(Y_samples, dtype=float)
    if Y.ndim != 3:
        raise ValueError("Y_samples must have shape (n_designs, n_samples, n_objectives)")
    n_designs, n_samples, _ = Y.shape
    idxs = _bootstrap_indices(n_samples, int(n_bootstrap), seed)
    hv_boot = np.zeros((n_bootstrap, n_designs), dtype=float)
    share_boot = np.zeros((n_bootstrap, n_designs), dtype=float)
    pf_any_boot = np.zeros((n_bootstrap, n_designs), dtype=float)
    rng = np.random.default_rng(None if seed is None else seed + 12345)

    for b, idx in enumerate(idxs):
        Yb = Y[:, idx, :]
        contours, _, front_mask, hv, share = _nominal_summary(
            Yb,
            ref_point,
            directions,
            alpha=alpha,
            hv_mc_samples=hv_mc_samples,
            seed=int(rng.integers(0, 2**31 - 1)),
            discard_below_reference=discard_below_reference,
        )
        hv_boot[b] = hv
        share_boot[b] = share
        pf_any_boot[b] = front_mask.any(axis=1).astype(float)

    hv_low = np.zeros(n_designs)
    hv_high = np.zeros(n_designs)
    share_low = np.zeros(n_designs)
    share_high = np.zeros(n_designs)
    for i in range(n_designs):
        hv_low[i], hv_high[i] = _ci(hv_boot[:, i], ci_level)
        share_low[i], share_high[i] = _ci(share_boot[:, i], ci_level)

    return {
        "hv_boot": hv_boot,
        "share_boot": share_boot,
        "expected_hv_mean": hv_boot.mean(axis=0),
        "expected_hv_ci_low": hv_low,
        "expected_hv_ci_high": hv_high,
        "expected_share_mean": share_boot.mean(axis=0),
        "expected_share_ci_low": share_low,
        "expected_share_ci_high": share_high,
        "pf_probability": pf_any_boot.mean(axis=0),
    }


def survival_contour_dataframe(
    X: Array,
    contours: Array,
    probabilities: Array,
    directions: Array,
    ref_point: Array,
    front_mask: Array,
) -> pd.DataFrame:
    rows = []
    n_designs, n_directions, n_objectives = contours.shape
    single_hv = single_point_hv_2d(contours.reshape(-1, n_objectives), ref_point).reshape(n_designs, n_directions)
    for i in range(n_designs):
        for k in range(n_directions):
            row: dict[str, float | int | bool] = {"design_id": i, "direction_id": k}
            for j in range(X.shape[1]):
                row[f"x_{j}"] = float(X[i, j])
            for m in range(n_objectives):
                row[f"direction_{m}"] = float(directions[k, m])
                row[f"contour_obj_{m}"] = float(contours[i, k, m])
            row["estimated_survival_probability"] = float(probabilities[i, k])
            row["single_point_hv"] = float(single_hv[i, k])
            row["on_robust_pareto_front"] = bool(front_mask[i, k])
            rows.append(row)
    return pd.DataFrame(rows)


def noisy_worst_case_dataframe(
    X: Array,
    Y_samples: Array,
    ref_point: Array,
    directions: Array,
    *,
    perturbed_X_samples: Array | None = None,
) -> pd.DataFrame:
    """Return realizable noisy worst-case samples for each design.

    Directional rows use the worst radial survival score along each reporting
    direction.  Marginal rows use the worst value of each objective separately.
    Marginal rows are diagnostic: worst values for different objectives need not
    co-occur.
    """

    from prmobo.postprocessing.survival import directional_scores

    X = np.asarray(X, dtype=float)
    Y = np.asarray(Y_samples, dtype=float)
    ref = np.asarray(ref_point, dtype=float)
    D = np.asarray(directions, dtype=float)
    rows = []
    n_designs, _, n_objectives = Y.shape
    for i in range(n_designs):
        scores = directional_scores(Y[i], ref, D)  # n_samples x n_directions
        for k in range(D.shape[0]):
            idx = int(np.argmin(scores[:, k]))
            row: dict[str, float | int | str] = {
                "design_id": i,
                "case_type": "directional",
                "direction_id": k,
                "sample_id": idx,
                "worst_score": float(scores[idx, k]),
            }
            for j in range(X.shape[1]):
                row[f"x_{j}"] = float(X[i, j])
            for m in range(n_objectives):
                row[f"direction_{m}"] = float(D[k, m])
                row[f"worst_obj_{m}"] = float(Y[i, idx, m])
            if perturbed_X_samples is not None:
                PX = np.asarray(perturbed_X_samples, dtype=float)
                for j in range(PX.shape[2]):
                    row[f"perturbed_x_{j}"] = float(PX[i, idx, j])
            rows.append(row)

        for m_worst in range(n_objectives):
            idx = int(np.argmin(Y[i, :, m_worst]))
            row = {
                "design_id": i,
                "case_type": f"marginal_obj_{m_worst}",
                "direction_id": -1,
                "sample_id": idx,
                "worst_score": float(Y[i, idx, m_worst]),
            }
            for j in range(X.shape[1]):
                row[f"x_{j}"] = float(X[i, j])
            for m in range(n_objectives):
                row[f"direction_{m}"] = np.nan
                row[f"worst_obj_{m}"] = float(Y[i, idx, m])
            if perturbed_X_samples is not None:
                PX = np.asarray(perturbed_X_samples, dtype=float)
                for j in range(PX.shape[2]):
                    row[f"perturbed_x_{j}"] = float(PX[i, idx, j])
            rows.append(row)
    return pd.DataFrame(rows)


def make_final_recommendation_report(
    X: Array,
    Y_samples: Array,
    ref_point: Array,
    directions: Array,
    *,
    alpha: float = 0.9,
    n_bootstrap: int = 500,
    ci_level: float = 0.95,
    hv_mc_samples: int = 20000,
    seed: int | None = 0,
    discard_below_reference: bool = True,
    perturbed_X_samples: Array | None = None,
) -> FinalRecommendationReport:
    """Build all final reporting tables for a set of returned designs."""

    X = np.asarray(X, dtype=float)
    Y = np.asarray(Y_samples, dtype=float)
    ref = np.asarray(ref_point, dtype=float)
    D = np.asarray(directions, dtype=float)
    if X.ndim != 2:
        raise ValueError("X must have shape (n_designs, n_inputs)")
    if Y.ndim != 3 or Y.shape[0] != X.shape[0]:
        raise ValueError("Y_samples must have shape (n_designs, n_samples, n_objectives)")
    if ref.shape != (Y.shape[2],):
        raise ValueError("ref_point has incompatible shape")

    contours, probabilities, front_mask, nominal_hv, nominal_share = _nominal_summary(
        Y,
        ref,
        D,
        alpha=alpha,
        hv_mc_samples=hv_mc_samples,
        seed=seed,
        discard_below_reference=discard_below_reference,
    )
    boot = bootstrap_design_statistics(
        Y,
        ref,
        D,
        alpha=alpha,
        n_bootstrap=n_bootstrap,
        ci_level=ci_level,
        hv_mc_samples=hv_mc_samples,
        seed=seed,
        discard_below_reference=discard_below_reference,
    )

    n_designs = X.shape[0]
    base = {
        "design_id": np.arange(n_designs, dtype=int),
        **_x_columns(X),
        "nominal_survival_contour_hv": nominal_hv,
        "expected_survival_contour_hv": boot["expected_hv_mean"],
        "expected_survival_contour_hv_ci_low": boot["expected_hv_ci_low"],
        "expected_survival_contour_hv_ci_high": boot["expected_hv_ci_high"],
        "nominal_nondominated_share": nominal_share,
        "expected_nondominated_share": boot["expected_share_mean"],
        "expected_nondominated_share_ci_low": boot["expected_share_ci_low"],
        "expected_nondominated_share_ci_high": boot["expected_share_ci_high"],
        "pf_probability": boot["pf_probability"],
        "n_survival_contour_points_on_front": front_mask.sum(axis=1),
        **_objective_summary_columns(Y),
    }
    final_designs = pd.DataFrame(base)
    expected_hv = final_designs[
        [
            "design_id",
            *[f"x_{j}" for j in range(X.shape[1])],
            "expected_survival_contour_hv",
            "expected_survival_contour_hv_ci_low",
            "expected_survival_contour_hv_ci_high",
            "nominal_survival_contour_hv",
        ]
    ].copy()
    expected_share = final_designs[
        [
            "design_id",
            *[f"x_{j}" for j in range(X.shape[1])],
            "expected_nondominated_share",
            "expected_nondominated_share_ci_low",
            "expected_nondominated_share_ci_high",
            "nominal_nondominated_share",
            "pf_probability",
        ]
    ].copy()
    contours_df = survival_contour_dataframe(X, contours, probabilities, D, ref, front_mask)
    worst_df = noisy_worst_case_dataframe(
        X,
        Y,
        ref,
        D,
        perturbed_X_samples=perturbed_X_samples,
    )
    return FinalRecommendationReport(
        final_designs=final_designs,
        survival_contour_points=contours_df,
        noisy_worst_case_points=worst_df,
        expected_hypervolume_by_design=expected_hv,
        expected_share_by_design=expected_share,
    )


def write_final_recommendation_report(report: FinalRecommendationReport, out_dir: str | Path) -> None:
    """Write all report tables to ``out_dir``."""

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    report.final_designs.to_csv(out / "final_designs.csv", index=False)
    report.survival_contour_points.to_csv(out / "survival_contour_points.csv", index=False)
    report.noisy_worst_case_points.to_csv(out / "noisy_worst_case_points.csv", index=False)
    report.expected_hypervolume_by_design.to_csv(out / "expected_hypervolume_by_design.csv", index=False)
    report.expected_share_by_design.to_csv(out / "expected_share_by_design.csv", index=False)
