"""Post-processing utilities for final robust-design recommendation.

The acquisition functions in the paper use path-wise hypervolume improvement.
These utilities are deliberately different: they summarize the final *single-design*
choices a decision maker can make after optimization.

All objectives are assumed to be maximized. Convert minimization objectives before
calling these routines.
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from ._np_hypervolume import hypervolume, is_non_dominated

Array = np.ndarray


@dataclass(frozen=True)
class SurvivalContourResult:
    """Survival-contour approximation for a set of designs.

    Attributes
    ----------
    contours:
        Array of shape ``(n_designs, n_directions, n_objectives)`` containing
        threshold points on the empirical survival contour.
    probabilities:
        Array of shape ``(n_designs, n_directions)`` with empirical survival
        probabilities of the returned contour points.
    scores:
        Array of shape ``(n_designs, n_samples, n_directions)`` containing
        directional radial scores.  Large scores are better.
    """

    contours: Array
    probabilities: Array
    scores: Array


def simplex_directions(
    n_objectives: int,
    *,
    n_directions: int | None = None,
    divisions: int | None = None,
    min_component: float = 1e-6,
    seed: int = 0,
) -> Array:
    """Construct positive directions on the probability simplex.

    For two objectives, ``n_directions`` gives an evenly-spaced set of rays.
    For more objectives, ``divisions`` gives a deterministic simplex lattice;
    otherwise a reproducible Dirichlet design is returned.
    """

    if n_objectives < 2:
        raise ValueError("n_objectives must be at least 2")

    if n_objectives == 2 and n_directions is not None:
        if n_directions < 2:
            raise ValueError("n_directions must be at least 2 for two objectives")
        grid = np.linspace(min_component, 1.0 - min_component, int(n_directions))
        W = np.column_stack([grid, 1.0 - grid])
        return W / W.sum(axis=1, keepdims=True)

    if divisions is not None:
        divisions = int(divisions)
        if divisions < 1:
            raise ValueError("divisions must be positive")

        rows: list[list[float]] = []

        def rec(prefix: list[int], remaining: int, k: int) -> None:
            if k == 1:
                rows.append(prefix + [remaining])
                return
            for value in range(remaining + 1):
                rec(prefix + [value], remaining - value, k - 1)

        rec([], divisions, n_objectives)
        W = np.asarray(rows, dtype=float) / float(divisions)
        W = np.maximum(W, min_component)
        W = W / W.sum(axis=1, keepdims=True)
        return W

    if n_directions is None:
        n_directions = max(10, 5 * n_objectives)
    rng = np.random.default_rng(seed)
    W = rng.dirichlet(np.ones(n_objectives), size=int(n_directions))
    W = np.maximum(W, min_component)
    return W / W.sum(axis=1, keepdims=True)


def _validate_outcome_samples(Y_samples: Array) -> Array:
    Y = np.asarray(Y_samples, dtype=float)
    if Y.ndim != 3:
        raise ValueError("Y_samples must have shape (n_designs, n_samples, n_objectives)")
    if Y.shape[0] < 1 or Y.shape[1] < 1 or Y.shape[2] < 2:
        raise ValueError("Y_samples must contain at least one design, one sample, and two objectives")
    if not np.all(np.isfinite(Y)):
        raise ValueError("Y_samples contains non-finite values")
    return Y


def directional_scores(Y_samples_one_design: Array, ref_point: Array, directions: Array) -> Array:
    """Return radial survival scores for one design and several directions.

    For a direction ``d`` and reference point ``r``, a threshold point has the
    form ``r + t d``.  A realized outcome ``Y`` survives this threshold iff
    ``Y >= r + t d`` componentwise.  Therefore the largest threshold radius
    survived by ``Y`` is

    ``min_m (Y_m - r_m) / d_m``.

    The empirical alpha-survival threshold is the ``1-alpha`` quantile of this
    score distribution.
    """

    Y = np.asarray(Y_samples_one_design, dtype=float)
    ref = np.asarray(ref_point, dtype=float)
    D = np.asarray(directions, dtype=float)
    if Y.ndim != 2:
        raise ValueError("Y_samples_one_design must have shape (n_samples, n_objectives)")
    if ref.shape != (Y.shape[1],):
        raise ValueError("ref_point has incompatible shape")
    if D.ndim != 2 or D.shape[1] != Y.shape[1]:
        raise ValueError("directions has incompatible shape")
    D = np.maximum(D, 1e-12)
    D = D / D.sum(axis=1, keepdims=True)
    # shape: n_samples x n_directions x n_objectives
    ratios = (Y[:, None, :] - ref[None, None, :]) / D[None, :, :]
    return np.min(ratios, axis=2)


def survival_contour_from_samples(
    Y_samples_one_design: Array,
    ref_point: Array,
    directions: Array,
    *,
    alpha: float = 0.9,
) -> tuple[Array, Array, Array]:
    """Approximate one design's alpha-survival contour by directional rays.

    Parameters
    ----------
    Y_samples_one_design:
        Realized noisy/perturbed outcomes for one design, shape
        ``(n_samples, n_objectives)``.
    ref_point:
        Hypervolume reference point.  Directions are cast from this point.
    directions:
        Positive simplex directions, shape ``(n_directions, n_objectives)``.
    alpha:
        Required survival probability.  For maximization, each returned point
        ``ell`` approximately satisfies ``P(Y >= ell) >= alpha``.
    """

    if not (0.0 < alpha < 1.0):
        raise ValueError("alpha must be in (0, 1)")
    Y = np.asarray(Y_samples_one_design, dtype=float)
    ref = np.asarray(ref_point, dtype=float)
    D = np.asarray(directions, dtype=float)
    D = np.maximum(D, 1e-12)
    D = D / D.sum(axis=1, keepdims=True)
    scores = directional_scores(Y, ref, D)  # n_samples x n_directions
    t_alpha = np.quantile(scores, q=1.0 - alpha, axis=0)
    contours = ref[None, :] + t_alpha[:, None] * D
    probabilities = np.mean(np.all(Y[:, None, :] >= contours[None, :, :], axis=2), axis=0)
    return contours, probabilities, scores


def survival_contours_for_designs(
    Y_samples: Array,
    ref_point: Array,
    directions: Array,
    *,
    alpha: float = 0.9,
) -> SurvivalContourResult:
    """Approximate survival contours for all designs."""

    Y = _validate_outcome_samples(Y_samples)
    contours = []
    probs = []
    scores = []
    for i in range(Y.shape[0]):
        c_i, p_i, s_i = survival_contour_from_samples(Y[i], ref_point, directions, alpha=alpha)
        contours.append(c_i)
        probs.append(p_i)
        scores.append(s_i)
    return SurvivalContourResult(
        contours=np.asarray(contours, dtype=float),
        probabilities=np.asarray(probs, dtype=float),
        scores=np.asarray(scores, dtype=float),
    )


def robust_front_membership(
    contours: Array,
    ref_point: Array | None = None,
    *,
    discard_below_reference: bool = True,
) -> Array:
    """Return mask of contour points that lie on the final robust Pareto front.

    ``contours`` must have shape ``(n_designs, n_directions, n_objectives)``.
    The returned boolean mask has shape ``(n_designs, n_directions)``.
    """

    C = np.asarray(contours, dtype=float)
    if C.ndim != 3:
        raise ValueError("contours must have shape (n_designs, n_directions, n_objectives)")
    n_designs, n_directions, n_objectives = C.shape
    flat = C.reshape(-1, n_objectives)
    valid = np.ones(flat.shape[0], dtype=bool)
    if discard_below_reference and ref_point is not None:
        ref = np.asarray(ref_point, dtype=float)
        valid = np.all(flat > ref[None, :], axis=1)
    mask = np.zeros(flat.shape[0], dtype=bool)
    if np.any(valid):
        nd_valid = is_non_dominated(flat[valid])
        valid_idx = np.flatnonzero(valid)
        mask[valid_idx[nd_valid]] = True
    return mask.reshape(n_designs, n_directions)


def contour_hypervolume_by_design(
    contours: Array,
    ref_point: Array,
    *,
    mc_samples: int = 20000,
    seed: int | None = None,
) -> Array:
    """Hypervolume of each design's survival contour."""

    C = np.asarray(contours, dtype=float)
    if C.ndim != 3:
        raise ValueError("contours must have shape (n_designs, n_directions, n_objectives)")
    rng = np.random.default_rng(seed)
    hvs = []
    for i in range(C.shape[0]):
        hvs.append(hypervolume(C[i], ref_point, mc_samples=mc_samples, seed=int(rng.integers(0, 2**31 - 1))))
    return np.asarray(hvs, dtype=float)


def nondominated_share_by_design(front_mask: Array) -> Array:
    """Count share of each design among final robust nondominated contour points."""

    mask = np.asarray(front_mask, dtype=bool)
    total = int(mask.sum())
    if total == 0:
        return np.zeros(mask.shape[0], dtype=float)
    return mask.sum(axis=1).astype(float) / float(total)


def single_point_hv_2d(points: Array, ref_point: Array) -> Array:
    """Return the HV of each point alone for 2D or use rectangle volume generally."""

    P = np.asarray(points, dtype=float)
    ref = np.asarray(ref_point, dtype=float)
    return np.prod(np.maximum(P - ref[None, :], 0.0), axis=1)
