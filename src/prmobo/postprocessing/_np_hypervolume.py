from __future__ import annotations

import itertools
import numpy as np

Array = np.ndarray


def is_non_dominated(Y: Array) -> Array:
    """Return mask of non-dominated rows for maximization."""
    Y = np.asarray(Y, dtype=float)
    n = Y.shape[0]
    keep = np.ones(n, dtype=bool)
    for i in range(n):
        if not keep[i]:
            continue
        dominates_i = np.all(Y >= Y[i], axis=1) & np.any(Y > Y[i], axis=1)
        if np.any(dominates_i):
            keep[i] = False
    return keep


def pareto_front(Y: Array) -> Array:
    Y = np.asarray(Y, dtype=float)
    if len(Y) == 0:
        return Y
    return Y[is_non_dominated(Y)]


def hypervolume_2d(Y: Array, ref_point: Array) -> float:
    """Exact 2D hypervolume for maximization with a dominated reference point."""
    Y = pareto_front(np.asarray(Y, dtype=float))
    ref = np.asarray(ref_point, dtype=float)
    Y = Y[np.all(Y > ref, axis=1)]
    if len(Y) == 0:
        return 0.0
    # sort by first objective descending; non-dominated front then has second ascending
    Y = Y[np.argsort(-Y[:, 0])]
    hv = 0.0
    top_y = ref[1]
    for x, y in Y:
        if y > top_y:
            hv += max(x - ref[0], 0.0) * (y - top_y)
            top_y = y
    return float(max(hv, 0.0))


def hypervolume_mc(Y: Array, ref_point: Array, upper: Array | None = None, n_mc: int = 20000, seed: int | None = None) -> float:
    """Monte Carlo hypervolume for m >= 3 maximization.

    This is intended for diagnostics and quick experiments.  Use an exact library
    (e.g. BoTorch/PyGMO) for final large-scale reporting.
    """
    Y = pareto_front(np.asarray(Y, dtype=float))
    ref = np.asarray(ref_point, dtype=float)
    if len(Y) == 0:
        return 0.0
    if upper is None:
        upper = np.max(Y, axis=0)
    upper = np.asarray(upper, dtype=float)
    if np.any(upper <= ref):
        return 0.0
    rng = np.random.default_rng(seed)
    samples = rng.uniform(ref, upper, size=(n_mc, len(ref)))
    dominated = np.zeros(n_mc, dtype=bool)
    for y in Y:
        dominated |= np.all(samples <= y, axis=1)
    return float(np.mean(dominated) * np.prod(upper - ref))


def hypervolume(Y: Array, ref_point: Array, *, mc_samples: int = 20000, seed: int | None = None) -> float:
    Y = np.asarray(Y, dtype=float)
    ref_point = np.asarray(ref_point, dtype=float)
    if Y.size == 0:
        return 0.0
    if Y.shape[1] == 2:
        return hypervolume_2d(Y, ref_point)
    return hypervolume_mc(Y, ref_point, n_mc=mc_samples, seed=seed)


def hypervolume_improvement(Y_incumbent: Array, y_new: Array, ref_point: Array, **kwargs) -> float:
    Y_incumbent = np.asarray(Y_incumbent, dtype=float)
    y_new = np.asarray(y_new, dtype=float).reshape(1, -1)
    return hypervolume(np.vstack([Y_incumbent, y_new]), ref_point, **kwargs) - hypervolume(Y_incumbent, ref_point, **kwargs)
