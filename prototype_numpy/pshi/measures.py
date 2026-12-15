"""Hypervolume, its scalarisation representation, and the realised-front measures.

The identity at the heart of the method (Zhang & Golovin, 2020): for a finite
set ``F`` of outcome vectors and reference point ``r`` (maximisation),

    HV_r(F) = c_M * E_{w ~ Unif(S^{M-1}_+)} [ max_{y in F} s_w(y)^M ],
    s_w(y)  = min_m ( (y_m - r_m) / w_m )_+ ,
    c_M     = pi^{M/2} / (2^M Gamma(M/2 + 1))      (volume of the positive
                                                    orthant of the unit ball),

with ``w`` uniform on the positive part of the unit sphere.  The hypervolume
of a random front is therefore an expectation, over scalarisations, of the
*maximum scalarised value* -- a scalar random variable.  ``check_identity``
verifies the constant and the sampling numerically.
"""
from __future__ import annotations

import math
from typing import Dict

import numpy as np

Array = np.ndarray


# ---------------------------------------------------------------------------
# Exact hypervolume (maximisation, reference point r)
# ---------------------------------------------------------------------------

def pareto_mask(Y: Array) -> Array:
    n = Y.shape[0]
    keep = np.ones(n, bool)
    for i in range(n):
        if not keep[i]:
            continue
        dom = np.all(Y >= Y[i], axis=1) & np.any(Y > Y[i], axis=1)
        if dom.any():
            keep[i] = False
    return keep


def hypervolume(Y: Array, r: Array) -> float:
    """Exact hypervolume of the region dominated by ``Y`` and dominating ``r``."""
    Y = np.asarray(Y, float); r = np.asarray(r, float)
    if Y.ndim != 2 or Y.shape[0] == 0:
        return 0.0
    Y = Y[np.all(Y > r, axis=1)]
    if Y.shape[0] == 0:
        return 0.0
    Y = Y[pareto_mask(Y)]
    M = Y.shape[1]
    if M == 2:
        order = np.argsort(-Y[:, 0])
        total, prev = 0.0, r[1]
        for a, b in Y[order]:
            if b > prev:
                total += (a - r[0]) * (b - prev); prev = b
        return float(total)
    return _hv_recursive(Y, r)


def _hv_recursive(Y: Array, r: Array) -> float:
    """Slice-sweep hypervolume for M >= 3 (fine for the small fronts here)."""
    if Y.shape[1] == 2:
        return hypervolume(Y, r)
    # sweep along the last objective
    order = np.argsort(-Y[:, -1])
    Y = Y[order]
    total, prev_level = 0.0, None
    levels = Y[:, -1]
    for i in range(len(Y)):
        level = levels[i]
        nxt = levels[i + 1] if i + 1 < len(Y) else r[-1]
        if level <= r[-1]:
            break
        slab = level - max(nxt, r[-1])
        if slab <= 0:
            continue
        pts = Y[: i + 1, :-1]
        total += slab * hypervolume(pts, r[:-1])
    return float(total)


# ---------------------------------------------------------------------------
# Hypervolume scalarisation
# ---------------------------------------------------------------------------

def c_M(M: int) -> float:
    return math.pi ** (M / 2) / (2 ** M * math.gamma(M / 2 + 1))


def sample_directions(L: int, M: int, rng: np.random.Generator) -> Array:
    """``L x M`` directions uniform on the positive orthant of the unit sphere."""
    w = np.abs(rng.standard_normal((L, M)))
    return w / np.linalg.norm(w, axis=1, keepdims=True)


def hv_scalarize(Y: Array, r: Array, W: Array) -> Array:
    """``s_w(y)^M`` for every outcome row and direction: ``(..., N, L)``.

    ``Y`` is ``(..., N, M)``; ``W`` is ``(L, M)``.
    """
    M = Y.shape[-1]
    diff = (Y[..., :, None, :] - r) / W[None, :, :]        # (..., N, L, M)
    s = np.clip(diff.min(axis=-1), 0.0, None)               # (..., N, L)
    return s ** M


def max_scalarized(Y: Array, r: Array, W: Array) -> Array:
    """``max_i s_w(y_i)^M`` per direction: ``(..., L)``."""
    return hv_scalarize(Y, r, W).max(axis=-2)


def check_identity(Y: Array, r: Array, L: int = 20_000, seed: int = 0) -> Dict[str, float]:
    rng = np.random.default_rng(seed)
    W = sample_directions(L, Y.shape[1], rng)
    est = c_M(Y.shape[1]) * max_scalarized(Y, r, W).mean()
    exact = hypervolume(Y, r)
    return {"exact": exact, "scalarised": float(est),
            "rel_err": float(abs(est - exact) / max(exact, 1e-12))}


# ---------------------------------------------------------------------------
# Realised-front risk measures (the correct robust value), from exact outcomes
# ---------------------------------------------------------------------------

def cvar_lower(values: Array, alpha: float) -> float:
    """Mean of the worst ``1 - alpha`` fraction (hypervolume is maximised)."""
    v = np.sort(np.asarray(values, float).ravel())
    k = max(1, int(math.ceil(tail_size(v.size, alpha))))
    return float(v[:k].mean())


def realized_front_values(problem, X: Array, J: int, seed: int) -> Array:
    """Hypervolume of the realised front under ``J`` joint noise draws.

    Draw ``j`` implements every design at its ``j``-th perturbation (draws are
    independent across designs), so ``H_j`` is the hypervolume of outcomes that
    genuinely co-occur.  Common random numbers across calls with the same seed
    make one-step gains of candidates comparable.
    """
    X = np.asarray(X, float)
    xi = perturbations_by_design(problem, X.shape[0], J, seed)    # J x n x d
    Y = problem.f(problem.implemented(X[None, :, :], xi))         # J x n x M
    return np.array([hypervolume(Y[j], problem.ref_point) for j in range(J)])


def perturbations_by_design(problem, n: int, J: int, seed: int) -> Array:
    """``J x n x d`` perturbations with a separate stream per design index.

    Design ``i`` always receives the same ``J`` draws whatever ``n`` is, so
    adding a design never changes the realisations of the earlier ones.  That
    makes the realised-front hypervolume exactly monotone along a trajectory
    (the gate checks this) and the one-step gains exact rather than noisy.
    """
    cols = [problem.draw_perturbations((J,), np.random.default_rng(seed * 1_000_003 + 7919 * i))
            for i in range(n)]
    return np.stack(cols, axis=1) if n else np.zeros((J, 0, problem.dim))


def realized_front_risk(problem, X: Array, J: int, seed: int, alpha: float) -> Dict[str, float]:
    """Every measure of a collection from one set of ``J`` exact realisations.

    ``mean``/``cvar``/``var``: expectation, lower-tail CVaR and lower quantile
    of the realised-front hypervolume H (the realisable measures J);
    ``joint_mvar_hv``: hypervolume of the MVaR set of the realised front, Q_VaR;
    ``union_mvar_hv``: the yardstick of Daulton et al. (2022), the union of
    per-design MVaR sets (exact for M = 2, radial identity otherwise);
    ``nominal``: hypervolume of the nominal outcomes.
    """
    X = np.asarray(X, float); n = X.shape[0]; M = problem.M; r = problem.ref_point
    out = {"nominal": hypervolume(problem.f(X), r)}
    if n == 0:
        out.update(mean=0.0, cvar=0.0, var=0.0, joint_mvar_hv=0.0, union_mvar_hv=0.0)
        return out
    xi = perturbations_by_design(problem, n, J, seed)
    Y = problem.f(problem.implemented(X[None], xi))                     # J x n x M
    H = np.array([hypervolume(Y[j], r) for j in range(J)])
    out["mean"] = float(H.mean()); out["cvar"] = cvar_lower(H, alpha)
    out["var"] = float(radial_var(H, alpha))
    W = sample_directions(EVAL_DIRECTIONS, M, np.random.default_rng(seed + 11))
    out["joint_mvar_hv"] = joint_mvar_hv_from_outcomes(Y, r, alpha, W)
    out["union_mvar_hv"] = union_mvar_hv_from_outcomes(Y, r, alpha, W)
    return out


EVAL_DIRECTIONS = 256   # directions for the radial estimates in realized_front_risk


def joint_mvar_hv_from_outcomes(Y: Array, ref: Array, alpha: float, W: Array) -> float:
    """c_M E_w[VaR_alpha(max_i s_w(y_i)^M)]: hypervolume of the realised front's MVaR set.

    ``Y``: J x n x M exact outcomes (one row per realisation); ``W``: L x M directions.
    """
    Smax = hv_scalarize(Y, ref, W).max(axis=1)                          # J x L
    return float(c_M(Y.shape[-1]) * radial_var(Smax, alpha, axis=0).mean())


def union_mvar_hv_from_outcomes(Y: Array, ref: Array, alpha: float, W: Array) -> float:
    """Hypervolume of the union of per-design MVaR sets (Daulton et al. 2022).

    Exact for M = 2 through ``mvar_boundary_2d``; for other M the radial
    identity c_M E_w[max_i VaR_alpha(s_w(y_i)^M)] with the directions ``W``.
    """
    M = Y.shape[-1]
    if M == 2:
        B = np.vstack([mvar_boundary_2d(Y[:, i, :], alpha) for i in range(Y.shape[1])])
        return hypervolume(B, ref)
    per_design = radial_var(hv_scalarize(Y, ref, W), alpha, axis=0)     # n x L
    return float(c_M(M) * per_design.max(axis=0).mean())


def true_one_step_gains(problem, X: Array, C: Array, J: int, seed: int,
                        alpha: float) -> Dict[str, Array]:
    """True gain of adding each candidate in ``C`` to ``X``, on both measures.

    The candidates' perturbations are drawn from an independent stream so that
    every candidate is scored against the same ``J`` joint realisations of the
    incumbent designs (common random numbers).
    """
    X = np.asarray(X, float); C = np.asarray(C, float)
    xi = perturbations_by_design(problem, X.shape[0], J, seed)
    Yb = problem.f(problem.implemented(X[None, :, :], xi))         # J x n x M
    H0 = np.array([hypervolume(Yb[j], problem.ref_point) for j in range(J)])
    rng_c = np.random.default_rng(seed + 77)
    xic = problem.draw_perturbations((J,), rng_c)                 # J x d
    gains_mean = np.empty(C.shape[0]); gains_cvar = np.empty(C.shape[0])
    base_cvar = cvar_lower(H0, alpha)
    for i in range(C.shape[0]):
        yc = problem.f(problem.implemented(C[i][None, :], xic))   # J x M
        H1 = np.array([hypervolume(np.vstack([Yb[j], yc[j][None, :]]), problem.ref_point)
                       for j in range(J)])
        gains_mean[i] = H1.mean() - H0.mean()
        gains_cvar[i] = cvar_lower(H1, alpha) - base_cvar
    return {"mean": gains_mean, "cvar": gains_cvar, "H0_mean": float(H0.mean()),
            "H0_cvar": base_cvar}


# ---------------------------------------------------------------------------
# Radial representation of MVaR hypervolume and the three operator orderings
# ---------------------------------------------------------------------------

def tail_size(n: int, alpha: float) -> float:
    """``(1 - alpha) * n`` snapped to the nearest integer within rounding error
    (``(1 - 0.9) * 10`` is 0.9999999999999998 in floating point)."""
    x = (1.0 - float(alpha)) * int(n); r = round(x)
    return float(r) if abs(x - r) <= 1e-9 * max(1, int(n)) else x


def radial_var(v: Array, alpha: float, axis: int = 0) -> Array:
    """Lower alpha-quantile along ``axis``: the largest t with at least alpha*n
    values >= t, the (floor((1-alpha) n) + 1)-th smallest. Same convention as
    ``acquisitions.var_lower_axis`` and the torch package."""
    n = int(v.shape[axis]); idx = min(n - 1, int(math.floor(tail_size(n, alpha))))
    return np.take(np.sort(v, axis=axis), idx, axis=axis)


def commutation_measures(problem, X: Array, J: int, L: int, alpha: float, seed: int,
                         coupling: str = "independent") -> Dict[str, float]:
    """The same functional with the operators in different orders.

    ``coupling="independent"`` draws one perturbation per build and design (the
    paper's Definition 5.1); ``coupling="common"`` applies one draw per build to
    every design (the common shock). The union score U and the comonotone
    certificate C depend only on the per-design laws and are the same under both.

    With ``S_w^{(i)}(xi_i) = s_w(y_{x_i}(xi_i))^M`` and rho a law-invariant risk
    functional over the noise,

      U_rho = c_M E_w[ max_i rho_xi( S^{(i)}_w ) ]   union of marginal certificates
                                                  (rho = VaR: HV of the union of MVaR sets)
      Q_rho = c_M E_w[ rho_xi( max_i S^{(i)}_w ) ]   direction-wise joint certificate
                                                  (rho = VaR: HV of the collection's MVaR set;
                                                   rho = CVaR: the bound V^down)
      J_rho = rho_xi( c_M E_w[ max_i S^{(i)}_w ] )   the realised-front value V_rho

      C_rho = c_M E_w[ rho_V( max_i q_V(S^{(i)}_w) ) ]   the comonotone certificate:
                                                  the same risk of the max of the designs'
                                                  quantile functions, V uniform on (0, 1),
                                                  direction by direction (it need not be the
                                                  value of any one coupling of the draws)

    Theorem: U_rho <= Q_rho for every monotone rho; Q_rho <= J_rho for concave
    rho (CVaR^-).  The union rule is not comparable to J_rho in general.  Under
    every coupling the max of the S^{(i)}_w dominates the comonotone max
    stochastically (Frechet-Hoeffding), so U_CVaR <= C_CVaR <= Q_CVaR.
    """
    if coupling not in ("independent", "common"):
        raise ValueError(f"coupling must be 'independent' or 'common', got {coupling!r}")
    X = np.asarray(X, float); n, M = X.shape[0], problem.M
    rng = np.random.default_rng(seed)
    W = sample_directions(L, M, rng)
    xi = problem.draw_perturbations((J, n), rng)
    if coupling == "common":
        xi = np.repeat(xi[:, :1], n, axis=1)                       # the first design's draws, shared by all
    Y = problem.f(problem.implemented(X[None], xi))                # J x n x M
    Sc = hv_scalarize(Y, problem.ref_point, W)                     # J x n x L
    cm = c_M(M)
    Smax = Sc.max(axis=1)                                          # J x L
    U_var = cm * np.mean(np.max(radial_var(Sc, alpha, axis=0), axis=0))
    Q_var = cm * np.mean(radial_var(Smax, alpha, axis=0))
    k = max(1, int(math.ceil(tail_size(J, alpha))))
    U_cv = cm * np.mean(np.max(np.sort(Sc, axis=0)[:k].mean(axis=0), axis=0))
    Q_cv = cm * np.mean(np.sort(Smax, axis=0)[:k].mean(axis=0))
    como = np.max(np.sort(Sc, axis=0), axis=1)                    # J x L: rank-by-rank max of the designs' sorted draws
    C_cv = cm * np.mean(como[:k].mean(axis=0))
    C_mean = cm * np.mean(como.mean(axis=0))
    H = np.array([hypervolume(Y[j], problem.ref_point) for j in range(J)])
    return {"U_var_union_mvar_hv": float(U_var), "Q_var_joint_mvar_hv": float(Q_var),
            "U_cvar": float(U_cv), "C_cvar_comonotone": float(C_cv), "Q_cvar_Vdown": float(Q_cv),
            "J_cvar_realised": cvar_lower(H, alpha), "J_var_realised": float(radial_var(H, alpha)),
            "J_mean_realised": float(H.mean()), "C_mean_comonotone": float(C_mean)}


# ---------------------------------------------------------------------------
# The yardstick of Daulton et al. (2022): hypervolume of the union of the
# per-design MVaR sets. Exact for M = 2 (sorted-sample construction); the
# radial identity (Theorem radial) for any M.
# ---------------------------------------------------------------------------

def mvar_boundary_2d(Y: Array, alpha: float) -> Array:
    """Pareto boundary of the MVaR_alpha set of a 2-D sample ``Y`` (n x 2).

    z is in the MVaR set iff at least alpha*n sample points dominate it. Sort
    by y1 descending; for the j-th threshold z1 = y1_(j), the points with
    y1 >= z1 are the first j, and z2 is the k-th largest y2 among them
    (k = ceil(alpha n)). Returns the nondominated boundary points.
    """
    Y = np.asarray(Y, float); n = Y.shape[0]
    k = int(math.ceil(n - tail_size(n, alpha)))          # ceil(alpha n), rounding-safe
    order = np.argsort(-Y[:, 0]); y1 = Y[order, 0]; y2 = Y[order, 1]
    pts = []
    for j in range(k, n + 1):
        z2 = np.partition(y2[:j], j - k)[j - k]          # k-th largest of the first j
        pts.append((y1[j - 1], z2))
    P = np.array(pts)
    return P[pareto_mask(P)]


def union_mvar_hv(problem, X: Array, J: int, seed: int, alpha: float,
                  L: int = 2048) -> Dict[str, float]:
    """Both estimates of Daulton's yardstick for one collection, for checking
    the radial identity against the exact 2-D construction."""
    X = np.asarray(X, float)
    xi = perturbations_by_design(problem, X.shape[0], J, seed)
    Y = problem.f(problem.implemented(X[None], xi))                          # J x n x M
    W = sample_directions(L, problem.M, np.random.default_rng(seed + 23))
    per_design = radial_var(hv_scalarize(Y, problem.ref_point, W), alpha, axis=0)
    out = {"radial": float(c_M(problem.M) * per_design.max(axis=0).mean())}
    if problem.M == 2:
        out["exact_2d"] = union_mvar_hv_from_outcomes(Y, problem.ref_point, alpha, W)
    return out
