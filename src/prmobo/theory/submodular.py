"""EHVR as a monotone submodular set function, and its greedy analysis.

This module backs the *non-asymptotic lower bound* of the paper
(Theorem: submodular lower bound).  It is intentionally free of any torch /
botorch dependency so that the bound-validation experiments run anywhere.

Construction
------------
Fix a finite ground set ``V = {x_1, ..., x_N}`` of designs and, for every
design ``i``, ``K`` independent perturbed outcome draws

    ``Y[i, k, :] = f(T(x_i, xi_k^{(i)})),   xi_k^{(i)} ~ P_xi  (i.i.d.)``.

Pairing draws by the path index ``k`` couples the product perturbation law
across designs (each design keeps its own independent stream), so

    ``g(S) = mean_k HV({Y[i, k, :] : i in S}; r)``

is the common-random-number path estimator of the path-averaged robust
hypervolume EHVR(S; r) (paper, Eq. (ehvr-direct)).  For every fixed path
``k`` the map ``S -> HV(union of boxes [r, Y[i,k]])`` is a coverage function
with respect to Lebesgue measure, hence normalised, monotone and submodular;
these properties are preserved by averaging.  *The estimator therefore
inherits exact monotone submodularity at any finite K* -- the guarantee of
the paper applies verbatim to the estimated objective, and the empirical
submodularity check below must pass to machine precision.

Total curvature (Conforti & Cornuejols, 1984)
---------------------------------------------
    ``c = 1 - min_{x in V+} g(x | V \\ {x}) / g({x})``,

with ``V+ = {x : g({x}) > 0}``; elements with ``g({x}) = 0`` have zero
marginal value onto every set (by submodularity) and are discarded.
``c = 0`` iff g is modular on V (disjoint dominated regions almost surely);
``c -> 1`` under strong overlap.

Greedy guarantee with per-step errors
-------------------------------------
``kappa_c(T) = (1/c) * (1 - (1 - c/T)^T)`` is the non-asymptotic greedy
constant; ``kappa_c(T) >= (1 - e^{-c}) / c >= 1 - 1/e``.  See
:func:`kappa_curvature` and :func:`epsilon_greedy_floor`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

import numpy as np

Array = np.ndarray

__all__ = [
    "hv_exact",
    "hvi_2d_batch",
    "EHVRSetFunction",
    "kappa_curvature",
    "epsilon_greedy_floor",
    "GreedyTrace",
]


# ---------------------------------------------------------------------------
# Exact hypervolume (maximisation, dominated reference point)
# ---------------------------------------------------------------------------

def _pareto_mask(Y: Array) -> Array:
    """Non-dominated mask for maximisation (vectorised, O(n^2))."""
    n = Y.shape[0]
    if n == 0:
        return np.zeros(0, dtype=bool)
    ge = np.all(Y[:, None, :] >= Y[None, :, :], axis=-1)
    gt = np.any(Y[:, None, :] > Y[None, :, :], axis=-1)
    dominated = np.any(ge & gt, axis=0)
    return ~dominated


def _hv_2d(front: Array, ref: Array) -> float:
    """Exact 2-D hypervolume of a clipped non-dominated front."""
    order = np.argsort(-front[:, 0])
    front = front[order]
    hv = 0.0
    top = ref[1]
    for x0, x1 in front:
        if x1 > top:
            hv += (x0 - ref[0]) * (x1 - top)
            top = x1
    return float(hv)


def _hv_recursive(front: Array, ref: Array) -> float:
    """Exact hypervolume by dimension sweep on the last objective.

    Sorts descending in the last coordinate and accumulates
    ``(y_M - previous level) * HV_{M-1}(points seen so far)``.
    Exact for any M; intended for the small fronts (<= budget T) that occur
    in the validation experiments.
    """
    m = front.shape[1]
    if m == 2:
        return _hv_2d(front, ref)
    order = np.argsort(-front[:, -1])
    front = front[order]
    levels = np.append(front[:, -1], ref[-1])
    hv = 0.0
    for j in range(front.shape[0]):
        depth = levels[j] - levels[j + 1]
        if depth <= 0.0:
            continue
        slab = front[: j + 1, :-1]
        keep = _pareto_mask(slab)
        hv += depth * _hv_recursive(slab[keep], ref[:-1])
    return float(hv)


def hv_exact(Y: Array, ref: Array) -> float:
    """Exact dominated hypervolume of ``Y`` (rows) above ``ref``, maximisation."""
    Y = np.asarray(Y, dtype=float)
    ref = np.asarray(ref, dtype=float)
    if Y.size == 0:
        return 0.0
    Y = Y[np.all(Y > ref, axis=1)]
    if Y.shape[0] == 0:
        return 0.0
    Y = Y[_pareto_mask(Y)]
    return _hv_recursive(Y, ref)


def hvi_2d_batch(front: Array, Z: Array, ref: Array) -> Array:
    """Exact 2-D hypervolume improvements of every row of ``Z`` over ``front``.

    Vectorised staircase integration: with the (clipped, non-dominated)
    front sorted ascending in the first objective, the dominated height is
    piecewise constant, and

        ``HVI(z) = sum_s (min(z1, hi_s) - max(lo_s, r1))^+ *
                         (z2 - max(H_s, r2))^+``

    over the staircase segments ``s``.  ``front`` may be empty.
    """
    ref = np.asarray(ref, dtype=float)
    Z = np.atleast_2d(np.asarray(Z, dtype=float))
    if front.size:
        F = front[np.all(front > ref, axis=1)]
        if F.shape[0]:
            F = F[_pareto_mask(F)]
    else:
        F = front
    if front.size == 0 or F.shape[0] == 0:
        return np.maximum(Z[:, 0] - ref[0], 0.0) * np.maximum(
            Z[:, 1] - ref[1], 0.0)
    order = np.argsort(F[:, 0])
    a = F[order, 0]                      # ascending; b descending on the front
    b = F[order, 1]
    lo = np.concatenate([[ref[0]], a])   # segment left edges,  length n+1
    hi = np.concatenate([a, [np.inf]])   # segment right edges
    H = np.concatenate([b, [ref[1]]])    # dominated height per segment
    H = np.maximum(H, ref[1])
    width = np.clip(np.minimum(Z[:, :1], hi[None, :]) - lo[None, :],
                    0.0, None)
    height = np.clip(Z[:, 1:2] - H[None, :], 0.0, None)
    return np.einsum("zs,zs->z", width, height)


# ---------------------------------------------------------------------------
# The EHVR set function
# ---------------------------------------------------------------------------

@dataclass
class GreedyTrace:
    """Trajectory of a greedy run on the set function."""

    order: List[int]
    values: Array            # g(S_t), t = 1..T
    gains: Array             # rho_t = g(S_t) - g(S_{t-1})


class EHVRSetFunction:
    """Path-coupled EHVR over a finite ground set.

    Parameters
    ----------
    outcomes:
        ``(N, K, M)`` array; ``outcomes[i, k]`` is the outcome of design ``i``
        on path ``k`` (independent perturbation streams across designs).
    ref_point:
        ``(M,)`` dominated reference point (maximisation).
    """

    def __init__(self, outcomes: Array, ref_point: Array) -> None:
        outcomes = np.asarray(outcomes, dtype=float)
        if outcomes.ndim != 3:
            raise ValueError("outcomes must have shape (N, K, M)")
        self.Y = outcomes
        self.N, self.K, self.M = outcomes.shape
        self.ref = np.asarray(ref_point, dtype=float).reshape(-1)
        if self.ref.shape[0] != self.M:
            raise ValueError("ref_point dimension mismatch")
        self._value_cache: Dict[frozenset, float] = {}
        # Upper corner of the outcome box (for the Lipschitz constant).
        self.upper = self.Y.reshape(-1, self.M).max(axis=0)

    # -- basic evaluations --------------------------------------------------
    def value(self, S: Sequence[int]) -> float:
        """``g(S)``: path-averaged hypervolume of the subset ``S``."""
        key = frozenset(int(i) for i in S)
        if key in self._value_cache:
            return self._value_cache[key]
        if not key:
            self._value_cache[key] = 0.0
            return 0.0
        idx = np.fromiter(key, dtype=int)
        total = 0.0
        for k in range(self.K):
            total += hv_exact(self.Y[idx, k, :], self.ref)
        out = total / self.K
        self._value_cache[key] = out
        return out

    def marginal(self, S: Sequence[int], x: int) -> float:
        """``g(x | S) = g(S + x) - g(S)`` (>= 0 by monotonicity)."""
        s = frozenset(int(i) for i in S)
        if int(x) in s:
            return 0.0
        return self.value(s | {int(x)}) - self.value(s)

    def marginals_all(self, S: Sequence[int],
                      candidates: Sequence[int] | None = None) -> Array:
        """Marginal gains of every candidate onto ``S`` (vectorised in paths)."""
        cand = (np.arange(self.N) if candidates is None
                else np.asarray(list(candidates), dtype=int))
        base = self.value(S)
        idx = np.asarray(sorted(int(i) for i in set(S)), dtype=int)
        gains = np.zeros(cand.shape[0])
        for k in range(self.K):
            front = self.Y[idx, k, :] if idx.size else np.zeros((0, self.M))
            if self.M == 2:
                gains += hvi_2d_batch(front, self.Y[cand, k, :], self.ref)
            else:
                base_k = hv_exact(front, self.ref)
                for j, x in enumerate(cand):
                    if idx.size and x in idx:
                        continue
                    aug = np.vstack([front, self.Y[x, k, :][None, :]])
                    gains[j] += hv_exact(aug, self.ref) - base_k
        gains /= self.K
        # For members of S the marginal is exactly zero.
        if idx.size:
            member = np.isin(cand, idx)
            gains[member] = 0.0
        # Guard tiny negative float noise; theory guarantees >= 0.
        gains = np.maximum(gains, 0.0)
        # Consistency with the cached base value.
        _ = base
        return gains

    # -- structural diagnostics ----------------------------------------------
    def singleton_values(self) -> Array:
        return np.array([self.value([i]) for i in range(self.N)])

    def positive_ground_set(self, tol: float = 0.0) -> Array:
        """Indices with ``g({x}) > tol`` (the effective ground set V+)."""
        return np.flatnonzero(self.singleton_values() > tol)

    def total_curvature(self) -> Tuple[float, Dict[str, Array]]:
        """Exact total curvature on V+ with per-element diagnostics."""
        sing = self.singleton_values()
        vplus = np.flatnonzero(sing > 0.0)
        if vplus.size == 0:
            raise ValueError("Empty effective ground set: no design dominates "
                             "the reference point on any path.")
        full = self.value(vplus)
        ratios = np.empty(vplus.size)
        for j, x in enumerate(vplus):
            rest = self.value([i for i in vplus if i != x])
            ratios[j] = (full - rest) / sing[x]
        c = float(np.clip(1.0 - ratios.min(), 0.0, 1.0))
        return c, {"vplus": vplus, "ratios": ratios, "singletons": sing}

    def submodularity_check(self, n_triples: int, rng: np.random.Generator,
                            tol: float = 1e-9) -> Dict[str, float]:
        """Random (A subset B, x notin B) triples: test g(x|A) >= g(x|B) >= 0.

        Because the path estimator is an average of coverage functions, both
        inequalities must hold *exactly* (up to float round-off): any
        violation beyond ``tol`` indicates an implementation bug rather than
        Monte Carlo noise.
        """
        viol_sub = 0
        viol_mono = 0
        worst = 0.0
        for _ in range(int(n_triples)):
            size_b = int(rng.integers(1, max(2, min(self.N - 1, 12))))
            B = rng.choice(self.N, size=size_b, replace=False)
            size_a = int(rng.integers(0, size_b + 1))
            A = rng.choice(B, size=size_a, replace=False) if size_a else np.array([], dtype=int)
            outside = np.setdiff1d(np.arange(self.N), B)
            x = int(rng.choice(outside))
            ga = self.marginal(A, x)
            gb = self.marginal(B, x)
            if gb < -tol:
                viol_mono += 1
            if ga - gb < -tol:
                viol_sub += 1
                worst = max(worst, gb - ga)
        return {"n_triples": float(n_triples),
                "submodularity_violations": float(viol_sub),
                "monotonicity_violations": float(viol_mono),
                "worst_violation": float(worst)}

    # -- greedy oracle and optimum bounds -------------------------------------
    def greedy(self, T: int, forbidden: Sequence[int] = ()) -> GreedyTrace:
        """Exact-gain greedy for ``T`` steps, optionally avoiding ``forbidden``."""
        forbidden = set(int(i) for i in forbidden)
        S: List[int] = []
        vals, gains = [], []
        cand = np.array([i for i in range(self.N) if i not in forbidden],
                        dtype=int)
        for _ in range(int(T)):
            g = self.marginals_all(S, candidates=cand)
            j = int(np.argmax(g))
            S.append(int(cand[j]))
            gains.append(float(g[j]))
            vals.append((vals[-1] if vals else 0.0) + float(g[j]))
        return GreedyTrace(order=S, values=np.asarray(vals),
                           gains=np.asarray(gains))

    def opt_upper_bound(self, S: Sequence[int], T: int) -> float:
        """Data-dependent upper bound on ``max_{|O| <= T} g(O)``.

        By monotone submodularity, for any set ``S``:
        ``g(O) <= g(S) + sum of the T largest marginals g(x | S)``.
        """
        gains = self.marginals_all(S)
        top = np.sort(gains)[::-1][: int(T)]
        return float(self.value(S) + top.sum())


# ---------------------------------------------------------------------------
# Greedy constants and the deterministic floor
# ---------------------------------------------------------------------------

def kappa_curvature(T: int, c: float) -> float:
    """Non-asymptotic greedy constant ``(1/c) (1 - (1 - c/T)^T)``.

    Continuous limits: ``kappa -> 1`` as ``c -> 0`` (modular case is exact)
    and ``kappa = 1 - (1 - 1/T)^T >= 1 - 1/e`` at ``c = 1``.  For every
    ``c in [0, 1]``, ``kappa_c(T) >= (1 - e^{-c}) / c``.
    """
    T = int(T)
    if T <= 0:
        return 0.0
    c = float(np.clip(c, 0.0, 1.0))
    if c < 1e-12:
        return 1.0
    return float((1.0 - (1.0 - c / T) ** T) / c)


def epsilon_greedy_floor(opt_values: Array, epsilons: Array, c: float) -> Array:
    """Deterministic floor of the epsilon-greedy recursion (Theorem, part ii).

    For each horizon ``t`` (1-indexed over the input arrays) returns

        ``F_t = kappa_c(t) * OPT_t - sum_{s<=t} (1 - c/t)^{t-s} eps_s``,

    which the realised trajectory ``g(X_t)`` must dominate whenever
    ``OPT_t`` upper-... is computed over sets disjoint from the selections
    (Theorem, part (ii)); with ``c = 1`` fixed it reduces to the classical
    (1 - 1/e) floor of part (i) which needs no disjointness.
    """
    opt_values = np.asarray(opt_values, dtype=float)
    epsilons = np.asarray(epsilons, dtype=float)
    Tmax = opt_values.shape[0]
    out = np.empty(Tmax)
    for t in range(1, Tmax + 1):
        decay = (1.0 - c / t) ** (t - np.arange(1, t + 1))
        out[t - 1] = kappa_curvature(t, c) * opt_values[t - 1] \
            - float(np.dot(decay, epsilons[:t]))
    return out
