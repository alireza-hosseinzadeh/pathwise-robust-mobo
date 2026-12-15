"""Many-objective benchmark problems (v2.10.0, extended in v2.11.0).

Every name here is new, so every problem of the paper keeps its definition. The
DTLZ problems at five or more objectives need no code of their own: ``dtlzK_mM``
(K = 1, 2, 3, 5, 7) is BoTorch's DTLZK with ``d = M + 4``, parsed in
``problems.get_problem_from_name`` exactly like the paper's ``dtlz2_m3``
(``tests/test_many.py`` checks them against pymoo at M = 5 and 8). This module adds
the problems whose BoTorch version departs from its source, or that BoTorch lacks:

``dtlz4c_mM``
    DTLZ4 as Deb et al. (2005) define it: DTLZ2 with the M - 1 position variables
    raised to the power 100 (a front with a strongly biased density). BoTorch's
    ``DTLZ4`` stores the exponent but never applies it, so it is DTLZ2 (the paper's
    ``dtlz4`` and ``dtlz4_m3`` keep that definition; supplement, benchmark table).
``c2dtlz2_mM``
    C2-DTLZ2 as Jain and Deb (2014) define it (and pymoo implements it), for M >= 3:
    one constraint, feasible inside M + 1 spheres of radius r around the corners and
    the centre of the DTLZ2 front, r = 0.4 at M = 3 and 0.5 above. BoTorch's
    ``C2DTLZ2`` uses r = 0.2 and subtracts r^2 once per summand, which is a
    different constraint; the paper's two-objective ``c2dtlz2`` keeps it.
``polygon_mM``
    The multi-point distance minimisation problem (Ishibuchi et al., 2010) in the
    form of MaF8 (Cheng et al., 2017): two design variables, objective m the
    Euclidean distance to vertex m of a regular M-gon of circumradius 1 centred at
    the origin. MaF8 fixes the centre and the radius, not the rotation; here vertex
    m sits at angle pi/2 - 2 pi m / M. The Pareto set is the polygon. The domain is
    the square [-1.5, 1.5]^2 rather than MaF8's [-10^4, 10^4]^2, so that an input
    noise of a few percent of the range is a tolerance and not a jump across the
    plane. With d = 2 < M the noise has rank 2, the r < M regime of the paper, for
    every M.
``re61``
    RE6-3-1 of Tanabe and Ishibuchi (2020), the water resource planning problem of Ray
    et al. (2001): three variables, five objectives and the sum of the violations of
    seven constraints as the sixth (Tanabe and Ishibuchi's reference code, with the
    violation max(0, -g); the jMetalPy port takes max(0, g)). Raw objective units,
    as for the paper's VehicleSafety and CarSideImpact.

Added in v2.11.0 (more problems, up to ten objectives):

``wfgK_mM`` (K = 1, ..., 9)
    The WFG suite of Huband et al. (2006) with k = M - 1 position and l = 4 distance
    parameters (d = M + 3) on ``z_i in [0, 2i]``, a port of pymoo's
    ``pymoo.problems.many.wfg`` (``tests/test_many.py`` checks it against pymoo).
    Objective m lies in ``[0, 2m + 1]``.
``invdtlz1_mM``
    Inverted DTLZ1 of Jain and Deb (2014): ``f_i = 0.5 (1 + g) - f_i^DTLZ1`` with
    DTLZ1's g, d = M + 4 (pymoo's ``InvertedDTLZ1``).
``cvxdtlz2_mM``
    Convex DTLZ2 of Deb and Jain (2014): DTLZ2's objectives to the fourth power and
    the last one squared, d = M + 4 (pymoo's ``ConvexDTLZ2``).
``sdtlz2_mM``
    Scaled DTLZ2 (Deb and Jain, 2014): objective i of DTLZ2 times ``2^(i-1)``, the
    factor of the many-objective Bayesian optimisation study of arXiv:2604.09417 at
    five and ten objectives; d = M + 4.
``re91``
    RE9-7-1 of Tanabe and Ishibuchi (2020), the car cab design problem of Deb and Jain
    (2014): seven variables and nine objectives (Tanabe and Ishibuchi's reference
    code). The source also draws four stochastic parameters at every evaluation,
    ``N(0.345, 0.006^2)``, ``N(0.192, 0.006^2)`` and twice ``N(0, 10^2)``; here they sit
    at their means, so the problem is deterministic and the only noise is the input
    noise of the configuration. With d = 7 < M - 1 = 8 that noise has rank 7, the
    r < M - 1 regime of the paper. Raw objective units.
``re61n``, ``re91n``
    The two RE problems with each objective rescaled to [0, 1] by its range on the
    domain (``_UnitScaled``), the forms the many-objective study runs. Tanabe and
    Ishibuchi (2020) also normalise every objective of their suite before a
    hypervolume is computed, by the ideal and nadir points of their approximated
    fronts; those points cannot be used here, because their reference code of
    RE9-7-1 draws the four stochastic parameters.

All objectives are minimised, as in the sources; ``negate=True`` (what the package
passes) turns them into the maximisation convention of the package.
"""

from __future__ import annotations

import math
import re
from typing import Optional

import torch
from torch import Tensor

from botorch.test_functions.base import ConstrainedBaseTestProblem, MultiObjectiveTestProblem
from botorch.test_functions.multi_objective import DTLZ1, DTLZ2

# Names this module resolves (``many_problem_from_name``) and the objective counts
# it accepts for each scalable family.
SCALABLE = {"dtlz4c": 2, "c2dtlz2": 3, "polygon": 3,
            "invdtlz1": 2, "cvxdtlz2": 2, "sdtlz2": 2, **{f"wfg{i}": 2 for i in range(1, 10)}}
# WFG: l distance parameters (even, as WFG2 and WFG3 require); k = M - 1 position parameters.
WFG_L = 4


class DTLZ4Corrected(DTLZ2):
    r"""DTLZ4 of Deb et al. (2005): DTLZ2 with ``x_i ** alpha`` (alpha = 100) for the
    ``M - 1`` position variables. Same front (the unit sphere) and reference value
    as DTLZ2; the density of solutions on it is strongly biased."""

    _alpha = 100.0

    def _evaluate_true(self, X: Tensor) -> Tensor:
        M = self.num_objectives
        X_m = X[..., -self.k:]
        g_plus1 = 1 + (X_m - 0.5).pow(2).sum(dim=-1)
        P = X[..., : M - 1].pow(self._alpha) * (math.pi / 2)
        fs = []
        for i in range(M):
            idx = M - 1 - i
            f_i = g_plus1 * torch.cos(P[..., :idx]).prod(dim=-1)
            if i > 0:
                f_i = f_i * torch.sin(P[..., idx])
            fs.append(f_i)
        return torch.stack(fs, dim=-1)


class C2DTLZ2JainDeb(DTLZ2, ConstrainedBaseTestProblem):
    r"""C2-DTLZ2 of Jain and Deb (2014), M >= 3.

    ``c(x) = -min{ min_i [ (f_i - 1)^2 + sum_{j != i} f_j^2 - r^2 ],
                   sum_i (f_i - 1/sqrt(M))^2 - r^2 } >= 0``

    with ``r = 0.4`` at M = 3 and ``r = 0.5`` for M > 3 (their Section VI; pymoo's
    ``C2DTLZ2`` uses the same values). Returned as BoTorch slack (feasible iff >= 0).
    """

    num_constraints = 1

    def __init__(self, dim: int, num_objectives: int = 3, noise_std=None,
                 negate: bool = False, dtype: torch.dtype = torch.double) -> None:
        if num_objectives < 3:
            raise ValueError("c2dtlz2_mM is defined here for M >= 3; the paper's two-objective "
                             "'c2dtlz2' is BoTorch's C2DTLZ2")
        self.r = 0.4 if num_objectives == 3 else 0.5
        super().__init__(dim=dim, num_objectives=num_objectives, noise_std=noise_std,
                         negate=negate, dtype=dtype)

    def _evaluate_slack_true(self, X: Tensor) -> Tensor:
        f = DTLZ2._evaluate_true(self, X)
        M = f.shape[-1]
        sq = f.pow(2)
        v1 = ((f - 1).pow(2) + (sq.sum(dim=-1, keepdim=True) - sq) - self.r ** 2).min(dim=-1).values
        v2 = (f - 1 / math.sqrt(M)).pow(2).sum(dim=-1) - self.r ** 2
        return -torch.minimum(v1, v2).unsqueeze(-1)


class PolygonDistance(MultiObjectiveTestProblem):
    r"""Distances to the M vertices of a regular polygon (MaF8's objective), d = 2.

    ``f_m(x) = || x - v_m ||``, ``v_m = (cos t_m, sin t_m)``, ``t_m = pi/2 - 2 pi m / M``,
    m = 1, ..., M, on ``[-1.5, 1.5]^2``. The Pareto set is the closed polygon.
    """

    HALF_WIDTH = 1.5

    def __init__(self, num_objectives: int, noise_std=None, negate: bool = False,
                 dtype: torch.dtype = torch.double) -> None:
        if num_objectives < 3:
            raise ValueError("polygon_mM needs M >= 3 vertices")
        self.num_objectives = int(num_objectives)
        self.dim = 2
        self.continuous_inds = [0, 1]
        h = self.HALF_WIDTH
        self._bounds = [(-h, h), (-h, h)]
        # A placeholder (the configurations derive or validate their own): the
        # largest distance from the domain to a vertex is below 2 h sqrt(2).
        self._ref_point = [round(2 * h * math.sqrt(2), 4)] * self.num_objectives
        super().__init__(noise_std=noise_std, negate=negate, dtype=dtype)
        t = math.pi / 2 - 2 * math.pi * torch.arange(1, self.num_objectives + 1, dtype=torch.double) / self.num_objectives
        self.register_buffer("vertices", torch.stack([torch.cos(t), torch.sin(t)], dim=-1).to(dtype))

    def _evaluate_true(self, X: Tensor) -> Tensor:
        V = self.vertices.to(X)
        return (X.unsqueeze(-2) - V).pow(2).sum(dim=-1).sqrt()


class RE61(MultiObjectiveTestProblem):
    r"""RE6-3-1 (Tanabe and Ishibuchi, 2020), water resource planning; minimise all six.

    ``f1 = 106780.37 (x2 + x3) + 61704.67``, ``f2 = 3000 x1``,
    ``f3 = 305700 * 2289 x2 / (0.06 * 2289)^0.65``,
    ``f4 = 250 * 2289 exp(-39.75 x2 + 9.9 x3 + 2.74)``,
    ``f5 = 25 (1.39 / (x1 x2) + 4940 x3 - 80)``,
    ``f6 = sum_i max(0, -g_i)`` over the seven constraints ``g_i >= 0`` of the source
    (``g1 = 1 - (0.00139 / (x1 x2) + 4.94 x3 - 0.08)`` and so on, below), on
    ``x1 in [0.01, 0.45]``, ``x2, x3 in [0.01, 0.10]``.
    """

    dim = 3
    num_objectives = 6
    continuous_inds = [0, 1, 2]
    _bounds = [(0.01, 0.45), (0.01, 0.10), (0.01, 0.10)]
    # A placeholder (the configurations derive their own): the largest value of each
    # objective on the domain, rounded up. Each is attained at a corner; f6 at
    # (0.01, 0.01, 0.10), where x1 x2 is smallest and x3 largest.
    _ref_point = [83061.0, 1350.0, 2853470.0, 16027700.0, 357850.0, 99728.0]

    @staticmethod
    def constraints(X: Tensor) -> Tensor:
        """The seven constraint values ``g_i`` of the source (feasible iff ``g_i >= 0``)."""
        x1, x2, x3 = X[..., 0], X[..., 1], X[..., 2]
        p = x1 * x2
        g = [1 - (0.00139 / p + 4.94 * x3 - 0.08),
             1 - (0.000306 / p + 1.082 * x3 - 0.0986),
             50000 - (12.307 / p + 49408.24 * x3 + 4051.02),
             16000 - (2.098 / p + 8046.33 * x3 - 696.71),
             10000 - (2.138 / p + 7883.39 * x3 - 705.04),
             2000 - (0.417 * x1 * x2 + 1721.26 * x3 - 136.54),
             550 - (0.164 / p + 631.13 * x3 - 54.48)]
        return torch.stack(g, dim=-1)

    def _evaluate_true(self, X: Tensor) -> Tensor:
        x1, x2, x3 = X[..., 0], X[..., 1], X[..., 2]
        f1 = 106780.37 * (x2 + x3) + 61704.67
        f2 = 3000.0 * x1
        f3 = 305700.0 * 2289.0 * x2 / (0.06 * 2289.0) ** 0.65
        f4 = 250.0 * 2289.0 * torch.exp(-39.75 * x2 + 9.9 * x3 + 2.74)
        f5 = 25.0 * (1.39 / (x1 * x2) + 4940.0 * x3 - 80.0)
        f6 = (-self.constraints(X)).clamp_min(0.0).sum(dim=-1)
        return torch.stack([f1, f2, f3, f4, f5, f6], dim=-1)


# ---------------------------------------------------------------------------
# v2.11.0
# ---------------------------------------------------------------------------

class InvertedDTLZ1(DTLZ1):
    r"""Inverted DTLZ1 (Jain and Deb, 2014): ``f_i = 0.5 (1 + g) - f_i^DTLZ1`` with
    DTLZ1's multimodal g. The front is the inverted simplex
    ``sum_i f_i = 0.5 (M - 1)``, ``0 <= f_i <= 0.5``; reference value as DTLZ1."""

    def _evaluate_true(self, X: Tensor) -> Tensor:
        X_m = X[..., -self.k:] - 0.5
        g = 100 * (self.k + (X_m.pow(2) - torch.cos(20 * math.pi * X_m)).sum(dim=-1))
        return 0.5 * (1 + g).unsqueeze(-1) - DTLZ1._evaluate_true(self, X)


class ConvexDTLZ2(DTLZ2):
    r"""Convex DTLZ2 (Deb and Jain, 2014): ``f_i = (f_i^DTLZ2)^4`` for i < M and
    ``f_M = (f_M^DTLZ2)^2``. The front is ``sum_{i<M} sqrt(f_i) + f_M = 1``."""

    def _evaluate_true(self, X: Tensor) -> Tensor:
        f = DTLZ2._evaluate_true(self, X)
        return torch.cat([f[..., :-1].pow(4), f[..., -1:].pow(2)], dim=-1)


class ScaledDTLZ2(DTLZ2):
    r"""Scaled DTLZ2 (Deb and Jain, 2014): objective i of DTLZ2 times ``2^(i-1)``
    (i = 1, ..., M), so the objectives span ranges from 1 to ``2^(M-1)``. The
    placeholder reference point is DTLZ2's value scaled the same way."""

    FACTOR = 2.0

    def __init__(self, dim: int, num_objectives: int = 2, noise_std=None,
                 negate: bool = False, dtype: torch.dtype = torch.double) -> None:
        super().__init__(dim=dim, num_objectives=num_objectives, noise_std=noise_std,
                         negate=negate, dtype=dtype)
        self.register_buffer("scales", self.FACTOR ** torch.arange(num_objectives, dtype=dtype))
        self.ref_point.mul_(self.scales)

    def _evaluate_true(self, X: Tensor) -> Tensor:
        return DTLZ2._evaluate_true(self, X) * self.scales.to(X)


# -- WFG (Huband et al., 2006), after pymoo.problems.many.wfg -----------------

def _wfg_01(y: Tensor, eps: float = 1.0e-10) -> Tensor:
    """pymoo's correct_to_01: values within eps outside [0, 1] are moved onto it."""
    y = torch.where((y < 0) & (y >= -eps), torch.zeros_like(y), y)
    return torch.where((y > 1) & (y <= 1 + eps), torch.ones_like(y), y)


def _s_linear(y: Tensor, A: float = 0.35) -> Tensor:
    return _wfg_01((y - A).abs() / (torch.floor(A - y) + A).abs())


def _s_decept(y: Tensor, A: float = 0.35, B: float = 0.005, C: float = 0.05) -> Tensor:
    t1 = torch.floor(y - A + B) * (1.0 - C + (A - B) / B) / (A - B)
    t2 = torch.floor(A + B - y) * (1.0 - C + (1.0 - A - B) / B) / (1.0 - A - B)
    return _wfg_01(1.0 + ((y - A).abs() - B) * (t1 + t2 + 1.0 / B))


def _s_multi(y: Tensor, A: float, B: float, C: float) -> Tensor:
    t1 = (y - C).abs() / (2.0 * (torch.floor(C - y) + C))
    t2 = (4.0 * A + 2.0) * math.pi * (0.5 - t1)
    return _wfg_01((1.0 + torch.cos(t2) + 4.0 * B * t1.pow(2)) / (B + 2.0))


def _b_flat(y: Tensor, A: float, B: float, C: float) -> Tensor:
    out = (A + torch.floor(y - B).clamp(max=0) * (A * (B - y) / B)
           - torch.floor(C - y).clamp(max=0) * ((1.0 - A) * (y - C) / (1.0 - C)))
    return _wfg_01(out)


def _b_poly(y: Tensor, alpha: float) -> Tensor:
    return _wfg_01(y.pow(alpha))


def _b_param(y: Tensor, u: Tensor, A: float = 0.98 / 49.98, B: float = 0.02, C: float = 50.0) -> Tensor:
    aux = A - (1.0 - 2.0 * u) * (torch.floor(0.5 - u) + A).abs()
    return _wfg_01(y.pow(B + (C - B) * aux))


def _r_sum(y: Tensor, w: Optional[Tensor] = None) -> Tensor:
    if w is None:
        return _wfg_01(y.mean(dim=-1))
    return _wfg_01((y * w).sum(dim=-1) / w.sum())


def _r_nonsep(y: Tensor, A: int) -> Tensor:
    m = y.shape[-1]
    num = torch.zeros_like(y[..., 0])
    for j in range(m):
        num = num + y[..., j]
        for k in range(A - 1):
            num = num + (y[..., j] - y[..., (1 + j + k) % m]).abs()
    val = math.ceil(A / 2.0)
    return _wfg_01(num / (m * val * (1.0 + 2.0 * A - 2 * val) / A))


def _h_concave(x: Tensor, m: int) -> Tensor:
    P = x.shape[-1]
    s = torch.sin(0.5 * math.pi * x)
    if m == 1:
        out = s.prod(dim=-1)
    elif m <= P:
        out = s[..., : P - m + 1].prod(dim=-1) * torch.cos(0.5 * math.pi * x[..., P - m + 1])
    else:
        out = torch.cos(0.5 * math.pi * x[..., 0])
    return _wfg_01(out)


def _h_convex(x: Tensor, m: int) -> Tensor:
    P = x.shape[-1]
    c = 1.0 - torch.cos(0.5 * math.pi * x)
    if m == 1:
        out = c.prod(dim=-1)
    elif m <= P:
        out = c[..., : P - m + 1].prod(dim=-1) * (1.0 - torch.sin(0.5 * math.pi * x[..., P - m + 1]))
    else:
        out = 1.0 - torch.sin(0.5 * math.pi * x[..., 0])
    return _wfg_01(out)


def _h_linear(x: Tensor, m: int) -> Tensor:
    P = x.shape[-1]
    if m == 1:
        out = x.prod(dim=-1)
    elif m <= P:
        out = x[..., : P - m + 1].prod(dim=-1) * (1.0 - x[..., P - m + 1])
    else:
        out = 1.0 - x[..., 0]
    return _wfg_01(out)


def _h_mixed(x1: Tensor, A: float = 5.0, alpha: float = 1.0) -> Tensor:
    a = 2.0 * A * math.pi
    return _wfg_01((1.0 - x1 - torch.cos(a * x1 + 0.5 * math.pi) / a).pow(alpha))


def _h_disc(x1: Tensor, alpha: float = 1.0, beta: float = 1.0, A: float = 5.0) -> Tensor:
    return _wfg_01(1.0 - x1.pow(alpha) * torch.cos(A * math.pi * x1.pow(beta)).pow(2))


class WFG(MultiObjectiveTestProblem):
    r"""WFG1, ..., WFG9 (Huband et al., 2006), a line-by-line port of pymoo's
    ``pymoo.problems.many.wfg`` to torch (batched, double precision).

    ``z_i in [0, 2i]``, i = 1, ..., n with n = k + l; ``f_m = x_M + 2m h_m(x)``
    (D = 1, S_m = 2m), so objective m lies in [0, 2m + 1] and the Pareto front has
    ``x_M = 0``. k must be a multiple of M - 1 and l even for WFG2 and WFG3. The
    placeholder reference point is that upper bound, 2m + 1.
    """

    def __init__(self, variant: int, num_objectives: int, k: Optional[int] = None,
                 l: int = WFG_L, noise_std=None, negate: bool = False,
                 dtype: torch.dtype = torch.double) -> None:
        M = int(num_objectives)
        k = M - 1 if k is None else int(k)
        if not 1 <= int(variant) <= 9:
            raise ValueError("WFG variant must be 1, ..., 9")
        if M < 2 or k % (M - 1) != 0 or l < 1:
            raise ValueError(f"WFG needs M >= 2, k a multiple of M - 1 and l >= 1 (M={M}, k={k}, l={l})")
        if int(variant) in (2, 3) and l % 2:
            raise ValueError("WFG2 and WFG3 need an even number l of distance parameters")
        self.variant, self.k, self.l = int(variant), k, int(l)
        self.num_objectives = M
        self.dim = k + self.l
        self.continuous_inds = list(range(self.dim))
        self._bounds = [(0.0, 2.0 * (i + 1)) for i in range(self.dim)]
        self._ref_point = [2.0 * (m + 1) + 1.0 for m in range(M)]
        super().__init__(noise_std=noise_std, negate=negate, dtype=dtype)

    # the position groups and the distance part (the r_sum and r_nonsep steps)
    def _groups(self, y: Tensor, reduce) -> Tensor:
        M, k = self.num_objectives, self.k
        gap = k // (M - 1)
        t = [reduce(y[..., (m - 1) * gap: m * gap], m - 1) for m in range(1, M)]
        t.append(reduce(y[..., k:], None))
        return torch.stack(t, dim=-1)

    def _post(self, t: Tensor, A: Tensor) -> Tensor:
        tM = t[..., -1:]
        return torch.cat([torch.maximum(tM, A) * (t[..., :-1] - 0.5) + 0.5, tM], dim=-1)

    def _evaluate_true(self, X: Tensor) -> Tensor:
        M, k, n, v = self.num_objectives, self.k, self.dim, self.variant
        y = X / (2.0 * torch.arange(1, n + 1, dtype=X.dtype, device=X.device))
        A = torch.ones(M - 1, dtype=X.dtype, device=X.device)
        gap = k // (M - 1)
        uniform = lambda part, i: _r_sum(part)                                   # noqa: E731
        if v == 1:
            y = torch.cat([y[..., :k], _s_linear(y[..., k:], 0.35)], dim=-1)
            y = torch.cat([y[..., :k], _b_flat(y[..., k:], 0.8, 0.75, 0.85)], dim=-1)
            y = _b_poly(y, 0.02)
            w = 2.0 * torch.arange(1, n + 1, dtype=X.dtype, device=X.device)
            t = [_r_sum(y[..., (m - 1) * gap: m * gap], w[(m - 1) * gap: m * gap]) for m in range(1, M)]
            t.append(_r_sum(y[..., k:], w[k:]))
            y = self._post(torch.stack(t, dim=-1), A)
            x = y[..., :-1]
            h = [_h_convex(x, m) for m in range(1, M)] + [_h_mixed(x[..., 0], A=5.0, alpha=1.0)]
        elif v in (2, 3):
            y = torch.cat([y[..., :k], _s_linear(y[..., k:], 0.35)], dim=-1)
            pairs = [_r_nonsep(y[..., k + 2 * j: k + 2 * j + 2], 2) for j in range(self.l // 2)]
            y = torch.cat([y[..., :k], torch.stack(pairs, dim=-1)], dim=-1)
            y = self._groups(y, uniform)
            if v == 3:
                A = A.clone()
                A[1:] = 0.0
            y = self._post(y, A)
            x = y[..., :-1]
            if v == 2:
                h = [_h_convex(x, m) for m in range(1, M)] + [_h_disc(x[..., 0], alpha=1.0, beta=1.0, A=5.0)]
            else:
                h = [_h_linear(x, m) for m in range(1, M + 1)]
        else:
            if v == 4:
                y = _s_multi(y, 30.0, 10.0, 0.35)
            elif v == 5:
                y = _s_decept(y, 0.35, 0.001, 0.05)
            elif v == 7:
                u = torch.stack([_r_sum(y[..., i + 1:]) for i in range(k)], dim=-1)
                y = torch.cat([_b_param(y[..., :k], u), y[..., k:]], dim=-1)
            elif v == 8:
                u = torch.stack([_r_sum(y[..., :i]) for i in range(k, n)], dim=-1)
                y = torch.cat([y[..., :k], _b_param(y[..., k:], u, A=0.98 / 49.98, B=0.02, C=50.0)], dim=-1)
            elif v == 9:
                u = torch.stack([_r_sum(y[..., i + 1:]) for i in range(n - 1)], dim=-1)
                y = torch.cat([_b_param(y[..., :-1], u), y[..., -1:]], dim=-1)
                y = torch.cat([_s_decept(y[..., :k], 0.35, 0.001, 0.05),
                               _s_multi(y[..., k:], 30.0, 95.0, 0.35)], dim=-1)
            if v in (6, 7, 8):
                y = torch.cat([y[..., :k], _s_linear(y[..., k:], 0.35)], dim=-1)
            if v in (6, 9):
                y = self._groups(y, lambda part, i: _r_nonsep(part, gap if i is not None else self.l))
            else:
                y = self._groups(y, uniform)
            y = self._post(y, A)          # the identity for A = 1 (pymoo omits it for WFG9)
            x = y[..., :-1]
            h = [_h_concave(x, m) for m in range(1, M + 1)]
        S = 2.0 * torch.arange(1, M + 1, dtype=X.dtype, device=X.device)
        return y[..., -1:] + S * torch.stack(h, dim=-1)


# -- RE9-7-1, the car cab design problem ---------------------------------------

class RE91(MultiObjectiveTestProblem):
    r"""RE9-7-1 (Tanabe and Ishibuchi, 2020), the car cab design problem of Deb and
    Jain (2014); minimise all nine.

    Seven design variables (the car side impact model's: B-pillar inner and
    reinforcement, floor side inner, cross members, door beam, door beltline and roof
    rail thicknesses) on ``[0.5, 1.5] x [0.45, 1.35] x [0.5, 1.5] x [0.5, 1.5] x
    [0.875, 2.625] x [0.4, 1.2] x [0.4, 1.2]``. Tanabe and Ishibuchi's reference code
    draws four stochastic parameters at every call, ``x8 ~ N(0.345, 0.006^2)``,
    ``x9 ~ N(0.192, 0.006^2)``, ``x10, x11 ~ N(0, 10^2)``; here they are fixed at
    their means (``STOCHASTIC_MEANS``), so the problem is deterministic. The nine
    objectives are the reference code's ``f[0]``, ..., ``f[8]`` (below).
    """

    dim = 7
    num_objectives = 9
    continuous_inds = list(range(7))
    _bounds = [(0.5, 1.5), (0.45, 1.35), (0.5, 1.5), (0.5, 1.5), (0.875, 2.625), (0.4, 1.2), (0.4, 1.2)]
    STOCHASTIC_MEANS = (0.345, 0.192, 0.0, 0.0)
    # A placeholder (the configurations derive their own): the largest value of each
    # objective on the domain (2^16 Sobol points and the 128 corners), rounded up. No
    # objective reaches its floor of zero there, and the Jacobian has rank 7.
    _ref_point = [42.7, 1.03, 0.93, 0.79, 1.48, 1.14, 1.11, 1.03, 1.03]

    def _evaluate_true(self, X: Tensor) -> Tensor:
        x1, x2, x3, x4, x5, x6, x7 = (X[..., i] for i in range(7))
        x8, x9, x10, x11 = (torch.full_like(x1, v) for v in self.STOCHASTIC_MEANS)
        z = torch.zeros_like(x1)
        f1 = 1.98 + 4.9 * x1 + 6.67 * x2 + 6.98 * x3 + 4.01 * x4 + 1.75 * x5 + 0.00001 * x6 + 2.73 * x7
        f2 = torch.maximum(z, (1.16 - 0.3717 * x2 * x4 - 0.00931 * x2 * x10 - 0.484 * x3 * x9
                               + 0.01343 * x6 * x10) / 1.0)
        f3 = torch.maximum(z, (0.261 - 0.0159 * x1 * x2 - 0.188 * x1 * x8 - 0.019 * x2 * x7
                               + 0.0144 * x3 * x5 + 0.87570001 * x5 * x10 + 0.08045 * x6 * x9
                               + 0.00139 * x8 * x11 + 0.00001575 * x10 * x11) / 0.32)
        f4 = torch.maximum(z, (0.214 + 0.00817 * x5 - 0.131 * x1 * x8 - 0.0704 * x1 * x9
                               + 0.03099 * x2 * x6 - 0.018 * x2 * x7 + 0.0208 * x3 * x8
                               + 0.121 * x3 * x9 - 0.00364 * x5 * x6 + 0.0007715 * x5 * x10
                               - 0.0005354 * x6 * x10 + 0.00121 * x8 * x11 + 0.00184 * x9 * x10
                               - 0.018 * x2 * x2) / 0.32)
        f5 = torch.maximum(z, (0.74 - 0.61 * x2 - 0.163 * x3 * x8 + 0.001232 * x3 * x10
                               - 0.166 * x7 * x9 + 0.227 * x2 * x2) / 0.32)
        tmp = ((28.98 + 3.818 * x3 - 4.2 * x1 * x2 + 0.0207 * x5 * x10 + 6.63 * x6 * x9
                - 7.77 * x7 * x8 + 0.32 * x9 * x10)
               + (33.86 + 2.95 * x3 + 0.1792 * x10 - 5.057 * x1 * x2 - 11 * x2 * x8
                  - 0.0215 * x5 * x10 - 9.98 * x7 * x8 + 22 * x8 * x9)
               + (46.36 - 9.9 * x2 - 12.9 * x1 * x8 + 0.1107 * x3 * x10)) / 3
        f6 = torch.maximum(z, tmp / 32)
        f7 = torch.maximum(z, (4.72 - 0.5 * x4 - 0.19 * x2 * x3 - 0.0122 * x4 * x10
                               + 0.009325 * x6 * x10 + 0.000191 * x11 * x11) / 4.0)
        f8 = torch.maximum(z, (10.58 - 0.674 * x1 * x2 - 1.95 * x2 * x8 + 0.02054 * x3 * x10
                               - 0.0198 * x4 * x10 + 0.028 * x6 * x10) / 9.9)
        f9 = torch.maximum(z, (16.45 - 0.489 * x3 * x7 - 0.843 * x5 * x6 + 0.0432 * x9 * x10
                               - 0.0556 * x9 * x11 - 0.000786 * x11 * x11) / 15.7)
        return torch.stack([f1, f2, f3, f4, f5, f6, f7, f8, f9], dim=-1)


# -- the RE problems on the unit scale ----------------------------------------

class _UnitScaled:
    r"""Mixin: objective m rescaled to ``(f_m - LO_m) / (HI_m - LO_m)``, with LO and HI
    the smallest and largest value of f_m on the domain, rounded outwards to four
    significant digits (2^18 Sobol points and every corner; ``tests/test_many.py``
    checks the bounds). An increasing affine map of each objective leaves the Pareto
    set, the reference point rule of the package (it is equivariant) and every
    hypervolume up to the factor ``prod_m (HI_m - LO_m)`` unchanged. It removes the
    differences between the raw ranges, a factor of about 12,000 on RE6-3-1 (from
    1.3e3 to 1.6e7) and 150 on RE9-7-1, which make any direction average on the raw
    scale (PSHI's, and the evaluation's radial yardsticks) dominated by rare
    directions."""

    LO: tuple = ()
    HI: tuple = ()

    def _evaluate_true(self, X: Tensor) -> Tensor:
        f = super()._evaluate_true(X)
        lo = torch.tensor(self.LO, dtype=f.dtype, device=f.device)
        hi = torch.tensor(self.HI, dtype=f.dtype, device=f.device)
        return (f - lo) / (hi - lo)


class RE61Unit(_UnitScaled, RE61):
    """RE6-3-1 with each objective on [0, 1] over the domain (name ``re61n``)."""

    LO = (63840.0, 30.0, 285300.0, 183700.0, 7.222, 0.0)
    HI = (83070.0, 1350.0, 2854000.0, 16030000.0, 357900.0, 99730.0)
    _ref_point = [1.0] * 6


class RE91Unit(_UnitScaled, RE91):
    """RE9-7-1 with each objective on [0, 1] over the domain (name ``re91n``)."""

    LO = (15.54, 0.2679, 0.3537, 0.318, 0.6487, 0.6592, 0.8963, 0.839, 0.8225)
    HI = (42.69, 1.03, 0.9276, 0.7816, 1.471, 1.14, 1.107, 1.023, 1.023)
    _ref_point = [1.0] * 9


def many_problem_from_name(key: str) -> Optional[MultiObjectiveTestProblem]:
    """The problem of one of this module's names (lower case), negated for maximisation,
    or ``None`` if the name is not one of them."""
    key = str(key).lower()
    if key == "re61":
        return RE61(negate=True)
    if key == "re91":
        return RE91(negate=True)
    if key == "re61n":
        return RE61Unit(negate=True)
    if key == "re91n":
        return RE91Unit(negate=True)
    m = re.fullmatch(r"(dtlz4c|c2dtlz2|polygon|invdtlz1|cvxdtlz2|sdtlz2|wfg[1-9])_m(\d+)", key)
    if m is None:
        return None
    family, M = m.group(1), int(m.group(2))
    if M < SCALABLE[family]:
        raise ValueError(f"{key!r}: the {family} family needs at least {SCALABLE[family]} objectives")
    if family.startswith("wfg"):
        return WFG(variant=int(family[3:]), num_objectives=M, negate=True)
    if family == "polygon":
        return PolygonDistance(num_objectives=M, negate=True)
    cls = {"dtlz4c": DTLZ4Corrected, "c2dtlz2": C2DTLZ2JainDeb, "invdtlz1": InvertedDTLZ1,
           "cvxdtlz2": ConvexDTLZ2, "sdtlz2": ScaledDTLZ2}[family]
    return cls(dim=M + 4, num_objectives=M, negate=True)
