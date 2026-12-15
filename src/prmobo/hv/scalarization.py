"""Hypervolume scalarization and sample risk functionals.

Shared by the PSHI acquisitions and the evaluation code, so that the same
direction law, the same constant and the same quantile convention are used
on both sides of the comparison.

Identity (Zhang & Golovin, 2020), for a finite set ``F`` above the reference
point ``r`` and ``w`` uniform on the positive part of the unit sphere:

    HV(F; r) = c_M * E_w[ max_{y in F} s_w(y)^M ],     s_w(y) = min_m ((y_m - r_m) / w_m)_+ .

Quantile convention.  All quantities here are maximized, so risk lives in
the lower tail.  For a sample of ``n`` values the lower quantile at level
``alpha`` is the largest ``t`` with at least ``alpha * n`` sample values
``>= t``, that is the ``(floor((1 - alpha) n) + 1)``-th smallest value.  The
lower-tail CVaR is the mean of the ``ceil((1 - alpha) n)`` smallest values.
"""

from __future__ import annotations

import math

import torch

RISK_FORMS = ("mean", "cvar", "var", "jcvar", "jvar", "union", "capped")
DIRECTION_LAWS = ("sphere", "sphere_sobol", "simplex_sobol", "simplex_stick", "simplex_stick_iw", "dirichlet")
SCALARIZATIONS = ("hypervolume", "chebyshev")


def c_M(M: int) -> float:
    """Volume of the positive orthant of the unit ball in R^M."""
    return math.pi ** (M / 2) / (2 ** M * math.gamma(M / 2 + 1))


def sample_directions(L: int, M: int, seed: int, dtype, device,
                      law: str = "sphere") -> torch.Tensor:
    """``L x M`` directions on the positive orthant, as unit vectors.

    ``law`` selects the sampling law (an ablation; see the paper):
      ``"sphere"``        uniform on the positive part of the unit sphere, the
                          law under which the scalarization identity is exact
                          (i.i.d. draws: the absolute value of a standard
                          normal vector, normalised);
      ``"sphere_sobol"``  the same law from scrambled Sobol points pushed
                          through the normal quantile function: uniform on
                          the orthant of the sphere in distribution, so the
                          identity stays exact, with the lower variance of a
                          quasi-random point set;
      ``"simplex_sobol"`` scrambled Sobol points on the probability simplex by
                          exponential spacings, the weight law of ParEGO-style
                          methods, normalised to unit length afterwards;
      ``"simplex_stick"`` scrambled Sobol points on the simplex by the
                          Dirichlet(1, ..., 1) stick-breaking map
                          (``utils.sampling.sobol_dirichlet_stick_breaking``),
                          normalised afterwards; the same law as
                          ``"simplex_sobol"``, a different quasi-random map;
      ``"simplex_stick_iw"`` the ``"simplex_stick"`` directions, to be used with
                          the importance weights of ``direction_weights``,
                          which turn the simplex law back into the sphere law
                          in expectation: quasi-random directions and an
                          unbiased hypervolume at the same time;
      ``"dirichlet"``     i.i.d. Dirichlet(1, ..., 1) points on the simplex,
                          normalised afterwards.
    The two sphere laws, and the weighted simplex law, make the direction
    average equal to the hypervolume; the unweighted simplex laws are valid
    scalarisation rules with a different weighting of directions (more mass
    near the axes), and the ``c_M`` constant no longer converts them to a
    volume (the error depends on the shape of the front).
    Drawn on the CPU from a generator seeded with ``seed`` so that the same
    seed gives the same directions on every device.
    """
    if law not in DIRECTION_LAWS:
        raise ValueError(f"direction law must be one of {DIRECTION_LAWS}; got {law!r}")
    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    if law == "sphere":
        w = torch.randn(int(L), int(M), generator=gen, dtype=torch.double).abs()
    elif law == "sphere_sobol":
        from torch.quasirandom import SobolEngine
        u = SobolEngine(dimension=int(M), scramble=True, seed=int(seed)).draw(int(L)).double()
        w = torch.special.ndtri(u.clamp(1e-12, 1.0 - 1e-12)).abs()   # |N(0, I)| from Sobol points
    elif law in ("simplex_stick", "simplex_stick_iw"):
        from prmobo.utils.sampling import sobol_dirichlet_stick_breaking
        w = sobol_dirichlet_stick_breaking(int(L), int(M), simplex_eps=0.0, seed=int(seed),
                                           dtype=torch.double, device=torch.device("cpu"))
    elif law == "dirichlet":
        e = -torch.log(torch.rand(int(L), int(M), generator=gen, dtype=torch.double).clamp_min(1e-12))
        w = e / e.sum(dim=1, keepdim=True)
    else:
        from torch.quasirandom import SobolEngine
        u = SobolEngine(dimension=int(M), scramble=True, seed=int(seed)).draw(int(L)).double()
        e = -torch.log(u.clamp_min(1e-12))              # exponential spacings -> uniform on the simplex
        w = e / e.sum(dim=1, keepdim=True)
    w = w / w.norm(dim=1, keepdim=True)
    return w.to(dtype=dtype, device=device)


def orthant_sphere_area(M: int) -> float:
    """Surface area of the positive orthant of the unit sphere in R^M."""
    return 2.0 * math.pi ** (M / 2) / math.gamma(M / 2) / 2 ** M


def direction_weights(W: torch.Tensor, law: str) -> torch.Tensor | None:
    """Per-direction importance weights that make a law's average the sphere average.

    ``None`` for every law except ``"simplex_stick_iw"``.  For ``w`` uniform on
    the probability simplex, the direction ``u = w / ||w||_2`` has density on
    the orthant of the sphere proportional to ``||u||_1^-M`` (radial
    projection of a flat uniform law), so
    ``E_simplex[ g(u) rho(u) ] = E_sphere[ g(u) ]`` for
    ``rho(u) = ||u||_1^M / (sigma(S_+) (M - 1)!)``, where ``sigma(S_+)`` is the
    area of the orthant; ``E_simplex[rho] = 1``.  Multiplying every scalarised
    value in direction ``u`` by ``rho(u)`` therefore keeps the identity exact
    under the quasi-random simplex points.  Returns ``(L,)``.
    """
    if law != "simplex_stick_iw":
        return None
    M = int(W.shape[-1])
    return W.abs().sum(dim=-1) ** M / (orthant_sphere_area(M) * math.factorial(M - 1))


def hv_scalarize(Y: torch.Tensor, ref: torch.Tensor, W: torch.Tensor,
                 kind: str = "hypervolume") -> torch.Tensor:
    """Scalarised value of every outcome in every direction; returns ``(..., L)``.

    ``Y``: ``(..., M)`` outcomes; ``ref``: ``(M,)``; ``W``: ``(L, M)`` unit directions.
      ``"hypervolume"``  ``s_w(y)^M`` with ``s_w(y) = min_m ((y_m - r_m) / w_m)_+``: the
                         exit distance to the power ``M``; its direction average
                         times ``c_M`` is the hypervolume (the identity).
      ``"chebyshev"``    ``min_m w_m (y_m - r_m)``, clamped at zero: a degree-one
                         Chebyshev scalarisation on the raw outcome scale, for the
                         ablation of the power and the weighting (ParEGO, sParEGO
                         and MARS normalise the outcomes first; this does not).
    Outcomes at or below the reference point in some objective score zero in
    every direction under both kinds.
    """
    if kind not in SCALARIZATIONS:
        raise ValueError(f"scalarisation must be one of {SCALARIZATIONS}; got {kind!r}")
    M = Y.shape[-1]
    diff = Y.unsqueeze(-2) - ref                          # (..., L, M)
    if kind == "chebyshev":
        return (diff * W).min(dim=-1).values.clamp_min(0.0)
    s = (diff / W).min(dim=-1).values.clamp_min(0.0)      # (..., L)
    return s ** M


def tail_size(n: int, alpha: float) -> float:
    """``(1 - alpha) * n``, snapped to the nearest integer when within rounding error.

    In floating point ``(1 - 0.9) * 10`` is ``0.9999999999999998`` and
    ``(1 - 0.7) * 10`` is ``3.0000000000000004``; without the snap, ``floor``
    and ``ceil`` of these land one order statistic off exactly when the
    tail size is an integer.
    """
    x = (1.0 - float(alpha)) * int(n)
    r = round(x)
    return float(r) if abs(x - r) <= 1e-9 * max(1, int(n)) else x


def lower_quantile_index(n: int, alpha: float) -> int:
    """Zero-based index into the ascending sort of ``n`` values of the lower
    ``alpha``-quantile: the largest ``t`` with at least ``alpha n`` values ``>= t``."""
    return min(n - 1, int(math.floor(tail_size(n, alpha))))


def var_lower(values: torch.Tensor, alpha: float, dim: int) -> torch.Tensor:
    """Lower ``alpha``-quantile along ``dim`` (see the module docstring)."""
    idx = lower_quantile_index(int(values.shape[dim]), alpha)
    return torch.sort(values, dim=dim).values.narrow(dim, idx, 1).squeeze(dim)


def cvar_lower(values: torch.Tensor, alpha: float, dim: int) -> torch.Tensor:
    """Mean of the ``ceil((1 - alpha) n)`` smallest values along ``dim``."""
    n = int(values.shape[dim])
    k = max(1, int(math.ceil(tail_size(n, alpha))))
    return torch.sort(values, dim=dim).values.narrow(dim, 0, k).mean(dim=dim)


def capped_mean(values: torch.Tensor, tau: float, dim: int) -> torch.Tensor:
    """``E[min(H, tau)]`` along ``dim``: the capped expectation ``F_tau`` of the
    supplement's Section S4 (submodular in the design set for every fixed
    ``tau``; ``tau = inf`` gives the plain mean).  Lower-tail by construction:
    only values below the cap can move it."""
    if not math.isfinite(float(tau)):
        return values.mean(dim=dim)
    return values.clamp_max(float(tau)).mean(dim=dim)


def scalarised_gain(z: torch.Tensor, T: torch.Tensor, ref: torch.Tensor, W: torch.Tensor,
                    M: int) -> torch.Tensor:
    """Expected-improvement kernel ``c_M * mean_l (s_w(z)^M - T_l)_+``.

    ``z``: ``(..., M)`` candidate outcomes; ``T``: ``(..., L)`` incumbent
    values, broadcast against ``z``'s leading dimensions.  Returns ``(...)``.
    """
    g = hv_scalarize(z, ref, W)
    return c_M(M) * (g - T).clamp_min(0.0).mean(dim=-1)
