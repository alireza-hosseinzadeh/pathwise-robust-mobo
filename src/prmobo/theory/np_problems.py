"""Torch-free problem backends for the bound-validation experiments.

``ToyRobustNP`` and ``GMMNP`` are line-by-line numpy transcriptions of the
BoTorch test functions used by the benchmark (``ToyRobust``, ``GMM``; both
with ``negate=True`` so that all objectives are maximised), evaluated through
the same normalised-input / perturb-in-normalised-space / clamp-to-bounds
convention as :class:`prmobo.problems.ProblemContext`.  Perturbations follow
the canonical configs: i.i.d. Gaussian input noise with standard deviation
``std_dev`` in the *raw* input space, i.e. ``std_dev / span`` in normalised
coordinates (``PERTURBATION_KWARGS = {"method": "sobol-normal", ...}``; the
validation backend uses plain Monte Carlo normal draws, which sample the same
perturbation law).

A backend exposes exactly what the validation loop needs:

* ``ground_set()``      -- the finite candidate set ``V`` (normalised),
* ``outcome_samples(K, seed)`` -- an ``(N, K, M)`` tensor of true perturbed
                           outcomes with independent per-design streams,
* ``evaluate(i, seed)`` -- one fresh noisy evaluation of design ``i``,
                           returning the implemented input and its outcome,
* ``ref_point`` / ``M`` / ``name``.
"""

from __future__ import annotations

from typing import Tuple

import numpy as np

Array = np.ndarray

__all__ = ["ToyRobustNP", "GMMNP", "make_numpy_backend"]


# ---------------------------------------------------------------------------
# Objective transcriptions (BoTorch, negate=True -> maximisation)
# ---------------------------------------------------------------------------

def _levy_2d(U: Array) -> Array:
    w = 1.0 + (U - 1.0) / 4.0
    part1 = np.sin(np.pi * w[..., 0]) ** 2
    part2 = ((w[..., 0] - 1.0) ** 2
             * (1.0 + 10.0 * np.sin(np.pi * w[..., 0] + 1.0) ** 2))
    part3 = ((w[..., 1] - 1.0) ** 2
             * (1.0 + np.sin(2 * np.pi * w[..., 1]) ** 2))
    return part1 + part2 + part3


def _toy_f1(X: Array) -> Array:
    p1 = 2.4 - 10.0 * X - 0.1 * X ** 2
    p2 = 2.0 * X - 0.1 * X ** 2
    smoother = (X - 0.5) ** 2 + np.sin(30.0 * X) * 0.1
    x_mask = 1.0 / (1.0 + np.exp(-(0.2 - X) / 0.005))
    return -(p1 * x_mask + p2 * (1.0 - x_mask) + smoother) * 30.0 + 30.0


def _toy_f2(X: Array) -> Array:
    # BoTorch: X2 = [x, 0] * 0.95 + 0.03, unnormalised to Levy bounds
    # [-10, 10]^2; Y = levy(U) - 0.75 * U_1^2.
    X2 = np.stack([X, np.zeros_like(X)], axis=-1)
    X2 = X2 * 0.95 + 0.03
    U = -10.0 + 20.0 * X2
    return _levy_2d(U) - U[..., 0] ** 2 * 0.75


class ToyRobustNP:
    """1-D ToyRobust (maximisation), canonical reference and noise."""

    dim = 1
    M = 2
    bounds = np.array([[0.0], [0.7]])
    name = "toy"

    def __init__(self, std_dev: float = 0.1,
                 ref_point: Tuple[float, float] = (-14.1951, -3.1887),
                 grid_n: int = 101) -> None:
        self.std_norm = std_dev / (self.bounds[1] - self.bounds[0])  # (d,)
        self.ref_point = np.asarray(ref_point, dtype=float)
        self.grid_n = int(grid_n)

    def ground_set(self) -> Array:
        return np.linspace(0.0, 1.0, self.grid_n)[:, None]

    def _f(self, Xn: Array) -> Array:
        """Objectives from normalised inputs (with clamping, as in prmobo)."""
        Xr = self.bounds[0] + Xn * (self.bounds[1] - self.bounds[0])
        Xr = np.clip(Xr, self.bounds[0], self.bounds[1])
        x = Xr[..., 0]
        return np.stack([_toy_f1(x), _toy_f2(x)], axis=-1)

    def outcome_samples(self, K: int, seed: int) -> Array:
        V = self.ground_set()
        N = V.shape[0]
        out = np.empty((N, K, self.M))
        for i in range(N):
            rng = np.random.default_rng(seed + 1013 * i)
            xi = rng.standard_normal((K, self.dim)) * self.std_norm[None, :]
            out[i] = self._f(V[i][None, :] + xi)
        return out

    def evaluate(self, i: int, V: Array, seed: int) -> Tuple[Array, Array]:
        rng = np.random.default_rng(seed)
        xi = rng.standard_normal(self.dim) * self.std_norm
        u = V[i] + xi
        return u, self._f(u[None, :])[0]


class GMMNP:
    """2-D GMM with 2/3/4 positive Gaussian-mixture objectives (maximised)."""

    dim = 2
    bounds = np.array([[0.0, 0.0], [1.0, 1.0]])

    _POS = np.array([
        [[0.2, 0.2], [0.8, 0.2], [0.5, 0.7]],
        [[0.07, 0.2], [0.4, 0.8], [0.85, 0.1]],
        [[0.08, 0.21], [0.45, 0.75], [0.86, 0.11]],
        [[0.09, 0.19], [0.44, 0.72], [0.89, 0.13]],
    ])
    _STD = np.array([
        [0.20, 0.10, 0.10],
        [0.20, 0.10, 0.05],
        [0.20, 0.10, 0.07],
        [0.15, 0.07, 0.09],
    ])
    _MIX = np.array([
        [0.5, 0.7, 0.7],
        [0.5, 0.7, 0.7],
        [0.5, 0.7, 0.9],
        [0.5, 0.7, 0.9],
    ])
    _REF = {2: (0.2756, 0.2368),
            3: (0.2756, 0.2368, 0.5183),
            4: (0.2756, 0.2368, 0.5183, 0.1866)}

    def __init__(self, num_objectives: int = 2, std_dev: float = 0.05,
                 ref_point: Tuple[float, ...] | None = None,
                 sobol_n: int = 144, seed: int = 12345) -> None:
        if num_objectives not in (2, 3, 4):
            raise ValueError("GMM supports 2-4 objectives")
        self.M = int(num_objectives)
        self.name = f"gmm{self.M}"
        self.std_norm = np.full(self.dim, std_dev)  # span = 1
        self.ref_point = np.asarray(
            ref_point if ref_point is not None else self._REF[self.M],
            dtype=float)
        rng = np.random.default_rng(seed)
        # Low-discrepancy-ish ground set: stratified jittered lattice.
        g = int(np.ceil(np.sqrt(sobol_n)))
        xs, ys = np.meshgrid((np.arange(g) + 0.5) / g, (np.arange(g) + 0.5) / g)
        pts = np.stack([xs.ravel(), ys.ravel()], axis=-1)[:sobol_n]
        self._V = np.clip(pts + rng.uniform(-0.5 / g, 0.5 / g, pts.shape),
                          0.0, 1.0)

    def ground_set(self) -> Array:
        return self._V

    def _f(self, Xn: Array) -> Array:
        Xn = np.clip(Xn, 0.0, 1.0)
        vals = []
        for m in range(self.M):
            var = self._STD[m] ** 2                                # (3,)
            norm = 2 * np.pi * var * self._MIX[m]                  # (3,)
            d2 = np.sum((Xn[..., None, :] - self._POS[m][None, :, :]) ** 2,
                        axis=-1)                                   # (..., 3)
            pdf = np.exp(-0.5 * d2 / var[None, :]) / (2 * np.pi * var[None, :])
            vals.append(np.sum(norm[None, :] * pdf, axis=-1))
        return np.stack(vals, axis=-1)

    def outcome_samples(self, K: int, seed: int) -> Array:
        V = self.ground_set()
        N = V.shape[0]
        out = np.empty((N, K, self.M))
        for i in range(N):
            rng = np.random.default_rng(seed + 1013 * i)
            xi = rng.standard_normal((K, self.dim)) * self.std_norm[None, :]
            out[i] = self._f(V[i][None, :] + xi)
        return out

    def evaluate(self, i: int, V: Array, seed: int) -> Tuple[Array, Array]:
        rng = np.random.default_rng(seed)
        xi = rng.standard_normal(self.dim) * self.std_norm
        u = V[i] + xi
        return u, self._f(u[None, :])[0]


def make_numpy_backend(problem: str, **kwargs):
    key = problem.lower()
    if key in {"toy", "toyrobust", "1d_toy"}:
        return ToyRobustNP(**kwargs)
    if key.startswith("gmm"):
        m = int(key[3]) if len(key) > 3 and key[3].isdigit() else 2
        kwargs.setdefault("num_objectives", m)
        return GMMNP(**kwargs)
    raise ValueError(
        f"No numpy backend for problem {problem!r}; use --backend prmobo "
        "for the full benchmark suite (requires torch/botorch).")
