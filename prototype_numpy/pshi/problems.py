"""Test problems (maximisation), transcribed from the benchmark's NumPy backend.

Inputs live in the unit cube; perturbations are additive Gaussian in
normalised coordinates with standard deviation ``std_dev / span`` (the
benchmark's ``sobol-normal`` law); implemented inputs are clamped to the
domain before evaluation, as ``ProblemContext.eval_problem_raw`` does.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Tuple

import numpy as np

Array = np.ndarray


# ---------------------------------------------------------------------------
# ToyRobust (1-D, 2 objectives): BoTorch's ToyRobust with negate=True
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
    X2 = np.stack([X, np.zeros_like(X)], axis=-1)
    X2 = X2 * 0.95 + 0.03
    U = -10.0 + 20.0 * X2
    return _levy_2d(U) - U[..., 0] ** 2 * 0.75


@dataclass
class Problem:
    """Common interface: ``f(Xn)`` on normalised inputs, ``perturb`` law."""
    name: str
    dim: int
    M: int
    bounds: Array                     # 2 x d raw bounds
    std_norm: Array                   # (d,) perturbation std in normalised units
    ref_point: Array                  # (M,) maximisation reference point
    n_initial: int = 6

    def f(self, Xn: Array) -> Array:  # pragma: no cover - abstract
        raise NotImplementedError

    def implemented(self, Xn: Array, xi: Array) -> Array:
        """Perturb in normalised space and clamp to the domain."""
        return np.clip(Xn + xi, 0.0, 1.0)

    def draw_perturbations(self, shape: Tuple[int, ...], rng: np.random.Generator
                           ) -> Array:
        return rng.standard_normal(tuple(shape) + (self.dim,)) * self.std_norm


class ToyRobust(Problem):
    def __init__(self, std_dev: float = 0.1,
                 ref_point: Tuple[float, float] = (-14.1951, -3.1887)):
        bounds = np.array([[0.0], [0.7]])
        super().__init__(name="toy", dim=1, M=2, bounds=bounds,
                         std_norm=std_dev / (bounds[1] - bounds[0]),
                         ref_point=np.asarray(ref_point, float), n_initial=4)

    def f(self, Xn: Array) -> Array:
        Xn = np.asarray(Xn, float)
        Xr = self.bounds[0] + Xn * (self.bounds[1] - self.bounds[0])
        Xr = np.clip(Xr, self.bounds[0], self.bounds[1])
        x = Xr[..., 0]
        return np.stack([_toy_f1(x), _toy_f2(x)], axis=-1)


class GMM(Problem):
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
    _REF = {2: (0.2756, 0.2368), 3: (0.2756, 0.2368, 0.5183),
            4: (0.2756, 0.2368, 0.5183, 0.1866)}

    def __init__(self, num_objectives: int = 2, std_dev: float = 0.05,
                 ref_point: Tuple[float, ...] | None = None):
        M = int(num_objectives)
        ref = ref_point if ref_point is not None else self._REF[M]
        super().__init__(name=f"gmm{M}", dim=2, M=M,
                         bounds=np.array([[0.0, 0.0], [1.0, 1.0]]),
                         std_norm=np.full(2, float(std_dev)),
                         ref_point=np.asarray(ref, float), n_initial=6)

    def f(self, Xn: Array) -> Array:
        Xn = np.clip(np.asarray(Xn, float), 0.0, 1.0)
        vals = []
        for m in range(self.M):
            var = self._STD[m] ** 2
            norm = 2 * np.pi * var * self._MIX[m]
            d2 = np.sum((Xn[..., None, :] - self._POS[m][None, :, :]) ** 2, axis=-1)
            pdf = np.exp(-0.5 * d2 / var[None, :]) / (2 * np.pi * var[None, :])
            vals.append(np.sum(norm[None, :] * pdf, axis=-1))
        return np.stack(vals, axis=-1)


def make_problem(name: str, **kw) -> Problem:
    key = name.lower()
    if key == "toy":
        return ToyRobust(**kw)
    if key == "gmm2":
        return GMM(2, **kw)
    if key == "gmm2_noise4x":
        kw.setdefault("std_dev", 0.2); kw.setdefault("ref_point", (0.016, 0.0131))
        return GMM(2, **kw)
    if key == "gmm3":
        return GMM(3, **kw)
    raise ValueError(f"unknown problem {name!r}")


def initial_design(problem: Problem, seed: int) -> Array:
    """Scrambled-Sobol-free but reproducible space-filling initial design."""
    rng = np.random.default_rng(1_000 + seed)
    n, d = problem.n_initial, problem.dim
    # stratified (Latin hypercube) sample in the unit cube
    cut = (np.arange(n) + rng.random(n)) / n
    X = np.stack([cut[rng.permutation(n)] for _ in range(d)], axis=-1)
    return X
