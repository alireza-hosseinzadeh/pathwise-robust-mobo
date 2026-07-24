"""Minimal exact Gaussian-process regression in numpy.

Used by the bound-validation experiments so that they run without torch /
botorch (the cluster path can swap in the botorch surrogate through
``theory.torch_backend``).  One independent GP per objective, RBF-ARD
kernel, hyperparameters by multi-start L-BFGS on the exact log marginal
likelihood, jittered Cholesky solves, and the empirical information gain

    ``gamma_hat = 1/2 * log det(I + K / sigma_n^2)``

of the training inputs -- the quantity that enters the error budget of the
non-asymptotic lower bound (Srinivas et al., 2012).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple

import numpy as np
from scipy.optimize import minimize

Array = np.ndarray

__all__ = ["GPRegressor", "IndependentGPs"]

_JITTER = 1e-10


def _rbf(X1: Array, X2: Array, ls: Array, outputscale: float) -> Array:
    d = (X1[:, None, :] - X2[None, :, :]) / ls[None, None, :]
    return outputscale * np.exp(-0.5 * np.sum(d * d, axis=-1))


@dataclass
class GPRegressor:
    """Exact GP regression with an RBF-ARD kernel."""

    lengthscales: Array
    outputscale: float
    noise: float
    X: Array | None = None
    y: Array | None = None
    _chol: Array | None = None
    _alpha: Array | None = None
    _mean_const: float = 0.0

    # -- fitting -------------------------------------------------------------
    @staticmethod
    def fit(X: Array, y: Array, noise_floor: float = 1e-6,
            n_starts: int = 3, seed: int = 0,
            maxiter: int = 100) -> "GPRegressor":
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float).reshape(-1)
        n, d = X.shape
        mean_const = float(y.mean())
        yc = y - mean_const
        y_var = max(float(yc.var()), 1e-12)

        span = np.maximum(X.max(axis=0) - X.min(axis=0), 1e-3)

        def nll(theta: Array) -> float:
            theta = np.clip(theta, -30.0, 30.0)
            ls = np.exp(theta[:d])
            os_ = np.exp(theta[d])
            sn2 = np.exp(theta[d + 1]) + noise_floor
            K = _rbf(X, X, ls, os_) + (sn2 + _JITTER) * np.eye(n)
            try:
                L = np.linalg.cholesky(K)
            except np.linalg.LinAlgError:
                return 1e10
            alpha = np.linalg.solve(L.T, np.linalg.solve(L, yc))
            return float(0.5 * yc @ alpha + np.log(np.diag(L)).sum()
                         + 0.5 * n * np.log(2 * np.pi))

        rng = np.random.default_rng(seed)
        best, best_val = None, np.inf
        for s in range(n_starts):
            if s == 0:
                theta0 = np.concatenate([
                    np.log(0.3 * span), [np.log(y_var)], [np.log(1e-4 * y_var)]
                ])
            else:
                theta0 = np.concatenate([
                    np.log(span * np.exp(rng.uniform(-2.0, 0.5, size=d))),
                    [np.log(y_var * np.exp(rng.uniform(-1, 1)))],
                    [np.log(y_var * 10 ** rng.uniform(-6, -2))],
                ])
            res = minimize(nll, theta0, method="L-BFGS-B",
                           options={"maxiter": maxiter})
            if res.fun < best_val:
                best_val, best = res.fun, res.x
        ls = np.exp(best[:d])
        os_ = float(np.exp(best[d]))
        sn2 = float(np.exp(best[d + 1]) + noise_floor)
        gp = GPRegressor(lengthscales=ls, outputscale=os_, noise=sn2)
        gp._condition(X, yc, mean_const)
        return gp

    def _condition(self, X: Array, yc: Array, mean_const: float) -> None:
        n = X.shape[0]
        K = _rbf(X, X, self.lengthscales, self.outputscale)
        K += (self.noise + _JITTER) * np.eye(n)
        self._chol = np.linalg.cholesky(K)
        self._alpha = np.linalg.solve(
            self._chol.T, np.linalg.solve(self._chol, yc))
        self.X, self.y, self._mean_const = X, yc, mean_const

    # -- prediction ------------------------------------------------------------
    def posterior(self, Xq: Array) -> Tuple[Array, Array]:
        """Posterior mean and standard deviation of the latent f at ``Xq``."""
        Xq = np.asarray(Xq, dtype=float)
        Ks = _rbf(Xq, self.X, self.lengthscales, self.outputscale)
        mu = Ks @ self._alpha + self._mean_const
        v = np.linalg.solve(self._chol, Ks.T)
        var = self.outputscale - np.sum(v * v, axis=0)
        return mu, np.sqrt(np.maximum(var, 1e-14))

    def sample(self, Xq: Array, n_samples: int,
               rng: np.random.Generator) -> Array:
        """Joint posterior samples of f at ``Xq``: shape (n_samples, len(Xq))."""
        Xq = np.asarray(Xq, dtype=float)
        Ks = _rbf(Xq, self.X, self.lengthscales, self.outputscale)
        mu = Ks @ self._alpha + self._mean_const
        v = np.linalg.solve(self._chol, Ks.T)
        cov = _rbf(Xq, Xq, self.lengthscales, self.outputscale) - v.T @ v
        cov += 1e-10 * np.eye(Xq.shape[0])
        L = np.linalg.cholesky(cov)
        z = rng.standard_normal((n_samples, Xq.shape[0]))
        return mu[None, :] + z @ L.T

    # -- information gain --------------------------------------------------------
    def information_gain(self) -> float:
        """``1/2 log det(I + K / sigma_n^2)`` of the training inputs."""
        n = self.X.shape[0]
        K = _rbf(self.X, self.X, self.lengthscales, self.outputscale)
        sign, logdet = np.linalg.slogdet(np.eye(n) + K / self.noise)
        return float(0.5 * max(logdet, 0.0)) if sign > 0 else 0.0


class IndependentGPs:
    """One :class:`GPRegressor` per objective (matching the paper's model)."""

    def __init__(self, gps: List[GPRegressor]) -> None:
        self.gps = gps
        self.M = len(gps)

    @staticmethod
    def fit(X: Array, Y: Array, noise_floor: float = 1e-6,
            seed: int = 0) -> "IndependentGPs":
        Y = np.asarray(Y, dtype=float)
        return IndependentGPs([
            GPRegressor.fit(X, Y[:, m], noise_floor=noise_floor,
                            seed=seed + 17 * m)
            for m in range(Y.shape[1])
        ])

    def posterior(self, Xq: Array) -> Tuple[Array, Array]:
        """Means and stds, each of shape ``(len(Xq), M)``."""
        mus, sds = zip(*(gp.posterior(Xq) for gp in self.gps))
        return np.stack(mus, axis=-1), np.stack(sds, axis=-1)

    def sample(self, Xq: Array, n_samples: int,
               rng: np.random.Generator) -> Array:
        """Joint samples, shape ``(n_samples, len(Xq), M)`` (independent outputs)."""
        return np.stack(
            [gp.sample(Xq, n_samples, rng) for gp in self.gps], axis=-1)

    def information_gain_max(self) -> float:
        """``max_m gamma_hat_m`` -- the gamma that enters the error budget."""
        return max(gp.information_gain() for gp in self.gps)

    def outputscale_max(self) -> float:
        return max(gp.outputscale for gp in self.gps)

    def noise_min(self) -> float:
        return min(gp.noise for gp in self.gps)
