"""One ARD-RBF Gaussian process per objective, with sample paths.

Hyperparameters come from L-BFGS on the log marginal likelihood, on
standardised targets. Sample paths use pathwise conditioning (Wilson et al.,
2020): a random-feature draw from the prior, then the Matheron update through
the training data. The point of doing it this way is that a path is just a
cheap function. Evaluating it at a perturbed input costs one feature
evaluation, and no joint covariance over the perturbed points is ever built.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, List

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import minimize

Array = np.ndarray


def _sqdist(A: Array, B: Array, ls: Array) -> Array:
    A = A / ls; B = B / ls
    return (np.sum(A * A, -1)[:, None] + np.sum(B * B, -1)[None, :]
            - 2.0 * A @ B.T).clip(min=0.0)


def rbf(A: Array, B: Array, ls: Array, var: float) -> Array:
    return var * np.exp(-0.5 * _sqdist(A, B, ls))


@dataclass
class GP:
    X: Array
    y: Array                    # standardised targets
    ls: Array
    var: float
    noise: float
    y_mean: float
    y_std: float
    chol: object
    alpha: Array                # K^{-1} y

    # ------------------------------------------------------------------
    @staticmethod
    def fit(X: Array, y_raw: Array, noise_floor: float = 1e-6,
            restarts: int = 3, seed: int = 0) -> "GP":
        X = np.asarray(X, float); y_raw = np.asarray(y_raw, float).ravel()
        y_mean, y_std = float(y_raw.mean()), float(y_raw.std() + 1e-12)
        y = (y_raw - y_mean) / y_std
        n, d = X.shape
        rng = np.random.default_rng(seed)

        def nll(theta):
            ls = np.exp(theta[:d]); var = np.exp(theta[d]); noise = np.exp(theta[d + 1])
            K = rbf(X, X, ls, var) + (noise + noise_floor) * np.eye(n)
            try:
                c = cho_factor(K, lower=True)
            except np.linalg.LinAlgError:
                return 1e10
            a = cho_solve(c, y)
            return float(0.5 * y @ a + np.sum(np.log(np.diag(c[0]))) + 0.5 * n * np.log(2 * np.pi))

        best = None
        for r in range(restarts):
            theta0 = np.concatenate([
                np.log(rng.uniform(0.05, 0.5, d)), [np.log(1.0)], [np.log(1e-4)]])
            if r == 0:
                theta0 = np.concatenate([np.log(np.full(d, 0.2)), [0.0], [np.log(1e-4)]])
            res = minimize(nll, theta0, method="L-BFGS-B",
                           bounds=[(np.log(0.01), np.log(3.0))] * d
                           + [(np.log(0.05), np.log(50.0)), (np.log(1e-8), np.log(1e-1))])
            if best is None or res.fun < best.fun:
                best = res
        th = best.x
        ls = np.exp(th[:d]); var = float(np.exp(th[d])); noise = float(np.exp(th[d + 1]))
        K = rbf(X, X, ls, var) + (noise + noise_floor) * np.eye(n)
        c = cho_factor(K, lower=True)
        return GP(X=X, y=y, ls=ls, var=var, noise=noise + noise_floor,
                  y_mean=y_mean, y_std=y_std, chol=c, alpha=cho_solve(c, y))

    # ------------------------------------------------------------------
    def posterior(self, Xq: Array):
        Ks = rbf(Xq, self.X, self.ls, self.var)
        mu = Ks @ self.alpha
        v = cho_solve(self.chol, Ks.T)
        var = self.var - np.sum(Ks * v.T, axis=1)
        return mu * self.y_std + self.y_mean, np.clip(var, 1e-12, None) * self.y_std ** 2

    # ------------------------------------------------------------------
    def sample_paths(self, S: int, rng: np.random.Generator, n_features: int = 512
                     ) -> "SamplePaths":
        """``S`` posterior sample paths (pathwise conditioning with RFF priors)."""
        d = self.X.shape[1]
        W = rng.standard_normal((n_features, d)) / self.ls[None, :]
        b = rng.uniform(0.0, 2 * np.pi, n_features)
        theta = rng.standard_normal((S, n_features))
        scale = np.sqrt(2.0 * self.var / n_features)
        f_prior_X = theta @ (scale * np.cos(self.X @ W.T + b)).T      # S x n
        eps = rng.standard_normal(f_prior_X.shape) * np.sqrt(self.noise)
        coef = cho_solve(self.chol, (self.y[None, :] - f_prior_X - eps).T).T   # S x n
        return SamplePaths(self, W, b, theta, scale, coef)


class SamplePaths:
    """Callable sample paths: ``__call__`` broadcasts inputs over all paths,
    ``diag`` evaluates path ``s`` at its own inputs ``Xq[s]``."""

    def __init__(self, gp: "GP", W, b, theta, scale, coef):
        self.gp, self.W, self.b, self.theta, self.scale, self.coef = gp, W, b, theta, scale, coef
        self.S = theta.shape[0]

    def _finish(self, out: Array) -> Array:
        return out * self.gp.y_std + self.gp.y_mean

    def __call__(self, Xq: Array) -> Array:
        """``Xq (..., d) -> (S, ...)``: every path at every input."""
        gp = self.gp
        Xq = np.asarray(Xq, float); lead = Xq.shape[:-1]
        flat = Xq.reshape(-1, gp.X.shape[1])
        phi = self.scale * np.cos(flat @ self.W.T + self.b)                 # N x D
        out = self.theta @ phi.T + self.coef @ rbf(gp.X, flat, gp.ls, gp.var)   # S x N
        return self._finish(out).reshape((self.S,) + lead)

    def diag(self, Xq: Array, block: int = 1024) -> Array:
        """``Xq (S, ..., d) -> (S, ...)``: path ``s`` at inputs ``Xq[s]`` only.

        Processed in blocks of ``block`` inputs per path so that peak memory is
        bounded (``S x block x n_features`` doubles) whatever the caller asks.
        """
        gp = self.gp
        Xq = np.asarray(Xq, float)
        assert Xq.shape[0] == self.S, "leading dimension must index the paths"
        lead = Xq.shape[1:-1]
        flat = Xq.reshape(self.S, -1, gp.X.shape[1])                        # S x N x d
        N = flat.shape[1]
        out = np.empty((self.S, N))
        A = gp.X / gp.ls
        a2 = np.sum(A * A, -1)
        for lo in range(0, N, block):
            F = flat[:, lo:lo + block]                                      # S x B x d
            phi = self.scale * np.cos(F @ self.W.T + self.b)                # S x B x D
            prior = np.einsum("sd,sbd->sb", self.theta, phi)
            B_ = F / gp.ls[None, None, :]
            d2 = (a2[None, :, None] + np.sum(B_ * B_, -1)[:, None, :]
                  - 2.0 * np.einsum("nd,sbd->snb", A, B_)).clip(min=0.0)     # S x n x B
            upd = np.einsum("sn,snb->sb", self.coef, gp.var * np.exp(-0.5 * d2))
            out[:, lo:lo + block] = prior + upd
        return self._finish(out).reshape((self.S,) + lead)


class MultiGP:
    """One GP per objective; sample paths return ``(S, ..., M)``."""

    def __init__(self, gps: List[GP]):
        self.gps = gps

    @staticmethod
    def fit(X: Array, Y: Array, seed: int = 0) -> "MultiGP":
        return MultiGP([GP.fit(X, Y[:, m], seed=seed + m) for m in range(Y.shape[1])])

    def posterior(self, Xq: Array):
        mus, vars_ = zip(*(gp.posterior(Xq) for gp in self.gps))
        return np.stack(mus, -1), np.stack(vars_, -1)

    def sample_paths(self, S: int, rng: np.random.Generator, n_features: int = 512
                     ) -> "MultiPaths":
        return MultiPaths([gp.sample_paths(S, rng, n_features) for gp in self.gps])


class MultiPaths:
    def __init__(self, paths):
        self.paths = paths

    def __call__(self, Xq: Array) -> Array:
        return np.stack([p(Xq) for p in self.paths], axis=-1)      # S x ... x M

    def diag(self, Xq: Array) -> Array:
        return np.stack([p.diag(Xq) for p in self.paths], axis=-1)  # S x ... x M
