"""Acquisition functions on shared sample paths and common random numbers.

The state is built once per iteration: S posterior sample paths, one
perturbation per (path, design) for the designs we already have, one per path
for the candidate, and L scalarisation directions. After that every
acquisition here is a deterministic function of the candidate. Two candidates
scored against the same state differ only because they are different points,
never because the dice fell differently.

PSHI -- path-wise scalarised hypervolume improvement
----------------------------------------------------
For direction ``w`` and joint sample ``s``, the realised front of the
evaluated designs has scalarised value ``T[s, w] = max_i s_w(y_i^s)^M`` and a
candidate contributes ``g[s, w] = s_w(y_x^s)^M``.  Since ``HV = c_M E_w[max]``,

    PSHI-E(x)    = c_M * mean_{s,w} ( g - T )_+                 (greedy step for E[H])
    PSHI-CVaR(x) = c_M * mean_w [ CVaR_a^-( max(T, g) ) - CVaR_a^-( T ) ]
                                                          (greedy step for the
                                                           scalarisation-wise
                                                           certificate V^down)

Both are one-dimensional expected-improvement-type quantities: no box
decompositions, no hypervolume computations, no contour programs.  The
hard positive part may be replaced by a softplus for gradient optimisers.

MARS-lite
---------
A faithful-in-spirit re-implementation of MARS (Daulton et al., 2022) at the
same cost: one random Chebyshev weight per iteration, VaR_a of the scalarised
outcome over ``K`` noise draws per design and per path, noisy expected
improvement over the incumbent VaR.  It is *not* the reference BoTorch code.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, Dict, Optional

import numpy as np

from .measures import c_M, sample_directions

Array = np.ndarray


def var_lower_axis(v: Array, alpha: float, axis: int = 0) -> Array:
    """Lower alpha-quantile along ``axis``: the largest t with at least alpha*n
    sample values >= t, i.e. the (floor((1-alpha) n) + 1)-th smallest. The same
    convention is used by ``measures.radial_var`` and by the torch package."""
    from .measures import tail_size
    n = int(v.shape[axis]); idx = min(n - 1, int(math.floor(tail_size(n, alpha))))
    return np.take(np.sort(v, axis=axis), idx, axis=axis)


def cvar_lower_axis(v: Array, alpha: float, axis: int = 0) -> Array:
    """Mean of the worst ``1 - alpha`` fraction along ``axis``."""
    v = np.sort(v, axis=axis)
    from .measures import tail_size
    k = max(1, int(math.ceil(tail_size(v.shape[axis], alpha))))
    idx = [slice(None)] * v.ndim
    idx[axis] = slice(0, k)
    return v[tuple(idx)].mean(axis=axis)


def _softplus(z: Array, tau: float) -> Array:
    return tau * np.logaddexp(0.0, z / tau)


@dataclass
class AcqState:
    problem: object
    model: object
    X: Array                                # n x d evaluated designs
    path: Callable[[Array], Array]          # Xq (..., d) -> (S, ..., M)
    xi_base: Array                          # S x n x d
    xi_cand: Array                          # S x d
    W: Array                                # L x M directions
    Yb: Array                               # S x n x M realised baseline outcomes
    T: Array                                # S x L  max scalarised baseline value
    alpha: float
    S: int
    L: int

    @staticmethod
    def build(problem, model, X: Array, S: int, L: int, alpha: float,
              rng: np.random.Generator, n_features: int = 256,
              clairvoyant: bool = False) -> "AcqState":
        """``clairvoyant=True`` replaces the sample paths by the true function:
        the acquisition then estimates the exact one-step gain (up to Monte
        Carlo error), which isolates estimator error from surrogate error."""
        X = np.asarray(X, float)
        if clairvoyant:
            path = TruePaths(problem, S)
        else:
            path = model.sample_paths(S, rng, n_features)
        xi_base = problem.draw_perturbations((S, X.shape[0]), rng)
        xi_cand = problem.draw_perturbations((S,), rng)
        W = sample_directions(L, problem.M, rng)
        Xp = problem.implemented(X[None, :, :], xi_base)          # S x n x d
        Yb = path.diag(Xp)                                        # S x n x M (path s at its own inputs)
        from .measures import max_scalarized
        T = max_scalarized(Yb, problem.ref_point, W)              # S x L
        return AcqState(problem, model, X, path, xi_base, xi_cand, W, Yb, T,
                        alpha, S, L)

    # ------------------------------------------------------------------
    def candidate_outcomes(self, Xc: Array) -> Array:
        """Realised outcome of each candidate under each joint sample: ``b x S x M``."""
        Xc = np.asarray(Xc, float).reshape(-1, self.X.shape[1])
        Xp = self.problem.implemented(Xc[None, :, :], self.xi_cand[:, None, :])  # S x b x d
        return self.path.diag(Xp).transpose(1, 0, 2)              # b x S x M


class TruePaths:
    """Stand-in for sample paths that evaluates the true function."""

    def __init__(self, problem, S: int):
        self.problem, self.S = problem, int(S)

    def __call__(self, Xq: Array) -> Array:
        y = self.problem.f(np.asarray(Xq, float))
        return np.broadcast_to(y, (self.S,) + y.shape).copy()

    def diag(self, Xq: Array) -> Array:
        return self.problem.f(np.asarray(Xq, float))


class Acquisition:
    name = "base"

    def __init__(self, state: AcqState, **kw):
        self.st = state

    def __call__(self, Xc: Array) -> Array:  # pragma: no cover - abstract
        raise NotImplementedError


class PSHI(Acquisition):
    """Path-wise scalarised hypervolume improvement (mean or CVaR form)."""

    def __init__(self, state: AcqState, risk: str = "mean", tau: float = 0.0,
                 log: bool = False):
        super().__init__(state)
        self.risk = risk
        self.tau = float(tau)
        self.log = bool(log)
        self.name = {"mean": "pshi_e", "cvar": "pshi_cvar", "var": "pshi_mvar",
                     "jcvar": "pshi_jcvar", "jvar": "pshi_jvar"}[risk]
        self.cM = c_M(state.problem.M)
        if risk == "cvar":
            self.T_cvar = cvar_lower_axis(state.T, state.alpha, axis=0)   # L
        elif risk == "var":
            self.T_var = var_lower_axis(state.T, state.alpha, axis=0)     # L
        elif risk in ("jcvar", "jvar"):
            # PSHI-J: the risk is taken LAST. Per build s, the realised-front
            # hypervolume is H_s = c_M mean_l T_sl (the identity applied to
            # that build's front); the target is CVaR / VaR over builds of H.
            # Every H_s is the hypervolume of a front that occurred, so the
            # target is the realisable measure J of the paper, not the
            # direction-wise certificate Q.
            self.H0 = self.cM * state.T.mean(axis=1)                       # S
            f = cvar_lower_axis if risk == "jcvar" else var_lower_axis
            self.H0_risk = float(f(self.H0[None], state.alpha, axis=1)[0])

    def __call__(self, Xc: Array) -> Array:
        from .measures import hv_scalarize
        st = self.st
        yc = st.candidate_outcomes(Xc)                            # b x S x M
        g = hv_scalarize(yc[:, :, None, :], st.problem.ref_point, st.W)[..., 0, :]  # b x S x L
        if self.risk == "mean":
            imp = g - st.T[None]                                  # b x S x L
            imp = _softplus(imp, self.tau) if self.tau > 0 else np.clip(imp, 0.0, None)
            val = self.cM * imp.mean(axis=(1, 2))
            return np.log(val + 1e-12) if self.log else val
        with_x = np.maximum(st.T[None], g)                        # b x S x L
        if self.risk in ("jcvar", "jvar"):                        # PSHI-J: hypervolume per build, then the risk
            H1 = self.cM * with_x.mean(axis=2)                    # b x S
            f = cvar_lower_axis if self.risk == "jcvar" else var_lower_axis
            return f(H1, st.alpha, axis=1) - self.H0_risk
        if self.risk == "var":                                    # PSHI-MVaR: joint MVaR set of the realised front
            v = var_lower_axis(with_x, st.alpha, axis=1)          # b x L
            return self.cM * (v - self.T_var[None]).mean(axis=1)
        cv = cvar_lower_axis(with_x, st.alpha, axis=1)            # b x L
        return self.cM * (cv - self.T_cvar[None]).mean(axis=1)


class MARSLite(Acquisition):
    """One random Chebyshev scalarisation, VaR over noise, NEI over the posterior."""

    def __init__(self, state: AcqState, K: int = 16, seed: int = 0):
        super().__init__(state)
        self.name = "mars_lite"
        st = state
        rng = np.random.default_rng(seed)
        w = rng.dirichlet(np.ones(st.problem.M))
        self.w = w
        self.K = int(K)
        # per-design VaR of the Chebyshev scalarisation, per path, over K draws
        xi = st.problem.draw_perturbations((st.S, st.X.shape[0], self.K), rng)  # S x n x K x d
        Xp = st.problem.implemented(st.X[None, :, None, :], xi)                 # S x n x K x d
        Yp = st.path.diag(Xp)                                                     # S x n x K x M
        sc = self._cheb(Yp)                                                       # S x n x K
        var_i = np.quantile(sc, 1.0 - st.alpha, axis=-1)                          # S x n
        self.incumbent = var_i.max(axis=1)                                        # S
        self.xi_c = st.problem.draw_perturbations((st.S, self.K), rng)            # S x K x d

    def _cheb(self, Y: Array) -> Array:
        return np.min(self.w * (Y - self.st.problem.ref_point), axis=-1)

    def __call__(self, Xc: Array) -> Array:
        st = self.st
        Xc = np.asarray(Xc, float).reshape(-1, st.X.shape[1])
        Xp = st.problem.implemented(Xc[None, :, None, :], self.xi_c[:, None, :, :])  # S x b x K x d
        Yp = st.path.diag(Xp).transpose(1, 0, 2, 3)                                    # b x S x K x M
        var_c = np.quantile(self._cheb(Yp), 1.0 - st.alpha, axis=-1)             # b x S
        return np.clip(var_c - self.incumbent[None], 0.0, None).mean(axis=1)


class RandomAcq(Acquisition):
    name = "random"

    def __init__(self, state: AcqState, seed: int = 0):
        super().__init__(state)
        self.rng = np.random.default_rng(seed)

    def __call__(self, Xc: Array) -> Array:
        Xc = np.asarray(Xc, float).reshape(-1, self.st.X.shape[1])
        return self.rng.random(Xc.shape[0])


def make_acquisition(name: str, state: AcqState, seed: int, cfg: Optional[Dict] = None
                     ) -> Acquisition:
    cfg = cfg or {}
    if name == "pshi_e":
        return PSHI(state, risk="mean", tau=cfg.get("tau", 0.0), log=cfg.get("log", False))
    if name == "pshi_cvar":
        return PSHI(state, risk="cvar")
    if name == "pshi_mvar":
        return PSHI(state, risk="var")
    if name == "pshi_jcvar":
        return PSHI(state, risk="jcvar")
    if name == "pshi_jvar":
        return PSHI(state, risk="jvar")
    if name == "pshi_q":
        return PSHIQ(state, risk="mean", K=cfg.get("K", 32), G=cfg.get("G", 128), seed=seed)
    if name == "pshi_cvar_q":
        return PSHIQ(state, risk="cvar", K=cfg.get("K", 32), G=cfg.get("G", 128), seed=seed)
    if name == "pshi_ucb":
        return PSHIUCB(state, beta=cfg.get("beta", 2.0), K=cfg.get("K", 32), G=cfg.get("G", 128), seed=seed)
    if name == "mars_lite":
        return MARSLite(state, K=cfg.get("K", 16), seed=seed)
    if name == "random":
        return RandomAcq(state, seed=seed)
    raise ValueError(f"unknown acquisition {name!r}")


# ---------------------------------------------------------------------------
# PSHI-Q: the greedy step as an integral of products of one-dimensional CDFs,
# with the noise integral done by r-dimensional quadrature
# ---------------------------------------------------------------------------

def _sobol_normal_nodes(K: int, d: int, std: Array, seed: int) -> Array:
    """``K x d`` low-discrepancy Gaussian nodes: scrambled Sobol through the
    inverse normal CDF. The noise support has dimension r = d here; when the
    perturbation law is r-dimensional (a fixed direction, a low-rank cov)
    the nodes should be drawn in those r coordinates."""
    from scipy.stats import norm, qmc
    u = qmc.Sobol(d, scramble=True, seed=seed).random(K)
    u = np.clip(u, 1e-6, 1 - 1e-6)
    return norm.ppf(u) * std[None, :]


class PSHIQ(Acquisition):
    """Product-of-CDF greedy step (exact across designs), quadrature over noise.

    For direction w and path s let F_i be the CDF of S^{(i)}_w = s_w(y_i)^M
    over the noise of design i and F_c that of the candidate. Independence
    across designs makes P(max_i S^{(i)} <= t) = prod_i F_i(t), hence

        E[(g - max_i S^{(i)})_+] = int_0^inf (1 - F_c(t)) prod_i F_i(t) dt,

    and the CVaR form uses the product CDF prod_i F_i * F_c of max(T, g).
    Each F_i is an r-dimensional integral over the noise support, computed on
    K low-discrepancy nodes shared by all designs (error O(K^{-1}(log K)^r)
    for smooth integrands, against O(K^{-1/2}) for the joint Monte Carlo of
    PSHI-E). The t-integral is done on a grid of G points.
    """

    def __init__(self, state: AcqState, risk: str = "mean", K: int = 32,
                 G: int = 128, seed: int = 0):
        super().__init__(state)
        st = state
        self.risk = risk; self.K = int(K); self.G = int(G)
        self.name = "pshi_q" if risk == "mean" else "pshi_cvar_q"
        self.cM = c_M(st.problem.M)
        self.nodes = _sobol_normal_nodes(self.K, st.problem.dim, st.problem.std_norm, seed)  # K x d
        # baseline node values: path s at x_i + node_k
        Xn = st.problem.implemented(st.X[None, :, None, :], self.nodes[None, None, :, :])  # 1 x n x K x d
        Xn = np.broadcast_to(Xn, (st.S,) + Xn.shape[1:])
        from .measures import hv_scalarize
        Yn = st.path.diag(Xn)                                                # S x n x K x M
        Sn = hv_scalarize(Yn, st.problem.ref_point, st.W)                    # S x n x K x L
        self.tmax = float(np.max(Sn)) * 1.5 + 1e-12
        self.dt = self.tmax / self.G
        # histogram of node values on the grid -> per-design CDFs -> product
        F = self._cdf_on_grid(Sn)                                            # F_i(t_g), S x n x L x G
        self.logP = np.sum(np.log(np.clip(F, 1e-300, 1.0)), axis=1)          # log prod_i F_i, S x L x G
        self.P = np.exp(self.logP)
        if risk == "cvar":
            self.cvar_base = self._cvar_from_cdf(self.P)                     # S x L

    def _cdf_on_grid(self, V: Array) -> Array:
        """Empirical CDFs of node values ``(A, B, K, L)`` on the grid: ``(A, B, L, G)``.

        Bucket counts by one ``bincount`` over a flattened index, then a
        cumulative sum: identical to a histogram, an order of magnitude faster
        than ``np.add.at``.
        """
        A, B, K, L = V.shape
        idx = np.minimum((V / self.dt).astype(np.int64), self.G)              # A x B x K x L
        cell = np.arange(A * B * L).reshape(A, B, 1, L) * (self.G + 1)
        counts = np.bincount((cell + idx).ravel(), minlength=A * B * L * (self.G + 1))
        H = counts.reshape(A, B, L, self.G + 1)
        return np.cumsum(H, axis=-1)[..., :self.G] / self.K

    def _cvar_from_cdf(self, Fm: Array) -> Array:
        """Lower-tail CVaR at alpha from a CDF on the grid: q - int_0^q F / (1-alpha)."""
        a = self.st.alpha
        g_idx = np.argmax(Fm >= (1.0 - a), axis=-1)                          # first grid index with F >= 1-a
        q = (g_idx + 1) * self.dt
        cum = np.cumsum(Fm, axis=-1) * self.dt                               # int_0^{t_g} F
        integral = np.take_along_axis(cum, g_idx[..., None], axis=-1)[..., 0]
        return q - integral / (1.0 - a)

    def __call__(self, Xc: Array) -> Array:
        from .measures import hv_scalarize
        st = self.st
        Xc = np.asarray(Xc, float).reshape(-1, st.X.shape[1]); b = Xc.shape[0]
        Xn = st.problem.implemented(Xc[None, :, None, :], self.nodes[None, None, :, :])    # 1 x b x K x d
        Xn = np.broadcast_to(Xn, (st.S,) + Xn.shape[1:])
        Yc = st.path.diag(Xn)                                                # S x b x K x M
        Sc = hv_scalarize(Yc, st.problem.ref_point, st.W)                    # S x b x K x L
        Fc = self._cdf_on_grid(Sc)                                           # S x b x L x G
        if self.risk == "mean":
            gain = ((1.0 - Fc) * self.P[:, None]).sum(axis=-1) * self.dt      # S x b x L
            return self.cM * gain.mean(axis=(0, 2))
        Fmax = Fc * self.P[:, None]                                          # CDF of max(T, g)
        cv = self._cvar_from_cdf(Fmax)                                       # S x b x L
        return self.cM * (cv - self.cvar_base[:, None]).mean(axis=(0, 2))


class PSHIUCB(PSHIQ):
    """Optimistic product-of-CDF acquisition (the variant with the guarantee).

    Candidate node outcomes are the upper confidence function mu + beta*sigma,
    incumbent node outcomes the lower one mu - beta*sigma, so on the event
    that f lies in the band the value is an upper bound on the true marginal
    gain (the gain is nonincreasing in F_c and nondecreasing in every F_i).
    No sample paths: deterministic given the posterior.
    """

    def __init__(self, state: AcqState, beta: float = 2.0, K: int = 32, G: int = 128,
                 seed: int = 0):
        Acquisition.__init__(self, state)
        st = state
        self.risk = "mean"; self.K = int(K); self.G = int(G); self.beta = float(beta)
        self.name = "pshi_ucb"
        self.cM = c_M(st.problem.M)
        self.nodes = _sobol_normal_nodes(self.K, st.problem.dim, st.problem.std_norm, seed)
        from .measures import hv_scalarize
        Xn = st.problem.implemented(st.X[:, None, :], self.nodes[None, :, :])      # n x K x d
        mu, var = st.model.posterior(Xn.reshape(-1, st.X.shape[1]))
        lcb = (mu - self.beta * np.sqrt(var)).reshape(1, st.X.shape[0], self.K, st.problem.M)
        Sn = hv_scalarize(lcb, st.problem.ref_point, st.W)                       # 1 x n x K x L
        self.tmax = float(np.max(Sn)) * 2.0 + 1e-12
        self.dt = self.tmax / self.G
        F = self._cdf_on_grid(Sn)                                                # 1 x n x L x G
        self.P = np.exp(np.sum(np.log(np.clip(F, 1e-300, 1.0)), axis=1))         # 1 x L x G

    def __call__(self, Xc: Array) -> Array:
        from .measures import hv_scalarize
        st = self.st
        Xc = np.asarray(Xc, float).reshape(-1, st.X.shape[1]); b = Xc.shape[0]
        Xn = st.problem.implemented(Xc[:, None, :], self.nodes[None, :, :])       # b x K x d
        mu, var = st.model.posterior(Xn.reshape(-1, st.X.shape[1]))
        ucb = (mu + self.beta * np.sqrt(var)).reshape(1, b, self.K, st.problem.M)
        Sc = hv_scalarize(ucb, st.problem.ref_point, st.W)                       # 1 x b x K x L
        Fc = self._cdf_on_grid(np.minimum(Sc, self.tmax - 1e-12))                # 1 x b x L x G
        gain = ((1.0 - Fc) * self.P[:, None]).sum(axis=-1) * self.dt              # 1 x b x L
        return self.cM * gain.mean(axis=(0, 2))
