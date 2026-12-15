"""The common-shock results of the supplement (Section S4.6), checked numerically.

* the comonotone theorem: under a scalar shock that moves every design the same
  way, U_VaR = Q_VaR = J_VaR (the hypervolume of the outcomes at the shock's
  quantile) and C_CVaR = Q_CVaR = J_CVaR;
* the coupling-free certificate: under any coupling the max of the designs'
  scalarized outcomes dominates the comonotone max, so U <= C <= Q <= J, and
  when every design moves with one scalar shock the common shock attains C,
  below the value under independent draws;
* the comonotone certificate is submodular;
* no greedy ratio under the common shock: the instance of the proposition.
"""
import itertools
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pshi.measures import c_M, commutation_measures, hv_scalarize, hypervolume, sample_directions  # noqa: E402
from pshi.problems import make_problem  # noqa: E402


def _cvar(v, a, axis=0):
    v = np.sort(v, axis=axis)
    k = max(1, int(math.ceil((1 - a) * v.shape[axis] - 1e-9)))
    return np.take(v, range(k), axis=axis).mean(axis=axis)


def _var(v, a, axis=0):
    """Lower alpha-level value-at-risk of the paper: the (floor((1-alpha) n) + 1)-th smallest."""
    v = np.sort(v, axis=axis)
    return np.take(v, int(math.floor((1 - a) * v.shape[axis] + 1e-9)), axis=axis)


def test_comonotone_common_shock_collapses_the_three_orders():
    rng = np.random.default_rng(3)
    xi = np.sort(rng.normal(size=2001)); alpha = 0.9
    W = sample_directions(1000, 2, rng); cm = c_M(2); ref = np.zeros(2)
    base = np.array([[1.0, 3.0], [2.0, 2.0], [3.0, 1.0], [2.5, 1.5]])
    slope = np.array([[0.3, 0.1], [0.2, 0.2], [0.1, 0.4], [0.05, 0.05]])
    Y = np.clip(base[None] + slope[None] * xi[:, None, None], 0.01, None)      # every design increasing in the shock
    Sc = hv_scalarize(Y, ref, W)                                                 # J x n x L
    H = cm * Sc.max(axis=1).mean(axis=1)                                         # realized fronts, identity estimate
    U_var = cm * np.mean(np.max(_var(Sc, alpha), axis=0))
    Q_var = cm * np.mean(_var(Sc.max(axis=1), alpha))
    J_var = float(_var(H, alpha))
    C_cvar = cm * np.mean(_cvar(np.max(np.sort(Sc, axis=0), axis=1), alpha))
    Q_cvar = cm * np.mean(_cvar(Sc.max(axis=1), alpha))
    J_cvar = float(_cvar(H, alpha))
    assert abs(U_var - Q_var) < 1e-9 and abs(Q_var - J_var) < 1e-9 * J_var
    assert abs(C_cvar - Q_cvar) < 1e-9 and abs(Q_cvar - J_cvar) < 1e-9 * J_cvar
    # and J_VaR is the hypervolume of the outcomes at the shock's quantile
    q = xi[int(math.floor(0.1 * len(xi) + 1e-9))]
    y_q = np.clip(base + slope * q, 0.01, None)
    assert abs(J_var - hypervolume(y_q, ref)) < 0.02 * J_var                     # identity estimate with 1000 directions


def test_common_shock_is_the_pessimistic_coupling_when_comonotone():
    # Proposition (lower bound under every coupling), part (c): with every design increasing in one
    # scalar shock, J_CVaR under the common shock equals C_CVaR and is below J_CVaR under independent draws
    rng = np.random.default_rng(4)
    alpha, n = 0.9, 4000
    W = sample_directions(1000, 2, rng); cm = c_M(2); ref = np.zeros(2)
    base = np.array([[1.0, 3.0], [2.0, 2.0], [3.0, 1.0], [2.5, 1.5]])
    slope = np.array([[0.3, 0.1], [0.2, 0.2], [0.1, 0.4], [0.05, 0.05]])
    Yc = np.clip(base[None] + slope[None] * rng.normal(size=n)[:, None, None], 0.01, None)
    Yi = np.clip(base[None] + slope[None] * rng.normal(size=(n, 4))[:, :, None], 0.01, None)
    Hc = cm * hv_scalarize(Yc, ref, W).max(axis=1).mean(axis=1)
    Hi = cm * hv_scalarize(Yi, ref, W).max(axis=1).mean(axis=1)
    assert _cvar(Hc, alpha) < _cvar(Hi, alpha) and Hc.mean() < Hi.mean()
    C_cvar = cm * np.mean(_cvar(np.max(np.sort(hv_scalarize(Yi, ref, W), axis=0), axis=1), alpha))
    assert C_cvar <= _cvar(Hi, alpha) and abs(C_cvar - _cvar(Hc, alpha)) < 0.02 * C_cvar   # same marginals, two samples


def test_any_coupling_dominates_the_comonotone_max():
    rng = np.random.default_rng(0)
    for _ in range(100):
        n, J = int(rng.integers(2, 5)), 400
        marg = [np.sort(rng.gamma(rng.uniform(0.5, 3.0), size=J)) for _ in range(n)]
        Z = np.max(np.stack([m[rng.permutation(J)] if rng.random() < 0.7 else m for m in marg]), axis=0)
        Zc = np.max(np.stack(marg), axis=0)                                      # comonotone: rank-by-rank max
        a = rng.uniform(0.5, 0.99)
        assert np.all(np.sort(Z) >= Zc - 1e-12)
        assert _cvar(Z, a) >= _cvar(Zc, a) - 1e-12 and _var(Z, a) >= _var(Zc, a) - 1e-12


def test_certificate_chain_on_toyrobust_under_both_couplings():
    prob = make_problem("toy"); X = np.array([[0.3], [0.45], [0.6], [0.75]])
    for coupling in ("independent", "common"):
        m = commutation_measures(prob, X, J=600, L=400, alpha=0.9, seed=1, coupling=coupling)
        assert m["U_cvar"] <= m["C_cvar_comonotone"] + 1e-9 <= m["Q_cvar_Vdown"] + 2e-9
        assert m["Q_cvar_Vdown"] <= m["J_cvar_realised"] + 1e-6
        assert m["C_mean_comonotone"] <= m["J_mean_realised"] + 1e-6


def test_comonotone_certificate_is_submodular():
    rng = np.random.default_rng(1)
    n, K, L, a = 6, 64, 16, 0.9
    k = int(math.ceil((1 - a) * K - 1e-9))
    for _ in range(30):
        qtab = np.sort(rng.gamma(2.0, size=(n, K, L)), axis=1)                 # per design and direction: a quantile function
        C = lambda A: float(np.mean(np.max(qtab[sorted(A)], axis=0)[:k].mean(axis=0))) if A else 0.0
        for A in itertools.combinations(range(n), 2):
            B = set(A) | {2, 3}
            for x in set(range(n)) - B:
                assert C(set(A) | {x}) - C(set(A)) >= C(B | {x}) - C(B) - 1e-12


def test_no_greedy_ratio_under_the_common_shock():
    # any alpha in (0, 1) with p in (alpha/2, alpha): the pair has VaR 1 and CVaR 1 - (1-2p)_+/(1-alpha) > 0
    u = (np.arange(20000) + 0.5) / 20000                                         # the shock's quantile rank
    eta = 0.05
    for alpha, p in [(0.9, 0.6), (0.5, 0.3), (0.3, 0.2)]:
        success = {1: u < p, 2: u > 1 - p}

        def value(S, f):
            h = np.zeros_like(u)
            for d in S:
                h = np.maximum(h, eta if d == 3 else success[d].astype(float))
            return float(f(h, alpha))

        pair_cvar = 1 - max(0.0, 1 - 2 * p) / (1 - alpha)
        for f in (_cvar, _var):
            assert value({1}, f) == 0.0 and value({2}, f) == 0.0 and abs(value({3}, f) - eta) < 1e-12
            assert abs(value({1, 2}, f) - (1.0 if f is _var else pair_cvar)) < 1e-9 and value({1, 2}, f) > eta
            assert abs(value({1, 3}, f) - eta) < 1e-12 and abs(value({2, 3}, f) - eta) < 1e-12   # greedy is stuck at eta
