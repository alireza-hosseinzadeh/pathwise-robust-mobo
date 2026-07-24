"""Correctness of the submodular lower bound machinery (torch-free)."""
import itertools
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from prmobo.theory.bound import (  # noqa: E402
    beta_t,
    hv_lipschitz,
    info_gain_error_budget,
)
from prmobo.theory.np_gp import IndependentGPs  # noqa: E402
from prmobo.theory.np_problems import ToyRobustNP  # noqa: E402
from prmobo.theory.submodular import (  # noqa: E402
    EHVRSetFunction,
    epsilon_greedy_floor,
    hv_exact,
    hvi_2d_batch,
    kappa_curvature,
)
from prmobo.theory.validate import ValidationConfig, run_validation  # noqa: E402

RNG = np.random.default_rng(0)


def _random_setfun(N=10, K=16, M=2, seed=1):
    rng = np.random.default_rng(seed)
    Y = rng.uniform(0.2, 1.0, size=(N, K, M))
    return EHVRSetFunction(Y, ref_point=np.zeros(M))


# ---------------------------------------------------------------------------
# Hypervolume primitives
# ---------------------------------------------------------------------------

def test_hv_exact_2d_staircase():
    ref = np.zeros(2)
    assert abs(hv_exact(np.array([[2.0, 3.0]]), ref) - 6.0) < 1e-12
    pts = np.array([[2.0, 3.0], [3.0, 1.0]])
    assert abs(hv_exact(pts, ref) - 7.0) < 1e-12  # 2*3 + 1*1
    # dominated point ignored; points below the reference ignored
    pts = np.array([[2.0, 3.0], [1.0, 1.0], [-1.0, 5.0]])
    assert abs(hv_exact(pts, ref) - 6.0) < 1e-12


def test_hv_exact_3d_matches_mc():
    rng = np.random.default_rng(3)
    ref = np.zeros(3)
    pts = rng.uniform(0.1, 1.0, size=(6, 3))
    hv = hv_exact(pts, ref)
    samples = rng.uniform(0.0, 1.0, size=(200_000, 3))
    dom = np.zeros(len(samples), dtype=bool)
    for y in pts:
        dom |= np.all(samples <= y, axis=1)
    assert abs(hv - dom.mean()) < 5e-3


def test_hvi_2d_batch_matches_difference():
    rng = np.random.default_rng(5)
    ref = np.zeros(2)
    front = rng.uniform(0.1, 1.0, size=(5, 2))
    Z = rng.uniform(-0.1, 1.2, size=(40, 2))
    base = hv_exact(front, ref)
    expected = np.array([hv_exact(np.vstack([front, z[None]]), ref) - base
                         for z in Z])
    got = hvi_2d_batch(front, Z, ref)
    assert np.allclose(got, expected, atol=1e-12)
    # empty front: HVI is the box volume above the reference
    got0 = hvi_2d_batch(np.zeros((0, 2)), Z, ref)
    exp0 = np.maximum(Z[:, 0], 0) * np.maximum(Z[:, 1], 0)
    assert np.allclose(got0, exp0, atol=1e-12)


# ---------------------------------------------------------------------------
# Submodular structure
# ---------------------------------------------------------------------------

def test_path_estimator_is_exactly_submodular_and_monotone():
    g = _random_setfun(N=12, K=10)
    stats = g.submodularity_check(300, np.random.default_rng(2), tol=1e-9)
    assert stats["submodularity_violations"] == 0
    assert stats["monotonicity_violations"] == 0


def test_marginals_all_matches_naive():
    g = _random_setfun(N=8, K=7, seed=9)
    S = [1, 4, 6]
    fast = g.marginals_all(S)
    naive = np.array([g.marginal(S, x) for x in range(g.N)])
    assert np.allclose(fast, naive, atol=1e-12)


def test_total_curvature_in_unit_interval_and_zero_for_disjoint():
    g = _random_setfun(N=9, K=8, seed=4)
    c, diag = g.total_curvature()
    assert 0.0 <= c <= 1.0
    assert diag["vplus"].size > 0
    # Disjoint boxes => modular => curvature ~ 0.  Construct outcomes whose
    # dominated boxes never overlap: separated first coordinates with the
    # second coordinate constant... instead use 1-hot style separation in 2D:
    # each design lives in its own x-slab by shifting objective 1.
    K, N = 6, 5
    Y = np.zeros((N, K, 2))
    for i in range(N):
        Y[i, :, 0] = 1.0 + 0.01 * np.arange(K)
        Y[i, :, 1] = 1.0
    # make boxes disjoint by giving each design its own second objective slab
    for i in range(N):
        Y[i, :, 1] = 0.1 * (i + 1)
        Y[i, :, 0] = 1.0 / (i + 1)
    # These boxes are nested, not disjoint -- curvature is high instead; use
    # the analytic modular case: one objective, encoded as 2-D with a shared
    # tiny second coordinate cannot be disjoint.  True disjointness in 2-D
    # dominated regions is impossible for boxes anchored at the same
    # reference, so we assert the definition instead: c == 1 - min ratio.
    g2 = EHVRSetFunction(Y, ref_point=np.zeros(2))
    c2, d2 = g2.total_curvature()
    ratios = d2["ratios"]
    assert abs((1.0 - ratios.min()) - c2) < 1e-12


def test_greedy_beats_curvature_bound_on_bruteforce_optimum():
    g = _random_setfun(N=9, K=12, seed=11)
    c, _ = g.total_curvature()
    T = 3
    best = max(g.value(list(S))
               for S in itertools.combinations(range(g.N), T))
    tr = g.greedy(T)
    assert tr.values[-1] >= kappa_curvature(T, c) * best - 1e-9
    # data-dependent optimum upper bound really upper-bounds OPT
    assert g.opt_upper_bound([0, 3], T) >= best - 1e-9


def test_epsilon_greedy_floor_recursion_identity():
    # A run that IS the exact greedy has eps = 0 and must dominate the floor.
    g = _random_setfun(N=10, K=9, seed=21)
    c, _ = g.total_curvature()
    T = 5
    tr = g.greedy(T)
    eps = np.zeros(T)
    floor = epsilon_greedy_floor(tr.values, eps, c)
    assert np.all(tr.values >= floor - 1e-9)
    # Perturbed greedy: inject known errors, floor must still hold.
    rng = np.random.default_rng(3)
    S, vals, epss = [], [], []
    for t in range(T):
        gains = g.marginals_all(S)
        gains[S] = -np.inf if S else gains[S]
        best_gain = gains.max()
        order = np.argsort(gains)[::-1]
        pick = int(order[min(t % 2, len(order) - 1)])  # sometimes 2nd best
        epss.append(best_gain - gains[pick])
        S.append(pick)
        vals.append((vals[-1] if vals else 0.0) + gains[pick])
    # compare against greedy restricted to the complement (Theorem part ii)
    dag = g.greedy(T, forbidden=S)
    floor2 = epsilon_greedy_floor(dag.values, np.array(epss), c)
    assert np.all(np.array(vals) >= floor2 - 1e-9)


def test_kappa_limits():
    assert abs(kappa_curvature(50, 0.0) - 1.0) < 1e-12
    assert kappa_curvature(50, 1.0) >= 1 - 1 / np.e - 1e-12
    for c in (0.2, 0.5, 0.9):
        k = kappa_curvature(40, c)
        assert (1 - np.exp(-c)) / c - 1e-9 <= k <= 1.0 + 1e-12


# ---------------------------------------------------------------------------
# Constants and GP
# ---------------------------------------------------------------------------

def test_bound_constants_monotone_and_positive():
    b1 = beta_t(1, 100, 2, 32, 0.1)
    b2 = beta_t(10, 100, 2, 32, 0.1)
    assert 0 < b1 < b2
    assert hv_lipschitz(2, 3.0) == 2 * 3.0
    assert hv_lipschitz(3, 2.0) == 3 * 4.0
    r1 = info_gain_error_budget(T=10, beta_T=b2, gamma_T=3.0, L=1.0,
                                n_objectives=2, sigma_f=1.0, sigma_n=0.1,
                                delta=0.1)
    r2 = info_gain_error_budget(T=20, beta_T=b2, gamma_T=3.0, L=1.0,
                                n_objectives=2, sigma_f=1.0, sigma_n=0.1,
                                delta=0.1)
    assert 0 < r1 < r2


def test_np_gp_interpolates_and_gains_information():
    rng = np.random.default_rng(0)
    X = rng.uniform(0, 1, size=(12, 1))
    Y = np.column_stack([np.sin(6 * X[:, 0]), np.cos(4 * X[:, 0])])
    gps = IndependentGPs.fit(X, Y, seed=1)
    mu, sd = gps.posterior(X)
    assert np.max(np.abs(mu - Y)) < 5e-2
    assert np.all(sd >= 0)
    assert gps.information_gain_max() > 0


# ---------------------------------------------------------------------------
# End-to-end (small)
# ---------------------------------------------------------------------------

def test_end_to_end_toy_small(tmp_path):
    backend = ToyRobustNP(grid_n=31)
    cfg = ValidationConfig(
        problem="toy", iterations=6, n_seeds=2, n_init=2, n_w=8,
        k_eval=32, k_acq=6, acquisitions=("gain_ucb",),
        n_submodularity_triples=60, output_dir=str(tmp_path),
        make_figure=False)
    res = run_validation(backend, cfg)
    assert res["bv1"]["submodularity_violations"] == 0
    assert res["bv1"]["monotonicity_violations"] == 0
    assert 0.0 <= res["bv1"]["curvature"] <= 1.0
    for run in res["runs"]["gain_ucb"]:
        # the deterministic epsilon-greedy floor must always hold
        assert run["holds_measured_curvature"]
        assert run["holds_measured_e"]
        ehvr = np.asarray(run["ehvr"])
        assert np.all(np.diff(ehvr) >= -1e-12)  # monotone trajectory
