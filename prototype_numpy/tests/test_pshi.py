"""Correctness tests for the PSHI prototype (numpy/scipy only)."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pshi.acquisitions import AcqState, PSHI, MARSLite, cvar_lower_axis  # noqa: E402
from pshi.gp import MultiGP  # noqa: E402
from pshi.measures import (c_M, check_identity, cvar_lower, hv_scalarize, hypervolume,  # noqa: E402
                           max_scalarized, sample_directions, true_one_step_gains)
from pshi.problems import initial_design, make_problem  # noqa: E402


def test_hypervolume_2d_exact():
    Y = np.array([[1.0, 0.2], [0.5, 0.5], [0.2, 1.0], [0.3, 0.3]])   # last is dominated
    # 1*0.2 + 0.5*(0.5-0.2) + 0.2*(1-0.5)
    assert np.isclose(hypervolume(Y, np.zeros(2)), 0.45)
    # points on the reference boundary add no volume
    assert np.isclose(hypervolume(np.array([[1.0, 0.0], [0.5, 0.5]]), np.zeros(2)), 0.25)


def test_hypervolume_3d_matches_2d_slab():
    Y = np.array([[1.0, 1.0, 1.0]])
    assert np.isclose(hypervolume(Y, np.zeros(3)), 1.0)
    Y = np.array([[1.0, 0.5, 1.0], [0.5, 1.0, 0.5]])
    # exact: 1*0.5*1 + region of second point not covered: 0.5*0.5*0.5
    assert np.isclose(hypervolume(Y, np.zeros(3)), 0.5 + 0.125)


@pytest.mark.parametrize("M", [2, 3])
def test_scalarisation_identity(M):
    rng = np.random.default_rng(1)
    Y = rng.random((6, M))
    res = check_identity(Y, np.zeros(M), L=30_000, seed=2)
    assert res["rel_err"] < 0.02


def test_cvar_lower():
    v = np.arange(1.0, 11.0)
    assert cvar_lower(v, 0.9) == 1.0
    assert cvar_lower(v, 0.8) == 1.5
    assert np.isclose(cvar_lower(v, 0.0), v.mean())
    assert np.allclose(cvar_lower_axis(np.stack([v, v + 1]), 0.8, axis=1), [1.5, 2.5])


def test_clairvoyant_pshi_tracks_exact_gain():
    """With the true function in place of sample paths, PSHI-E is an unbiased
    estimate of the exact one-step gain of the realised-front mean."""
    prob = make_problem("toy")
    X = initial_design(prob, 0); Y = prob.f(X)
    model = MultiGP.fit(X, Y, seed=0)
    C = np.linspace(0.05, 0.95, 12)[:, None]
    g = true_one_step_gains(prob, X, C, J=512, seed=500, alpha=0.9)
    st = AcqState.build(prob, model, X, S=256, L=256, alpha=0.9,
                        rng=np.random.default_rng(3), clairvoyant=True)
    est = PSHI(st, "mean")(C)
    rho = np.corrcoef(np.argsort(np.argsort(est)), np.argsort(np.argsort(g["mean"])))[0, 1]
    assert rho > 0.9
    assert np.abs(est - g["mean"]).max() < 0.25 * g["mean"].max()


def test_pshi_shapes_and_nonnegativity():
    prob = make_problem("gmm2")
    X = initial_design(prob, 1); Y = prob.f(X)
    model = MultiGP.fit(X, Y, seed=1)
    st = AcqState.build(prob, model, X, S=16, L=16, alpha=0.9, rng=np.random.default_rng(0))
    C = np.random.default_rng(5).random((7, 2))
    for acq in (PSHI(st, "mean"), PSHI(st, "cvar"), MARSLite(st, K=4, seed=0)):
        v = acq(C)
        assert v.shape == (7,) and np.all(np.isfinite(v)) and np.all(v >= -1e-12)


def test_sample_paths_diag_matches_broadcast():
    prob = make_problem("toy")
    X = initial_design(prob, 0); Y = prob.f(X)
    model = MultiGP.fit(X, Y, seed=0)
    paths = model.sample_paths(8, np.random.default_rng(0), n_features=128)
    Xq = np.random.default_rng(1).random((8, 5, 1))
    full = paths(Xq)                      # 8 x 8 x 5 x M
    diag = paths.diag(Xq)                 # 8 x 5 x M
    assert np.allclose(np.stack([full[s, s] for s in range(8)]), diag)


def test_max_scalarised_recovers_hv_in_expectation():
    rng = np.random.default_rng(0)
    Y = rng.random((5, 2)); W = sample_directions(50_000, 2, rng)
    est = c_M(2) * max_scalarized(Y, np.zeros(2), W).mean()
    assert abs(est - hypervolume(Y, np.zeros(2))) < 0.01


def test_operator_orderings_hold():
    """U_rho <= Q_rho (monotone rho) and Q_rho <= J_rho (concave rho = CVaR)."""
    from pshi.measures import commutation_measures
    prob = make_problem("toy")
    for X in ([[0.35]], [[0.35], [0.55]], [[0.3], [0.45], [0.6], [0.75]]):
        m = commutation_measures(prob, np.array(X), J=600, L=400, alpha=0.9, seed=1)
        assert m["U_var_union_mvar_hv"] <= m["Q_var_joint_mvar_hv"] + 1e-9
        assert m["U_cvar"] <= m["Q_cvar_Vdown"] + 1e-9
        assert m["Q_cvar_Vdown"] <= m["J_cvar_realised"] + 1e-6


def test_radial_identity_recovers_mvar_hypervolume():
    """HV(MVaR_alpha(x)) == c_M E_w[VaR_alpha(s_w)^M], against a brute-force grid."""
    from pshi.measures import radial_var
    prob = make_problem("toy"); r = prob.ref_point
    rng = np.random.default_rng(0); J, L = 4000, 4000
    W = sample_directions(L, 2, rng)
    xi = prob.draw_perturbations((J, 1), rng)
    Y = prob.f(prob.implemented(np.array([[0.35]])[None], xi))[:, 0]     # J x M
    radial = c_M(2) * np.mean(radial_var(hv_scalarize(Y[:, None, :], r, W)[:, 0, :], 0.9, axis=0))
    g0 = np.linspace(r[0], Y[:, 0].max() + 0.5, 400); g1 = np.linspace(r[1], Y[:, 1].max() + 0.5, 400)
    Z = np.stack(np.meshgrid(g0, g1, indexing="ij"), -1).reshape(-1, 2)
    dom = (Y[:, None, :] >= Z[None]).all(-1).mean(0)
    grid = (dom >= 0.9).sum() * (g0[1] - g0[0]) * (g1[1] - g1[0])
    assert abs(radial - grid) < 0.15 * max(grid, 1e-9) + 0.05


def test_union_mvar_radial_matches_exact_2d():
    """Daulton's yardstick: the radial identity agrees with the exact 2-D construction."""
    from pshi.measures import union_mvar_hv
    prob = make_problem("toy")
    u = union_mvar_hv(prob, np.array([[0.3], [0.45], [0.6], [0.75]]), J=3000, seed=1, alpha=0.9, L=4096)
    assert abs(u["radial"] - u["exact_2d"]) < 0.02 * u["exact_2d"]


def test_pshi_j_targets_the_realisable_measure():
    """Clairvoyant PSHI-J ranks candidates by the exact gain in CVaR[H]."""
    prob = make_problem("toy")
    X = initial_design(prob, 0); model = MultiGP.fit(X, prob.f(X), seed=0)
    C = np.linspace(0.05, 0.95, 12)[:, None]
    # CVaR at alpha = 0.9 rests on the worst 10% of draws, so both the exact
    # reference and the estimate carry tail noise; use large samples and ask
    # for a near-best pick rather than the argmax.
    g = true_one_step_gains(prob, X, C, J=2048, seed=500, alpha=0.9)["cvar"]
    st = AcqState.build(prob, model, X, S=2048, L=128, alpha=0.9, rng=np.random.default_rng(3), clairvoyant=True)
    est = PSHI(st, "jcvar")(C)
    rho = np.corrcoef(np.argsort(np.argsort(est)), np.argsort(np.argsort(g)))[0, 1]
    assert rho > 0.85 and g[np.argmax(est)] >= 0.8 * g.max()
