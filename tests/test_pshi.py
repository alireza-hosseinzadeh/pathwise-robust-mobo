"""PSHI kernels against exact hypervolume (torch required)."""
import math
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
torch = pytest.importorskip("torch")
pytest.importorskip("botorch")

from prmobo.acquisitions import pshi  # noqa: E402
from prmobo.hv.hypervolume import hypervolume_general  # noqa: E402


def _front(n, M, seed):
    g = torch.Generator().manual_seed(seed)
    return torch.rand(n, M, generator=g, dtype=torch.double)


@pytest.mark.parametrize("M", [2, 3])
def test_scalarisation_identity(M):
    """HV(F) == c_M E_w[max_y s_w(y)^M], up to Monte Carlo error."""
    F = _front(7, M, 1); ref = torch.zeros(M, dtype=torch.double)
    W = pshi.sample_directions(40_000, M, seed=3, dtype=torch.double, device="cpu")
    est = pshi.c_M(M) * pshi.hv_scalarize(F, ref, W).max(dim=0).values.mean()
    exact = hypervolume_general(F, ref)
    assert abs(float(est) - exact) < 0.02 * exact


@pytest.mark.parametrize("M", [2, 3])
def test_gain_kernel_matches_exact_hypervolume_increment(M):
    """c_M E_w[(s_w(z)^M - max_F s_w^M)_+] == HV(F u {z}) - HV(F)."""
    F = _front(6, M, 2); ref = torch.zeros(M, dtype=torch.double)
    W = pshi.sample_directions(40_000, M, seed=5, dtype=torch.double, device="cpu")
    T = pshi.hv_scalarize(F, ref, W).max(dim=0).values                   # L
    Z = torch.rand(4, M, generator=torch.Generator().manual_seed(9), dtype=torch.double)
    est = pshi.scalarised_gain(Z, T.unsqueeze(0), ref, W, M)             # 4
    for b in range(4):
        exact = hypervolume_general(torch.cat([F, Z[b:b + 1]]), ref) - hypervolume_general(F, ref)
        assert abs(float(est[b]) - exact) < 0.02 * max(exact, 1e-3) + 2e-3


def test_cvar_lower():
    v = torch.arange(1.0, 11.0, dtype=torch.double).unsqueeze(0)
    assert float(pshi.cvar_lower(v, 0.9, dim=1)) == 1.0
    assert float(pshi.cvar_lower(v, 0.8, dim=1)) == 1.5
    assert float(pshi.cvar_lower(v, 0.7, dim=1)) == 2.0                 # mean of 1, 2, 3; (1-0.7)*10 is 3.0000000000000004
    assert math.isclose(float(pshi.cvar_lower(v, 0.0, dim=1)), float(v.mean()))


def test_gain_is_zero_when_dominated_and_positive_otherwise():
    M = 2; ref = torch.zeros(M, dtype=torch.double)
    F = torch.tensor([[0.9, 0.9]], dtype=torch.double)
    W = pshi.sample_directions(2000, M, seed=1, dtype=torch.double, device="cpu")
    T = pshi.hv_scalarize(F, ref, W).max(dim=0).values.unsqueeze(0)
    dominated = torch.tensor([[0.3, 0.3]], dtype=torch.double)
    better = torch.tensor([[1.0, 1.0]], dtype=torch.double)
    assert float(pshi.scalarised_gain(dominated, T, ref, W, M)) == 0.0
    assert float(pshi.scalarised_gain(better, T, ref, W, M)) > 0.0


def test_var_lower_is_the_largest_t_with_alpha_mass_above():
    """The lower alpha-quantile of a sample: the largest t with at least alpha*n values >= t."""
    v = torch.arange(1.0, 11.0, dtype=torch.double).unsqueeze(0)     # 1..10
    assert float(pshi.var_lower(v, 0.9, dim=1)) == 2.0                  # 9 of 10 values are >= 2
    assert float(pshi.var_lower(v, 0.8, dim=1)) == 3.0                  # 8 of 10 values are >= 3
    assert float(pshi.var_lower(v, 0.5, dim=1)) == 6.0
    v = torch.arange(1.0, 257.0, dtype=torch.double).unsqueeze(0)    # n = 256, (1-alpha)n = 25.6
    assert float(pshi.var_lower(v, 0.9, dim=1)) == 26.0                 # floor(25.6) + 1


def test_joint_mvar_contains_the_union_of_per_design_mvars():
    """Direction by direction: max_i VaR(S_i) <= VaR(max_i S_i)  (Theorem commutation, U <= Q)."""
    g = torch.Generator().manual_seed(4)
    S = torch.rand(500, 3, 20, generator=g, dtype=torch.double)        # samples x designs x directions
    union = pshi.var_lower(S, 0.9, dim=0).max(dim=0).values             # L
    joint = pshi.var_lower(S.max(dim=1).values, 0.9, dim=0)             # L
    assert torch.all(union <= joint + 1e-12)


def test_union_mvar_2d_boundary_against_brute_force():
    """Daulton's yardstick: the 2-D boundary construction matches a grid count."""
    from prmobo.benchmark.evaluation import mvar_boundary_2d
    g = torch.Generator().manual_seed(0)
    Y = torch.rand(300, 2, generator=g, dtype=torch.double); a = 0.9
    B = mvar_boundary_2d(Y, a)
    grid = torch.linspace(0, 1, 201, dtype=torch.double)
    Z = torch.cartesian_prod(grid, grid)                                    # 40401 x 2
    inside = ((Y.unsqueeze(1) >= Z.unsqueeze(0)).all(-1).double().mean(0) >= a)
    hv_grid = float(inside.double().mean())                                  # fraction of the unit square
    hv_b = hypervolume_general(B, torch.zeros(2, dtype=torch.double))
    assert abs(hv_grid - hv_b) < 0.01 + 0.15 * hv_b


def test_pshi_j_forms_reduce_to_realised_hypervolume():
    """With one build (S = 1) the J incumbent is exactly the identity's estimate of HV."""
    M = 2; ref = torch.zeros(M, dtype=torch.double)
    F = _front(5, M, 3)
    W = pshi.sample_directions(20_000, M, seed=8, dtype=torch.double, device="cpu")
    T = pshi.hv_scalarize(F, ref, W).max(dim=0).values.unsqueeze(0)           # 1 x L (one build)
    H = pshi.c_M(M) * T.mean(dim=1)                                            # 1
    assert abs(float(H) - hypervolume_general(F, ref)) < 0.02 * hypervolume_general(F, ref)


@pytest.mark.parametrize("law", ["sphere", "simplex_sobol", "dirichlet"])
def test_direction_laws_give_unit_vectors_in_the_positive_orthant(law):
    W = pshi.sample_directions(500, 3, seed=2, dtype=torch.double, device="cpu", law=law)
    assert torch.allclose(W.norm(dim=1), torch.ones(500, dtype=torch.double))
    assert bool((W > 0).all())


def test_only_the_sphere_law_recovers_the_hypervolume():
    """The identity needs directions uniform on the sphere; simplex laws weight
    directions differently and bias it. The size of the bias depends on the
    front's shape (for balanced two-objective fronts it can nearly cancel), so
    check on three-objective fronts, where it is several per cent."""
    M = 3; ref = torch.zeros(M, dtype=torch.double)
    biased = 0
    for seed in (4, 5, 6):
        F = _front(6, M, seed); exact = hypervolume_general(F, ref)
        est = {}
        for law in ["sphere", "simplex_sobol", "dirichlet"]:
            W = pshi.sample_directions(40_000, M, seed=6, dtype=torch.double, device="cpu", law=law)
            est[law] = float(pshi.c_M(M) * pshi.hv_scalarize(F, ref, W).max(dim=0).values.mean())
        assert abs(est["sphere"] - exact) < 0.01 * exact
        biased += all(abs(est[law] - exact) > 0.02 * exact for law in ("simplex_sobol", "dirichlet"))
    assert biased >= 2


def test_chebyshev_scalarisation_is_degree_one():
    """Doubling the outcomes doubles the Chebyshev value and multiplies the HV value by 2^M."""
    M = 3; y = torch.tensor([[0.4, 0.5, 0.6]], dtype=torch.double); ref = torch.zeros(M, dtype=torch.double)
    W = pshi.sample_directions(50, M, seed=1, dtype=torch.double, device="cpu")
    c1, c2 = pshi.hv_scalarize(y, ref, W, kind="chebyshev"), pshi.hv_scalarize(2 * y, ref, W, kind="chebyshev")
    h1, h2 = pshi.hv_scalarize(y, ref, W), pshi.hv_scalarize(2 * y, ref, W)
    assert torch.allclose(c2, 2 * c1) and torch.allclose(h2, (2 ** M) * h1)


def test_union_rule_never_exceeds_the_joint_quantile():
    """max_i VaR(S_i) <= VaR(max_i S_i), the ordering U <= Q that PSHI-U inherits."""
    g = torch.Generator().manual_seed(11)
    Sd = torch.rand(400, 4, 30, generator=g, dtype=torch.double)             # paths x designs x directions
    U = pshi.var_lower(Sd, 0.9, dim=0).max(dim=0).values
    Q = pshi.var_lower(Sd.max(dim=1).values, 0.9, dim=0)
    assert bool((U <= Q + 1e-12).all())
