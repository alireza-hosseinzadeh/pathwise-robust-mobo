"""Direction laws of the scalarisation identity: which ones are unbiased."""
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from prmobo.hv.scalarization import (  # noqa: E402
    DIRECTION_LAWS, c_M, direction_weights, hv_scalarize, sample_directions,
)


def _convex_front(M: int, n: int = 30, seed: int = 0) -> torch.Tensor:
    """Points with sum sqrt(y_i) = 1: the shape on which the simplex law errs most."""
    gen = torch.Generator().manual_seed(seed)
    z = torch.randn(n, M, generator=gen, dtype=torch.double).abs()
    return (z / z.norm(dim=1, keepdim=True)) ** 4


def _estimate(Y, ref, law, L, seed):
    W = sample_directions(L, Y.shape[-1], seed, Y.dtype, Y.device, law=law)
    s = hv_scalarize(Y, ref, W).max(dim=0).values
    rho = direction_weights(W, law)
    return float(c_M(Y.shape[-1]) * (s if rho is None else s * rho).mean())


@pytest.mark.parametrize("law", DIRECTION_LAWS)
def test_directions_are_unit_vectors_on_the_orthant(law):
    W = sample_directions(64, 3, 1, torch.double, torch.device("cpu"), law=law)
    assert W.shape == (64, 3) and bool((W >= 0).all())
    assert torch.allclose(W.norm(dim=1), torch.ones(64, dtype=torch.double))


def test_importance_weights_have_unit_mean():
    W = sample_directions(8192, 3, 2, torch.double, torch.device("cpu"), law="simplex_stick_iw")
    rho = direction_weights(W, "simplex_stick_iw")
    assert abs(float(rho.mean()) - 1.0) < 0.01
    assert direction_weights(W, "sphere") is None


@pytest.mark.parametrize("M", [2, 3])
def test_sphere_and_weighted_simplex_laws_are_unbiased_and_plain_simplex_is_not(M):
    from botorch.utils.multi_objective.hypervolume import Hypervolume
    Y = _convex_front(M); ref = torch.full((M,), -0.1, dtype=torch.double)
    hv = float(Hypervolume(ref_point=ref).compute(Y))
    for law in ("sphere", "sphere_sobol", "simplex_stick_iw"):
        est = sum(_estimate(Y, ref, law, 2048, s) for s in range(8)) / 8
        assert abs(est / hv - 1.0) < 0.03, (law, est, hv)
    biased = sum(_estimate(Y, ref, "simplex_stick", 2048, s) for s in range(8)) / 8
    assert biased / hv - 1.0 > 0.08          # over-credits a front that bulges towards the reference


def test_pshi_scores_finite_values_under_the_weighted_simplex_law():
    from prmobo.acquisitions.registry import resolve_method
    from prmobo.benchmark.initial_conditions import get_initial_data
    from prmobo.config import load_config
    from prmobo.models import build_and_fit_model
    from prmobo.problems import build_context

    cfg = load_config(str(ROOT / "configs" / "smoke_pshi_toy.json")).with_overrides({
        "PSHI_DIRECTION_LAW": "simplex_stick_iw", "DEVICE": "cpu", "GP_FIT_MAXITER": 5,
        "PSHI_SAMPLES": 8, "PSHI_DIRECTIONS": 16, "EVAL_REALIZED_RISK": False,
        "REFERENCE_POINT_CHECK": False})
    spec, mcfg = resolve_method("pshi_jcvar", cfg)
    ctx = build_context(mcfg)
    X, Y = get_initial_data(ctx=ctx, cfg=mcfg, init_seed=0)
    X, Y = X.to(**ctx.tkwargs), Y.to(**ctx.tkwargs)
    model = build_and_fit_model(train_x=X, train_y=Y, ctx=ctx, cfg=mcfg,
                                model_kind=spec.model_kind, seed=0, iteration=0)
    acq = spec.factory(model=model, X_baseline=X, ctx=ctx, cfg=mcfg, seed=0)
    with torch.no_grad():
        val = acq(X[:3].unsqueeze(-2))
    assert val.shape[0] == 3 and bool(torch.isfinite(val).all())
    assert acq.dir_weight is not None and tuple(acq.dir_weight.shape) == (16,)
