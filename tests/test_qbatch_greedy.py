"""Sequential-greedy q-batch: shapes, pending-point conditioning, gating."""

import pytest
import torch

from prmobo.acquisitions import baselines
from prmobo.acquisitions.registry import resolve_method
from prmobo.benchmark.loop import (
    _validate_method_capabilities,
    propose_greedy_batch,
    run_one_method,
)
from prmobo.config import load_config
from prmobo.models import build_and_fit_model
from prmobo.problems import build_context
from prmobo.utils.sampling import sobol_dirichlet_stick_breaking

torch.set_default_dtype(torch.double)


def _setup(q: int, method: str = "qnehvi_nominal", **extra):
    cfg = load_config(extra={
        "FUNCTION_NAME": "toy", "QUICK_TEST": True, "BATCH_SIZE": q,
        "USE_OPTIMIZE_ACQF": False, "CANDIDATE_SET_N": 32,
        "USE_GRID_FOR_1D": False, **extra,
    })
    ctx = build_context(cfg)
    spec, mcfg = resolve_method(method, cfg)
    X, _ = torch.rand(6, ctx.dim), None
    Y = ctx.eval_problem(X)
    model = build_and_fit_model(train_x=X, train_y=Y, ctx=ctx, cfg=mcfg,
                                model_kind=spec.model_kind, seed=0,
                                iteration=0)
    return spec, mcfg, ctx, X, model


@pytest.mark.parametrize("q", [1, 2, 4])
def test_greedy_batch_shape_and_bounds(q):
    spec, mcfg, ctx, X, model = _setup(q)
    cand, val = propose_greedy_batch(
        spec=spec, model=model, X_obs=X, ctx=ctx, mcfg=mcfg,
        sampler_seed=1, acq_seed=2, opt_seed=3,
    )
    assert cand.shape == (q, ctx.dim)
    assert torch.isfinite(torch.as_tensor(val))
    assert (cand >= 0).all() and (cand <= 1).all()
    # sequential greedy must not propose duplicate designs
    if q > 1:
        d = torch.cdist(cand, cand) + torch.eye(q)
        assert d.min() > 1e-8


def test_greedy_conditions_on_pending_points():
    """Step j must see step j-1 in its baseline: with a deterministic grid
    optimiser and identical seeds, an unconditioned repeat would return the
    same argmax twice; pending conditioning must move the second point."""
    spec, mcfg, ctx, X, model = _setup(2, method="rep_ehvi")
    cand, _ = propose_greedy_batch(
        spec=spec, model=model, X_obs=X, ctx=ctx, mcfg=mcfg,
        sampler_seed=11, acq_seed=11, opt_seed=11,
    )
    assert (cand[0] - cand[1]).norm() > 1e-6


def test_q1_greedy_matches_direct_single_step():
    """With q = 1 the greedy wrapper is exactly one optimisation call."""
    from prmobo.benchmark.loop import optimize_acquisition_q1

    spec, mcfg, ctx, X, model = _setup(1)
    cand, val = propose_greedy_batch(
        spec=spec, model=model, X_obs=X, ctx=ctx, mcfg=mcfg,
        sampler_seed=5, acq_seed=6, opt_seed=7,
    )
    from prmobo.utils.sampling import set_seed
    set_seed(5)
    acq = spec.factory(model=model, X_baseline=X, ctx=ctx, cfg=mcfg, seed=6)
    cand_ref, val_ref = optimize_acquisition_q1(acq, ctx, mcfg, seed=7)
    assert torch.allclose(cand, cand_ref)
    assert val == pytest.approx(val_ref)


def test_random_candidate_batched():
    cfg = load_config(extra={"FUNCTION_NAME": "toy", "QUICK_TEST": True})
    ctx = build_context(cfg)
    c = baselines.random_candidate(ctx=ctx, cfg=cfg, seed=9, q=4)
    assert c.shape == (4, ctx.dim)
    assert len({tuple(r.tolist()) for r in c}) == 4


def test_zeroth_order_batch_rejected():
    cfg = load_config(extra={"FUNCTION_NAME": "toy", "QUICK_TEST": True,
                             "BATCH_SIZE": 4})
    ctx = build_context(cfg)
    for name in ("cma_es", "nsga2", "diff_evolution"):
        spec, mcfg = resolve_method(name, cfg)
        with pytest.raises(ValueError, match="BATCH_SIZE"):
            _validate_method_capabilities(spec, ctx, mcfg)


def test_full_iteration_with_q4_extends_data_by_q():
    cfg = load_config(extra={
        "FUNCTION_NAME": "toy", "QUICK_TEST": True, "BATCH_SIZE": 4,
        "ITERATIONS": 1, "USE_OPTIMIZE_ACQF": False,
        "CANDIDATE_SET_N": 16, "USE_GRID_FOR_1D": False,
        "METHODS": ["qnehvi_nominal"], "VERBOSE_ITERATIONS": False,
    })
    ctx = build_context(cfg)
    dirs = sobol_dirichlet_stick_breaking(
        n=cfg.N_REPRESENTATIVES, m=ctx.M, simplex_eps=cfg.SIMPLEX_EPS,
        seed=12_345, dtype=cfg.DTYPE, device=ctx.device)
    res = run_one_method(method="qnehvi_nominal", init_seed=0, ctx=ctx,
                         cfg=cfg, eval_directions=dirs)
    assert res["batch_size"] == 4
    assert res["X_final"].shape[0] == cfg.N_INITIAL_POINTS + 4
    assert len(res["candidate_trajectory"][0]) == 4 * ctx.dim
