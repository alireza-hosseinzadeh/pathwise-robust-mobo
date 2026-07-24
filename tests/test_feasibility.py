"""Feasibility-weighted constrained protocol: math + capability gating."""

import pytest
import torch

from prmobo.acquisitions.feasibility import (
    botorch_constraint_kwargs,
    compute_slack_scale,
    feasibility_probability,
    is_soft_constrained,
    make_soft_masker,
    model_output_dim,
)
from prmobo.acquisitions.registry import resolve_method
from prmobo.benchmark.loop import _validate_method_capabilities
from prmobo.config import load_config
from prmobo.problems import build_context

torch.set_default_dtype(torch.double)


def _ctx(handling: str = "feasibility_weighted", **extra):
    cfg = load_config(extra={
        "FUNCTION_NAME": "constrained_branin_currin",
        "CONSTRAINT_HANDLING": handling,
        "QUICK_TEST": True,
        **extra,
    })
    return build_context(cfg), cfg


def test_soft_mode_detection_and_output_dim():
    ctx, cfg = _ctx()
    assert ctx.is_constrained and ctx.num_constraints == 1
    assert is_soft_constrained(ctx, cfg)
    assert model_output_dim(ctx, cfg) == ctx.M + 1
    ctx2, cfg2 = _ctx("masking")
    assert not is_soft_constrained(ctx2, cfg2)
    assert model_output_dim(ctx2, cfg2) == ctx2.M


def test_feasibility_probability_limits_and_gradient():
    scale = torch.ones(2)
    s = torch.tensor([[5.0, 5.0], [-5.0, 5.0]], requires_grad=True)
    p = feasibility_probability(s, scale, tau=0.05)
    assert p.shape == (2, 1)
    assert p[0, 0] > 0.999 and p[1, 0] < 1e-3  # -> hard indicator
    p.sum().backward()
    assert torch.isfinite(s.grad).all()  # smooth everywhere


def test_soft_mask_interpolates_to_reference_point():
    ctx, cfg = _ctx()
    soften = make_soft_masker(ctx, cfg)
    M, C = ctx.M, ctx.num_constraints
    Y = torch.randn(7, 4, M)
    big = 50.0 * torch.ones(7, 4, C)
    feas = soften(torch.cat([Y, big], dim=-1))
    infeas = soften(torch.cat([Y, -big], dim=-1))
    assert torch.allclose(feas, Y, atol=1e-6)
    assert torch.allclose(infeas, ctx.ref_point.expand_as(Y), atol=1e-6)
    # identity slice on unconstrained-width input (defensive path)
    assert torch.allclose(soften(Y), Y)


def test_soft_mask_is_differentiable_through_slack():
    ctx, cfg = _ctx()
    z = torch.zeros(3, ctx.M + ctx.num_constraints, requires_grad=True)
    out = make_soft_masker(ctx, cfg)(z)
    out.sum().backward()
    assert torch.isfinite(z.grad).all()
    assert z.grad[..., ctx.M:].abs().sum() > 0  # slack gradient flows


def test_botorch_constraint_kwargs_convention():
    ctx, cfg = _ctx()
    ctx.slack_scale = torch.tensor([2.0])
    kw = botorch_constraint_kwargs(ctx, cfg)
    assert set(kw) == {"objective", "constraints", "eta"}
    Z = torch.zeros(5, 3, ctx.M + 1)
    Z[..., ctx.M] = 4.0  # feasible slack
    c = kw["constraints"][0](Z)
    assert c.shape == (5, 3)
    assert torch.allclose(c, torch.full_like(c, -2.0))  # -s/scale
    assert torch.allclose(kw["objective"](Z), Z[..., :ctx.M])
    assert kw["eta"] == pytest.approx(cfg.FEAS_TAU)
    assert botorch_constraint_kwargs(*_ctx("masking")) == {}


def test_compute_slack_scale_floor_and_single_row():
    s = torch.tensor([[1.0, 0.0], [1.0, 0.0], [1.0, 0.0]])
    assert torch.allclose(compute_slack_scale(s),
                          torch.tensor([1e-3, 1e-3]))
    one = torch.tensor([[3.0, -0.5]])
    assert torch.allclose(compute_slack_scale(one),
                          torch.tensor([3.0, 0.5]))


def test_capability_gate_rejects_risk_measure_methods_in_soft_mode():
    ctx, cfg = _ctx()
    for name in ("rep_ehvi", "qnehvi_nominal", "qnparego_nominal",
                 "dir_rep_ei", "random"):
        spec, mcfg = resolve_method(name, cfg)
        _validate_method_capabilities(spec, ctx, mcfg)  # no raise
    for name in ("mars", "expectation_nehvi", "mvar_nehvi",
                 "exp_qnparego"):
        spec, mcfg = resolve_method(name, cfg)
        with pytest.raises(ValueError, match="feasibility_weighted"):
            _validate_method_capabilities(spec, ctx, mcfg)


def test_masking_mode_supports_full_method_set():
    ctx, cfg = _ctx("masking")
    for name in ("mars", "rep_ehvi", "mvar_nehvi", "nsga2"):
        spec, mcfg = resolve_method(name, cfg)
        _validate_method_capabilities(spec, ctx, mcfg)
