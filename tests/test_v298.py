"""v2.9.8: independent draws that are independent (the two defects of the Sobol draws and
their fix), the shared-factor noise model (PSHI-F), the form robust to the coupling, the
factor yardstick, and the scalar and lower-tail forms of the shared-draw moment NEHVI."""
import math
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
torch = pytest.importorskip("torch")
pytest.importorskip("botorch")

from botorch.utils.sampling import draw_sobol_normal_samples  # noqa: E402

from prmobo.acquisitions.literature import MeanVarianceObjective  # noqa: E402
from prmobo.acquisitions.path_ehvi import (  # noqa: E402
    DESIGN_SEED_STRIDE, _candidate_perturbations, _factor_candidate_perturbations,
    _factor_perturbations, _joint_perturbations, _shared_perturbations)
from prmobo.acquisitions.pshi import PSHIAcquisition, RobustCouplingPSHI  # noqa: E402
from prmobo.acquisitions.registry import resolve_method  # noqa: E402
from prmobo.benchmark.evaluation import realized_front_risk  # noqa: E402
from prmobo.benchmark.initial_conditions import get_initial_data  # noqa: E402
from prmobo.config import load_config  # noqa: E402
from prmobo.hv.hypervolume import hypervolume_general  # noqa: E402
from prmobo.hv.scalarization import cvar_lower  # noqa: E402
from prmobo.models import build_and_fit_model  # noqa: E402
from prmobo.problems import GAUSSIAN_LAWS, build_context, factor_mix  # noqa: E402

SMALL = {"MC_SAMPLES_ACQ": 8, "N_W_MODEL": 8, "OPT_RAW_SAMPLES": 8, "OPT_NUM_RESTARTS": 2, "OPT_MAXITER": 5,
         "GP_FIT_MAXITER": 5, "PSHI_SAMPLES": 16, "PSHI_DIRECTIONS": 8, "PATH_ACQ_SAMPLES": 16,
         "DEVICE": "cpu", "EVAL_REALIZED_RISK": False, "REFERENCE_POINT_CHECK": False}


def _state(stem, **extra):
    cfg = load_config(ROOT / "configs" / f"canonical_{stem}.json").with_overrides(
        {"CONFIG_NAME": f"v298_{stem}", **SMALL, **extra})
    ctx = build_context(cfg)
    X, Y = get_initial_data(ctx=ctx, cfg=cfg, init_seed=0)
    return cfg, ctx, X.to(**ctx.tkwargs), Y.to(**ctx.tkwargs)


def _model(method, cfg, ctx, X, Y):
    spec, mcfg = resolve_method(method, cfg)
    model = build_and_fit_model(train_x=X, train_y=Y, ctx=ctx, cfg=mcfg, model_kind=spec.model_kind,
                                seed=0, iteration=0)
    return spec, mcfg, model


def _mean_abs_corr(z: torch.Tensor) -> float:
    """``J x n``: mean absolute correlation between the columns."""
    C = torch.corrcoef(z.T)
    n = int(z.shape[1])
    return float((C.abs().sum() - n) / (n * n - n))


# ---------------------------------------------------------------------------
# The two defects of the Sobol draws, for the record
# ---------------------------------------------------------------------------

def test_strided_sobol_subsequences_are_not_samples_of_the_law():
    """Up to v2.9.7 design i of an additive law took every n-th row of one Sobol
    sequence of S n points inside the acquisition."""
    strided = draw_sobol_normal_samples(d=2, n=256 * 16, seed=40123, dtype=torch.double).view(256, 16, 2)
    assert float(strided.mean(dim=0).abs().max()) > 1.0 and float(strided.std(dim=0).min()) < 0.2


def test_sobol_sequences_of_different_seeds_are_correlated_draw_for_draw():
    """Up to v2.9.7 the yardstick gave design i the sequence of seed + 1000 i; the
    scrambling keeps the stratification of the index, so the j-th draws of two designs
    are correlated with |rho| well above the 0.05 of independent draws."""
    rows = torch.stack([draw_sobol_normal_samples(d=3, n=256, seed=1234 + 1000 * i, dtype=torch.double)
                        for i in range(12)], dim=1)                                 # J x n x d
    assert min(_mean_abs_corr(rows[:, :, k]) for k in range(3)) > 0.4


# ---------------------------------------------------------------------------
# The fix: independent pseudo-random streams per design
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("stem", ["gmm2", "gmm2_mul"])
def test_pseudo_base_draws_keep_the_law(stem):
    cfg, ctx, X, Y = _state(stem)
    sobol = ctx.exact_perturbations(X[:1], 4096, 5)
    pseudo = ctx.exact_perturbations(X[:1], 4096, 5, base="pseudo")
    assert sobol.shape == pseudo.shape and not torch.equal(sobol, pseudo)
    assert torch.allclose(pseudo.std(dim=0), sobol.std(dim=0), rtol=0.06)
    assert float((pseudo.mean(dim=0) - sobol.mean(dim=0)).abs().max()) < 0.06 * float(sobol.std(dim=0).max())
    assert torch.equal(pseudo, ctx.exact_perturbations(X[:1], 4096, 5, base="pseudo"))   # deterministic


@pytest.mark.parametrize("n", [6, 8, 16, 20, 33, 56])
def test_independent_draws_give_every_design_a_sample_of_the_law(n):
    cfg, ctx, X, Y = _state("gmm2")
    sigma = float(cfg.PERTURBATION_KWARGS["std_dev"])
    Xn = torch.rand(n, X.shape[-1], dtype=X.dtype)
    xi = _joint_perturbations(ctx, Xn, 256, 40123)                                 # S x n x d
    assert xi.shape == (256, n, X.shape[-1])
    assert float(xi.mean(dim=0).abs().max()) < 0.25 * sigma
    assert 0.85 * sigma < float(xi.std(dim=0).min()) and float(xi.std(dim=0).max()) < 1.15 * sigma
    assert max(_mean_abs_corr(xi[:, :, k]) for k in range(X.shape[-1])) < 0.1       # independent across designs
    # design i's stream is seed + 1000 i, so adding a design leaves the earlier draws unchanged
    assert torch.equal(xi[:, 1], ctx.get_perturbations(n_w=256, seed=40123 + DESIGN_SEED_STRIDE, base="pseudo").to(xi))
    assert torch.equal(_joint_perturbations(ctx, torch.rand(n + 1, X.shape[-1], dtype=X.dtype), 256, 40123)[:, :n], xi)


def test_independent_draws_under_a_heteroscedastic_law_scale_each_design():
    cfg, ctx, X, Y = _state("gmm2_mul")
    xi = _joint_perturbations(ctx, X[:3], 16, 9, callable_draws="independent")
    for i in range(3):
        pert = ctx.get_perturbations(n_w=16, seed=9 + DESIGN_SEED_STRIDE * i, base="pseudo")
        assert torch.allclose(xi[:, i], pert(X[i:i + 1])[0].to(xi))
    shared = _joint_perturbations(ctx, X[:3], 16, 9, callable_draws="shared")      # the v2.9.6 record: one base draw
    pert = ctx.get_perturbations(n_w=16, seed=9)
    assert torch.allclose(shared[:, 1], pert(X[1:2])[0].to(shared))


def test_common_shock_draws_are_the_sobol_rows_as_before():
    cfg, ctx, X, Y = _state("gmm2")
    rows = ctx.get_perturbations(n_w=16, seed=7).to(X)
    assert torch.equal(_shared_perturbations(ctx, X, 16, 7), rows.view(16, 1, -1).expand(16, X.shape[0], -1))
    assert torch.equal(_candidate_perturbations(ctx, X[:3].unsqueeze(-2), 16, 7), rows.view(1, 16, 1, -1).expand(3, 16, 1, -1))


def test_yardstick_draws_are_independent_across_designs_and_the_common_shock_is_unchanged():
    cfg, ctx, X, Y = _state("gmm2", EVAL_REALIZED_DRAWS=512)
    J, seed = 512, 3
    xi = torch.stack([ctx.exact_perturbations(X[i:i + 1], J, seed + 1000 * i, base="pseudo") for i in range(X.shape[0])], dim=1)
    assert max(_mean_abs_corr(xi[:, :, k]) for k in range(X.shape[-1])) < 0.1
    old = torch.stack([ctx.exact_perturbations(X[i:i + 1], J, seed + 1000 * i) for i in range(X.shape[0])], dim=1)
    assert min(_mean_abs_corr(old[:, :, k]) for k in range(X.shape[-1])) > 0.4      # what the campaigns used
    common = ctx.exact_noisy_outcomes(X[0], J, seed)
    assert torch.equal(common, ctx.exact_noisy_outcomes(X[0], J, seed, base="sobol"))


# ---------------------------------------------------------------------------
# The shared-factor draws
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("stem", ["gmm2", "gmm2_mul"])
def test_factor_draws_reproduce_the_two_forms_at_the_ends(stem):
    cfg, ctx, X, Y = _state(stem)
    S, seed = 16, 7
    assert torch.equal(_factor_perturbations(ctx, X, S, seed, 0.0),
                       _joint_perturbations(ctx, X, S, seed, callable_draws="independent"))
    assert torch.equal(_factor_perturbations(ctx, X, S, seed, 1.0), _shared_perturbations(ctx, X, S, seed))
    Xc = X[:3].unsqueeze(-2)
    assert torch.equal(_factor_candidate_perturbations(ctx, Xc, S, seed, 0.0),
                       _candidate_perturbations(ctx, Xc, S, seed + 1, base="pseudo"))
    assert torch.equal(_factor_candidate_perturbations(ctx, Xc, S, seed, 1.0),
                       _candidate_perturbations(ctx, Xc, S, seed))


def test_factor_draws_keep_the_marginal_law_and_share_the_variance():
    """At share 0.3 every design keeps its law and two designs of a scenario have
    correlation 0.3 per coordinate, within the Monte Carlo error of 4,096 scenarios."""
    cfg, ctx, X, Y = _state("gmm2")
    share, S, sigma = 0.3, 4096, float(cfg.PERTURBATION_KWARGS["std_dev"])
    xi = _factor_perturbations(ctx, X[:2], S, 11, share)                             # S x 2 x d
    assert torch.allclose(xi.std(dim=0), torch.full_like(xi.std(dim=0), sigma), rtol=0.06)
    assert float(xi.mean(dim=0).abs().max()) < 0.05 * sigma
    for k in range(X.shape[-1]):
        corr = torch.corrcoef(torch.stack([xi[:, 0, k], xi[:, 1, k]]))[0, 1]
        assert abs(float(corr) - share) < 0.06
    shared = _shared_perturbations(ctx, X[:2], S, 11)
    own = _joint_perturbations(ctx, X[:2], S, 11, callable_draws="independent")
    assert torch.allclose(xi, factor_mix(shared, own, share))


def test_factor_draws_scale_each_design_under_a_heteroscedastic_law():
    cfg, ctx, X, Y = _state("gmm2_mul")
    S, seed, share = 16, 5, 0.5
    xi = _factor_perturbations(ctx, X[:2], S, seed, share)
    pert_shared = ctx.get_perturbations(n_w=S, seed=seed)
    for i in range(2):
        pert_own = ctx.get_perturbations(n_w=S, seed=seed + DESIGN_SEED_STRIDE * i, base="pseudo")
        expected = factor_mix(pert_shared(X[i:i + 1])[0].to(xi), pert_own(X[i:i + 1])[0].to(xi), share)
        assert torch.allclose(xi[:, i], expected)


def test_factor_model_rejects_the_uniform_law():
    cfg, ctx, X, Y = _state("gmm2", PERTURBATION_KWARGS={"method": "uniform", "delta": [0.05, 0.05]})
    assert "uniform" not in GAUSSIAN_LAWS
    with pytest.raises(NotImplementedError):
        _factor_perturbations(ctx, X, 8, 3, 0.5)
    with pytest.raises(NotImplementedError):
        ctx.exact_noisy_outcomes_factor(X[0], 8, seed_shared=1, seed_own=2, share=0.5)


# ---------------------------------------------------------------------------
# The acquisition: PSHI-F and the robust form
# ---------------------------------------------------------------------------

def test_pshi_factor_equals_the_two_forms_at_the_ends():
    cfg, ctx, X, Y = _state("gmm2")
    _, mcfg, model = _model("pshi_jcvar", cfg, ctx, X, Y)
    Xc = X[:3].unsqueeze(-2)
    with torch.no_grad():
        indep = PSHIAcquisition(model, X, ctx, mcfg, seed=0, risk="jcvar")(Xc)
        common = PSHIAcquisition(model, X, ctx, mcfg.with_overrides({"PSHI_NOISE_COUPLING": "common"}),
                                 seed=0, risk="jcvar")(Xc)
        f0 = PSHIAcquisition(model, X, ctx, mcfg.with_overrides({"PSHI_NOISE_COUPLING": "factor", "PSHI_FACTOR_SHARE": 0.0}),
                             seed=0, risk="jcvar")(Xc)
        f1 = PSHIAcquisition(model, X, ctx, mcfg.with_overrides({"PSHI_NOISE_COUPLING": "factor", "PSHI_FACTOR_SHARE": 1.0}),
                             seed=0, risk="jcvar")(Xc)
    assert torch.allclose(f1, common)
    # share 0 differs from the independent form only in the candidate's base draws
    # (pseudo-random instead of the Sobol rows of seed + 1): the incumbents' draws coincide
    acq_i = PSHIAcquisition(model, X, ctx, mcfg, seed=0, risk="jcvar")
    acq_0 = PSHIAcquisition(model, X, ctx, mcfg.with_overrides({"PSHI_NOISE_COUPLING": "factor", "PSHI_FACTOR_SHARE": 0.0}),
                            seed=0, risk="jcvar")
    assert torch.equal(acq_i.T, acq_0.T) and torch.isfinite(f0).all() and torch.isfinite(indep).all()


def test_pshi_factor_is_registered_finite_and_differentiable():
    cfg, ctx, X, Y = _state("gmm2", PSHI_FACTOR_SHARE=0.5)
    spec, mcfg, model = _model("pshi_jcvar_factor", cfg, ctx, X, Y)
    assert mcfg.PSHI_NOISE_COUPLING == "factor" and spec.constraint_aware
    acq = spec.factory(model=model, X_baseline=X, ctx=ctx, cfg=mcfg, seed=0)
    assert isinstance(acq, PSHIAcquisition) and acq.coupling == "factor" and acq.share == 0.5
    Xc = X[:2].unsqueeze(-2).clone().requires_grad_(True)
    value = acq(Xc)
    assert value.shape == (2,) and torch.isfinite(value).all() and (value >= 0).all()
    value.sum().backward()
    assert Xc.grad is not None and torch.isfinite(Xc.grad).all()


def test_robust_form_is_the_smallest_relative_gain_over_the_shares():
    cfg, ctx, X, Y = _state("gmm2", PSHI_ROBUST_SHARES=[0.0, 0.5, 1.0])
    spec, mcfg, model = _model("pshi_jcvar_robust", cfg, ctx, X, Y)
    acq = spec.factory(model=model, X_baseline=X, ctx=ctx, cfg=mcfg, seed=0)
    assert isinstance(acq, RobustCouplingPSHI) and acq.shares == (0.0, 0.5, 1.0)
    Xc = X[:3].unsqueeze(-2)
    with torch.no_grad():
        value = acq(Xc)
        members = []
        for share in acq.shares:
            m = PSHIAcquisition(model, X, ctx, mcfg.with_overrides({"PSHI_NOISE_COUPLING": "factor", "PSHI_FACTOR_SHARE": share}),
                                seed=0, risk="jcvar")
            scale = m.incumbent_value()
            members.append(m(Xc) / (scale if scale > 0 else 1.0))
    assert torch.allclose(value, torch.stack(members).min(dim=0).values)
    assert all(scale > 0 for scale in acq.scales)


def test_robust_coupling_is_rejected_by_the_plain_acquisition_and_shares_are_validated():
    cfg, ctx, X, Y = _state("gmm2")
    _, mcfg, model = _model("pshi_jcvar", cfg, ctx, X, Y)
    with pytest.raises(ValueError):
        PSHIAcquisition(model, X, ctx, mcfg.with_overrides({"PSHI_NOISE_COUPLING": "robust"}), seed=0, risk="jcvar")
    for bad in ({"PSHI_FACTOR_SHARE": 1.5}, {"PSHI_ROBUST_SHARES": [0.0, 2.0]}, {"EVAL_FACTOR_SHARE": -0.1}):
        with pytest.raises(ValueError):
            cfg.with_overrides(bad).validate()
    assert cfg.with_overrides({"PSHI_ROBUST_SHARES": [0, 1]}).PSHI_ROBUST_SHARES == (0.0, 1.0)


# ---------------------------------------------------------------------------
# The factor yardstick
# ---------------------------------------------------------------------------

def test_factor_yardstick_reproduces_the_two_yardsticks_at_the_ends():
    cfg, ctx, X, Y = _state("gmm2", EVAL_REALIZED_RISK=True, EVAL_REALIZED_DRAWS=32)
    base = realized_front_risk(X[:4], ctx, cfg, seed=3)
    assert "ehvr_realized_cvar_factor" not in base                                   # None skips the columns
    at0 = realized_front_risk(X[:4], ctx, cfg.with_overrides({"EVAL_FACTOR_SHARE": 0.0}), seed=3)
    at1 = realized_front_risk(X[:4], ctx, cfg.with_overrides({"EVAL_FACTOR_SHARE": 1.0}), seed=3)
    assert at0["ehvr_realized_cvar_factor"] == base["ehvr_realized_cvar"]
    assert at0["ehvr_realized_mean_factor"] == base["ehvr_realized_mean"]
    assert at1["ehvr_realized_cvar_factor"] == base["ehvr_realized_cvar_common"]
    assert at1["ehvr_realized_mean_factor"] == base["ehvr_realized_mean_common"]
    mid = realized_front_risk(X[:4], ctx, cfg.with_overrides({"EVAL_FACTOR_SHARE": 0.5}), seed=3)
    assert math.isfinite(mid["ehvr_realized_cvar_factor"]) and mid["ehvr_realized_cvar_factor"] <= mid["ehvr_realized_mean_factor"]


def test_factor_outcomes_mix_the_sobol_and_the_pseudo_draws():
    cfg, ctx, X, Y = _state("gmm2")
    x, J, share = X[0], 16, 0.5
    noise = factor_mix(ctx.exact_perturbations(x.unsqueeze(0), J, 3), ctx.exact_perturbations(x.unsqueeze(0), J, 3003, base="pseudo"), share)
    expected = ctx.eval_problem(x.unsqueeze(0).expand(J, -1) + noise)
    assert torch.allclose(ctx.exact_noisy_outcomes_factor(x, J, seed_shared=3, seed_own=3003, share=share), expected)


# ---------------------------------------------------------------------------
# The scalar and lower-tail shared-draw moment NEHVI
# ---------------------------------------------------------------------------

def test_scalar_and_tail_multiples():
    alpha, S, m = 0.9, 4096, 3
    sym = MeanVarianceObjective(n_w=8, seed=1)._multiples(S, m)
    assert not torch.equal(sym[:, 0], sym[:, 1])                                       # one draw per objective
    scalar = MeanVarianceObjective(n_w=8, seed=1, scalar=True)._multiples(S, m)
    assert torch.equal(scalar[:, 0], scalar[:, 1]) and abs(float(scalar[:, 0].mean())) < 0.06
    tail = MeanVarianceObjective(n_w=8, seed=1, scalar=True, tail_alpha=alpha)._multiples(S, m)
    z_alpha = torch.special.ndtri(torch.tensor(1.0 - alpha, dtype=torch.double))
    assert torch.equal(tail[:, 0], tail[:, 2]) and (tail <= z_alpha).all()
    phi = math.exp(-0.5 * float(z_alpha) ** 2) / math.sqrt(2 * math.pi)                 # E[Z | Z <= z] = -phi(z) / (1 - alpha)
    assert abs(float(tail[:, 0].mean()) + phi / (1.0 - alpha)) < 0.03
    with pytest.raises(ValueError):
        MeanVarianceObjective(n_w=8, seed=1, tail_alpha=alpha)                        # the tail needs the scalar shock


def test_tail_average_is_the_cvar_of_a_monotone_hypervolume():
    """Under the comonotone one-factor model the realized-front hypervolume is
    nondecreasing in the shock, so its lower-tail CVaR is its mean over the tail of the
    shock (supplement, comonotone theorem (ii)); checked on a three-design front."""
    alpha = 0.8
    mu = torch.tensor([[2.0, 0.5], [1.2, 1.2], [0.4, 2.1]], dtype=torch.double)
    sd = torch.tensor([[0.3, 0.1], [0.2, 0.2], [0.1, 0.3]], dtype=torch.double)
    ref = torch.zeros(2, dtype=torch.double)
    u = (torch.arange(4000, dtype=torch.double) + 0.5) / 4000                           # a quantile grid of the shock
    z = torch.special.ndtri(u)
    hv = torch.tensor([hypervolume_general(mu + zk * sd, ref) for zk in z], dtype=torch.double)
    assert (hv[1:] >= hv[:-1]).all()
    cvar = float(cvar_lower(hv.unsqueeze(0), alpha, dim=1))
    tail_mean = float(hv[z <= torch.special.ndtri(torch.tensor(1.0 - alpha, dtype=torch.double))].mean())
    assert abs(cvar - tail_mean) / tail_mean < 2e-3


@pytest.mark.parametrize("method", ["ergo2_mv_scalar", "ergo2_mv_tail"])
def test_moment_nehvi_forms_run(method):
    cfg, ctx, X, Y = _state("gmm2")
    spec, mcfg, model = _model(method, cfg, ctx, X, Y)
    acq = spec.factory(model=model, X_baseline=X, ctx=ctx, cfg=mcfg, seed=0)
    obj = acq.objective
    assert isinstance(obj, MeanVarianceObjective) and obj.scalar
    assert (obj.tail_alpha == float(ctx.alpha)) == (method == "ergo2_mv_tail")
    with torch.no_grad():
        value = acq(X[:2].unsqueeze(-2))
    assert value.shape == (2,) and torch.isfinite(value).all()


# ---------------------------------------------------------------------------
# Resuming a run from its iteration checkpoint keeps every trajectory aligned
# ---------------------------------------------------------------------------

def test_resumed_run_keeps_the_factor_trajectories_aligned(tmp_path, monkeypatch, capsys):
    import prmobo.benchmark.loop as loop
    from prmobo.utils.sampling import sobol_dirichlet_stick_breaking
    cfg, ctx, X, Y = _state("gmm2", EVAL_REALIZED_RISK=True, EVAL_REALIZED_DRAWS=16, EVAL_FACTOR_SHARE=0.5,
                            ITER_CHECKPOINT=True, OUTPUT_DIR=str(tmp_path), ITERATIONS=2, VERBOSE_ITERATIONS=False)
    W = sobol_dirichlet_stick_breaking(n=cfg.N_REPRESENTATIVES, m=ctx.M, simplex_eps=cfg.SIMPLEX_EPS, seed=12_345,
                                       dtype=cfg.DTYPE, device=ctx.device)
    monkeypatch.setattr(loop, "clear_run_state", lambda *a, **k: None)          # keep the state, as a killed task would
    first = loop.run_one_method("pshi_jcvar", 0, ctx, cfg, W)
    capsys.readouterr()
    resumed = loop.run_one_method("pshi_jcvar", 0, ctx, cfg.with_overrides({"ITERATIONS": 3}), W)
    assert "resumed from iteration 2/3" in capsys.readouterr().out                # the checkpoint was used
    assert torch.equal(resumed["X_final"][: first["X_final"].shape[0]], first["X_final"])   # it continued, not restarted
    lengths = {k: len(v) for k, v in resumed.items() if k.endswith("_trajectory") and isinstance(v, list)
               and k.startswith("ehvr_")}
    assert set(lengths.values()) == {4}, lengths
    assert resumed["ehvr_realized_cvar_factor_trajectory"][:3] == first["ehvr_realized_cvar_factor_trajectory"]
    assert math.isfinite(resumed["final_ehvr_realized_cvar_factor"])


# ---------------------------------------------------------------------------
# Which archived runs are repeated (scripts/prune_runs_for_rerun.py)
# ---------------------------------------------------------------------------

def test_rerun_selector_lists_exactly_the_affected_methods():
    sys.path.insert(0, str(ROOT / "scripts"))
    from prune_runs_for_rerun import affected_methods
    stage = {"PERTURBATION_KWARGS": {"method": "sobol-normal", "std_dev": 0.05},
             "METHODS": ["pshi_jcvar", "pshi_e", "pshi_union", "path_ehvi", "path_ehvi_cs", "sparego", "sparego_norm",
                         "cma_es", "diff_evolution", "nsga2", "nsga2_nominal", "mars", "ergo2_mv", "qnehvi_nominal",
                         "nehvi_1path", "expectation_nehvi_1path", "mvar_nehvi_1path", "mvar_nehvi_1path_crn"]}
    assert affected_methods(stage) == {"pshi_jcvar", "pshi_e", "pshi_union", "path_ehvi", "sparego", "sparego_norm",
                                       "cma_es", "diff_evolution"}
    assert affected_methods(stage, include_superseded=True) - affected_methods(stage) == {"expectation_nehvi_1path",
                                                                                           "mvar_nehvi_1path"}
    common = dict(stage, METHODS=["pshi_jcvar"], PSHI_NOISE_COUPLING="common")
    assert affected_methods(common) == set()                                         # the common shock was a sample
    het_stage = dict(stage, PERTURBATION_KWARGS={"method": "heteroscedastic_linear_normal"})
    assert affected_methods(het_stage) == {"cma_es", "diff_evolution"}               # shared base draws: superseded by het_*
    het_check = dict(het_stage, METHODS=["pshi_jcvar", "pshi_e", "path_ehvi"], PATH_CALLABLE_DRAWS="independent")
    assert affected_methods(het_check) == {"pshi_jcvar", "pshi_e", "path_ehvi"}      # correlated blocks of one sequence
    clamp = dict(stage, METHODS=["mars", "mars_ucb", "expectation_nehvi", "ergo2_mv", "rmobo_iu", "bbox_inatsu"])
    assert affected_methods(clamp) == set()


def test_derivative_free_fitness_draws_are_independent_across_designs():
    from prmobo.acquisitions.zeroth_order.cma_es import make_cma_es
    cfg, ctx, X, Y = _state("gmm2", ZO_EVAL_DRAWS=256)
    zo = make_cma_es(ctx=ctx, cfg=cfg, seed=3)
    zo.initialize(X, Y)
    Ys = torch.stack([zo.outcomes(X[i]) for i in range(X.shape[0])], dim=1)            # J x n x M
    assert torch.equal(Ys[:, 0], ctx.exact_noisy_outcomes(X[0], 256, 3 + 7919, base="pseudo"))   # design 0's own stream
    # the draws behind two designs' outcomes are independent (v2.9.8), where the per-seed Sobol
    # sequences of v2.9.7 were correlated draw for draw
    seeds = [3 + 7919 * (i + 1) for i in range(X.shape[0])]
    new = torch.stack([ctx.exact_perturbations(X[i:i + 1], 256, s, base="pseudo") for i, s in enumerate(seeds)], dim=1)
    old = torch.stack([ctx.exact_perturbations(X[i:i + 1], 256, s) for i, s in enumerate(seeds)], dim=1)
    assert max(_mean_abs_corr(new[:, :, k]) for k in range(new.shape[-1])) < 0.1
    assert min(_mean_abs_corr(old[:, :, k]) for k in range(old.shape[-1])) > 0.4
    assert max(_mean_abs_corr(Ys[:, :, k]) for k in range(Ys.shape[-1])) < 0.15


def test_factor_suite_configs(tmp_path, monkeypatch):
    """The plan of 31 Oct 2026 (make_factor_pilot_configs.py --suite): every variant on the
    ablation's eight problems and PSHI-F at share 0.5 on every other problem of the paper with a
    zero-mean Gaussian law (52 of 54, the two DiscBrake problems are uniform), configurations the
    package accepts, and the law list of the package (the script copies it to run without torch)."""
    import importlib.util
    import json
    import shutil
    spec = importlib.util.spec_from_file_location("mfp", ROOT / "scripts" / "make_factor_pilot_configs.py")
    mfp = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mfp)
    assert tuple(mfp.GAUSSIAN_LAWS) == tuple(GAUSSIAN_LAWS)
    cdir, out = tmp_path / "configs", tmp_path / "output"
    cdir.mkdir()
    for stem in mfp.PAPER_PROBLEMS.split(","):
        shutil.copy(ROOT / "configs" / f"canonical_{stem}.json", cdir / f"pshi_{stem}.json")
        (out / f"pshi_{stem}").mkdir(parents=True)
        (out / f"abl_pshi_common_{stem}").mkdir()
    (out / "het_gmm2_mul").mkdir()
    monkeypatch.chdir(tmp_path)
    assert mfp.main(["--suite", "--configs-dir", str(cdir), "--results", str(out)]) == 0
    written = (tmp_path / "factor_list.txt").read_text().split()
    assert len(written) == len(set(written)) == 92
    assert not any("disc_brake" in s for s in written)
    assert sum(s.startswith("pilot_factor_f050_") for s in written) == 52
    for v in ("f025", "f075", "robust", "mvscalar", "mvtail"):
        assert sorted(s[len(f"pilot_factor_{v}_"):] for s in written if s.startswith(f"pilot_factor_{v}_")) == \
            sorted(mfp.ABLATION_PROBLEMS.split(","))
    rescore = (tmp_path / "rescore298_factor.txt").read_text().split()
    assert len(rescore) == 105 and "het_gmm2_mul" in rescore and "pshi_disc_brake" not in rescore
    f050 = load_config(cdir / "pilot_factor_f050_gmm2_mul.json")
    assert list(f050.METHODS) == ["pshi_jcvar_factor"] and f050.PSHI_FACTOR_SHARE == 0.5 and f050.EVAL_FACTOR_SHARE == 0.5
    robust = load_config(cdir / "pilot_factor_robust_toy.json")
    assert list(robust.METHODS) == ["pshi_jcvar_robust"] and tuple(robust.PSHI_ROBUST_SHARES) == (0.0, 0.5, 1.0)
    assert json.loads((cdir / "pilot_factor_mvtail_bc.json").read_text())["METHODS"] == ["ergo2_mv_tail"]
