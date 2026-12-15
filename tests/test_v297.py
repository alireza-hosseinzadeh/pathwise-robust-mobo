"""v2.9.7: the reference review. The published rules beside the campaign variants
(sParEGO's normalised Tchebycheff, RMOBO-IU's conditional local step, Inatsu et al.'s
maximin distance, MARS's own scalarisation in the multi-weight ablation, the path-wise
EHVI under the common shock), the clamp switch of the input-perturbation surrogate,
and the shared draws of the common shock under a heteroscedastic law."""
import json
import math
import runpy
import shutil
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
torch = pytest.importorskip("torch")
pytest.importorskip("botorch")

from prmobo.acquisitions.literature import (  # noqa: E402
    InatsuMaximinAcquisition, RMOBOIUAcquisition, get_sparego_norm, simplex_lattice,
    sparego_direction, sparego_weights)
from prmobo.acquisitions.mars_multi import get_mars_multi_norm  # noqa: E402
from prmobo.acquisitions.path_ehvi import (  # noqa: E402
    PathwiseRobustHVI, _candidate_perturbations, _joint_perturbations, _shared_perturbations)
from prmobo.acquisitions.pshi import PSHIAcquisition  # noqa: E402
from prmobo.acquisitions.registry import resolve_method  # noqa: E402
from prmobo.benchmark.initial_conditions import get_initial_data  # noqa: E402
from prmobo.config import load_config  # noqa: E402
from prmobo.models import build_and_fit_model  # noqa: E402
from prmobo.problems import build_context  # noqa: E402

SMALL = {"MC_SAMPLES_ACQ": 8, "N_W_MODEL": 8, "OPT_RAW_SAMPLES": 8, "OPT_NUM_RESTARTS": 2, "OPT_MAXITER": 5,
         "GP_FIT_MAXITER": 5, "PSHI_SAMPLES": 16, "PSHI_DIRECTIONS": 8, "PATH_ACQ_SAMPLES": 16,
         "SPAREGO_NEIGHBOURS": 16, "BBOX_CANDIDATES": 32, "MARS_MULTI_WEIGHTS": 2, "RMOBO_AL_POINTS": 64,
         "DEVICE": "cpu", "EVAL_REALIZED_RISK": False, "REFERENCE_POINT_CHECK": False}


def _state(stem, **extra):
    cfg = load_config(ROOT / "configs" / f"canonical_{stem}.json").with_overrides(
        {"CONFIG_NAME": f"v297_{stem}", **SMALL, **extra})
    ctx = build_context(cfg)
    X, Y = get_initial_data(ctx=ctx, cfg=cfg, init_seed=0)
    return cfg, ctx, X.to(**ctx.tkwargs), Y.to(**ctx.tkwargs)


def _model(method, cfg, ctx, X, Y):
    spec, mcfg = resolve_method(method, cfg)
    model = build_and_fit_model(train_x=X, train_y=Y, ctx=ctx, cfg=mcfg, model_kind=spec.model_kind,
                                seed=0, iteration=0)
    return spec, mcfg, model


# ---------------------------------------------------------------------------
# The clamp switch of the input-perturbation surrogate
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("clamp", [False, True])
def test_perturbation_clamp_switch(clamp):
    cfg, ctx, X, Y = _state("gmm2", PERTURBATION_CLAMP=clamp)
    _, mcfg, model = _model("mars", cfg, ctx, X, Y)
    tf = model.models[0].input_transform
    assert (tf.bounds is not None) == clamp                                   # default: unchanged (no bounds)
    corner = torch.zeros(1, 1, X.shape[-1], dtype=X.dtype)
    Xp = tf(corner)                                                           # the surrogate's perturbed copies
    if clamp:
        assert float(Xp.min()) >= 0.0 and float(Xp.max()) <= 1.0
    else:
        assert float(Xp.min()) < 0.0                                          # copies of a corner leave the box


# ---------------------------------------------------------------------------
# Shared draws (the common shock) and the independent form under a heteroscedastic law
# ---------------------------------------------------------------------------

def test_shared_draws_scale_by_each_design_under_a_heteroscedastic_law():
    cfg, ctx, X, Y = _state("gmm2_mul")
    pert = ctx.get_perturbations(n_w=16, seed=5)
    assert callable(pert)
    xi = _shared_perturbations(ctx, X, 16, 5)                                 # S x n x d
    for i in range(X.shape[0]):                                               # as the common-shock yardstick: one seed for all
        assert torch.allclose(xi[:, i], pert(X[i:i + 1])[0].to(xi))
    cand = _candidate_perturbations(ctx, X[:2].unsqueeze(-2), 16, 5)          # the candidate takes the same base draws
    assert torch.allclose(cand[0, :, 0], xi[:, 0]) and torch.allclose(cand[1, :, 0], xi[:, 1])
    assert not torch.allclose(xi[:, 0], xi[:, 1])                             # each design its own scale


def test_pshi_common_draws_are_unchanged_under_an_additive_law():
    cfg, ctx, X, Y = _state("gmm2", PSHI_NOISE_COUPLING="common")
    rows = ctx.get_perturbations(n_w=16, seed=7).to(X)                                   # the Sobol draws of the campaigns
    old = rows.view(16, 1, X.shape[-1]).expand(16, X.shape[0], X.shape[-1])              # the v2.9.6 branch
    assert torch.equal(_shared_perturbations(ctx, X, 16, 7), old)
    old_c = rows.view(1, 16, 1, X.shape[-1]).expand(3, 16, 1, X.shape[-1])
    assert torch.equal(_candidate_perturbations(ctx, X[:3].unsqueeze(-2), 16, 7), old_c)


def test_independent_draws_under_a_heteroscedastic_law():
    cfg, ctx, X, Y = _state("gmm2_hetero")
    shared = _joint_perturbations(ctx, X, 16, 9)                              # v2.9.6: one base draw per sample
    indep = _joint_perturbations(ctx, X, 16, 9, callable_draws="independent")
    assert shared.shape == indep.shape == (16, X.shape[0], X.shape[-1])
    pert = ctx.get_perturbations(n_w=16, seed=9)
    assert torch.allclose(shared[:, 1], pert(X[1:2])[0].to(shared))
    assert not torch.allclose(indep[:, 1], shared[:, 1])                      # design 1 has its own base draws


def test_path_ehvi_cs_scores_the_candidate_under_the_incumbents_draws():
    cfg, ctx, X, Y = _state("gmm2")
    spec, mcfg, model = _model("path_ehvi_cs", cfg, ctx, X, Y)
    assert mcfg.PATH_NOISE_COUPLING == "common"
    acq = spec.factory(model=model, X_baseline=X, ctx=ctx, cfg=mcfg, seed=0)
    assert isinstance(acq, PathwiseRobustHVI) and acq.common_noise
    # under the shared draw a candidate equal to an incumbent is built exactly as that
    # incumbent on every path, so it cannot improve the realised front anywhere
    acq.smooth, acq.use_log = False, False
    with torch.no_grad():
        assert float(acq(X[:1].unsqueeze(-2)).abs().max()) < 1e-9
    _, mcfg_i, _ = _model("path_ehvi", cfg, ctx, X, Y)
    assert mcfg_i.PATH_NOISE_COUPLING == "independent"


def test_coupling_values_are_validated():
    cfg = load_config(ROOT / "configs" / "canonical_gmm2.json")
    cfg.PATH_NOISE_COUPLING = "commn"
    with pytest.raises(ValueError):
        cfg.validate()


# ---------------------------------------------------------------------------
# sParEGO's own scalarisation
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("m,h", [(2, 9), (3, 3), (4, 2)])
def test_simplex_lattice_has_ten_directions(m, h):
    D = simplex_lattice(m, h)
    assert D.shape == (10, m) and torch.allclose(D.sum(dim=1), torch.ones(10, dtype=D.dtype))
    first_pass = torch.stack([sparego_direction(m, 10, s) for s in range(10)])
    assert {tuple(r.tolist()) for r in first_pass} == {tuple(r.tolist()) for r in D}   # each once per pass


def test_sparego_weights_point_the_tchebycheff_optimum_along_the_direction():
    d = torch.tensor([0.25, 0.75], dtype=torch.double)
    w = sparego_weights(d, 1e-6)
    assert math.isclose(float(w.sum()), 1.0) and torch.allclose(w[0] * d[0], w[1] * d[1], rtol=1e-4)


def test_sparego_norm_is_scale_free():
    """Rescaling one objective by 1e4 leaves sParEGO's normalised robust values unchanged."""
    cfg, ctx, X, Y = _state("gmm2")
    spec, mcfg, model = _model("sparego_norm", cfg, ctx, X, Y)
    acq = get_sparego_norm(model, X, ctx, mcfg, seed=3)
    robust = acq.model.train_targets.clone()

    class Scaled(torch.nn.Module):
        def __init__(self, base):
            super().__init__()
            self.base = base

        def posterior(self, Z):
            post = self.base.posterior(Z)

            class P:
                mean = post.mean * torch.tensor([1e4, 1.0], dtype=post.mean.dtype)
            return P()

    acq2 = get_sparego_norm(Scaled(model), X, ctx, mcfg, seed=3)
    assert torch.allclose(robust, acq2.model.train_targets, atol=1e-6)


# ---------------------------------------------------------------------------
# RMOBO-IU's conditional local step (their Eq. 14)
# ---------------------------------------------------------------------------

def test_rmobo_iu_al_moves_only_boundary_or_duplicate_proposals():
    cfg, ctx, X, Y = _state("gmm2")
    spec, mcfg, model = _model("rmobo_iu_al", cfg, ctx, X, Y)
    acq = spec.factory(model=model, X_baseline=X, ctx=ctx, cfg=mcfg, seed=0)
    assert isinstance(acq, RMOBOIUAcquisition)
    interior = torch.full((1, X.shape[-1]), 0.5, dtype=X.dtype)
    if torch.cdist(interior, X).min() >= mcfg.RMOBO_EPS:
        assert torch.equal(acq.relocate(interior), interior) and not acq.last_relocated
    edge = torch.tensor([[0.0, 0.5]], dtype=X.dtype)
    moved = acq.relocate(edge)
    delta = acq.half_width(edge.reshape(-1))
    assert acq.last_relocated
    assert bool(((moved - edge).abs().reshape(-1) <= delta + 1e-12).all())    # inside [x* - Dx, x* + Dx]
    assert float(moved.min()) >= 0.0 and float(moved.max()) <= 1.0
    dup = X[:1].clone()
    acq.relocate(dup)
    assert acq.last_relocated                                                  # a duplicate triggers it too


def test_rmobo_iu_al_gain_matches_the_two_by_two_determinant():
    cfg, ctx, X, Y = _state("gmm2")
    spec, mcfg, model = _model("rmobo_iu_al", cfg, ctx, X, Y)
    acq = spec.factory(model=model, X_baseline=X, ctx=ctx, cfg=mcfg, seed=0)
    x_star = torch.tensor([0.02, 0.4], dtype=X.dtype)
    C = torch.tensor([[0.05, 0.42], [0.3, 0.9], [0.02, 0.4]], dtype=X.dtype)
    with torch.no_grad():
        gain = acq.information_gain(x_star, C)
        ref = torch.zeros(3, dtype=X.dtype)
        for sub in model.models:
            P = sub.input_transform.perturbation_set
            Xs = x_star.view(1, -1) + P
            n = Xs.shape[0]
            a = torch.cat([torch.full((n,), 1.0 / n, dtype=X.dtype), torch.zeros(1, dtype=X.dtype)])
            b = torch.cat([torch.zeros(n, dtype=X.dtype), torch.ones(1, dtype=X.dtype)])
            for j in range(3):
                K = sub(torch.cat([Xs, C[j:j + 1]], dim=0)).covariance_matrix
                A = torch.stack([a, b])
                Sig = A @ K @ A.T
                Sig[1, 1] += sub.likelihood.noise.mean()
                ref[j] += 0.5 * torch.log(Sig[0, 0] * Sig[1, 1] / torch.linalg.det(Sig))
    assert torch.allclose(gain, ref, rtol=1e-5, atol=1e-8) and bool((gain >= 0).all())


# ---------------------------------------------------------------------------
# Inatsu et al.'s maximin distance (their Lemma 3.1)
# ---------------------------------------------------------------------------

def test_inatsu_maximin_matches_the_brute_force_distance():
    cfg, ctx, X, Y = _state("gmm2")
    spec, mcfg, model = _model("bbox_inatsu_mm", cfg, ctx, X, Y)
    acq = spec.factory(model=model, X_baseline=X, ctx=ctx, cfg=mcfg, seed=0)
    assert isinstance(acq, InatsuMaximinAcquisition)
    Z = torch.rand(20, 1, X.shape[-1], dtype=X.dtype, generator=torch.Generator().manual_seed(0))
    with torch.no_grad():
        a = acq(Z)
        _, u = acq._boxes(Z)
    L, s = acq.pessimistic, acq.scale
    # the L_inf distance from u to the region below some l^(i): min_i max_m (u_m - l^(i)_m)_+
    brute = torch.tensor([min(float(((u[k] - L[i]) / s).clamp_min(0).max()) for i in range(L.shape[0]))
                          for k in range(20)], dtype=a.dtype)
    assert torch.allclose(a, brute, atol=1e-12) and bool((a >= 0).all())


def test_inatsu_boxes_are_the_var_of_the_band_edges():
    cfg, ctx, X, Y = _state("gmm2")
    spec, mcfg, model = _model("bbox_inatsu_mm", cfg, ctx, X, Y)
    acq = spec.factory(model=model, X_baseline=X, ctx=ctx, cfg=mcfg, seed=0)
    with torch.no_grad():
        lo, up = acq._boxes(X[:3].unsqueeze(-2))
        post = model.posterior(X[:3].unsqueeze(-2))
    assert bool((up >= lo).all())
    mu, sd = post.mean, post.variance.sqrt()
    k = int(math.floor((1 - ctx.alpha) * mu.shape[-2] + 1e-9))
    assert torch.allclose(lo, torch.sort(mu - 3.0 * sd, dim=-2).values[:, k])


# ---------------------------------------------------------------------------
# Multi-weight MARS with MARS's own scalarisation
# ---------------------------------------------------------------------------

def test_mars_multi_norm_members_are_mars_objectives():
    from botorch.acquisition.multi_objective.multi_output_risk_measures import MARS
    cfg, ctx, X, Y = _state("gmm2")
    spec, mcfg, model = _model("mars_multi_norm", cfg, ctx, X, Y)
    acq = get_mars_multi_norm(model, X, ctx, mcfg, seed=0)
    assert len(acq.members) == mcfg.MARS_MULTI_WEIGHTS
    assert all(isinstance(m.objective, MARS) and m.objective.baseline_Y is not None for m in acq.members)


# ---------------------------------------------------------------------------
# MARS-UCB and MARS-TS as in the released code of Daulton et al. (2022)
# ---------------------------------------------------------------------------

def test_mars_ucb_chv_is_the_var_of_the_scalarised_ucbs():
    from botorch.acquisition.risk_measures import VaR
    from prmobo.acquisitions.mars_variants import observed_outcomes, ucb_beta
    from prmobo.utils.sampling import sobol_dirichlet_stick_breaking
    cfg, ctx, X, Y = _state("gmm2")
    spec, mcfg, model = _model("mars_ucb_chv", cfg, ctx, X, Y)
    acq = spec.factory(model=model, X_baseline=X, ctx=ctx, cfg=mcfg, seed=4)
    assert acq.t == 1 and acq.beta == pytest.approx(math.sqrt(2 * math.log(math.pi ** 2 / 0.6)))
    assert ucb_beta(10) > ucb_beta(2) > ucb_beta(1)                          # grows with the iteration
    Yobs = observed_outcomes(model, int(ctx.M))
    assert torch.allclose(Yobs, Y[:, : int(ctx.M)], atol=1e-6)                # the observed outcomes, original scale
    w = sobol_dirichlet_stick_breaking(n=1, m=int(ctx.M), simplex_eps=mcfg.SIMPLEX_EPS, seed=4, dtype=X.dtype)[0]
    lo, hi = Yobs.min(dim=0).values, Yobs.max(dim=0).values
    Z = X[:3].unsqueeze(-2)
    with torch.no_grad():
        post = model.posterior(Z)
        ucb = post.mean + acq.beta * post.variance.sqrt()                    # 3 x n_w x M
        # the released form: the weighted minimum of the outcomes normalised by the observed
        # range, from the observed minimum (botorch 0.6; the released test checks exactly this)
        cheb = lambda U: (w * (U - lo) / (hi - lo)).min(dim=-1).values      # noqa: E731
        var = VaR(alpha=float(ctx.alpha), n_w=int(mcfg.N_W_MODEL))
        ref = var(cheb(ucb).unsqueeze(-1)).squeeze(-1)
        assert torch.allclose(acq(Z), ref)
        mean_only = var(cheb(post.mean).unsqueeze(-1)).squeeze(-1)
        assert bool((acq(Z) >= mean_only - 1e-12).all())                      # optimistic
    # the two forms of the helper send a lopsided weight to opposite ends of the front
    from prmobo.acquisitions.mars_variants import released_chebyshev
    s = torch.linspace(0, 1, 11, dtype=torch.double)
    Yf = torch.stack([s, 1 - s], dim=-1)                                    # a linear front
    wl = torch.tensor([0.9, 0.1], dtype=torch.double)
    old = released_chebyshev(wl, Yf)(Yf)                                    # best at (0.1, 0.9)
    new = -(wl * (1.0 - Yf)).max(dim=-1).values                             # best at (0.9, 0.1)
    assert int(old.argmax()) == 1 and int(new.argmax()) == 9


def test_mars_ts_path_is_the_mars_objective_on_one_path():
    cfg, ctx, X, Y = _state("gmm2")
    spec, mcfg, model = _model("mars_ts_path", cfg, ctx, X, Y)
    assert mcfg.PSHI_SAMPLES == 1
    acq = spec.factory(model=model, X_baseline=X, ctx=ctx, cfg=mcfg, seed=0)
    Z = torch.rand(5, 1, X.shape[-1], dtype=X.dtype, generator=torch.Generator().manual_seed(1))
    with torch.no_grad():
        a, b = acq(Z), acq(Z)
        Yc = acq._copies(Z[:, 0, :], acq.pert_seed, hard=False)               # 5 x n_w x M, the incumbents' set
        manual = acq.mars(Yc.unsqueeze(0)).reshape(-1)
        alone = torch.cat([acq(Z[i:i + 1]) for i in range(5)])
        perm = torch.tensor([3, 1, 4, 0, 2])
        shuffled = acq(Z[perm])
    assert torch.equal(a, b) and torch.allclose(a, manual) and torch.isfinite(a).all()   # deterministic: one path
    assert torch.allclose(alone, a) and torch.allclose(shuffled, a[perm])    # a function of the design alone
    assert acq.mars.baseline_Y is not None and acq.mars.baseline_Y.shape[-1] == int(ctx.M)


@pytest.mark.parametrize("mode", ["expectation", "mvar"])
def test_single_path_draws(mode):
    """position (the campaign): a candidate's value depends on its place in the batch;
    crn: one fixed set for every design, so it does not; the incumbents use the same set."""
    cfg, ctx, X, Y = _state("zdt1")
    Z = torch.rand(6, 1, X.shape[-1], dtype=X.dtype, generator=torch.Generator().manual_seed(2))
    vals = {}
    for draws in ("position", "crn"):
        name = f"{mode}_nehvi_1path" + ("_crn" if draws == "crn" else "")
        spec, mcfg, model = _model(name, cfg, ctx, X, Y)
        assert mcfg.SINGLE_PATH_DRAWS == draws and mcfg.PSHI_SAMPLES == 1
        acq = spec.factory(model=model, X_baseline=X, ctx=ctx, cfg=mcfg, seed=0)
        with torch.no_grad():
            g_batch = acq._summaries(Z[:, 0, :], acq.pert_seed + 1, hard=False)              # 6 x L
            g_alone = torch.cat([acq._summaries(Z[i:i + 1, 0, :], acq.pert_seed + 1, hard=False) for i in range(6)])
        vals[draws] = (g_batch, g_alone)
    assert not torch.allclose(*vals["position"])                             # position draws: the batch matters
    assert torch.allclose(*vals["crn"])                                       # fixed draws: it does not


def test_single_path_draws_are_validated():
    cfg, ctx, X, Y = _state("gmm2")
    with pytest.raises(ValueError):
        cfg.with_overrides({"SINGLE_PATH_DRAWS": "fixed"}).validate()


# ---------------------------------------------------------------------------
# The stage generator and the check families
# ---------------------------------------------------------------------------

def test_stage_generator_appends_the_v297_methods(tmp_path, monkeypatch, capsys):
    (tmp_path / "configs").mkdir()
    for stem in ("gmm2", "car_side_impact", "bnh_soft", "gmm2_mul"):
        shutil.copy(ROOT / "configs" / f"canonical_{stem}.json", tmp_path / "configs")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", ["make_pshi_configs.py", "--seeds", "2", "--iterations", "3"])
    runpy.run_path(str(ROOT / "scripts" / "make_pshi_configs.py"), run_name="__main__")
    capsys.readouterr()
    m = {s: json.load(open(tmp_path / "configs" / f"pshi_{s}.json"))["METHODS"]
         for s in ("gmm2", "car_side_impact", "bnh_soft", "gmm2_mul")}
    new = ["sparego_norm", "rmobo_iu_al", "bbox_inatsu_mm", "mars_multi_norm", "path_ehvi_cs", "mars_ucb_chv",
           "mars_ts_path", "expectation_nehvi_1path_crn", "mvar_nehvi_1path_crn"]
    assert m["gmm2"][-9:] == new                                             # appended last: resumption runs only them
    assert "path_ehvi_cs" not in m["car_side_impact"] and "rmobo_iu_al" in m["car_side_impact"]
    assert "mars_ts_path" in m["car_side_impact"]
    assert m["bnh_soft"][-2:] == new[-2:] and not set(new[:-2]) & set(m["bnh_soft"])   # feasibility weighting: the
    assert m["gmm2"][:-9] == [x for x in m["gmm2"] if x not in new]                 # two single-path forms only
    assert m["bnh_soft"][:-2] == [x for x in m["bnh_soft"] if x not in new]


def test_check_family_generator(tmp_path, monkeypatch, capsys):
    (tmp_path / "configs").mkdir()
    for stem in ("gmm2", "gmm2_mul", "gmm2_hetero", "bc_hetero", "toy"):
        shutil.copy(ROOT / "configs" / f"canonical_{stem}.json", tmp_path / "configs")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", ["make_v297_checks.py", "--seeds", "2", "--iterations", "3",
                                      "--clamp-problems", "gmm2,toy"])
    runpy.run_path(str(ROOT / "scripts" / "make_v297_checks.py"), run_name="__main__")
    capsys.readouterr()
    c = json.load(open(tmp_path / "configs" / "clamp_gmm2.json"))
    assert c["PERTURBATION_CLAMP"] is True and "mars" in c["METHODS"] and "pshi_jcvar" not in c["METHODS"]
    h = json.load(open(tmp_path / "configs" / "het_gmm2_mul.json"))
    assert h["PATH_CALLABLE_DRAWS"] == "independent" and "pshi_jcvar" in h["METHODS"]
    assert not (tmp_path / "configs" / "het_gmm2.json").exists()             # additive law: nothing to redo
