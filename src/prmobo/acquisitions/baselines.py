"""Baseline acquisitions.

* ``mars``              -- MARS: qLogNEI on the VaR of a random Chebyshev
                           scalarisation (Daulton et al., 2022); the primary
                           comparator.
* ``qnehvi_nominal``    -- nominal qLogNEHVI that ignores input noise (lower
                           reference; model built without InputPerturbation).
* ``expectation_nehvi`` -- Bayes-risk MOBO in the style of RMOBO-IU:
                           qLogNEHVI on the MultiOutputExpectation risk
                           measure over the perturbed model.
* ``random``            -- scrambled-Sobol quasi-random policy (model-free).
"""

from __future__ import annotations

import torch

from botorch.acquisition.logei import qLogNoisyExpectedImprovement
from botorch.acquisition.multi_objective.multi_output_risk_measures import (
    MARS,
    MVaR,
    IndependentVaR,
    MultiOutputExpectation,
    MultiOutputWorstCase,
)
from botorch.sampling.normal import SobolQMCNormalSampler
from botorch.utils.sampling import draw_sobol_samples

try:  # BoTorch >= 0.12
    from botorch.acquisition.multi_objective.logei import (
        qLogNoisyExpectedHypervolumeImprovement as _qNEHVI,
    )
except ImportError:  # pragma: no cover - older BoTorch
    from botorch.acquisition.multi_objective.monte_carlo import (
        qNoisyExpectedHypervolumeImprovement as _qNEHVI,
    )

from ..config import Config
from ..problems import ProblemContext
from ..utils.sampling import sobol_dirichlet_stick_breaking


def make_sampler(cfg: Config, seed: int) -> SobolQMCNormalSampler:
    return SobolQMCNormalSampler(
        sample_shape=torch.Size([cfg.MC_SAMPLES_ACQ]), seed=seed
    )


def get_mars_nei(model, X_baseline: torch.Tensor, ctx: ProblemContext,
                 cfg: Config, seed: int):
    """MARS acquisition: qLogNEI of VaR-of-Chebyshev-scalarisation."""
    directions = sobol_dirichlet_stick_breaking(
        n=1, m=ctx.M, simplex_eps=cfg.SIMPLEX_EPS, seed=seed,
        dtype=X_baseline.dtype, device=X_baseline.device,
    )
    mars = MARS(
        alpha=ctx.alpha,
        n_w=cfg.N_W_MODEL,
        chebyshev_weights=directions.squeeze(0),
        ref_point=ctx.ref_point,
    )
    mars.set_baseline_Y(model=model, X_baseline=X_baseline)
    return qLogNoisyExpectedImprovement(
        model=model,
        X_baseline=X_baseline,
        objective=mars,
        prune_baseline=True,
        sampler=make_sampler(cfg, seed),
    )


def get_qnehvi_nominal(model, X_baseline: torch.Tensor, ctx: ProblemContext,
                       cfg: Config, seed: int):
    """Nominal qLogNEHVI on a plain (non-perturbed) model.

    Under ``CONSTRAINT_HANDLING="feasibility_weighted"`` this becomes the
    standard constrained qNEHVI: the model carries objective + slack outputs
    and BoTorch's smoothed feasibility indicator weighs the improvement
    (``eta = FEAS_TAU`` on scale-normalised slacks)."""
    from .feasibility import botorch_constraint_kwargs

    return _qNEHVI(
        model=model,
        ref_point=ctx.ref_point.tolist(),
        X_baseline=X_baseline,
        prune_baseline=True,
        sampler=make_sampler(cfg, seed),
        **botorch_constraint_kwargs(ctx, cfg),
    )


def get_expectation_nehvi(model, X_baseline: torch.Tensor,
                          ctx: ProblemContext, cfg: Config, seed: int):
    """qLogNEHVI on the input-noise expectation (Bayes-risk) objective."""
    objective = MultiOutputExpectation(n_w=cfg.N_W_MODEL)
    return _qNEHVI(
        model=model,
        ref_point=ctx.ref_point.tolist(),
        X_baseline=X_baseline,
        objective=objective,
        prune_baseline=True,
        sampler=make_sampler(cfg, seed),
    )


def get_ivar_nehvi(model, X_baseline: torch.Tensor, ctx: ProblemContext,
                   cfg: Config, seed: int):
    """qLogNEHVI on component-wise (independent) VaR.

    Literature reference baseline (Daulton et al., 2022 use IndependentVaR
    as a comparator risk measure).  Component-wise VaR ignores the joint
    co-occurrence of objective outcomes, so this baseline instantiates the
    non-jointness pathology that the paper analyses.
    """
    objective = IndependentVaR(alpha=ctx.alpha, n_w=cfg.N_W_MODEL)
    return _qNEHVI(
        model=model,
        ref_point=ctx.ref_point.tolist(),
        X_baseline=X_baseline,
        objective=objective,
        prune_baseline=True,
        sampler=make_sampler(cfg, seed),
    )


def get_mvar_nehvi(model, X_baseline: torch.Tensor, ctx: ProblemContext,
                   cfg: Config, seed: int):
    """qLogNEHVI on the expected MVaR point (tractable MVaR variant).

    Uses BoTorch's ``MVaR`` multi-output risk measure with
    ``expectation=True`` (the mean of the MVaR set), giving a tractable
    in-package counterpart to the exact set-valued MVaR-NEHVI of Daulton et
    al. (2022); the exact RFF-based variant runs via the authors' released
    robust_mobo code.
    """
    objective = MVaR(alpha=ctx.alpha, n_w=cfg.N_W_MODEL, expectation=True)
    return _qNEHVI(
        model=model,
        ref_point=ctx.ref_point.tolist(),
        X_baseline=X_baseline,
        objective=objective,
        prune_baseline=True,
        sampler=make_sampler(cfg, seed),
    )


def get_worstcase_nehvi(model, X_baseline: torch.Tensor,
                        ctx: ProblemContext, cfg: Config, seed: int):
    """qLogNEHVI on the multi-output worst case over perturbations.

    A conservative robust reference in the spirit of worst-case /
    bounding-box robust MOBO.
    """
    objective = MultiOutputWorstCase(n_w=cfg.N_W_MODEL)
    return _qNEHVI(
        model=model,
        ref_point=ctx.ref_point.tolist(),
        X_baseline=X_baseline,
        objective=objective,
        prune_baseline=True,
        sampler=make_sampler(cfg, seed),
    )


def random_candidate(ctx: ProblemContext, cfg: Config, seed: int,
                     q: int = 1) -> torch.Tensor:
    """``q`` scrambled-Sobol quasi-random designs in normalised coordinates
    (``q x d``)."""
    return draw_sobol_samples(
        bounds=ctx.standard_bounds, n=q, q=1, seed=seed
    ).squeeze(-2).to(**ctx.tkwargs)


# ----------------------------------------------------------------------
# Additional literature comparators (native implementations of the
# remaining computable robust_mobo methods).
# ----------------------------------------------------------------------

def _mars_objective(model, X_baseline: torch.Tensor, ctx: ProblemContext,
                    cfg: Config, seed: int) -> MARS:
    directions = sobol_dirichlet_stick_breaking(
        n=1, m=ctx.M, simplex_eps=cfg.SIMPLEX_EPS, seed=seed,
        dtype=X_baseline.dtype, device=X_baseline.device,
    )
    mars = MARS(
        alpha=ctx.alpha,
        n_w=cfg.N_W_MODEL,
        chebyshev_weights=directions.squeeze(0),
        ref_point=ctx.ref_point,
    )
    mars.set_baseline_Y(model=model, X_baseline=X_baseline)
    return mars


def get_mars_ucb(model, X_baseline: torch.Tensor, ctx: ProblemContext,
                 cfg: Config, seed: int):
    """MARS-UCB: qUpperConfidenceBound of the VaR-of-Chebyshev objective
    (Daulton et al., 2022, UCB variant), sharing the MARS scalarisation."""
    from botorch.acquisition.monte_carlo import qUpperConfidenceBound

    return qUpperConfidenceBound(
        model=model,
        beta=float(getattr(cfg, "MARS_UCB_BETA", 2.0)),
        objective=_mars_objective(model, X_baseline, ctx, cfg, seed),
        sampler=make_sampler(cfg, seed),
    )


def get_mars_ts(model, X_baseline: torch.Tensor, ctx: ProblemContext,
                cfg: Config, seed: int):
    """MARS-TS: Thompson-style maximisation of a single fixed posterior draw
    of the MARS objective (one quasi-Monte Carlo base sample, seeded per
    iteration, so the acquisition is a deterministic sample path)."""
    from botorch.acquisition.monte_carlo import qSimpleRegret

    ts_sampler = SobolQMCNormalSampler(sample_shape=torch.Size([1]), seed=seed)
    return qSimpleRegret(
        model=model,
        objective=_mars_objective(model, X_baseline, ctx, cfg, seed),
        sampler=ts_sampler,
    )


def get_qnparego_nominal(model, X_baseline: torch.Tensor, ctx: ProblemContext,
                         cfg: Config, seed: int):
    """qLogNParEGO (Daulton et al., 2021) on the nominal (noise-blind) model
    with a seeded Sobol--Dirichlet Chebyshev weight per iteration."""
    from botorch.acquisition.multi_objective.parego import qLogNParEGO

    weights = sobol_dirichlet_stick_breaking(
        n=1, m=ctx.M, simplex_eps=cfg.SIMPLEX_EPS, seed=seed,
        dtype=X_baseline.dtype, device=X_baseline.device,
    ).squeeze(0)
    from .feasibility import botorch_constraint_kwargs

    return qLogNParEGO(
        model=model,
        X_baseline=X_baseline,
        scalarization_weights=weights,
        prune_baseline=True,
        sampler=make_sampler(cfg, seed),
        **botorch_constraint_kwargs(ctx, cfg),
    )


def get_exp_qnparego(model, X_baseline: torch.Tensor, ctx: ProblemContext,
                     cfg: Config, seed: int):
    """Exp-qNParEGO: qLogNParEGO on the input-noise expectation objective
    (the Bayes-risk counterpart, RMOBO-IU style)."""
    from botorch.acquisition.multi_objective.parego import qLogNParEGO

    weights = sobol_dirichlet_stick_breaking(
        n=1, m=ctx.M, simplex_eps=cfg.SIMPLEX_EPS, seed=seed,
        dtype=X_baseline.dtype, device=X_baseline.device,
    ).squeeze(0)
    return qLogNParEGO(
        model=model,
        X_baseline=X_baseline,
        scalarization_weights=weights,
        objective=MultiOutputExpectation(n_w=cfg.N_W_MODEL),
        prune_baseline=True,
        sampler=make_sampler(cfg, seed),
    )
