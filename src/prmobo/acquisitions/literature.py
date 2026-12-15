"""Methods from the literature, re-implemented in this package's machinery.

Each method here runs on the same surrogate machinery, initial designs,
optimiser and evaluation as every other method in the package, written from
its published description. Public code exists for four of the methods
re-implemented or stood for here (sParEGO in the Liger software, the R code of
Inatsu et al., the notebooks of Zhou et al., the RAMBOAU repository); it is not
used, because each runs on its own surrogates, noise model and benchmarks. Every difference from the published method is named below
and in the supplement's coverage table. ``sparego``, ``rmobo_iu`` and
``bbox_inatsu`` are the forms that ran in the third campaign; each departs
from the published method in a way the reference review of v2.9.7 found
material, so v2.9.7 adds the published rule beside it (``sparego_norm``,
``rmobo_iu_al``, ``bbox_inatsu_mm``) and the paper calls the campaign forms
variants.

* ``sparego`` (variant after Duro et al., 2019): one random Sobol-Dirichlet
  weight per iteration; the robust value of an observed design is the lower
  ``alpha``-quantile of the scalarised outcome over ``SPAREGO_NEIGHBOURS``
  draws of the known noise law, read from the nominal surrogate's posterior
  mean; a single-output Gaussian process is fitted to those values and log
  expected improvement is maximised. Departures: the scalarisation is
  ``min_m w_m (y_m - r_m)`` on the raw outcome scale, clamped at zero
  (``hv_scalarize(kind="chebyshev")``), where sParEGO normalises every
  objective by the estimated ideal and nadir and minimises the weighted
  Tchebycheff distance to the ideal; with objectives on different scales the
  smallest-scale objective binds almost everywhere. sParEGO assumes no noise
  law: it fits a normal law to the distance-weighted fitness of neighbouring
  observations, takes its c-th percentile, and evaluates a perturbed
  companion of every new design to keep the neighbourhoods populated; here
  the known law replaces both. Its weight lattice, density-based variance
  and ACROMUSE search are replaced by a random weight, the GP variance and
  the shared optimiser.
* ``sparego_norm`` (v2.9.7, after Duro et al., 2019): as ``sparego`` with
  sParEGO's own scalarisation: objectives normalised by the ideal and nadir
  of the posterior means at the observed designs (their Eq. 5), the weighted
  Tchebycheff distance to the ideal ``max_m w_m z~_m`` minimised (Eq. 7),
  weights ``w`` proportional to ``1 / (d + eps)`` (Eq. 8) for direction
  vectors ``d`` of a simplex lattice of ``SPAREGO_DIRECTIONS`` points,
  traversed in an order reshuffled after every pass (Eq. 6, Algorithm 1).
  The robust value is the worse-side percentile at level ``alpha``, their
  c-th percentile with ``c = alpha``. The known noise law still replaces the
  neighbourhood fit and the companion evaluation.
* ``rmobo_iu`` (variant after Qing et al., 2023): the Bayes-risk
  (expectation) objective on the input-perturbation surrogate under noisy
  expected hypervolume improvement (their first stage, with the front
  sampled from the posterior rather than taken at the posterior mean),
  alternated every other iteration with uncertainty sampling on the
  posterior variance of the perturbation mean, averaged over objectives.
  RMOBO-IU's own second stage is conditional and local: it runs only when
  the proposal lies on the boundary or on an evaluated design, and moves it
  to the nearby point that most reduces the Bayes-risk variance there (their
  Sec. 3.3.2, Eq. 14). The variant spends half the budget on global
  uncertainty sampling instead.
* ``rmobo_iu_al`` (v2.9.7, Qing et al., 2023): the first stage as above;
  then, when the proposal ``x*`` lies within ``RMOBO_EPS`` of an evaluated
  design or of the boundary, ``x*`` is replaced by the maximiser of
  ``1/2 sum_m log V_Jm(x*|D) / V_Jm(x*|D, x)`` over ``RMOBO_AL_POINTS`` Sobol
  points of the box ``[x* - Dx, x* + Dx]`` cut to the design space, where
  ``V_Jm(x*|D, x)`` is the Bayes-risk variance at ``x*`` after an
  observation at ``x`` (hyperparameters fixed, in closed form) and ``Dx`` is
  the distance from the mean to the ``RMOBO_DELTA_QUANTILE`` quantile of
  each noise coordinate (the bound, for a uniform law). The paper lets ``x``
  leave the design space; here the box is cut to it, because evaluations
  are of the clamped design. ``RMOBO_EPS`` is ours (the paper leaves it
  open).
* ``ergo_mv`` (after Wauters, 2022): the perturbation mean and standard
  deviation of each objective as ``2M`` objectives, under a random Chebyshev
  weight on the ``2M``-simplex and log noisy expected improvement. ERGO
  minimises the mean and the variance of one objective, with moments from a
  second-order Taylor expansion of the posterior mean, under a Euclidean
  expected improvement. Here the moments are Monte Carlo moments on the
  input-perturbation surrogate, the deviation replaces the variance (the
  Pareto set is the same, but a Chebyshev weight then targets other
  trade-offs), and the scalarised improvement replaces the Euclidean one,
  which is defined for two objectives.
* ``mv_parego`` (represented by, after Zhou et al., 2026): the per-objective
  score ``mean_m - kappa * std_m`` under a random Chebyshev weight and log
  noisy expected improvement. Zhou et al. score each objective by
  ``CVaR_theta + alpha ln(1 + sigma)``, combine the scores by expected
  hypervolume improvement, evaluate a second, exploration design every
  iteration, and filter the final designs by a spread bound; the score, the
  combination and the exploration step are replaced, and the filter is
  omitted.
* ``bbox_inatsu`` (variant after Inatsu et al., 2024): boxes of the
  per-objective lower ``alpha``-quantile over the ``n_w`` perturbations,
  between its ``BBOX_CREDIBLE`` and ``1 - BBOX_CREDIBLE`` posterior
  quantiles; designs whose box is dominated by the lower corner of a
  reference design are penalised and the largest box volume among the rest
  is chosen. Inatsu et al. choose the design whose upper corner is farthest,
  in the ``L_inf`` sense, from the region dominated by the lower corners of
  the pessimistic front (their Lemma 3.1), argue against size-based rules
  such as the box volume, and build their boxes from the credible band
  ``mu -/+ beta^{1/2} sigma``, which carries their high-probability guarantee.
* ``bbox_inatsu_mm`` (v2.9.7, Inatsu et al., 2024): their rule. The box of a
  design is the value at risk of the band edges ``mu -/+ BBOX_BETA_SQRT *
  sigma`` over its ``n_w`` perturbed copies (their decomposition form); the
  acquisition is ``max(0, min_i max_m (u_m(x) - l^(i)_m) / s_m)``, the
  ``L_inf`` distance from the upper corner to the region dominated by the
  lower corners ``l^(i)`` of the pessimistic front over ``BBOX_CANDIDATES``
  Sobol points and the evaluated designs, on objectives scaled by the range
  ``s`` of the boxes (the distance depends on units; the paper does not
  scale). Departures shared with the rest of the study: evaluation at the
  nominal design rather than at the environmental value of largest
  posterior deviation, a fixed budget rather than their stopping rule, and
  the evaluated designs scored rather than the pessimistic Pareto set. SABBa
  (Rivier and Congedo, 2022) shares only boxed dominance with these methods
  and is represented by them.
* ``ergo2_ehvi`` (Wauters, 2024, ERGO-II): the perturbation mean and the
  perturbation *variance* of each objective as ``2M`` objectives (mean
  maximised, variance minimised), under noisy expected hypervolume
  improvement over the mean-variance front, as in the paper (its Eqs. 1, 11
  and 20). Departures: Monte Carlo moments on the input-perturbation
  surrogate (``N_W_MODEL`` draws) instead of the paper's second-order Taylor
  propagation through the Gaussian process; the reference front sampled
  from the posterior (qNEHVI's baseline) instead of taken at the posterior
  mean; the reference point is the problem's for the means and ``-1.5``
  times the largest posterior-mean perturbation variance among the observed
  designs for the variances, where the paper takes the worst value plus a
  margin in each coordinate; no activation factor (their Eq. 12; under
  qNEHVI a re-proposed design already has no improvement). Beyond four
  outcomes (M >= 3) the box decomposition is approximate
  (``ERGO2_EHVI_ALPHA``); it does not support feasibility weighting, like
  the other NEHVI forms on the perturbation surrogate. The "safe" factor for
  failed evaluations and the two-step choice of stochastic parameters do not
  apply (no failed evaluations; the noise is on the design variables).
* ``ergo2_mv`` (our construction, v2.8; mislabelled "ERGO-II" up to v2.9.4):
  the shared-draw moment NEHVI: qNEHVI on the perturbation mean plus a
  standard normal multiple of the perturbation standard deviation, with ONE
  multiple per Monte Carlo sample shared by every design, so the sample is a
  common shock in outcome space. It is a common-shock Gaussian outcome model
  built from the perturbation mean and spread; it does not penalise the
  spread (an improvement criterion rewards a spread difference to the
  incumbent of either sign), so it is not ERGO-II, whose front is over mean
  and variance jointly. The registry name is kept so that the stage-3
  results stay addressable.
* ``ergo2_mv_scalar`` and ``ergo2_mv_tail`` (v2.9.8): the same model with one
  scalar multiple for every objective (a comonotone one-factor shock), drawn
  from the whole standard normal law or from its lower ``1 - alpha`` tail. Under
  the model the tail form's Monte Carlo average is the lower-tail CVaR of the
  realized-front hypervolume improvement (supplement, comonotone theorem), so
  it is a risk-averse, realized-outcome version of the campaign's form at the
  same cost.
"""

from __future__ import annotations

import itertools
import math
import warnings

import torch
from botorch.acquisition.acquisition import AcquisitionFunction
from botorch.acquisition.logei import qLogExpectedImprovement, qLogNoisyExpectedImprovement
from botorch.utils.sampling import draw_sobol_samples
from botorch.acquisition.multi_objective.multi_output_risk_measures import (
    MultiOutputExpectation,
    MultiOutputRiskMeasureMCObjective,
)
from botorch.acquisition.risk_measures import RiskMeasureMCObjective
from botorch.models import SingleTaskGP
from botorch.models.transforms.outcome import Standardize
from botorch.utils.multi_objective.pareto import is_non_dominated
from gpytorch.mlls import ExactMarginalLogLikelihood
from botorch.fit import fit_gpytorch_mll

from ..config import Config
from ..hv.scalarization import hv_scalarize, lower_quantile_index
from ..problems import ProblemContext
from ..utils.sampling import sobol_dirichlet_stick_breaking
from .baselines import _qNEHVI, make_sampler, nehvi_alpha_kwargs
from .path_ehvi import _joint_perturbations


# ---------------------------------------------------------------------------
# sParEGO
# ---------------------------------------------------------------------------

def get_sparego(model, X_baseline: torch.Tensor, ctx: ProblemContext, cfg: Config,
                seed: int) -> AcquisitionFunction:
    """Log expected improvement of a GP fitted to neighbourhood robust scalars."""
    w = sobol_dirichlet_stick_breaking(n=1, m=int(ctx.M), simplex_eps=cfg.SIMPLEX_EPS, seed=seed,
                                       dtype=X_baseline.dtype, device=X_baseline.device)
    ref = ctx.ref_point.to(X_baseline)
    K = int(cfg.SPAREGO_NEIGHBOURS)
    with torch.no_grad():
        xi = _joint_perturbations(ctx, X_baseline, K, seed + 17)             # K x t x d
        Xp = (X_baseline.unsqueeze(0) + xi).clamp(0.0, 1.0)                   # K x t x d
        mean = model.posterior(Xp.reshape(-1, Xp.shape[-1])).mean            # (K t) x m
        Y = mean[..., : int(ctx.M)].reshape(K, X_baseline.shape[0], int(ctx.M))
        s = hv_scalarize(Y, ref, w, kind="chebyshev")[..., 0]                 # K x t
        idx = lower_quantile_index(K, float(ctx.alpha))
        robust = torch.sort(s, dim=0).values[idx]                             # t
    gp = SingleTaskGP(X_baseline, robust.unsqueeze(-1), outcome_transform=Standardize(m=1))
    fit_gpytorch_mll(ExactMarginalLogLikelihood(gp.likelihood, gp))
    return qLogExpectedImprovement(model=gp, best_f=robust.max(), sampler=make_sampler(cfg, seed))


def simplex_lattice(m: int, h: int) -> torch.Tensor:
    """The simplex-lattice design (Duro et al., 2019, Eq. 6): every vector with entries in
    ``{0, 1/h, ..., 1}`` that sum to one, as rows of a ``C(h + m - 1, m - 1) x m`` tensor."""
    rows = []
    for bars in itertools.combinations(range(h + m - 1), m - 1):
        parts, prev = [], -1
        for b in bars:
            parts.append(b - prev - 1)
            prev = b
        parts.append(h + m - 2 - prev)
        rows.append([p / h for p in parts])
    return torch.tensor(rows, dtype=torch.double)


def sparego_direction(m: int, n_directions: int, step: int) -> torch.Tensor:
    """Direction vector of iteration ``step``: the smallest lattice with at least ``n_directions``
    points (ten points for two, three and four objectives), traversed in an order reshuffled
    after every full pass (their Algorithm 1, lines 5-6). The shuffles are fixed by the pass
    number, so a run is reproducible and every run sees each direction once per pass."""
    h = 1
    while math.comb(h + m - 1, m - 1) < int(n_directions):
        h += 1
    D = simplex_lattice(int(m), h)
    epoch, pos = divmod(max(int(step), 0), int(D.shape[0]))
    perm = torch.randperm(int(D.shape[0]), generator=torch.Generator().manual_seed(1_000 + epoch))
    return D[perm[pos]]


def sparego_weights(d: torch.Tensor, eps: float) -> torch.Tensor:
    """Their Eq. 8: ``w_i = t_i / sum_j t_j`` with ``t_i = 1 / (d_i + eps)``."""
    t = 1.0 / (d + float(eps))
    return t / t.sum()


def get_sparego_norm(model, X_baseline: torch.Tensor, ctx: ProblemContext, cfg: Config,
                     seed: int) -> AcquisitionFunction:
    """sParEGO's normalised Tchebycheff scalarisation, robust value and log EI (v2.9.7)."""
    M, K = int(ctx.M), int(cfg.SPAREGO_NEIGHBOURS)
    t, d = int(X_baseline.shape[0]), int(X_baseline.shape[-1])
    step = t - int(cfg.N_INITIAL_POINTS)
    w = sparego_weights(sparego_direction(M, int(cfg.SPAREGO_DIRECTIONS), step),
                        float(cfg.SPAREGO_WEIGHT_EPS)).to(X_baseline)
    with torch.no_grad():
        nominal = model.posterior(X_baseline).mean[..., :M]                   # t x M, close to the observations
        ideal, nadir = nominal.max(dim=0).values, nominal.min(dim=0).values  # estimated ideal and nadir
        span = (ideal - nadir).clamp_min(1e-12)
        xi = _joint_perturbations(ctx, X_baseline, K, seed + 17)             # K x t x d
        Xp = (X_baseline.unsqueeze(0) + xi).clamp(0.0, 1.0)                   # K x t x d
        Y = model.posterior(Xp.reshape(-1, d)).mean[..., :M].reshape(K, t, M)
        z = (ideal - Y) / span                                                # 0 at the ideal, 1 at the nadir
        fitness = -(w * z).max(dim=-1).values                                 # minus their Eq. 7: K x t
        idx = lower_quantile_index(K, float(ctx.alpha))
        robust = torch.sort(fitness, dim=0).values[idx]                       # worse-side percentile: t
    gp = SingleTaskGP(X_baseline, robust.unsqueeze(-1), outcome_transform=Standardize(m=1))
    fit_gpytorch_mll(ExactMarginalLogLikelihood(gp.likelihood, gp))
    return qLogExpectedImprovement(model=gp, best_f=robust.max(), sampler=make_sampler(cfg, seed))


# ---------------------------------------------------------------------------
# RMOBO-IU
# ---------------------------------------------------------------------------

class BayesRiskVariance(AcquisitionFunction):
    """Posterior variance of the perturbation-averaged outcome, averaged over objectives."""

    def __init__(self, model, n_w: int, sampler) -> None:
        super().__init__(model=model)
        self.n_w = int(n_w)
        self.sampler = sampler

    def forward(self, X: torch.Tensor) -> torch.Tensor:
        samples = self.sampler(self.model.posterior(X))                       # S x b x (q n_w) x m
        S, b = samples.shape[0], samples.shape[1]
        means = samples.reshape(S, b, -1, self.n_w, samples.shape[-1]).mean(dim=3)   # S x b x q x m
        return means.var(dim=0).mean(dim=(-1, -2))                             # b


def get_rmobo_iu(model, X_baseline: torch.Tensor, ctx: ProblemContext, cfg: Config,
                 seed: int) -> AcquisitionFunction:
    """The campaign variant: expectation-NEHVI proposal when the number of designs is even,
    global uncertainty sampling on the Bayes-risk variance when it is odd. Not RMOBO-IU's
    conditional local step (see ``get_rmobo_iu_al``)."""
    if int(X_baseline.shape[0]) % 2 == 1:
        return BayesRiskVariance(model, n_w=cfg.N_W_MODEL, sampler=make_sampler(cfg, seed))
    return _qNEHVI(model=model, ref_point=ctx.ref_point.tolist(), X_baseline=X_baseline,
                   objective=MultiOutputExpectation(n_w=cfg.N_W_MODEL), prune_baseline=True,
                   sampler=make_sampler(cfg, seed), **nehvi_alpha_kwargs(ctx, cfg))


class RMOBOIUAcquisition(AcquisitionFunction):
    """RMOBO-IU (Qing et al., 2023, v2.9.7): the first-stage Bayes-risk NEHVI, with the
    conditional local active-learning step of their Sec. 3.3.2 as ``relocate``.

    The loop maximises ``forward`` (the first stage) and then calls ``relocate`` on the
    maximiser ``x*``. When ``x*`` lies within ``RMOBO_EPS`` of an evaluated design or of the
    boundary, it returns the point of ``[x* - Dx, x* + Dx]`` (cut to the unit box) that
    maximises their Eq. 14, ``1/2 sum_m log V_Jm(x*|D) / V_Jm(x*|D, x)``; otherwise ``x*``.
    """

    def __init__(self, model, X_baseline: torch.Tensor, ctx: ProblemContext, cfg: Config,
                 seed: int) -> None:
        super().__init__(model=model)
        self.inner = _qNEHVI(model=model, ref_point=ctx.ref_point.tolist(), X_baseline=X_baseline,
                             objective=MultiOutputExpectation(n_w=cfg.N_W_MODEL), prune_baseline=True,
                             sampler=make_sampler(cfg, seed), **nehvi_alpha_kwargs(ctx, cfg))
        self.X_obs = X_baseline.detach()
        self.ctx, self.cfg, self.seed, self.M = ctx, cfg, int(seed), int(ctx.M)
        self.last_relocated = False

    def forward(self, X: torch.Tensor) -> torch.Tensor:
        return self.inner(X)

    # ------------------------------------------------------------------
    def triggered(self, x: torch.Tensor) -> bool:
        """Their Alg. 1, line 8: ``x*`` on the boundary or on an evaluated design."""
        eps = float(self.cfg.RMOBO_EPS)
        near_bound = bool((x < eps).any() or (x > 1.0 - eps).any())
        near_obs = bool(self.X_obs.numel() and
                        torch.cdist(x.view(1, -1), self.X_obs.to(x)).min() < eps)
        return near_bound or near_obs

    def half_width(self, x: torch.Tensor) -> torch.Tensor:
        """``Dx``: the distance from the mean to the ``RMOBO_DELTA_QUANTILE`` quantile of each noise
        coordinate at ``x`` (the bound of a uniform law), in normalised coordinates."""
        pert = self.ctx.get_perturbations(n_w=4096, seed=self.seed + 23)
        xi = (pert(x.view(1, -1))[0] if callable(pert) else pert).to(x)          # n x d
        centred = xi - xi.mean(dim=0)
        if str(dict(self.cfg.PERTURBATION_KWARGS).get("method", "")) == "uniform":
            return centred.abs().max(dim=0).values
        q = float(self.cfg.RMOBO_DELTA_QUANTILE)
        return torch.maximum(torch.quantile(centred, q, dim=0), -torch.quantile(centred, 1.0 - q, dim=0))

    def information_gain(self, x_star: torch.Tensor, C: torch.Tensor) -> torch.Tensor:
        """Their Eq. 14 at every row of ``C`` (``N x d``): ``1/2 sum_m -log(1 - rho_m^2)`` with
        ``rho_m`` the posterior correlation of the Bayes risk ``J_m(x*)`` (the mean over the
        surrogate's ``n_w`` perturbed copies of ``x*``) and an observation of ``f_m`` at the row
        (latent value plus the model's noise). Needs the independent surrogate (a model list)."""
        models = getattr(self.model, "models", None)
        if models is None:
            raise NotImplementedError("rmobo_iu_al needs the independent surrogate (a ModelListGP)")
        N = int(C.shape[0])
        total = torch.zeros(N, dtype=C.dtype, device=C.device)
        for sub in list(models)[: self.M]:
            tf = sub.input_transform
            pset = tf.perturbation_set
            P = (pset(x_star.view(1, -1))[0] if callable(pset) else pset).to(x_star)   # n_w x d
            Xs = x_star.view(1, -1) + P
            if getattr(tf, "bounds", None) is not None:
                Xs = torch.maximum(torch.minimum(Xs, tf.bounds[1].to(Xs)), tf.bounds[0].to(Xs))
            n_w = int(Xs.shape[0])
            Xj = torch.cat([Xs.unsqueeze(0).expand(N, -1, -1), C.unsqueeze(1)], dim=1)  # N x (n_w + 1) x d
            K = sub(Xj).covariance_matrix                                               # latent posterior, model space
            v_J = K[..., :n_w, :n_w].sum(dim=(-1, -2)) / n_w ** 2
            cov = K[..., :n_w, n_w].sum(dim=-1) / n_w
            noise = sub.likelihood.noise.mean().to(K)
            rho2 = cov.pow(2) / (v_J.clamp_min(1e-30) * (K[..., n_w, n_w] + noise))
            total = total - 0.5 * torch.log1p(-rho2.clamp(0.0, 1.0 - 1e-12))
        return total

    def relocate(self, x_star: torch.Tensor) -> torch.Tensor:
        x = x_star.detach().reshape(-1)
        self.last_relocated = False
        if not self.triggered(x):
            return x_star
        try:
            with torch.no_grad():
                delta = self.half_width(x)
                lo, hi = (x - delta).clamp(0.0, 1.0), (x + delta).clamp(0.0, 1.0)
                C = draw_sobol_samples(bounds=torch.stack([lo, hi]), n=int(self.cfg.RMOBO_AL_POINTS),
                                       q=1, seed=self.seed + 7).squeeze(1).to(x)
                C = torch.cat([C, x.view(1, -1)], dim=0)
                score = self.information_gain(x, C)
        except NotImplementedError as err:   # pragma: no cover - multi-output surrogates only
            warnings.warn(f"rmobo_iu_al: active-learning step skipped ({err})")
            return x_star
        self.last_relocated = True
        return C[int(torch.argmax(score))].view_as(x_star)


def get_rmobo_iu_al(model, X_baseline: torch.Tensor, ctx: ProblemContext, cfg: Config,
                    seed: int) -> RMOBOIUAcquisition:
    """RMOBO-IU with its own second stage: Bayes-risk NEHVI, then the conditional local step."""
    return RMOBOIUAcquisition(model, X_baseline, ctx, cfg, seed)


# ---------------------------------------------------------------------------
# The shared-draw moment NEHVI (ours; registry name ergo2_mv, see the module docstring)
# ---------------------------------------------------------------------------

class MeanVarianceObjective(MultiOutputRiskMeasureMCObjective):
    """Perturbation mean plus a standard normal multiple of the perturbation spread, the
    multiple shared across designs within a Monte Carlo sample (a common shock in outcome space).

    ``scalar=False`` (the campaign's form) draws one multiple per objective, shared by
    every design: an ``m``-factor model. ``scalar=True`` (v2.9.8) draws one multiple for
    every objective and every design, a scalar shock under which every outcome is
    coordinatewise nondecreasing in the shock (the spread is nonnegative): the
    comonotone model of the supplement's Theorem on the comonotone common shock.
    ``tail_alpha`` (v2.9.8, with ``scalar=True``) draws that multiple from the lower
    ``1 - alpha`` tail of the standard normal, ``Phi^{-1}(U (1 - alpha))``, so the
    Monte Carlo average of the hypervolume improvement is its lower-tail CVaR at level
    ``alpha`` under the model (part (ii) of that theorem): the improvement is monotone
    in the shock, and the CVaR of a monotone transform is its mean over the tail.
    """

    def __init__(self, n_w: int, seed: int, scalar: bool = False,
                 tail_alpha: float | None = None) -> None:
        super().__init__(n_w=n_w)
        self.seed = int(seed)
        self.scalar = bool(scalar)
        if tail_alpha is not None and not self.scalar:
            raise ValueError("the lower-tail multiple needs the scalar shock (scalar=True)")
        if tail_alpha is not None and not 0.0 < float(tail_alpha) < 1.0:
            raise ValueError(f"tail_alpha must lie in (0, 1); got {tail_alpha}")
        self.tail_alpha = None if tail_alpha is None else float(tail_alpha)
        self._eps: torch.Tensor | None = None

    def _multiples(self, S: int, m: int) -> torch.Tensor:
        """``S x m`` multiples: standard normal per objective, or one per sample
        (repeated over objectives), from the whole law or from its lower tail."""
        gen = torch.Generator(device="cpu").manual_seed(self.seed)
        if not self.scalar:
            return torch.randn(S, m, generator=gen, dtype=torch.double)           # one draw per sample and objective
        if self.tail_alpha is None:
            z = torch.randn(S, 1, generator=gen, dtype=torch.double)              # one draw per sample
        else:
            u = torch.rand(S, 1, generator=gen, dtype=torch.double)
            z = torch.special.ndtri(u * (1.0 - self.tail_alpha))                  # the lower (1 - alpha) tail
        return z.expand(S, m)

    def forward(self, samples: torch.Tensor, X: torch.Tensor | None = None) -> torch.Tensor:
        prepared = self._prepare_samples(samples)                              # S x ... x q x n_w x m
        mean, std = prepared.mean(dim=-2), prepared.std(dim=-2)                # S x ... x q x m
        S, m = int(mean.shape[0]), int(mean.shape[-1])
        if self._eps is None or self._eps.shape != (S, m):
            self._eps = self._multiples(S, m)
        eps = self._eps.to(mean).view(S, *([1] * (mean.ndim - 2)), m)          # broadcast over batch and q only
        return mean + eps * std


def get_ergo2_mv(model, X_baseline: torch.Tensor, ctx: ProblemContext, cfg: Config,
                 seed: int) -> AcquisitionFunction:
    """The shared-draw moment NEHVI (ours): qNEHVI on mean + eps * std with eps shared across designs."""
    return _qNEHVI(model=model, ref_point=ctx.ref_point.tolist(), X_baseline=X_baseline,
                   objective=MeanVarianceObjective(n_w=cfg.N_W_MODEL, seed=seed),
                   prune_baseline=True, sampler=make_sampler(cfg, seed), **nehvi_alpha_kwargs(ctx, cfg))


def get_ergo2_mv_scalar(model, X_baseline: torch.Tensor, ctx: ProblemContext, cfg: Config,
                        seed: int) -> AcquisitionFunction:
    """The shared-draw moment NEHVI with one scalar multiple for every objective (v2.9.8):
    the comonotone one-factor model, symmetric in the shock."""
    return _qNEHVI(model=model, ref_point=ctx.ref_point.tolist(), X_baseline=X_baseline,
                   objective=MeanVarianceObjective(n_w=cfg.N_W_MODEL, seed=seed, scalar=True),
                   prune_baseline=True, sampler=make_sampler(cfg, seed), **nehvi_alpha_kwargs(ctx, cfg))


def get_ergo2_mv_tail(model, X_baseline: torch.Tensor, ctx: ProblemContext, cfg: Config,
                      seed: int) -> AcquisitionFunction:
    """The lower-tail shared-draw moment NEHVI (v2.9.8): the scalar multiple from the lower
    ``1 - alpha`` tail, so the acquisition is the greedy step of the common-shock CVaR of
    the realized-front hypervolume under the comonotone one-factor model."""
    return _qNEHVI(model=model, ref_point=ctx.ref_point.tolist(), X_baseline=X_baseline,
                   objective=MeanVarianceObjective(n_w=cfg.N_W_MODEL, seed=seed, scalar=True,
                                                   tail_alpha=float(ctx.alpha)),
                   prune_baseline=True, sampler=make_sampler(cfg, seed), **nehvi_alpha_kwargs(ctx, cfg))


# ---------------------------------------------------------------------------
# ERGO-II (Wauters, 2024): hypervolume improvement over the mean-variance front
# ---------------------------------------------------------------------------

class MeanVarianceObjectives(MultiOutputRiskMeasureMCObjective):
    """The ``2M`` moment objectives of ERGO-II: the perturbation mean of each objective, then
    minus its perturbation variance, so that every output is maximised."""

    def __init__(self, n_w: int, M: int) -> None:
        super().__init__(n_w=n_w)
        self.M = int(M)

    def forward(self, samples: torch.Tensor, X: torch.Tensor | None = None) -> torch.Tensor:
        prepared = self._prepare_samples(samples)[..., : self.M]               # ... x q x n_w x M (constraint outputs dropped)
        mean, var = prepared.mean(dim=-2), prepared.var(dim=-2)                # ... x q x M
        return torch.cat([mean, -var], dim=-1)                                 # ... x q x 2M


def _baseline_variance(model, X_baseline: torch.Tensor, n_w: int, M: int) -> torch.Tensor:
    """Largest posterior-mean perturbation variance among the observed designs, per objective."""
    with torch.no_grad():
        mean = model.posterior(X_baseline).mean[..., :M]                        # (t n_w) x M
        return mean.reshape(-1, n_w, M).var(dim=1).max(dim=0).values


# BoTorch 0.18.1's fused log-EHVI kernel (botorch/csrc/logei_fused.cpp, used whenever it compiles)
# stops at eight outcomes (MAX_M = 8) with "subset_size or m too large" instead of falling back to
# its own pure-Python path. ERGO-II has 2M outcomes, so from M = 5 on (v2.10.0) it computes the same
# quantity on that path; up to M = 4 nothing changes. Since v2.11.0 nehvi_guards.py does the same
# for every NEHVI form with more than eight objectives (the nine- and ten-objective problems).
from .nehvi_guards import FUSED_MAX_OUTCOMES  # noqa: E402


if hasattr(_qNEHVI, "_compute_log_qehvi"):
    class _PythonPathQNEHVI(_qNEHVI):
        """qLogNEHVI on BoTorch's pure-Python path (the fused kernel switched off for its calls)."""

        def _compute_log_qehvi(self, samples, X=None):
            from botorch.acquisition.multi_objective import logei as _logei
            saved = getattr(_logei, "_C", None)
            _logei._C = None
            try:
                return super()._compute_log_qehvi(samples=samples, X=X)
            finally:
                _logei._C = saved
else:  # pragma: no cover - BoTorch without the log form
    _PythonPathQNEHVI = _qNEHVI


def get_ergo2_ehvi(model, X_baseline: torch.Tensor, ctx: ProblemContext, cfg: Config,
                   seed: int) -> AcquisitionFunction:
    """ERGO-II: noisy expected hypervolume improvement over the ``2M`` mean-variance objectives."""
    M, n_w = int(ctx.M), int(cfg.N_W_MODEL)
    ref = ctx.ref_point.to(X_baseline)
    v_max = 1.5 * _baseline_variance(model, X_baseline, n_w, M) + 1e-9
    ref2 = torch.cat([ref, -v_max.to(ref)])                                    # 2M reference point
    alpha = float(cfg.ERGO2_EHVI_ALPHA) if 2 * M > 4 else 0.0                  # approximate partitioning beyond four outcomes
    cls = _PythonPathQNEHVI if 2 * M > FUSED_MAX_OUTCOMES else _qNEHVI
    return cls(model=model, ref_point=ref2.tolist(), X_baseline=X_baseline,
               objective=MeanVarianceObjectives(n_w=n_w, M=M), prune_baseline=True,
               alpha=alpha, sampler=make_sampler(cfg, seed))


# ---------------------------------------------------------------------------
# ERGO and the variance-penalised scalarisation (v2.8)
# ---------------------------------------------------------------------------

class MeanDeviationScalarisation(RiskMeasureMCObjective):
    """Chebyshev scalarisation of the perturbation mean and standard deviation.

    ``mode="separate"`` (ERGO): the ``2M`` objectives ``(mean_m, -std_m)`` with a
    weight on the ``2M``-simplex; ``mode="penalised"`` (variance-penalised
    scalarisation): the ``M`` objectives ``mean_m - kappa * std_m``.
    """

    def __init__(self, n_w: int, weight: torch.Tensor, ref: torch.Tensor, mode: str,
                 M: int, kappa: float = 1.0) -> None:
        # The single-output risk-measure base is what BoTorch's noisy EI checks for a
        # one-to-many (input-perturbation) objective; the reshaping is done here.
        super().__init__(n_w=n_w)
        self.weight, self.ref, self.mode, self.M, self.kappa = weight, ref, mode, int(M), float(kappa)

    def forward(self, samples: torch.Tensor, X: torch.Tensor | None = None) -> torch.Tensor:
        Y = samples[..., : self.M]                                              # drop constraint outputs
        prepared = Y.view(*Y.shape[:-2], -1, self.n_w, self.M)                  # ... x q x n_w x M
        mean, std = prepared.mean(dim=-2), prepared.std(dim=-2)                 # ... x q x m
        Z = mean - self.kappa * std if self.mode == "penalised" else torch.cat([mean, -std], dim=-1)
        return ((Z - self.ref.to(Z)) * self.weight.to(Z)).min(dim=-1).values   # ... x q


def _baseline_spread(model, X_baseline: torch.Tensor, n_w: int, M: int) -> torch.Tensor:
    """Largest perturbation standard deviation of the posterior mean over the observed designs."""
    with torch.no_grad():
        mean = model.posterior(X_baseline).mean[..., :M]                        # (t n_w) x M
        return mean.reshape(-1, n_w, M).std(dim=1).max(dim=0).values


def _mean_deviation_acq(model, X_baseline, ctx, cfg, seed, mode):
    M, n_w = int(ctx.M), int(cfg.N_W_MODEL)
    ref = ctx.ref_point.to(X_baseline)
    if mode == "separate":
        s_max = 1.5 * _baseline_spread(model, X_baseline, n_w, M) + 1e-9
        ref = torch.cat([ref, -s_max.to(ref)])                                  # 2M reference
    w = sobol_dirichlet_stick_breaking(n=1, m=int(ref.numel()), simplex_eps=cfg.SIMPLEX_EPS,
                                       seed=seed, dtype=X_baseline.dtype, device=X_baseline.device)[0]
    objective = MeanDeviationScalarisation(n_w=n_w, weight=w, ref=ref, mode=mode, M=M, kappa=cfg.MV_KAPPA)
    return qLogNoisyExpectedImprovement(model=model, X_baseline=X_baseline, objective=objective,
                                        prune_baseline=True, sampler=make_sampler(cfg, seed))


def get_ergo_mv(model, X_baseline, ctx, cfg, seed):
    """After ERGO (Wauters, 2022): perturbation mean and standard deviation (ERGO: mean and
    variance) as separate objectives, random Chebyshev scalarisation."""
    return _mean_deviation_acq(model, X_baseline, ctx, cfg, seed, mode="separate")


def get_mv_parego(model, X_baseline, ctx, cfg, seed):
    """Mean-minus-deviation scalarisation standing for Zhou et al. (2026); see the module docstring."""
    return _mean_deviation_acq(model, X_baseline, ctx, cfg, seed, mode="penalised")


# ---------------------------------------------------------------------------
# Bounding boxes of per-design risk measures (Inatsu et al., 2024; SABBa lineage)
# ---------------------------------------------------------------------------

class BoundingBoxAcquisition(AcquisitionFunction):
    """Uncertainty sampling among designs whose risk box is not dominated (the campaign
    variant; the published rule is ``InatsuMaximinAcquisition``).

    The risk measure of a design is its per-objective lower ``alpha``-quantile
    over the ``n_w`` perturbations. Its box is the ``BBOX_CREDIBLE`` and
    ``1 - BBOX_CREDIBLE`` posterior quantiles of that vector. A design is
    discarded when some reference design's lower corner dominates its upper
    corner; among the rest the acquisition prefers the largest box volume.
    """

    def __init__(self, model, X_baseline: torch.Tensor, ctx: ProblemContext, cfg: Config,
                 seed: int) -> None:
        super().__init__(model=model)
        self.M, self.n_w, self.alpha = int(ctx.M), int(cfg.N_W_MODEL), float(ctx.alpha)
        self.beta = float(cfg.BBOX_CREDIBLE)
        self.sampler = make_sampler(cfg, seed)
        d = int(X_baseline.shape[-1])
        bounds = torch.stack([torch.zeros(d), torch.ones(d)]).to(X_baseline)
        C = draw_sobol_samples(bounds=bounds, n=int(cfg.BBOX_CANDIDATES), q=1, seed=seed).squeeze(1)
        C = torch.cat([C, X_baseline.detach()], dim=0)
        with torch.no_grad():
            self.ref_lower = torch.cat([self._boxes(C[i:i + 64].unsqueeze(-2))[0]
                                        for i in range(0, C.shape[0], 64)], dim=0)   # N x M

    def _boxes(self, X: torch.Tensor):
        samples = self.sampler(self.model.posterior(X))[..., : self.M]          # S x b x n_w x M
        risk = torch.sort(samples, dim=-2).values[..., lower_quantile_index(self.n_w, self.alpha), :]
        lo = torch.quantile(risk, self.beta, dim=0)                              # b x M
        hi = torch.quantile(risk, 1.0 - self.beta, dim=0)
        return lo, hi

    def forward(self, X: torch.Tensor) -> torch.Tensor:
        lo, hi = self._boxes(X)
        volume = (hi - lo).clamp_min(1e-12).log().sum(dim=-1)                   # b
        dominated = (self.ref_lower.unsqueeze(0) >= hi.unsqueeze(1)).all(dim=-1).any(dim=-1)
        return torch.where(dominated, volume - 1.0e3, volume)


def get_bbox_inatsu(model, X_baseline, ctx, cfg, seed) -> BoundingBoxAcquisition:
    return BoundingBoxAcquisition(model, X_baseline, ctx, cfg, seed)


class InatsuMaximinAcquisition(AcquisitionFunction):
    """Inatsu et al. (2024, v2.9.7): credible-band boxes of the per-objective value at risk and
    the maximin ``L_inf`` distance of their Lemma 3.1.

    The lower and upper corners of a design's box are the lower ``alpha``-quantiles over its
    ``n_w`` perturbed copies of ``mu - b sigma`` and ``mu + b sigma`` (``b = BBOX_BETA_SQRT``), the
    decomposition form of their box for the value at risk. The pessimistic front is the set of
    non-dominated lower corners over ``BBOX_CANDIDATES`` Sobol points and the evaluated designs;
    the acquisition is the ``L_inf`` distance from the candidate's upper corner to the region that
    front dominates, ``max(0, min_i max_m (u_m - l^(i)_m) / s_m)``, with ``s`` the per-objective
    range of the reference boxes.
    """

    def __init__(self, model, X_baseline: torch.Tensor, ctx: ProblemContext, cfg: Config,
                 seed: int) -> None:
        super().__init__(model=model)
        self.M, self.alpha, self.b = int(ctx.M), float(ctx.alpha), float(cfg.BBOX_BETA_SQRT)
        d = int(X_baseline.shape[-1])
        bounds = torch.stack([torch.zeros(d), torch.ones(d)]).to(X_baseline)
        C = draw_sobol_samples(bounds=bounds, n=int(cfg.BBOX_CANDIDATES), q=1, seed=seed).squeeze(1)
        C = torch.cat([C.to(X_baseline), X_baseline.detach()], dim=0)
        with torch.no_grad():
            boxes = [self._boxes(C[i:i + 64].unsqueeze(-2)) for i in range(0, C.shape[0], 64)]
            lcb = torch.cat([b[0] for b in boxes], dim=0)                              # N x M
            ucb = torch.cat([b[1] for b in boxes], dim=0)
        self.pessimistic = lcb[is_non_dominated(lcb)]                                  # P x M
        self.scale = (ucb.max(dim=0).values - lcb.min(dim=0).values).clamp_min(1e-12)  # M

    def _boxes(self, X: torch.Tensor):
        post = self.model.posterior(X)                                                 # b x (1 n_w) x m
        mu = post.mean[..., : self.M]
        sd = post.variance[..., : self.M].clamp_min(0.0).sqrt()
        k = lower_quantile_index(int(mu.shape[-2]), self.alpha)
        lower = torch.sort(mu - self.b * sd, dim=-2).values[..., k, :]                  # b x M
        upper = torch.sort(mu + self.b * sd, dim=-2).values[..., k, :]
        return lower, upper

    def forward(self, X: torch.Tensor) -> torch.Tensor:
        _, upper = self._boxes(X)                                                      # b x M
        gap = (upper.unsqueeze(-2) - self.pessimistic.to(upper)) / self.scale.to(upper)  # b x P x M
        return gap.amax(dim=-1).amin(dim=-1).clamp_min(0.0)                           # b


def get_bbox_inatsu_mm(model, X_baseline, ctx, cfg, seed) -> InatsuMaximinAcquisition:
    return InatsuMaximinAcquisition(model, X_baseline, ctx, cfg, seed)
