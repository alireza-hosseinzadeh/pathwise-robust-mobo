"""MARS-UCB and MARS-TS as in the released code of Daulton et al. (2022) (v2.9.7).

The campaign's ``mars_ucb`` and ``mars_ts`` (``baselines.py``) are built on BoTorch's
``MARS`` objective and depart from the released code of the MARS paper
(``robust_mobo``) in their defining step:

* ``mars_ucb`` is BoTorch's ``qUpperConfidenceBound`` (fixed ``beta = 2``) of the
  value at risk of the Chebyshev scalarisation: the UCB of the VaR. The released
  ``ChVUCB`` takes the value at risk, over the ``n_w`` perturbed copies, of the
  Chebyshev scalarisation of the per-objective upper confidence bounds
  ``mu + beta_t sigma``, with ``beta_t = sqrt(2 log(t^2 pi^2 / 0.6))``: the VaR of
  the UCBs.
* ``mars_ts`` is ``qSimpleRegret`` on one fixed quasi-Monte Carlo base sample of the
  joint posterior at the candidate's perturbed copies: a deterministic function of
  the design, but not one posterior sample path (two designs see draws that are
  not jointly consistent). The released TS maximises the MARS objective on one
  random-Fourier-feature sample path.

This module adds the released forms under their own names:

* ``mars_ucb_chv``: ``ChVUCB``. The Chebyshev weight follows the law of ``mars``
  (one Sobol-Dirichlet weight per iteration). The scalarisation is
  ``min_i w_i (u_i - lo_i) / (hi_i - lo_i)``, with ``lo`` and ``hi`` the smallest and
  largest observed outcomes: BoTorch's ``get_chebyshev_scalarization`` with
  ``alpha = 0`` as it stood when the code was released (botorch 0.6, the form its
  test checks). The current helper returns ``-max_i w_i (hi_i - u_i) / (hi_i - lo_i)``,
  the weighted distance to the observed best, which sends a weight to another part
  of the front, so it is not used here. The released code takes ``lo`` and ``hi``
  from the models' training targets, which BoTorch stores standardised, while it
  applies them to upper confidence bounds on the original scale; here both are on
  the original scale.
* ``mars_ts_path``: the MARS objective (BoTorch's ``MARS``, its baseline the MVaR
  of the path's values at the evaluated designs' perturbed copies) on ONE posterior
  sample path by pathwise conditioning, the substitution for random Fourier
  features that Daulton et al. name themselves and that the single-path family of
  this package uses (``single_path.py``). One fixed set of ``n_w`` perturbations
  serves every design, the evaluated ones and the candidate, as the
  input-perturbation set of the released code does, so the acquisition is a
  deterministic function of the candidate (``SINGLE_PATH_DRAWS="crn"`` of the
  single-path family). The perturbed copies are clamped to the design box, as in
  every path-wise form here.
"""

from __future__ import annotations

import math

import torch
from botorch.acquisition.acquisition import AcquisitionFunction
from botorch.acquisition.multi_objective.multi_output_risk_measures import MARS
from botorch.acquisition.risk_measures import VaR

from ..config import Config
from ..problems import ProblemContext
from ..utils.sampling import sobol_dirichlet_stick_breaking
from .path_ehvi import _shared_perturbations
from .pshi import PSHIAcquisition


def observed_outcomes(model, M: int) -> torch.Tensor:
    """The training outcomes of a model list on their original scale (``n x M``)."""
    cols = []
    for sub in list(model.models)[:M]:
        y = sub.train_targets.unsqueeze(-1)
        tf = getattr(sub, "outcome_transform", None)
        if tf is not None:
            y = tf.untransform(y)[0]
        cols.append(y.squeeze(-1))
    return torch.stack(cols, dim=-1)


def released_chebyshev(weights: torch.Tensor, Y: torch.Tensor):
    """``u -> min_i w_i (u_i - lo_i) / (hi_i - lo_i)`` with ``lo``, ``hi`` the column minima
    and maxima of ``Y`` (``n x M``): the Chebyshev scalarisation of the released ``ChVUCB``
    (BoTorch's helper with ``alpha = 0`` before it was changed to the distance to the best)."""
    lo = Y.min(dim=-2).values
    rng = Y.max(dim=-2).values - lo
    rng = torch.where(rng > 0, rng, torch.ones_like(rng))      # a constant outcome: unit range

    def scalarise(U: torch.Tensor) -> torch.Tensor:
        return (weights * (U - lo) / rng).min(dim=-1).values

    return scalarise


def ucb_beta(t: int) -> float:
    """``beta_t = sqrt(2 log(t^2 pi^2 / 0.6))`` of the released ``ChVUCB`` (after Nguyen et al., 2021)."""
    t = max(int(t), 1)
    return math.sqrt(2.0 * math.log(t * t * math.pi ** 2 / 0.6))


class ChebyshevVaRUCB(AcquisitionFunction):
    """MARS-UCB of the released code: ``VaR_alpha`` over the ``n_w`` perturbed copies of the
    normalised Chebyshev scalarisation of the per-objective upper confidence bounds."""

    def __init__(self, model, X_baseline: torch.Tensor, ctx: ProblemContext, cfg: Config,
                 seed: int) -> None:
        super().__init__(model=model)
        self.M = int(ctx.M)
        w = sobol_dirichlet_stick_breaking(n=1, m=self.M, simplex_eps=cfg.SIMPLEX_EPS, seed=seed,
                                           dtype=X_baseline.dtype, device=X_baseline.device)[0]
        # evaluations after the initial design: the released iteration count max(i, 1) when
        # q = 1, as in every stage configuration (with q > 1 the batch's pending points count)
        self.t = max(int(X_baseline.shape[0]) - int(cfg.N_INITIAL_POINTS), 1)
        self.beta = ucb_beta(self.t)
        with torch.no_grad():
            Y = observed_outcomes(model, self.M).to(X_baseline)
        self.scalarization = released_chebyshev(w, Y)
        self.var = VaR(alpha=float(ctx.alpha), n_w=int(cfg.N_W_MODEL))

    def forward(self, X: torch.Tensor) -> torch.Tensor:
        """``X``: ``b x 1 x d``; the input-perturbation surrogate expands it to ``n_w`` copies."""
        post = self.model.posterior(X)
        mean = post.mean[..., : self.M]                                        # b x n_w x M
        sd = post.variance[..., : self.M].clamp_min(0.0).sqrt()
        s = self.scalarization(mean + self.beta * sd)                          # b x n_w
        return self.var(s.unsqueeze(-1)).squeeze(-1)                           # b


def get_mars_ucb_chv(model, X_baseline, ctx, cfg, seed) -> ChebyshevVaRUCB:
    return ChebyshevVaRUCB(model, X_baseline, ctx, cfg, seed)


class MARSThompsonPath(PSHIAcquisition):
    """MARS-TS of the released code with a pathwise-conditioning sample path in place of
    random Fourier features: the MARS objective of the candidate's ``n_w`` perturbed copies
    on one posterior sample path (``PSHI_SAMPLES = 1``)."""

    def __init__(self, model, X_baseline: torch.Tensor, ctx: ProblemContext, cfg: Config,
                 seed: int) -> None:
        self.n_w = int(cfg.N_W_MODEL)
        self._weight_seed = int(seed)
        super().__init__(model, X_baseline, ctx, cfg, seed, risk="mean")

    def _copies(self, X: torch.Tensor, seed: int, hard: bool) -> torch.Tensor:
        """Path values at the ``n_w`` perturbed copies of every row of ``X`` (``n x d``): ``n x n_w x M``.

        The copies use one fixed set of ``n_w`` perturbations for every design (``seed``
        picks the set), so a design's value does not depend on the other rows of ``X``.
        """
        xi = _shared_perturbations(self.ctx, X, self.n_w, seed)                # n_w x n x d
        Xp = (X.unsqueeze(0) + xi).clamp(0.0, 1.0).unsqueeze(1)               # n_w x 1 x n x d
        Y = self._objectives(self.path_model(Xp), hard=hard)[:, 0]             # n_w x n x M
        return Y.transpose(0, 1)                                               # n x n_w x M

    def _build_incumbent(self) -> None:
        X = self.X_baseline
        w = sobol_dirichlet_stick_breaking(n=1, m=self.M, simplex_eps=self.cfg.SIMPLEX_EPS,
                                           seed=self._weight_seed, dtype=X.dtype, device=X.device)[0]
        self.mars = MARS(alpha=self.alpha, n_w=self.n_w, chebyshev_weights=w, ref_point=self.ref)
        with torch.no_grad():
            if int(X.shape[0]) > 0:
                Yb = self._copies(X, self.pert_seed, hard=True)                 # t x n_w x M
                self.mars.set_baseline_Y(model=None, X_baseline=None, Y_samples=Yb.reshape(-1, self.M))
        self.n_baseline = int(X.shape[0])

    def forward(self, X: torch.Tensor) -> torch.Tensor:
        if X.shape[-2] != 1:
            raise ValueError("MARSThompsonPath scores one candidate per batch element; "
                             "q > 1 is handled by the sequential greedy loop.")
        Y = self._copies(X[:, 0, :], self.pert_seed, hard=False)                # b x n_w x M, the incumbents' set
        return self.mars(Y.unsqueeze(0)).reshape(-1)                            # b


def get_mars_ts_path(model, X_baseline, ctx, cfg, seed) -> MARSThompsonPath:
    return MARSThompsonPath(model, X_baseline, ctx, cfg, seed)
