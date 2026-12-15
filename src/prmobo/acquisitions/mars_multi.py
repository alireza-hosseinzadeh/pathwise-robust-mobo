"""Multi-weight MARS: the union-of-MVaR acquisition with several scalarisations.

MARS (Daulton et al., 2022) draws one Chebyshev weight per iteration and runs
noisy expected improvement on the value-at-risk of that scalarisation, with
the input-perturbation surrogate. The union of per-design MVaR sets enters
through the incumbent: the best value-at-risk among the observed designs
along the drawn weight.

These variants keep MARS's surrogate, risk measure and incumbent rule and
change two things:

* ``L`` weights per iteration instead of one, with the acquisition the
  average of the ``L`` log expected improvements (a geometric mean of the
  improvements), so that one iteration sees the whole front rather than one
  direction of it;
* optionally the hypervolume scalarisation ``s_w(y)^M`` in place of the
  Chebyshev one, so that the direction average of the per-design
  value-at-risk is the union-MVaR hypervolume of the radial identity
  (Theorem radial in the paper) rather than a weighted Chebyshev sum.

``mars_multi`` is the Chebyshev form (the multi-weight union-MVaR acquisition
of the author's earlier work, without its interleaved MARS steps);
``mars_hv_multi`` is the hypervolume-scalarised form. Both cost about ``L``
times one MARS acquisition.

The Chebyshev form of ``mars_multi`` is ``min_m w_m (y_m - r_m)`` on the raw
outcome scale, clamped at zero (``hv_scalarize(kind="chebyshev")``). MARS
itself normalises the outcomes first, to the box between the reference point and
the per-objective best of the non-dominated MVaR points of the posterior means at
the evaluated designs (BoTorch's ``MARS.set_baseline_Y``), so ``mars_multi``
changes the scalarisation as well as the number of weights. ``mars_multi_norm`` (v2.9.7) builds every member from
BoTorch's ``MARS`` objective itself and changes the number of weights only:
it is the ablation of the single-weight rule.
"""

from __future__ import annotations

from typing import List

import torch
from botorch.acquisition.acquisition import AcquisitionFunction
from botorch.acquisition.logei import qLogNoisyExpectedImprovement
from botorch.acquisition.multi_objective.multi_output_risk_measures import MARS
from botorch.acquisition.risk_measures import VaR

from ..config import Config
from ..hv.scalarization import hv_scalarize, sample_directions
from ..problems import ProblemContext
from ..utils.sampling import sobol_dirichlet_stick_breaking
from .baselines import make_sampler


class ScalarisedVaR(VaR):
    """Value-at-risk over the ``n_w`` perturbed copies of a scalarised outcome.

    ``kind="hypervolume"`` uses ``s_w(y)^M`` with ``w`` a unit direction;
    ``kind="chebyshev"`` uses ``min_m w_m (y_m - r_m)``, clamped at zero, with ``w``
    on the simplex: MARS's weight law on the raw outcome scale, without MARS's
    normalisation (see ``kind="mars"`` of ``MultiWeightMARS``).
    """

    def __init__(self, alpha: float, n_w: int, weight: torch.Tensor, ref_point: torch.Tensor,
                 kind: str) -> None:
        w = weight.reshape(1, -1)
        ref = ref_point.to(w)

        def scalarise(Y: torch.Tensor) -> torch.Tensor:
            return hv_scalarize(Y.to(w), ref, w, kind=kind)[..., 0]

        super().__init__(alpha=alpha, n_w=n_w, preprocessing_function=scalarise)


class MultiWeightMARS(AcquisitionFunction):
    """Average of ``L`` MARS-style log noisy expected improvements.

    ``kind``: ``"chebyshev"`` and ``"hypervolume"`` (``ScalarisedVaR``, raw outcome scale)
    or ``"mars"`` (BoTorch's ``MARS`` objective per weight, normalised as in MARS).
    """

    def __init__(self, model, X_baseline: torch.Tensor, ctx: ProblemContext, cfg: Config,
                 seed: int, kind: str) -> None:
        super().__init__(model=model)
        L = int(cfg.MARS_MULTI_WEIGHTS)
        if kind == "hypervolume":
            W = sample_directions(L, int(ctx.M), seed=seed, dtype=X_baseline.dtype,
                                  device=X_baseline.device, law="sphere")
        else:
            W = sobol_dirichlet_stick_breaking(n=L, m=int(ctx.M), simplex_eps=cfg.SIMPLEX_EPS,
                                               seed=seed, dtype=X_baseline.dtype,
                                               device=X_baseline.device)
        self.members: List[qLogNoisyExpectedImprovement] = []
        for i in range(L):
            if kind == "mars":
                objective = MARS(alpha=float(ctx.alpha), n_w=int(cfg.N_W_MODEL),
                                 chebyshev_weights=W[i], ref_point=ctx.ref_point)
                objective.set_baseline_Y(model=model, X_baseline=X_baseline)
            else:
                objective = ScalarisedVaR(alpha=float(ctx.alpha), n_w=int(cfg.N_W_MODEL),
                                          weight=W[i], ref_point=ctx.ref_point, kind=kind)
            self.members.append(qLogNoisyExpectedImprovement(
                model=model, X_baseline=X_baseline, objective=objective,
                prune_baseline=True, sampler=make_sampler(cfg, seed + 1000 * i)))
        # register so that .to(), eval() and parameter traversal reach the members
        self.member_list = torch.nn.ModuleList(self.members)

    def forward(self, X: torch.Tensor) -> torch.Tensor:
        return torch.stack([m(X) for m in self.members], dim=0).mean(dim=0)


def get_mars_multi(model, X_baseline, ctx, cfg, seed) -> MultiWeightMARS:
    """Multi-weight MARS with Chebyshev scalarisation."""
    return MultiWeightMARS(model, X_baseline, ctx, cfg, seed, kind="chebyshev")


def get_mars_hv_multi(model, X_baseline, ctx, cfg, seed) -> MultiWeightMARS:
    """Multi-weight MARS with the hypervolume scalarisation."""
    return MultiWeightMARS(model, X_baseline, ctx, cfg, seed, kind="hypervolume")


def get_mars_multi_norm(model, X_baseline, ctx, cfg, seed) -> MultiWeightMARS:
    """Multi-weight MARS with MARS's own normalised Chebyshev scalarisation (v2.9.7)."""
    return MultiWeightMARS(model, X_baseline, ctx, cfg, seed, kind="mars")
