"""Differentiable constraint handling for the acquisition layer.

Two constrained protocols are supported (``cfg.CONSTRAINT_HANDLING``):

``"masking"`` (default)
    The original protocol.  Every infeasible *realisation* is mapped to the
    reference point at evaluation time (``ProblemContext.eval_problem``), so
    it carries zero hypervolume and enters the GP data as a penalised
    observation.  Every method is constraint-aware through the data itself;
    no acquisition changes.

``"feasibility_weighted"``
    The differentiable relaxation of masking described in the paper's
    constrained-extension section.  The surrogate is fit jointly on the
    ``M`` raw objectives and the ``C`` constraint slacks (``M + C`` outputs
    through the same independent / ICM / PCA-LMC machinery, sharing the
    ``InputPerturbation`` transform).  Inside a constraint-aware acquisition,
    each posterior realisation at each perturbed input is *soft-masked*
    toward the reference point by its smooth feasibility probability

        p(y, s) = prod_j sigmoid( s_j / (tau * scale_j) ),
        y_soft  = p * y + (1 - p) * r,

    which is exactly hard masking in the ``tau -> 0`` limit and is smooth in
    the candidate everywhere, so IFT/CG gradients through the contour solver
    are preserved.  ``scale_j`` is the per-constraint standard deviation of
    the observed slacks (set each iteration by the benchmark loop on
    ``ctx.slack_scale``), making ``FEAS_TAU`` a dimensionless smoothness.

For the BoTorch qNEHVI / qNParEGO family the same relaxation is expressed
natively: ``objective`` selects the first ``M`` outcomes and ``constraints``
are the (scale-normalised) negative slacks with ``eta = FEAS_TAU``, since
BoTorch's smooth feasibility indicator is ``sigmoid(-c/eta)``.
"""

from __future__ import annotations

from typing import Callable, Dict, List

import torch

from ..config import Config
from ..problems import ProblemContext


def is_soft_constrained(ctx: ProblemContext, cfg: Config) -> bool:
    """True iff the feasibility-weighted protocol is active for this run."""
    return bool(
        ctx.is_constrained
        and cfg.CONSTRAINT_HANDLING == "feasibility_weighted"
        and ctx.num_constraints > 0
    )


def model_output_dim(ctx: ProblemContext, cfg: Config) -> int:
    """Number of surrogate outputs: ``M`` or ``M + C`` in soft mode."""
    return ctx.M + (ctx.num_constraints if is_soft_constrained(ctx, cfg)
                    else 0)


def slack_scale_or_default(ctx: ProblemContext) -> torch.Tensor:
    """Per-constraint slack scale set by the loop, with a safe default."""
    scale = getattr(ctx, "slack_scale", None)
    if scale is None:
        return torch.ones(ctx.num_constraints, dtype=ctx.dtype,
                          device=ctx.device)
    return scale.to(dtype=ctx.dtype, device=ctx.device).clamp_min(1e-3)


def compute_slack_scale(slack: torch.Tensor) -> torch.Tensor:
    """Robust per-constraint scale from observed slacks (``N x C``)."""
    if slack.shape[0] >= 2:
        scale = slack.std(dim=0)
    else:
        scale = slack.abs().mean(dim=0)
    return scale.clamp_min(1e-3)


def feasibility_probability(slack: torch.Tensor, scale: torch.Tensor,
                            tau: float) -> torch.Tensor:
    """Smooth joint feasibility ``prod_j sigmoid(s_j / (tau * scale_j))``.

    ``slack``: ``... x C``; returns ``... x 1``.  Differentiable everywhere;
    converges to the hard indicator ``1{s >= 0}`` as ``tau -> 0``.
    """
    z = slack / (float(tau) * scale.to(slack))
    return torch.sigmoid(z).prod(dim=-1, keepdim=True)


def make_soft_masker(ctx: ProblemContext, cfg: Config
                     ) -> Callable[[torch.Tensor], torch.Tensor]:
    """Return ``samples (..., M[+C]) -> soft-masked objectives (..., M)``.

    Identity slice when soft mode is off or the trailing dimension already
    equals ``M`` (e.g. an unconstrained problem), so acquisition code can
    apply it unconditionally.
    """
    M = ctx.M
    if not is_soft_constrained(ctx, cfg):
        def identity(samples: torch.Tensor) -> torch.Tensor:
            return samples[..., :M] if samples.shape[-1] != M else samples
        return identity

    tau = float(cfg.FEAS_TAU)
    ref = ctx.ref_point

    def soft_mask(samples: torch.Tensor) -> torch.Tensor:
        if samples.shape[-1] == M:  # already objective-only (defensive)
            return samples
        Y = samples[..., :M]
        S = samples[..., M:]
        p = feasibility_probability(S, slack_scale_or_default(ctx), tau)
        r = ref.to(Y)
        return p * Y + (1.0 - p) * r

    return soft_mask


def botorch_constraint_kwargs(ctx: ProblemContext, cfg: Config
                              ) -> Dict[str, object]:
    """``objective`` / ``constraints`` / ``eta`` kwargs for the qNEHVI and
    qNParEGO families under the feasibility-weighted protocol.

    Empty dict in masking mode or for unconstrained problems, so factories
    can splat it unconditionally.  BoTorch convention: feasible iff
    ``constraint(samples) <= 0``; slacks are feasible when ``>= 0``, hence
    the negation, and the scale normalisation makes ``eta = FEAS_TAU`` the
    same dimensionless smoothness used by :func:`make_soft_masker`.
    """
    if not is_soft_constrained(ctx, cfg):
        return {}

    from botorch.acquisition.multi_objective.objective import (
        IdentityMCMultiOutputObjective,
    )

    M = ctx.M
    scale = slack_scale_or_default(ctx)

    def _make(j: int) -> Callable[..., torch.Tensor]:
        def _c(Z: torch.Tensor, X=None) -> torch.Tensor:
            return -(Z[..., M + j] / scale[j].to(Z))
        return _c

    constraints: List[Callable[..., torch.Tensor]] = [
        _make(j) for j in range(ctx.num_constraints)
    ]
    return {
        "objective": IdentityMCMultiOutputObjective(
            outcomes=list(range(M))),
        "constraints": constraints,
        "eta": float(cfg.FEAS_TAU),
    }


# NOTE on the constraint-aware method set.  BoTorch's smoothed feasibility
# indicator is evaluated on the *raw* sample tensor while risk-measure
# objectives (MultiOutputExpectation, IndependentVaR, MVaR, WorstCase, MARS)
# collapse the ``n_w`` perturbation block, so their objective and constraint
# shapes disagree inside qNEHVI/qNEI.  The feasibility-weighted protocol is
# therefore exposed for: the Rep-EHVI family (which owns its sampling and
# applies :func:`make_soft_masker` before any reduction) and the nominal
# qNEHVI / qNParEGO baselines (identity objectives).  Risk-measure baselines
# remain first-class citizens of the hard-masking protocol, matching how
# robust_mobo itself runs its constrained problems.
