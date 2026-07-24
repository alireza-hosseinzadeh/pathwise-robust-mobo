"""Support-intersection Rep-EHVI (``rep_ehvi_si``).

Method file for the Hausdorff-motivated acquisition variant.  It is the
path-averaged representative-EHVI of ``rep_ehvi.py`` with one substitution:
representatives are built by the solver-free support-intersection soft-argmax
(:mod:`prmobo.contours.support_intersection`) instead of the penalised
contour program.

Rationale: because the realised outcome support has Hausdorff dimension at
most the input-noise dimension ``r``, its intersection with the
``(M-1)``-dimensional ``alpha``-survival contour is a small (for ``r = 1``,
finite) set of realisable points.  Selecting representatives directly from
the cloud is therefore both statistically sufficient and computationally much
cheaper -- one softmax pass replaces an inner optimisation with implicit
differentiation -- while remaining exactly differentiable in the candidate.
"""

from __future__ import annotations

from ..contours.support_intersection import build_support_intersection_measure
from .rep_ehvi import RepEHVIAcquisition


class SupportIntersectionRepEHVI(RepEHVIAcquisition):
    """Rep-EHVI with support-intersection representative measures."""

    measure_builder = staticmethod(build_support_intersection_measure)


def get_rep_ehvi_si(model, X_baseline, ctx, cfg, seed):
    return SupportIntersectionRepEHVI(
        model=model, X_baseline=X_baseline, ctx=ctx, cfg=cfg, seed=seed
    )
