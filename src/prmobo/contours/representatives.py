"""Representative-measure construction: the single entry point.

``build_representative_measure`` turns an outcome cloud into a discrete
representative measure ``Pi = sum_l pi_l * delta_{z_l}``:

1. obtain directions (learned RADR or fixed Sobol--Dirichlet),
2. solve the survival-contour representative program (with IFT gradients in
   differentiable mode),
3. apply SparseRADR adaptive-cardinality compression.

Both the acquisition (differentiable, GP posterior clouds) and the offline
EHVR evaluation (non-differentiable, exact perturbed outcomes) call this one
function, so the acquisition optimises exactly the object that the evaluation
measures.
"""

from __future__ import annotations

from typing import Dict

import torch

from ..config import Config
from .radr import learn_radr_directions
from .solver import construct_contour_representatives
from .sparse import apply_sparse_radr_compression


def build_representative_measure(
    Y: torch.Tensor,
    cfg: Config,
    alpha: float,
    differentiable: bool,
    directions: torch.Tensor | None = None,
) -> Dict[str, torch.Tensor]:
    """Construct the representative measure for outcome cloud(s) ``Y``.

    Parameters
    ----------
    Y:
        ``... x N x M`` outcome cloud(s).
    directions:
        Fixed ``L x M`` simplex directions.  Required when
        ``cfg.REPRESENTATIVE_DIRECTION_MODE == "fixed"``; ignored for RADR.
    """
    mode = cfg.REPRESENTATIVE_DIRECTION_MODE
    if mode == "radr":
        dirs = learn_radr_directions(
            Y=Y, cfg=cfg, alpha=alpha, differentiable=differentiable
        )
        rep_info = construct_contour_representatives(
            Y=Y,
            directions=dirs,
            cfg=cfg,
            alpha=alpha,
            differentiable=differentiable,
            use_smooth_chebyshev=cfg.RADR_USE_SMOOTH_CHEBYSHEV_SELECTOR,
            rep_diversity_weight=cfg.RADR_REP_DIVERSITY_WEIGHT,
        )
        rep_info["directions"] = dirs
    elif mode == "fixed":
        if directions is None:
            raise ValueError(
                "Fixed-direction mode requires a directions tensor."
            )
        rep_info = construct_contour_representatives(
            Y=Y,
            directions=directions,
            cfg=cfg,
            alpha=alpha,
            differentiable=differentiable,
        )
        rep_info["directions"] = directions
    else:
        raise ValueError(
            "REPRESENTATIVE_DIRECTION_MODE must be 'radr' or 'fixed', "
            f"got {mode!r}."
        )

    return apply_sparse_radr_compression(
        rep_info=rep_info, cfg=cfg, differentiable=differentiable
    )
