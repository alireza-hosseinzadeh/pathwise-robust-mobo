"""Surrogate models.

The default surrogate follows the robust-MOBO convention: one
``SingleTaskGP`` per objective with a shared ``InputPerturbation`` input
transform, wrapped in a ``ModelListGP``.  ICM and PCA-LMC multi-output
surrogates are available as ablations through
``prmobo.surrogates_multioutput`` (SURROGATE_TYPE = "icm" | "pca_lmc").

Under ``CONSTRAINT_HANDLING="feasibility_weighted"`` the loop passes
``train_y = [Y_raw, slack]`` (M + C columns); all three surrogate types are
generic in the output dimension, so constraints share the perturbation
transform and hyperparameter treatment of the objectives.

``model_kind`` per acquisition:
    "perturbed" -- InputPerturbation appended (robust methods),
    "plain"     -- no input transform (nominal baselines),
    "none"      -- model-free methods (random search).
"""

from __future__ import annotations

from typing import Tuple

import torch

from botorch.fit import fit_gpytorch_mll
from botorch.models.gp_regression import SingleTaskGP
from botorch.models.model_list_gp_regression import ModelListGP
from botorch.models.transforms.input import InputPerturbation
from gpytorch.mlls import SumMarginalLogLikelihood

from .config import Config
from .problems import ProblemContext


def initialize_model(
    train_x: torch.Tensor,
    train_y: torch.Tensor,
    cfg: Config,
    perturbation_set=None,
) -> Tuple[object, object]:
    """Build (mll, model) for the configured surrogate type."""
    if cfg.SURROGATE_TYPE != "independent":
        from .surrogates_multioutput import build_surrogate_model

        return build_surrogate_model(
            train_x=train_x,
            train_y=train_y,
            config=cfg,
            perturbation_set=perturbation_set,
        )

    std = train_y.std(dim=0).clamp_min(1e-8)
    train_yvar = torch.full_like(train_y, cfg.TRAIN_YVAR_FLOOR) * std.pow(2)

    models = []
    for i in range(train_y.shape[-1]):
        kwargs = {}
        if perturbation_set is not None:
            # v2.9.7: optional clamp to the unit design box (cfg.PERTURBATION_CLAMP)
            unit = None
            if bool(getattr(cfg, "PERTURBATION_CLAMP", False)):
                d = int(train_x.shape[-1])
                unit = torch.stack([torch.zeros(d), torch.ones(d)]).to(train_x)
            kwargs["input_transform"] = InputPerturbation(
                perturbation_set=perturbation_set, bounds=unit
            )
        models.append(
            SingleTaskGP(
                train_X=train_x,
                train_Y=train_y[..., i: i + 1],
                train_Yvar=train_yvar[..., i: i + 1],
                **kwargs,
            )
        )
    model = ModelListGP(*models)
    mll = SumMarginalLogLikelihood(model.likelihood, model)
    return mll, model


def fit_model(mll, cfg: Config) -> None:
    fit_gpytorch_mll(
        mll, optimizer_kwargs={"options": {"maxiter": cfg.GP_FIT_MAXITER}}
    )


def build_and_fit_model(
    train_x: torch.Tensor,
    train_y: torch.Tensor,
    ctx: ProblemContext,
    cfg: Config,
    model_kind: str,
    seed: int,
    iteration: int,
):
    """Convenience wrapper used by the benchmark loop."""
    if model_kind == "none":
        return None
    if model_kind == "perturbed":
        perturbation_set = ctx.get_perturbations(
            n_w=cfg.N_W_MODEL, seed=20_000 + 100 * seed + iteration
        )
    elif model_kind == "plain":
        perturbation_set = None
    else:
        raise ValueError(f"Unknown model_kind {model_kind!r}.")

    torch.manual_seed(30_000 + 1000 * seed + iteration)
    mll, model = initialize_model(
        train_x=train_x, train_y=train_y, cfg=cfg,
        perturbation_set=perturbation_set,
    )
    fit_model(mll, cfg)
    return model
