"""
Multi-output surrogate options for the Rep-EHVI benchmark runners.

This module is a small integration layer around the existing runners. It
preserves the original independent-GP implementation by default and adds two
optional ablation surrogates controlled from JSON:

    SURROGATE_TYPE = "independent" | "icm" | "pca_lmc"

The public entry point is:

    build_surrogate_model(train_x, train_y, config, perturbation_set=None)

It returns the same pair expected by the existing code:

    mll, model

The returned model exposes posterior(X) with the same output convention used by
ModelListGP in the existing acquisition code. When input perturbations are
active, posterior(X) returns an event dimension of X.shape[-2] * n_perturbations
and an output dimension equal to train_y.shape[-1].
"""

from __future__ import annotations

import logging
from typing import Any, Callable, Dict, Mapping, Optional, Sequence, Tuple

import torch
from torch import Tensor

try:
    from botorch.models.gp_regression import SingleTaskGP
except Exception:  # pragma: no cover - compatibility fallback
    from botorch.models import SingleTaskGP  # type: ignore

try:
    from botorch.models.model_list_gp_regression import ModelListGP
except Exception:  # pragma: no cover - compatibility fallback
    from botorch.models import ModelListGP  # type: ignore

try:
    from botorch.models import MultiTaskGP
except Exception:  # pragma: no cover - some BoTorch versions expose it here
    from botorch.models.multitask import MultiTaskGP  # type: ignore

try:
    from botorch.models.model import Model
except Exception:  # pragma: no cover
    Model = torch.nn.Module  # type: ignore

try:
    from botorch.models.transforms.input import InputPerturbation
except Exception:  # pragma: no cover
    InputPertation = None  # type: ignore
    InputPerturbation = None  # type: ignore

from gpytorch.mlls import ExactMarginalLogLikelihood, SumMarginalLogLikelihood

LOGGER = logging.getLogger(__name__)

DEFAULT_SURROGATE_CONFIG: Dict[str, Any] = {
    "SURROGATE_TYPE": "independent",
    "LMC_RANK": 1,
    "STANDARDIZE_Y": True,
    "MULTIOUTPUT_JITTER": 1e-7,
    "MULTIOUTPUT_VERBOSE": False,
    "MULTIOUTPUT_USE_ORIGINAL_INDEPENDENT": True,
    "ICM_FALLBACK_TO_INDEPENDENT_ON_ERROR": True,
    "PCA_LMC_FALLBACK_TO_INDEPENDENT_ON_ERROR": True,
}

SUPPORTED_SURROGATES = {"independent", "icm", "pca_lmc"}


def cfg_get(config: Any, key: str, default: Any = None) -> Any:
    """Read key from either a dataclass/object config or a dict."""
    if config is None:
        return default
    if isinstance(config, Mapping):
        return config.get(key, default)
    return getattr(config, key, default)


def cfg_as_dict(config: Any) -> Dict[str, Any]:
    """Extract relevant surrogate config keys into a plain dict."""
    out = dict(DEFAULT_SURROGATE_CONFIG)
    if config is None:
        return out
    for key in DEFAULT_SURROGATE_CONFIG:
        out[key] = cfg_get(config, key, out[key])
    return out


def normalise_surrogate_type(value: Any) -> str:
    stype = str(value or "independent").strip().lower().replace("-", "_")
    aliases = {
        "model_list": "independent",
        "modellist": "independent",
        "single_task": "independent",
        "singletask": "independent",
        "mtgp": "icm",
        "multitask": "icm",
        "multi_task": "icm",
        "multioutput": "icm",
        "multi_output": "icm",
        "lmc": "pca_lmc",
        "pcalmc": "pca_lmc",
        "pca_lmc_approx": "pca_lmc",
    }
    stype = aliases.get(stype, stype)
    if stype not in SUPPORTED_SURROGATES:
        raise ValueError(
            f"Unsupported SURROGATE_TYPE={value!r}. Expected one of {sorted(SUPPORTED_SURROGATES)}."
        )
    return stype


def _as_bool(value: Any) -> bool:
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "y", "on"}
    return bool(value)


def _to_tensor_like(value: Any, like: Tensor) -> Tensor:
    if torch.is_tensor(value):
        return value.to(dtype=like.dtype, device=like.device)
    return torch.as_tensor(value, dtype=like.dtype, device=like.device)


def make_fixed_noise(train_y: Tensor, jitter: float = 1e-7) -> Tensor:
    """Small fixed observation variance matching the original runners."""
    std = train_y.std(dim=-2).clamp_min(1e-8)
    return torch.full_like(train_y, float(jitter)) * std.pow(2)


def _make_input_transform(perturbation_set: Optional[Any], bounds: Optional[Tensor] = None) -> Optional[Any]:
    if perturbation_set is None or InputPerturbation is None:
        return None
    if callable(perturbation_set):
        # BoTorch InputPerturbation usually expects a tensor perturbation set.
        # Callable heteroscedastic perturbations are handled manually by ICM and
        # left untransformed for independent/PCA latent GPs.
        return None
    # v2.9.7: ``bounds`` (the unit box) clamps the perturbed copies when
    # config.PERTURBATION_CLAMP is set.
    return InputPerturbation(perturbation_set=perturbation_set, bounds=bounds)


def _clamp_bounds(config: Optional[Any], train_x: Tensor) -> Optional[Tensor]:
    """The unit design box when the config asks for clamped perturbations, else None."""
    if not bool(getattr(config, "PERTURBATION_CLAMP", False)):
        return None
    d = int(train_x.shape[-1])
    return torch.stack([torch.zeros(d), torch.ones(d)]).to(train_x)


def _append_task_feature(train_x: Tensor, train_y: Tensor) -> Tuple[Tensor, Tensor, Tensor]:
    """Construct MultiTaskGP training inputs [x, task_index]."""
    if train_x.ndim != 2:
        raise ValueError(f"Expected train_x with shape n x d, got {tuple(train_x.shape)}.")
    if train_y.ndim != 2:
        raise ValueError(f"Expected train_y with shape n x m, got {tuple(train_y.shape)}.")
    n, d = train_x.shape
    m = train_y.shape[-1]
    x_rep = train_x.unsqueeze(-2).expand(n, m, d).reshape(n * m, d)
    task = torch.arange(m, dtype=train_x.dtype, device=train_x.device).view(1, m, 1)
    task = task.expand(n, m, 1).reshape(n * m, 1)
    aug_x = torch.cat([x_rep, task], dim=-1)
    aug_y = train_y.reshape(n * m, 1)
    return aug_x, aug_y, task.reshape(n * m, 1)


def apply_perturbation_set_to_X(X: Tensor, perturbation_set: Optional[Any]) -> Tensor:
    """Apply the runner perturbation convention manually.

    The output is flattened over the original q/design dimension and the
    perturbation dimension:

        batch_shape x q x d -> batch_shape x (q * n_w) x d
    """
    if perturbation_set is None:
        return X

    if callable(perturbation_set):
        noise = perturbation_set(X)
        if not torch.is_tensor(noise):
            noise = torch.as_tensor(noise, dtype=X.dtype, device=X.device)
        noise = noise.to(dtype=X.dtype, device=X.device)
        if noise.shape[-1] != X.shape[-1]:
            raise ValueError(
                "Callable perturbation returned a tensor whose last dimension does not match input dimension: "
                f"noise={tuple(noise.shape)}, X={tuple(X.shape)}."
            )
        if noise.ndim == X.ndim + 1:
            expanded = X.unsqueeze(-2) + noise
        elif noise.ndim == X.ndim and X.shape[-2] == 1:
            expanded = X.unsqueeze(-2) + noise.unsqueeze(-3)
        else:
            raise ValueError(
                "Callable perturbation must return shape batch x q x n_w x d "
                f"or batch x n_w x d for q=1. Got noise={tuple(noise.shape)}, X={tuple(X.shape)}."
            )
        return expanded.reshape(*X.shape[:-2], X.shape[-2] * expanded.shape[-2], X.shape[-1])

    perturb = _to_tensor_like(perturbation_set, X)
    if perturb.ndim != 2 or perturb.shape[-1] != X.shape[-1]:
        raise ValueError(
            "Tensor perturbation_set must have shape n_w x d. "
            f"Got perturbation_set={tuple(perturb.shape)}, X={tuple(X.shape)}."
        )
    n_w = int(perturb.shape[-2])
    view_shape = (1,) * (X.ndim - 2) + (1, n_w, X.shape[-1])
    expanded = X.unsqueeze(-2) + perturb.view(*view_shape)
    return expanded.reshape(*X.shape[:-2], X.shape[-2] * n_w, X.shape[-1])


class _TransformedPosterior:
    """Small posterior adapter used by the ICM and PCA-LMC wrappers."""

    def __init__(
        self,
        base_posterior: Any,
        transform_samples: Callable[[Tensor], Tensor],
        transform_mean: Callable[[Tensor], Tensor],
        transform_variance: Callable[[Tensor], Tensor],
    ) -> None:
        self.base_posterior = base_posterior
        self._transform_samples = transform_samples
        self._transform_mean = transform_mean
        self._transform_variance = transform_variance

    @property
    def mean(self) -> Tensor:
        return self._transform_mean(self.base_posterior.mean)

    @property
    def variance(self) -> Tensor:
        return self._transform_variance(self.base_posterior.variance)

    @property
    def device(self) -> torch.device:
        return self.mean.device

    @property
    def dtype(self) -> torch.dtype:
        return self.mean.dtype

    @property
    def event_shape(self) -> torch.Size:
        return self.mean.shape[-2:]

    @property
    def base_sample_shape(self) -> torch.Size:
        return getattr(self.base_posterior, "base_sample_shape", self.base_posterior.mean.shape)

    @property
    def batch_range(self) -> Tuple[int, int]:
        return getattr(self.base_posterior, "batch_range", (0, max(0, self.mean.ndim - 2)))

    def rsample(self, sample_shape: Optional[torch.Size] = None) -> Tensor:
        if sample_shape is None:
            sample_shape = torch.Size()
        return self._transform_samples(self.base_posterior.rsample(sample_shape=sample_shape))

    def sample(self, sample_shape: Optional[torch.Size] = None) -> Tensor:
        with torch.no_grad():
            return self.rsample(sample_shape=sample_shape)

    def rsample_from_base_samples(self, sample_shape: torch.Size, base_samples: Tensor) -> Tensor:
        if hasattr(self.base_posterior, "rsample_from_base_samples"):
            raw = self.base_posterior.rsample_from_base_samples(
                sample_shape=sample_shape,
                base_samples=base_samples,
            )
            return self._transform_samples(raw)
        return self.rsample(sample_shape=sample_shape)


class ICMModelListAdapter(Model):
    """Adapter exposing MultiTaskGP as a ModelListGP-like multi-output model."""

    def __init__(self, multitask_model: Any, num_outputs: int, perturbation_set: Optional[Any] = None,
                 clamp: bool = False):
        super().__init__()
        self.model = multitask_model
        self._num_outputs = int(num_outputs)
        self.perturbation_set = perturbation_set
        self.clamp = bool(clamp)   # v2.9.7: PERTURBATION_CLAMP
        self.likelihood = getattr(multitask_model, "likelihood", None)
        self.surrogate_type = "icm"

    @property
    def num_outputs(self) -> int:
        return self._num_outputs

    def _augment_prediction_X(self, X: Tensor) -> Tuple[Tensor, int]:
        Xp = apply_perturbation_set_to_X(X, self.perturbation_set)
        if self.clamp and self.perturbation_set is not None:
            Xp = Xp.clamp(0.0, 1.0)
        n_eval = int(Xp.shape[-2])
        d = int(Xp.shape[-1])
        m = self._num_outputs
        x_rep = Xp.unsqueeze(-2).expand(*Xp.shape[:-2], n_eval, m, d)
        tasks = torch.arange(m, dtype=Xp.dtype, device=Xp.device).view(*((1,) * (Xp.ndim - 2)), 1, m, 1)
        tasks = tasks.expand(*Xp.shape[:-2], n_eval, m, 1)
        aug = torch.cat([x_rep, tasks], dim=-1).reshape(*Xp.shape[:-2], n_eval * m, d + 1)
        return aug, n_eval

    def posterior(
        self,
        X: Tensor,
        output_indices: Optional[Sequence[int]] = None,
        observation_noise: bool = False,
        posterior_transform: Optional[Any] = None,
        **kwargs: Any,
    ) -> Any:
        aug_x, n_eval = self._augment_prediction_X(X)
        base = self.model.posterior(aug_x, observation_noise=observation_noise, posterior_transform=None, **kwargs)
        m_all = self._num_outputs
        if output_indices is None:
            output_indices = list(range(m_all))
        output_indices_tensor = torch.as_tensor(output_indices, dtype=torch.long, device=X.device)

        def reshape_raw(raw: Tensor) -> Tensor:
            squeezed = raw.squeeze(-1)
            prefix = squeezed.shape[:-1]
            out = squeezed.reshape(*prefix, n_eval, m_all).index_select(-1, output_indices_tensor)
            return out

        def reshape_var(raw_var: Tensor) -> Tensor:
            return reshape_raw(raw_var.clamp_min(0.0))

        posterior = _TransformedPosterior(
            base_posterior=base,
            transform_samples=reshape_raw,
            transform_mean=reshape_raw,
            transform_variance=reshape_var,
        )
        if posterior_transform is not None:
            return posterior_transform(posterior)
        return posterior

    def condition_on_observations(self, X: Tensor, Y: Tensor, **kwargs: Any) -> Any:
        raise NotImplementedError(
            "Conditioning the ICM adapter is not implemented. Rebuild the surrogate after adding observations."
        )


class PCALMCModelAdapter(Model):
    """Low-rank PCA-LMC posterior adapter."""

    def __init__(self, latent_model: Any, components: Tensor, y_mean: Tensor, y_scale: Tensor, rank: int) -> None:
        super().__init__()
        self.model = latent_model
        self.likelihood = getattr(latent_model, "likelihood", None)
        self.register_buffer("components", components.detach().clone())
        self.register_buffer("y_mean", y_mean.detach().clone())
        self.register_buffer("y_scale", y_scale.detach().clone())
        self.rank = int(rank)
        self._num_outputs = int(components.shape[-1])
        self.surrogate_type = "pca_lmc"

    @property
    def num_outputs(self) -> int:
        return self._num_outputs

    def _latent_to_output(self, latent: Tensor) -> Tensor:
        return latent.matmul(self.components.to(latent)) * self.y_scale.to(latent) + self.y_mean.to(latent)

    def _latent_var_to_output_var(self, latent_var: Tensor) -> Tensor:
        comp_sq = self.components.to(latent_var).pow(2)
        out_var = latent_var.clamp_min(0.0).matmul(comp_sq) * self.y_scale.to(latent_var).pow(2)
        return out_var.clamp_min(0.0)

    def posterior(
        self,
        X: Tensor,
        output_indices: Optional[Sequence[int]] = None,
        observation_noise: bool = False,
        posterior_transform: Optional[Any] = None,
        **kwargs: Any,
    ) -> Any:
        base = self.model.posterior(X, observation_noise=observation_noise, posterior_transform=None, **kwargs)
        if output_indices is None:
            output_indices = list(range(self._num_outputs))
        output_indices_tensor = torch.as_tensor(output_indices, dtype=torch.long, device=X.device)

        def transform_samples(raw: Tensor) -> Tensor:
            out = self._latent_to_output(raw)
            return out.index_select(-1, output_indices_tensor)

        def transform_mean(raw_mean: Tensor) -> Tensor:
            out = self._latent_to_output(raw_mean)
            return out.index_select(-1, output_indices_tensor)

        def transform_variance(raw_var: Tensor) -> Tensor:
            out = self._latent_var_to_output_var(raw_var)
            return out.index_select(-1, output_indices_tensor)

        posterior = _TransformedPosterior(
            base_posterior=base,
            transform_samples=transform_samples,
            transform_mean=transform_mean,
            transform_variance=transform_variance,
        )
        if posterior_transform is not None:
            return posterior_transform(posterior)
        return posterior

    def condition_on_observations(self, X: Tensor, Y: Tensor, **kwargs: Any) -> Any:
        raise NotImplementedError(
            "Conditioning the PCA-LMC adapter is not implemented. Rebuild the surrogate after adding observations."
        )


def build_independent_model(train_x: Tensor, train_y: Tensor, config: Optional[Any] = None, perturbation_set: Optional[Any] = None) -> Tuple[Any, Any]:
    """Original independent SingleTaskGP-per-output construction."""
    jitter = float(cfg_get(config, "MULTIOUTPUT_JITTER", DEFAULT_SURROGATE_CONFIG["MULTIOUTPUT_JITTER"]))
    train_yvar = make_fixed_noise(train_y, jitter=jitter)
    input_transform = _make_input_transform(perturbation_set, _clamp_bounds(config, train_x))
    models = []
    for i in range(train_y.shape[-1]):
        kwargs: Dict[str, Any] = {
            "train_X": train_x,
            "train_Y": train_y[..., i : i + 1],
            "train_Yvar": train_yvar[..., i : i + 1],
        }
        if input_transform is not None:
            kwargs["input_transform"] = input_transform
        models.append(SingleTaskGP(**kwargs))
    model = ModelListGP(*models)
    model.surrogate_type = "independent"
    mll = SumMarginalLogLikelihood(model.likelihood, model)
    return mll, model


def _construct_multitask_gp(aug_x: Tensor, aug_y: Tensor, aug_yvar: Optional[Tensor], task_feature: int) -> Any:
    """BoTorch-version-tolerant MultiTaskGP construction."""
    attempts = []
    if aug_yvar is not None:
        attempts.extend([
            lambda: MultiTaskGP(train_X=aug_x, train_Y=aug_y, task_feature=task_feature, train_Yvar=aug_yvar),
            lambda: MultiTaskGP(aug_x, aug_y, task_feature=task_feature, train_Yvar=aug_yvar),
        ])
    attempts.extend([
        lambda: MultiTaskGP(train_X=aug_x, train_Y=aug_y, task_feature=task_feature),
        lambda: MultiTaskGP(aug_x, aug_y, task_feature=task_feature),
    ])
    errors = []
    for attempt in attempts:
        try:
            return attempt()
        except TypeError as exc:
            errors.append(str(exc))
    raise TypeError("Could not construct MultiTaskGP with this BoTorch version. Errors: " + " | ".join(errors))


def build_icm_model(train_x: Tensor, train_y: Tensor, config: Optional[Any] = None, perturbation_set: Optional[Any] = None) -> Tuple[Any, ICMModelListAdapter]:
    """Build an ICM / MultiTaskGP surrogate with a ModelListGP-like adapter."""
    jitter = float(cfg_get(config, "MULTIOUTPUT_JITTER", DEFAULT_SURROGATE_CONFIG["MULTIOUTPUT_JITTER"]))
    aug_x, aug_y, _task = _append_task_feature(train_x, train_y)
    train_yvar = make_fixed_noise(train_y, jitter=jitter).reshape(-1, 1)
    task_feature = train_x.shape[-1]
    mtgp = _construct_multitask_gp(aug_x, aug_y, train_yvar, task_feature=task_feature)
    adapter = ICMModelListAdapter(multitask_model=mtgp, num_outputs=train_y.shape[-1], perturbation_set=perturbation_set,
                                  clamp=_clamp_bounds(config, train_x) is not None)
    mll = ExactMarginalLogLikelihood(mtgp.likelihood, mtgp)
    return mll, adapter


def _pca_decomposition(train_y: Tensor, rank: int, standardize: bool = True) -> Tuple[Tensor, Tensor, Tensor, Tensor]:
    """Return latent scores, components, y_mean, y_scale."""
    if train_y.ndim != 2:
        raise ValueError(f"PCA-LMC expects train_y with shape n x m. Got {tuple(train_y.shape)}.")
    m = train_y.shape[-1]
    if not (1 <= int(rank) <= m):
        raise ValueError(f"LMC_RANK must satisfy 1 <= LMC_RANK <= number of outputs ({m}).")
    y_mean = train_y.mean(dim=0)
    if standardize:
        y_scale = train_y.std(dim=0).clamp_min(1e-8)
    else:
        y_scale = torch.ones_like(y_mean)
    y_std = (train_y - y_mean) / y_scale
    _u, _s, vh = torch.linalg.svd(y_std, full_matrices=False)
    components = vh[: int(rank), :].contiguous()
    scores = y_std.matmul(components.transpose(-1, -2))
    return scores, components, y_mean, y_scale


def build_pca_lmc_model(train_x: Tensor, train_y: Tensor, config: Optional[Any] = None, perturbation_set: Optional[Any] = None) -> Tuple[Any, PCALMCModelAdapter]:
    """Build the PCA-LMC approximation surrogate."""
    rank = int(cfg_get(config, "LMC_RANK", DEFAULT_SURROGATE_CONFIG["LMC_RANK"]))
    standardize = _as_bool(cfg_get(config, "STANDARDIZE_Y", DEFAULT_SURROGATE_CONFIG["STANDARDIZE_Y"]))
    jitter = float(cfg_get(config, "MULTIOUTPUT_JITTER", DEFAULT_SURROGATE_CONFIG["MULTIOUTPUT_JITTER"]))
    scores, components, y_mean, y_scale = _pca_decomposition(train_y, rank=rank, standardize=standardize)
    score_yvar = make_fixed_noise(scores, jitter=jitter)
    input_transform = _make_input_transform(perturbation_set, _clamp_bounds(config, train_x))
    latent_models = []
    for k in range(rank):
        kwargs: Dict[str, Any] = {
            "train_X": train_x,
            "train_Y": scores[..., k : k + 1],
            "train_Yvar": score_yvar[..., k : k + 1],
        }
        if input_transform is not None:
            kwargs["input_transform"] = input_transform
        latent_models.append(SingleTaskGP(**kwargs))
    latent_model = ModelListGP(*latent_models)
    adapter = PCALMCModelAdapter(latent_model=latent_model, components=components, y_mean=y_mean, y_scale=y_scale, rank=rank)
    mll = SumMarginalLogLikelihood(latent_model.likelihood, latent_model)
    return mll, adapter


def build_surrogate_model(
    train_x: Tensor,
    train_y: Tensor,
    config: Optional[Any] = None,
    perturbation_set: Optional[Any] = None,
    fallback_independent: bool = True,
) -> Tuple[Any, Any]:
    """Build a surrogate selected by config.SURROGATE_TYPE."""
    stype = normalise_surrogate_type(cfg_get(config, "SURROGATE_TYPE", "independent"))
    verbose = _as_bool(cfg_get(config, "MULTIOUTPUT_VERBOSE", False))
    if verbose:
        LOGGER.info("Building surrogate type %s for train_y shape %s", stype, tuple(train_y.shape))

    if stype == "independent":
        return build_independent_model(train_x, train_y, config=config, perturbation_set=perturbation_set)

    if stype == "icm":
        try:
            return build_icm_model(train_x, train_y, config=config, perturbation_set=perturbation_set)
        except Exception as exc:
            if fallback_independent and _as_bool(cfg_get(config, "ICM_FALLBACK_TO_INDEPENDENT_ON_ERROR", True)):
                LOGGER.exception("ICM surrogate construction failed; falling back to independent GPs: %s", exc)
                return build_independent_model(train_x, train_y, config=config, perturbation_set=perturbation_set)
            raise

    if stype == "pca_lmc":
        try:
            return build_pca_lmc_model(train_x, train_y, config=config, perturbation_set=perturbation_set)
        except Exception as exc:
            if fallback_independent and _as_bool(cfg_get(config, "PCA_LMC_FALLBACK_TO_INDEPENDENT_ON_ERROR", True)):
                LOGGER.exception("PCA-LMC surrogate construction failed; falling back to independent GPs: %s", exc)
                return build_independent_model(train_x, train_y, config=config, perturbation_set=perturbation_set)
            raise

    raise AssertionError(f"Unhandled surrogate type: {stype}")


def attach_surrogate_config(cfg: Any, config_data: Optional[Mapping[str, Any]] = None) -> None:
    """Attach surrogate config fields to a runner CFG object."""
    if cfg is None:
        return
    for key, value in DEFAULT_SURROGATE_CONFIG.items():
        if not hasattr(cfg, key):
            setattr(cfg, key, value)
    if config_data:
        for key, value in config_data.items():
            if key in DEFAULT_SURROGATE_CONFIG:
                setattr(cfg, key, value)


def install_multioutput_surrogate_patch(
    runner_module: Any,
    config_data: Optional[Mapping[str, Any]] = None,
    use_original_independent: Optional[bool] = None,
) -> Any:
    """Monkey-patch a runner module's initialize_model function."""
    if getattr(runner_module, "_MULTIOUTPUT_SURROGATE_PATCH_INSTALLED", False):
        return runner_module
    if not hasattr(runner_module, "initialize_model"):
        raise AttributeError("Runner module does not define initialize_model; cannot patch surrogate factory.")

    cfg = getattr(runner_module, "CFG", None)
    attach_surrogate_config(cfg, config_data=config_data)
    original_initialize_model = runner_module.initialize_model

    def initialize_model_multioutput(train_x: Tensor, train_y: Tensor, perturbation_set: Optional[Any] = None, *args: Any, **kwargs: Any):
        stype = normalise_surrogate_type(cfg_get(cfg, "SURROGATE_TYPE", "independent"))
        preserve_original = _as_bool(
            cfg_get(cfg, "MULTIOUTPUT_USE_ORIGINAL_INDEPENDENT", DEFAULT_SURROGATE_CONFIG["MULTIOUTPUT_USE_ORIGINAL_INDEPENDENT"])
        )
        if use_original_independent is not None:
            preserve_original = bool(use_original_independent)
        if stype == "independent" and preserve_original:
            return original_initialize_model(train_x, train_y, perturbation_set, *args, **kwargs)
        mll, model = build_surrogate_model(
            train_x=train_x,
            train_y=train_y,
            config=cfg,
            perturbation_set=perturbation_set,
            fallback_independent=True,
        )
        setattr(model, "_rep_ehvi_surrogate_type", stype)
        return mll, model

    runner_module.initialize_model = initialize_model_multioutput
    runner_module._ORIGINAL_INITIALIZE_MODEL_BEFORE_MULTIOUTPUT_PATCH = original_initialize_model
    runner_module._MULTIOUTPUT_SURROGATE_PATCH_INSTALLED = True
    return runner_module
