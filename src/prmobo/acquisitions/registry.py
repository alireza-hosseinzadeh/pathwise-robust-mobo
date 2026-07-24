"""Method registry.

Every optimisation method is declared once here.  A :class:`MethodSpec` names
the acquisition factory, the surrogate the method needs
(``perturbed`` / ``plain`` / ``none``), and default config overrides.

Adding a method to a benchmark is a one-line change in the JSON config, and
ablations are variants defined entirely in configuration through
``METHOD_OVERRIDES`` with a ``BASE_METHOD`` key -- no code duplication.
Example::

    "METHODS": ["mars", "rep_ehvi", "rep_ehvi_unroll"],
    "METHOD_OVERRIDES": {
        "rep_ehvi_unroll": {"BASE_METHOD": "rep_ehvi", "GRAD_MODE": "unroll"}
    }
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Dict

from ..config import Config
from ..problems import ProblemContext
from . import baselines
from .directional import get_dir_rep_ei
from .rep_ehvi import RepEHVIAcquisition
from .support_intersection import get_rep_ehvi_si
from .zeroth_order.cma_es import make_cma_es
from .zeroth_order.differential_evolution import make_diff_evolution
from .zeroth_order.nsga2 import make_nsga2


@dataclass(frozen=True)
class MethodSpec:
    """Declaration of one optimisation method.

    ``factory`` builds a per-iteration acquisition (model-based methods);
    ``ask_tell_factory`` builds a persistent derivative-free optimiser that
    lives across iterations (zeroth-order methods).  Exactly one of the two
    is set for a non-random method.
    """

    name: str
    model_kind: str  # "perturbed" | "plain" | "none"
    factory: Callable[..., Any] | None = None
    ask_tell_factory: Callable[..., Any] | None = None
    default_overrides: Dict[str, Any] = field(default_factory=dict)
    # Supported under CONSTRAINT_HANDLING="feasibility_weighted".  Risk-
    # measure baselines are excluded by BoTorch shape semantics (see
    # acquisitions/feasibility.py) and run under the masking protocol.
    constraint_aware: bool = False
    # q > 1 via the loop's sequential-greedy selection.  Zeroth-order
    # optimisers are inherently one-ask-per-tell and stay q = 1.
    supports_batch: bool = True

    @property
    def is_model_free(self) -> bool:
        return self.model_kind == "none"

    @property
    def is_ask_tell(self) -> bool:
        return self.ask_tell_factory is not None


def _rep_ehvi_factory(model, X_baseline, ctx: ProblemContext, cfg: Config,
                      seed: int):
    return RepEHVIAcquisition(
        model=model, X_baseline=X_baseline, ctx=ctx, cfg=cfg, seed=seed
    )


_REGISTRY: Dict[str, MethodSpec] = {
    # ------------------------------------------------------------------
    # Proposed methods
    # ------------------------------------------------------------------
    "rep_ehvi": MethodSpec(
        name="rep_ehvi", model_kind="perturbed", factory=_rep_ehvi_factory,
        constraint_aware=True,
    ),
    "rep_ehvi_fixed": MethodSpec(
        name="rep_ehvi_fixed", model_kind="perturbed",
        factory=_rep_ehvi_factory,
        default_overrides={"REPRESENTATIVE_DIRECTION_MODE": "fixed"},
        constraint_aware=True,
    ),
    "rep_ehvi_si": MethodSpec(
        name="rep_ehvi_si", model_kind="perturbed",
        factory=get_rep_ehvi_si,
        constraint_aware=True,
    ),
    "dir_rep_ei": MethodSpec(
        name="dir_rep_ei", model_kind="perturbed", factory=get_dir_rep_ei,
        constraint_aware=True,
    ),
    "dir_rep_ei_fixed": MethodSpec(
        name="dir_rep_ei_fixed", model_kind="perturbed",
        factory=get_dir_rep_ei,
        default_overrides={"REPRESENTATIVE_DIRECTION_MODE": "fixed"},
        constraint_aware=True,
    ),
    "rep_uhvi": MethodSpec(
        name="rep_uhvi", model_kind="perturbed", factory=_rep_ehvi_factory,
        default_overrides={"PATH_UNION_TARGET": True},
        constraint_aware=True,
    ),
    # ------------------------------------------------------------------
    # Literature baselines
    # ------------------------------------------------------------------
    "mars": MethodSpec(
        name="mars", model_kind="perturbed", factory=baselines.get_mars_nei,
    ),
    "mars_ucb": MethodSpec(
        name="mars_ucb", model_kind="perturbed",
        factory=baselines.get_mars_ucb,
    ),
    "mars_ts": MethodSpec(
        name="mars_ts", model_kind="perturbed",
        factory=baselines.get_mars_ts,
    ),
    "qnparego_nominal": MethodSpec(
        name="qnparego_nominal", model_kind="plain",
        factory=baselines.get_qnparego_nominal,
        constraint_aware=True,
    ),
    "exp_qnparego": MethodSpec(
        name="exp_qnparego", model_kind="perturbed",
        factory=baselines.get_exp_qnparego,
    ),
    "qnehvi_nominal": MethodSpec(
        name="qnehvi_nominal", model_kind="plain",
        factory=baselines.get_qnehvi_nominal,
        constraint_aware=True,
    ),
    "expectation_nehvi": MethodSpec(
        name="expectation_nehvi", model_kind="perturbed",
        factory=baselines.get_expectation_nehvi,
    ),
    "ivar_nehvi": MethodSpec(
        name="ivar_nehvi", model_kind="perturbed",
        factory=baselines.get_ivar_nehvi,
    ),
    "worstcase_nehvi": MethodSpec(
        name="worstcase_nehvi", model_kind="perturbed",
        factory=baselines.get_worstcase_nehvi,
    ),
    "mvar_nehvi": MethodSpec(
        name="mvar_nehvi", model_kind="perturbed",
        factory=baselines.get_mvar_nehvi,
    ),
    "random": MethodSpec(
        name="random", model_kind="none",
    ),
    # ------------------------------------------------------------------
    # Zeroth-order methods driven by the SMC robustness measure
    # ------------------------------------------------------------------
    "cma_es": MethodSpec(
        name="cma_es", model_kind="none", ask_tell_factory=make_cma_es,
        supports_batch=False,
    ),
    "diff_evolution": MethodSpec(
        name="diff_evolution", model_kind="none",
        ask_tell_factory=make_diff_evolution,
        supports_batch=False,
    ),
    "nsga2": MethodSpec(
        name="nsga2", model_kind="none", ask_tell_factory=make_nsga2,
        supports_batch=False,
    ),
}


def available_methods() -> tuple[str, ...]:
    return tuple(sorted(_REGISTRY))


def resolve_method(name: str, cfg: Config) -> tuple[MethodSpec, Config]:
    """Resolve a method name to its spec and its effective configuration.

    Resolution order: (1) look up ``name`` directly or through
    ``BASE_METHOD`` in ``cfg.METHOD_OVERRIDES[name]``; (2) apply the spec's
    default overrides; (3) apply the user's per-method overrides on top.
    """
    user_overrides = dict(cfg.METHOD_OVERRIDES.get(name, {}))
    base = user_overrides.pop("BASE_METHOD", user_overrides.pop(
        "base_method", name))
    if base not in _REGISTRY:
        raise KeyError(
            f"Unknown method {name!r} (base {base!r}). Registered methods: "
            f"{available_methods()}. Use METHOD_OVERRIDES with BASE_METHOD "
            "to define ablation variants."
        )
    spec = _REGISTRY[base]
    method_cfg = cfg
    if spec.default_overrides:
        method_cfg = method_cfg.with_overrides(spec.default_overrides)
    if user_overrides:
        method_cfg = method_cfg.with_overrides(user_overrides)
    return spec, method_cfg
