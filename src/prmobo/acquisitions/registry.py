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
from .path_ehvi import get_path_cvar_hvi, get_path_ehvi, get_path_ts
from .literature import (get_bbox_inatsu, get_bbox_inatsu_mm, get_ergo2_ehvi, get_ergo2_mv, get_ergo2_mv_scalar,
                         get_ergo2_mv_tail, get_ergo_mv, get_mv_parego, get_rmobo_iu, get_rmobo_iu_al, get_sparego,
                         get_sparego_norm)
from .mars_multi import get_mars_hv_multi, get_mars_multi, get_mars_multi_norm
from .mars_variants import get_mars_ts_path, get_mars_ucb_chv
from .single_path import get_expectation_nehvi_1path, get_mvar_nehvi_1path, get_nehvi_1path
from .pshi import (get_pshi_capped, get_pshi_cvar, get_pshi_e, get_pshi_jcvar, get_pshi_jcvar_factor,
                   get_pshi_jcvar_robust, get_pshi_jvar, get_pshi_mvar, get_pshi_union)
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
    # ---- multi-weight MARS (v2.6): L scalarisations per iteration, averaged ----
    "mars_multi": MethodSpec(
        name="mars_multi", model_kind="perturbed", factory=get_mars_multi,
    ),
    "mars_hv_multi": MethodSpec(
        name="mars_hv_multi", model_kind="perturbed", factory=get_mars_hv_multi,
    ),
    # ---- literature re-implementations (v2.7): see acquisitions/literature.py ----
    "sparego": MethodSpec(name="sparego", model_kind="plain", factory=get_sparego),
    "rmobo_iu": MethodSpec(name="rmobo_iu", model_kind="perturbed", factory=get_rmobo_iu),
    "ergo2_mv": MethodSpec(name="ergo2_mv", model_kind="perturbed", factory=get_ergo2_mv),      # the shared-draw moment NEHVI (ours)
    # v2.9.8: the same model with one scalar multiple (the comonotone one-factor shock), from the
    # whole law and from its lower 1 - alpha tail (the common-shock CVaR under the model)
    "ergo2_mv_scalar": MethodSpec(name="ergo2_mv_scalar", model_kind="perturbed", factory=get_ergo2_mv_scalar),
    "ergo2_mv_tail": MethodSpec(name="ergo2_mv_tail", model_kind="perturbed", factory=get_ergo2_mv_tail),
    "ergo2_ehvi": MethodSpec(name="ergo2_ehvi", model_kind="perturbed", factory=get_ergo2_ehvi),  # ERGO-II (Wauters, 2024)
    "ergo_mv": MethodSpec(name="ergo_mv", model_kind="perturbed", factory=get_ergo_mv),
    "mv_parego": MethodSpec(name="mv_parego", model_kind="perturbed", factory=get_mv_parego),
    "bbox_inatsu": MethodSpec(name="bbox_inatsu", model_kind="perturbed", factory=get_bbox_inatsu),
    # ---- v2.9.7: the published rules beside the campaign variants (literature.py) ----
    "sparego_norm": MethodSpec(name="sparego_norm", model_kind="plain", factory=get_sparego_norm),
    "rmobo_iu_al": MethodSpec(name="rmobo_iu_al", model_kind="perturbed", factory=get_rmobo_iu_al),
    "bbox_inatsu_mm": MethodSpec(name="bbox_inatsu_mm", model_kind="perturbed", factory=get_bbox_inatsu_mm),
    # multi-weight MARS with MARS's own (normalised) Chebyshev scalarisation: the ablation
    # of the single-weight rule with nothing else changed (mars_multi is un-normalised)
    "mars_multi_norm": MethodSpec(name="mars_multi_norm", model_kind="perturbed", factory=get_mars_multi_norm),
    "mars_ucb": MethodSpec(
        name="mars_ucb", model_kind="perturbed",
        factory=baselines.get_mars_ucb,
    ),
    "mars_ts": MethodSpec(
        name="mars_ts", model_kind="perturbed",
        factory=baselines.get_mars_ts,
    ),
    # v2.9.7: MARS-UCB and MARS-TS as in the released code of Daulton et al. (2022);
    # mars_ucb and mars_ts are the campaign's variants (acquisitions/mars_variants.py)
    "mars_ucb_chv": MethodSpec(
        name="mars_ucb_chv", model_kind="perturbed", factory=get_mars_ucb_chv,
    ),
    "mars_ts_path": MethodSpec(
        name="mars_ts_path", model_kind="plain", factory=get_mars_ts_path,
        default_overrides={"PSHI_SAMPLES": 1},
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
    # ---- path-wise robust improvement on GP sample paths (v2.4) ----------
    # Plain surrogate: perturbations are applied inside the acquisition, one
    # draw per (sample path, design), so the realised front of each sample
    # is scored exactly as the evaluation target defines it.
    # ---- PSHI: path-wise scalarised hypervolume improvement (v2.5) -------
    # Hypervolume scalarisation on GP sample paths; the greedy step of the
    # path-averaged robust hypervolume as a one-dimensional expected
    # improvement. Plain surrogate, one perturbation per path and design.
    "pshi_e": MethodSpec(
        name="pshi_e", model_kind="plain", factory=get_pshi_e,
        constraint_aware=True,
    ),
    "pshi_cvar": MethodSpec(
        name="pshi_cvar", model_kind="plain", factory=get_pshi_cvar,
        constraint_aware=True,
    ),
    "pshi_mvar": MethodSpec(
        name="pshi_mvar", model_kind="plain", factory=get_pshi_mvar,
        constraint_aware=True,
    ),
    "pshi_jcvar": MethodSpec(
        name="pshi_jcvar", model_kind="plain", factory=get_pshi_jcvar,
        constraint_aware=True,
    ),
    "pshi_jvar": MethodSpec(
        name="pshi_jvar", model_kind="plain", factory=get_pshi_jvar,
        constraint_aware=True,
    ),
    # v2.9.8: PSHI-J under the shared-factor model (PSHI_FACTOR_SHARE) and the form robust
    # to the coupling (the smallest relative gain over PSHI_ROBUST_SHARES)
    "pshi_jcvar_factor": MethodSpec(
        name="pshi_jcvar_factor", model_kind="plain", factory=get_pshi_jcvar_factor,
        default_overrides={"PSHI_NOISE_COUPLING": "factor"},
        constraint_aware=True,
    ),
    "pshi_jcvar_robust": MethodSpec(
        name="pshi_jcvar_robust", model_kind="plain", factory=get_pshi_jcvar_robust,
        default_overrides={"PSHI_NOISE_COUPLING": "robust"},
        constraint_aware=True,
    ),
    "pshi_union": MethodSpec(
        name="pshi_union", model_kind="plain", factory=get_pshi_union,
        constraint_aware=True,
    ),
    # PSHI-tau (v2.9.2): the capped expectation E[min(H, tau)] of the realised-
    # front hypervolume, the form with a greedy guarantee (supplement, S4);
    # cap from PSHI_CAP_QUANTILE / PSHI_CAP_MULT.
    "pshi_capped": MethodSpec(
        name="pshi_capped", model_kind="plain", factory=get_pshi_capped,
        constraint_aware=True,
    ),
    "path_ehvi": MethodSpec(
        name="path_ehvi", model_kind="plain", factory=get_path_ehvi,
        constraint_aware=True,
    ),
    "path_cvar_hvi": MethodSpec(
        name="path_cvar_hvi", model_kind="plain", factory=get_path_cvar_hvi,
        constraint_aware=True,
    ),
    "path_ts": MethodSpec(
        name="path_ts", model_kind="plain", factory=get_path_ts,
        constraint_aware=True,
    ),
    # v2.9.7: the path-wise EHVI under the common shock, the stand-in for the integrated
    # EHVI of the conditional Pareto front method (Trappler et al., 2025)
    "path_ehvi_cs": MethodSpec(
        name="path_ehvi_cs", model_kind="plain", factory=get_path_ehvi,
        default_overrides={"PATH_NOISE_COUPLING": "common"},
        constraint_aware=True,
    ),
    "path_ehvi_hard": MethodSpec(
        name="path_ehvi_hard", model_kind="plain", factory=get_path_ehvi,
        default_overrides={"PATH_ACQ_SMOOTH": False, "PATH_ACQ_LOG": False},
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
    # NSGA-II on the nominal objectives, as in Daulton et al. (2022): the fitness is
    # the nominal outcome and its hypervolume gain against the archive.
    "nsga2_nominal": MethodSpec(
        name="nsga2_nominal", model_kind="none", ask_tell_factory=make_nsga2,
        supports_batch=False, default_overrides={"ZO_SIGNAL": "nominal"},
    ),
    # ---- the RFF family of Daulton et al. (2022), on one sample path (v2.9) ----
    "nehvi_1path": MethodSpec(
        name="nehvi_1path", model_kind="plain", factory=get_nehvi_1path,
        constraint_aware=True, default_overrides={"PSHI_SAMPLES": 1},
    ),
    "expectation_nehvi_1path": MethodSpec(
        name="expectation_nehvi_1path", model_kind="plain", factory=get_expectation_nehvi_1path,
        constraint_aware=True, default_overrides={"PSHI_SAMPLES": 1},
    ),
    "mvar_nehvi_1path": MethodSpec(
        name="mvar_nehvi_1path", model_kind="plain", factory=get_mvar_nehvi_1path,
        constraint_aware=True, default_overrides={"PSHI_SAMPLES": 1},
    ),
    # v2.9.7: the two single-path forms that draw perturbations, with one fixed set
    # for every design as in the released code (single_path.py, SINGLE_PATH_DRAWS)
    "expectation_nehvi_1path_crn": MethodSpec(
        name="expectation_nehvi_1path_crn", model_kind="plain", factory=get_expectation_nehvi_1path,
        constraint_aware=True, default_overrides={"PSHI_SAMPLES": 1, "SINGLE_PATH_DRAWS": "crn"},
    ),
    "mvar_nehvi_1path_crn": MethodSpec(
        name="mvar_nehvi_1path_crn", model_kind="plain", factory=get_mvar_nehvi_1path,
        constraint_aware=True, default_overrides={"PSHI_SAMPLES": 1, "SINGLE_PATH_DRAWS": "crn"},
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
