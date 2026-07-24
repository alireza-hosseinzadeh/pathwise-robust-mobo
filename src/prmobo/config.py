"""Configuration for path-wise robust MOBO experiments.

One :class:`Config` dataclass drives every method, ablation, and evaluation
setting.  Configs can be loaded from JSON files whose keys use either the
uppercase names below or the lowercase MARS-repository names
(``function_name``, ``n_w``, ``alpha``, ``mvar_ref_point``, ``iterations`` ...).

Per-method overrides
--------------------
``METHOD_OVERRIDES`` maps a method name to a dictionary of Config fields that
are applied only while that method runs.  This is how ablations are expressed
without duplicating code, e.g.::

    "METHOD_OVERRIDES": {
        "rep_ehvi_unroll": {"BASE_METHOD": "rep_ehvi", "GRAD_MODE": "unroll"},
        "rep_ehvi_nosparse": {"BASE_METHOD": "rep_ehvi",
                               "SPARSE_RADR_ENABLED": false}
    }

Any method name appearing in ``METHODS`` that is not a registered acquisition
must define ``BASE_METHOD`` in its override block.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
from dataclasses import dataclass, field, fields, replace
from pathlib import Path
from typing import Any, Dict, Tuple

import torch

# ---------------------------------------------------------------------------
# Mapping between MARS-repo (lowercase) config keys and Config field names.
# ---------------------------------------------------------------------------
_LOWER_KEY_MAP: Dict[str, str] = {
    "function_name": "FUNCTION_NAME",
    "n_w": "N_W_MODEL",
    "hv_n_w": "EVAL_NOISE_SAMPLES",
    "alpha": "ALPHA",
    "mvar_ref_point": "REFERENCE_POINT",
    "ref_point": "REFERENCE_POINT",
    "iterations": "ITERATIONS",
    "n_initial_points": "N_INITIAL_POINTS",
    "n_seeds": "N_SEEDS",
    "seed_offset": "SEED_OFFSET",
    "batch_size": "BATCH_SIZE",
    "mc_samples": "MC_SAMPLES_ACQ",
    "perturbation_kwargs": "PERTURBATION_KWARGS",
    "methods": "METHODS",
    "method_overrides": "METHOD_OVERRIDES",
    "output_dir": "OUTPUT_DIR",
    "config_name": "CONFIG_NAME",
    "surrogate_type": "SURROGATE_TYPE",
    "constraint_handling": "CONSTRAINT_HANDLING",
    "feas_tau": "FEAS_TAU",
    "grad_mode": "GRAD_MODE",
    "path_cache_scope": "PATH_CACHE_SCOPE",
    "path_union_target": "PATH_UNION_TARGET",
    "eval_contour_method": "EVAL_CONTOUR_METHOD",
    "device": "DEVICE",
    "initial_conditions_file": "INITIAL_CONDITIONS_FILE",
    "n_init_seeds": "N_INIT_SEEDS",
    "n_run_seeds": "N_RUN_SEEDS",
    "run_seed_offset": "RUN_SEED_OFFSET",
    "oracle_ehvr": "ORACLE_EHVR",
    "baseline_method": "BASELINE_METHOD",
}


@dataclass
class Config:
    # ------------------------------------------------------------------
    # Main toggles
    # ------------------------------------------------------------------
    QUICK_TEST: bool = False
    CONFIG_NAME: str = "default"

    # ------------------------------------------------------------------
    # Device / dtype
    # ------------------------------------------------------------------
    DEVICE: str = "auto"  # "auto" | "cpu" | "cuda"
    DTYPE: torch.dtype = torch.double

    # ------------------------------------------------------------------
    # Problem
    # ------------------------------------------------------------------
    FUNCTION_NAME: str = "toy"
    REFERENCE_POINT: Tuple[float, ...] | None = None
    PERTURBATION_KWARGS: Dict[str, Any] = field(
        default_factory=lambda: {"method": "sobol-normal", "std_dev": 0.1}
    )

    # ------------------------------------------------------------------
    # Methods to run.  Registered names (see acquisitions.registry):
    #   rep_ehvi, rep_ehvi_fixed, mars, qnehvi_nominal, expectation_nehvi,
    #   random.  Additional names are resolved through METHOD_OVERRIDES.
    # ------------------------------------------------------------------
    METHODS: Tuple[str, ...] = ("mars", "rep_ehvi")
    METHOD_OVERRIDES: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    BASELINE_METHOD: str = "mars"  # reference for the paired statistical tests

    # ------------------------------------------------------------------
    # Benchmark size and seeding protocol
    # ------------------------------------------------------------------
    # Single-level protocol (legacy): N_SEEDS runs, one seed drives both the
    # initial design and the algorithmic randomness.
    N_SEEDS: int = 30
    SEED_OFFSET: int = 0
    # Two-level bias--variance protocol: N_INIT_SEEDS initial-design seeds,
    # each replicated with N_RUN_SEEDS algorithmic-randomness seeds.  When
    # N_INIT_SEEDS is set, it supersedes N_SEEDS and the bias--variance
    # decomposition is reported (benchmark/bias_variance.py).
    N_INIT_SEEDS: int | None = None
    N_RUN_SEEDS: int = 1
    # Offset for run seeds (analogous to SEED_OFFSET for init seeds); lets an
    # HPC array job own one (init, run) block, e.g.
    #   --set SEED_OFFSET=$i --set N_INIT_SEEDS=1
    #   --set RUN_SEED_OFFSET=$r --set N_RUN_SEEDS=1
    RUN_SEED_OFFSET: int = 0
    # Optional oracle EHVR for absolute-bias reporting (else bias is reported
    # relative to BASELINE_METHOD only).
    ORACLE_EHVR: float | None = None
    ITERATIONS: int = 50
    N_INITIAL_POINTS: int = 4
    # Batch size q per BO iteration.  q > 1 uses exact sequential-greedy
    # selection (benchmark/loop.py): each of the q inner steps solves the
    # same differentiable q = 1 acquisition with the batch-so-far appended
    # to the (unobserved) baseline, i.e. the standard qNEHVI-style
    # pending-point conditioning.  Zeroth-order methods remain q = 1 and
    # raise a clear configuration error otherwise.
    BATCH_SIZE: int = 1

    # ------------------------------------------------------------------
    # Shared initial conditions
    # ------------------------------------------------------------------
    # Path of a .pt archive of initial designs (see
    # benchmark/initial_conditions.py).  If None, a deterministic default
    # under OUTPUT_DIR/shared_initial_conditions/ is created on first use, so
    # every per-method script automatically shares identical initial designs
    # (hence identical iteration-0 hypervolume).
    INITIAL_CONDITIONS_FILE: str | None = None

    # ------------------------------------------------------------------
    # Surrogate model
    # ------------------------------------------------------------------
    SURROGATE_TYPE: str = "independent"  # "independent" | "icm" | "pca_lmc"

    # ------------------------------------------------------------------
    # Constrained problems
    # ------------------------------------------------------------------
    # "masking": every infeasible realisation is mapped to the reference
    #   point at evaluation time (zero-hypervolume, penalised GP data); all
    #   methods supported; identical to the pre-2.0 protocol.
    # "feasibility_weighted": differentiable relaxation.  The surrogate is
    #   fit jointly on objectives + constraint slacks; constraint-aware
    #   acquisitions soft-mask each posterior realisation toward the
    #   reference point by its smooth feasibility probability (equals hard
    #   masking as FEAS_TAU -> 0).  See acquisitions/feasibility.py for the
    #   supported method set; other methods raise a configuration error.
    CONSTRAINT_HANDLING: str = "masking"
    # Dimensionless smoothness of the feasibility sigmoid (slacks are
    # normalised by their observed per-constraint standard deviation).
    FEAS_TAU: float = 0.05

    N_W_MODEL: int = 24
    GP_FIT_MAXITER: int = 100
    TRAIN_YVAR_FLOOR: float = 1e-7
    GP_JITTER: float = 1e-6

    # ------------------------------------------------------------------
    # Acquisition optimisation
    # ------------------------------------------------------------------
    MC_SAMPLES_ACQ: int = 8
    USE_OPTIMIZE_ACQF: bool = True
    OPT_NUM_RESTARTS: int = 10
    OPT_RAW_SAMPLES: int = 128
    OPT_MAXITER: int = 80
    OPT_BATCH_LIMIT: int = 5
    GRID_N: int = 41
    # Acquisition-optimizer strategy. "auto" uses an exhaustive grid
    # on problems with dim <= ACQ_GRID_MAX_DIM (linspace for d=1,
    # scrambled Sobol otherwise) followed by optional multi-start
    # L-BFGS refinement seeded at the top grid points; "grid" forces
    # it; "lbfgs" forces the plain optimize_acqf path. The grid path
    # is what makes the Toy / GMM(2,4) comparison land on the correct
    # conclusion: the Rep-EHVI landscape is harder to optimize than
    # MARS's single scalarization, so under-optimization masks its
    # advantage.
    ACQ_OPT_METHOD: str = "auto"
    ACQ_GRID_N: int = 1025
    ACQ_GRID_TOPK: int = 10
    ACQ_GRID_REFINE: bool = True
    ACQ_GRID_MAX_DIM: int = 2
    CANDIDATE_SET_N: int = 256
    USE_GRID_FOR_1D: bool = True

    # ------------------------------------------------------------------
    # MVaR level and representative construction
    # ------------------------------------------------------------------
    ALPHA: float = 0.90
    N_REPRESENTATIVES: int = 4
    SIMPLEX_EPS: float = 1e-4
    REPRESENTATIVE_DIRECTION_MODE: str = "radr"  # "radr" | "fixed"
    RADR_USE_FOR_EVAL: bool = True
    # optional: initialize the representative budget from the
    # participation-ratio effective dimension of the contour scatter
    # (contours.radr.effective_dimension); min(r, M-1) heuristic.
    RADR_BUDGET_FROM_EFFECTIVE_DIM: bool = False

    # Smooth survival estimator and local support scores
    SURVIVAL_TAU: float = 0.05
    SUPPORT_BANDWIDTH: float = 0.12
    SUPPORT_GAMMA: float = 1.0
    SUPPORT_EPS: float = 1e-12
    SUPPORT_UNIFORM_MIX: float = 0.02

    # ------------------------------------------------------------------
    # Inner contour program (representative solver)
    # ------------------------------------------------------------------
    CONTOUR_LR: float = 0.18
    CONTOUR_PENALTY: float = 40.0
    CONTOUR_INIT_QUANTILE: float = 0.10
    CONTOUR_MARGIN: float = 0.10
    # Forward solve: iterate to (approximate) stationarity under no_grad.
    CONTOUR_FORWARD_MAX_STEPS: int = 200
    CONTOUR_FORWARD_TOL: float = 1e-5
    # Legacy unrolled step count (used only when GRAD_MODE == "unroll").
    CONTOUR_STEPS: int = 18

    # ------------------------------------------------------------------
    # Gradient mode through the inner solvers (contour + RADR)
    #   "cg"      : exact implicit-function-theorem gradient, Hessian solve
    #               by damped conjugate gradients on Hessian-vector products.
    #   "neumann" : truncated Neumann re-attachment; K differentiable
    #               fixed-point steps started at the converged solution.
    #   "unroll"  : legacy behaviour -- differentiate through a fixed number
    #               of unrolled steps from the (detached) initialisation.
    # ------------------------------------------------------------------
    GRAD_MODE: str = "cg"
    IFT_NEUMANN_STEPS: int = 20
    IFT_CG_ITERS: int = 25
    IFT_CG_TOL: float = 1e-8
    IFT_CG_DAMPING: float = 1e-4

    # ------------------------------------------------------------------
    # RADR direction learning
    # ------------------------------------------------------------------
    RADR_DIRECTION_LR: float = 0.20
    RADR_DIRECTION_STEPS: int = 6           # unroll mode only
    RADR_FORWARD_MAX_STEPS: int = 100
    RADR_FORWARD_TOL: float = 1e-5
    RADR_CONTOUR_TAU: float = 0.08
    RADR_SOFTMAX_TAU: float = 0.08
    RADR_NOVELTY_TAU: float = 0.08
    RADR_PSI_EPS: float = 1e-4
    RADR_MATRIX_RIDGE: float = 1e-6
    RADR_RESIDUAL_DIVERSITY_WEIGHT: float = 1.0
    RADR_ORTHOGONALITY_WEIGHT: float = 0.25
    RADR_ENTROPY_WEIGHT: float = 1e-2
    RADR_CONTOUR_SCORE_WEIGHT: float = 1.0
    RADR_MEAN_SCORE_WEIGHT: float = 0.10
    RADR_USE_SMOOTH_CHEBYSHEV_SELECTOR: bool = True
    SMOOTH_CHEBYSHEV_TAU: float = 0.03
    RADR_REP_DIVERSITY_WEIGHT: float = 0.10
    RADR_REP_DIVERSITY_BANDWIDTH: float = 0.15

    # ------------------------------------------------------------------
    # SparseRADR adaptive-cardinality compression
    # ------------------------------------------------------------------
    SPARSE_RADR_ENABLED: bool = True
    SPARSE_MIN_REPRESENTATIVES: int = 1
    SPARSE_GATE_TAU: float = 0.08
    SPARSE_KEEP_THRESHOLD: float = 0.50
    SPARSE_SCORE_THRESHOLD: float = 0.35
    SPARSE_SUPPORT_WEIGHT: float = 0.45
    SPARSE_NOVELTY_WEIGHT: float = 0.35
    SPARSE_DIRECTION_NOVELTY_WEIGHT: float = 0.10
    SPARSE_CONTOUR_WEIGHT: float = 0.10
    SPARSE_COMPLEXITY_PENALTY: float = 0.0
    SPARSE_PRUNE_EVAL_REPS: bool = True

    # ------------------------------------------------------------------
    # Support-intersection representatives (Hausdorff-motivated variant)
    # ------------------------------------------------------------------
    # Representatives are constrained to the realised outcome cloud itself:
    # differentiable soft-argmax over cloud points whose logits combine
    # contour proximity, directional alignment, support, and sequential
    # diversity.  No inner solve is required (the intersection of the
    # dimension-<= r support with the contour is a small finite set), so the
    # construction is one softmax pass per direction.
    SI_TAU: float = 0.05
    SI_CONTOUR_WEIGHT: float = 30.0
    SI_ALIGN_WEIGHT: float = 4.0
    SI_SUPPORT_WEIGHT: float = 1.0
    SI_DIVERSITY_WEIGHT: float = 8.0
    SI_DIVERSITY_BANDWIDTH: float = 0.15

    # ------------------------------------------------------------------
    # Directional robust improvement acquisition (dir_rep_ei)
    # ------------------------------------------------------------------
    # Improvement is measured by Chebyshev scalarisations along the learned
    # (Sparse)RADR directions and averaged, instead of by hypervolume.
    DIR_EI_USE_SOFTPLUS: bool = True
    DIR_EI_SOFTPLUS_BETA: float = 50.0
    DIR_EI_WEIGHT_BY_PI: bool = True

    # ------------------------------------------------------------------
    # Zeroth-order (derivative-free) methods driven by the SMC robustness
    # measure: cma_es, diff_evolution, nsga2.
    # ------------------------------------------------------------------
    ZO_POPULATION: int = 16
    ZO_SMC_PARTICLES: int = 128
    ZO_SMC_REFERENCE_SAMPLES: int = 512
    ZO_SMC_STAGES: int = 4
    ZO_FITNESS_PATHS: int = 64
    ZO_CMA_SIGMA0: float = 0.25
    ZO_DE_F: float = 0.7
    ZO_DE_CR: float = 0.9
    ZO_NSGA_ETA_CROSSOVER: float = 15.0
    ZO_NSGA_ETA_MUTATION: float = 20.0
    ZO_NSGA_MUTATION_PROB: float | None = None  # default 1/dim

    # ------------------------------------------------------------------
    # Rep-EHVI path averaging
    # ------------------------------------------------------------------
    PATH_SAMPLES_ACQ: int = 12
    # "instance": historical representative measures and path decompositions
    #             are built once per acquisition instance from baseline-only
    #             posterior draws (qNEHVI-style caching; fast, deterministic).
    # "forward" : legacy joint resampling of baseline + candidate inside every
    #             forward call (exact joint coupling; slow; kept for ablation).
    PATH_CACHE_SCOPE: str = "instance"
    PATH_CACHE_MERGE_EQUIVALENT_FRONTS: bool = True
    PATH_CACHE_HASH_DECIMALS: int = 10
    # Rep-UHVI ablation: score candidates against the single union
    # front of all historical representatives instead of the cached
    # path fronts (Corollary 'cost of the union target').
    PATH_UNION_TARGET: bool = False

    # ------------------------------------------------------------------
    # Final EHVR evaluation
    # ------------------------------------------------------------------
    EVAL_NOISE_SAMPLES: int = 2048
    EHVR_PATH_SAMPLES: int = 4096
    EHVR_EXACT_ENUM_THRESHOLD: int = 4096
    EVAL_CACHE_DESIGN_MEASURES: bool = True
    UNION_HV_DIAGNOSTIC: bool = True
    EVAL_CONTOUR_METHOD: str = "plain"  # "plain" | "smc"
    # (D8) risk-neutral EHVR: representatives are uniform subsamples
    # of the exact outcome law itself; the difference to the alpha-
    # level value is the price of robustness.
    EVAL_RISK_NEUTRAL: bool = False
    EVAL_RISK_NEUTRAL_REPS: int = 16
    # posterior credibility intervals for surrogate-quoted measures
    EVAL_POSTERIOR_INTERVAL_DRAWS: int = 16

    # ------------------------------------------------------------------
    # SMC high-fidelity contour sampler (offline evaluation only)
    # ------------------------------------------------------------------
    SMC_PARTICLES: int = 512
    SMC_REFERENCE_SAMPLES: int = 2048
    SMC_STAGES: int = 8
    SMC_BETA_MAX: float = 60.0
    SMC_ESS_THRESHOLD: float = 0.5
    SMC_MUTATION: str = "rw"  # "rw" | "mala"
    SMC_MUTATION_STEPS: int = 3
    SMC_STEP_SIZE: float = 0.15
    SMC_ATTRACTION_DIRECTIONS: int = 8
    SMC_ATTRACTION_BANDWIDTH: float = 0.25
    SMC_ATTRACTION_EPS: float = 1e-3
    SMC_SUPPORT_KAPPA: float = 1.0

    # ------------------------------------------------------------------
    # Runtime / output
    # ------------------------------------------------------------------
    VERBOSE_ITERATIONS: bool = True
    CHECKPOINT_RESULTS: bool = True
    RESUME_COMPLETED: bool = True
    # Within-run checkpointing: after every completed iteration the
    # full run state (X, Y, trajectories) is written atomically; an
    # interrupted run resumes from the last completed iteration.
    ITER_CHECKPOINT: bool = True
    OUTPUT_DIR: str = "output"

    # ------------------------------------------------------------------
    # Statistical analysis
    # ------------------------------------------------------------------
    SIGNIFICANCE_LEVEL: float = 0.05
    CONFIDENCE_LEVEL: float = 0.95
    SAMPLE_EFFICIENCY_CENSORED_VALUE_OFFSET: int = 1

    # ------------------------------------------------------------------
    def apply_quick_test_overrides(self) -> None:
        if not self.QUICK_TEST:
            return
        self.N_SEEDS = 1
        self.ITERATIONS = 1
        self.N_INITIAL_POINTS = 3
        self.N_W_MODEL = 8
        self.MC_SAMPLES_ACQ = 2
        self.GRID_N = 9
        self.N_REPRESENTATIVES = 2
        self.CONTOUR_FORWARD_MAX_STEPS = 40
        self.RADR_FORWARD_MAX_STEPS = 20
        self.IFT_NEUMANN_STEPS = 3
        self.IFT_CG_ITERS = 10
        self.PATH_SAMPLES_ACQ = 3
        self.EVAL_NOISE_SAMPLES = 128
        self.EHVR_PATH_SAMPLES = 64
        self.EHVR_EXACT_ENUM_THRESHOLD = 128
        self.SMC_PARTICLES = 64
        self.SMC_REFERENCE_SAMPLES = 128
        self.SMC_STAGES = 3
        self.ZO_POPULATION = 6
        self.ZO_SMC_PARTICLES = 48
        self.ZO_SMC_REFERENCE_SAMPLES = 96
        self.ZO_SMC_STAGES = 2
        self.ZO_FITNESS_PATHS = 16

    def validate(self) -> None:
        """Cheap cross-field checks run once at load time."""
        if int(self.BATCH_SIZE) < 1:
            raise ValueError(
                f"BATCH_SIZE must be >= 1, got {self.BATCH_SIZE}.")
        self.BATCH_SIZE = int(self.BATCH_SIZE)
        if self.CONSTRAINT_HANDLING not in ("masking",
                                            "feasibility_weighted"):
            raise ValueError(
                "CONSTRAINT_HANDLING must be 'masking' or "
                f"'feasibility_weighted', got {self.CONSTRAINT_HANDLING!r}.")
        if float(self.FEAS_TAU) <= 0:
            raise ValueError(
                f"FEAS_TAU must be positive, got {self.FEAS_TAU}.")
        if self.SURROGATE_TYPE not in ("independent", "icm", "pca_lmc"):
            raise ValueError(
                "SURROGATE_TYPE must be 'independent', 'icm' or 'pca_lmc', "
                f"got {self.SURROGATE_TYPE!r}.")

    def with_overrides(self, overrides: Dict[str, Any]) -> "Config":
        """Return a copy of this config with method-specific overrides applied."""
        valid = {f.name for f in fields(self)}
        clean = {}
        for key, value in overrides.items():
            upper = _LOWER_KEY_MAP.get(key, key if key.isupper() else key.upper())
            if upper in valid:
                clean[upper] = _coerce_value(upper, value)
            elif upper == "BASE_METHOD":
                continue
            else:
                raise KeyError(f"Unknown config override key: {key!r}")
        return replace(self, **clean)


# ---------------------------------------------------------------------------
# JSON / CLI loading
# ---------------------------------------------------------------------------

def _coerce_value(key: str, value: Any) -> Any:
    if key == "DTYPE" and isinstance(value, str):
        return {"float32": torch.float, "float64": torch.double,
                "double": torch.double, "float": torch.float}[value.lower()]
    if key in {"METHODS"} and isinstance(value, (list, tuple)):
        return tuple(str(v) for v in value)
    if key == "REFERENCE_POINT" and value is not None:
        return tuple(float(v) for v in value)
    return value


# Keys from pre-1.1 config files whose features were removed or superseded;
# they are accepted and ignored (with a warning) for backward compatibility.
_LEGACY_IGNORED_KEYS = {
    "USE_CUDA_IF_AVAILABLE",   # superseded by DEVICE ("auto"/"cpu"/"cuda")
    "FEASIBILITY_TAU",         # renamed FEAS_TAU (feasibility_weighted mode)
    "MIN_FEASIBLE_EVAL_SAMPLES",
    "Q_BATCH_DIVERSITY_PENALTY",  # superseded by exact sequential greedy
    "MARS_SCALARIZATION",      # MARS objective is fixed (VaR of Chebyshev)
    "PATH_CACHE_ENABLED",      # cache is always on; see PATH_CACHE_SCOPE
}


def update_config_from_dict(cfg: Config, data: Dict[str, Any]) -> Config:
    valid = {f.name for f in fields(cfg)}
    for key, value in data.items():
        upper = _LOWER_KEY_MAP.get(key, key if key.isupper() else key.upper())
        if upper in _LEGACY_IGNORED_KEYS:
            print(f"[config] ignoring legacy key {key!r} "
                  f"(removed in prmobo >= 1.1)")
            continue
        if upper not in valid:
            raise KeyError(
                f"Unknown config key {key!r}. Valid keys are the Config "
                f"dataclass fields or their MARS-style lowercase aliases."
            )
        setattr(cfg, upper, _coerce_value(upper, value))
    return cfg


def load_config(path: str | Path | None = None,
                extra: Dict[str, Any] | None = None) -> Config:
    cfg = Config()
    if path is not None:
        with open(path, "r") as fh:
            data = json.load(fh)
        update_config_from_dict(cfg, data)
        cfg.CONFIG_NAME = Path(path).stem
    if extra:
        update_config_from_dict(cfg, extra)
    cfg.apply_quick_test_overrides()
    cfg.validate()
    return cfg


def parse_args_and_load_config(argv: list[str] | None = None) -> Config:
    parser = argparse.ArgumentParser(
        description="Path-wise robust MOBO benchmark runner"
    )
    parser.add_argument("config", nargs="?", default=None,
                        help="JSON config file")
    parser.add_argument("--quick", action="store_true",
                        help="quick smoke-test settings")
    parser.add_argument("--set", action="append", default=[],
                        metavar="KEY=VALUE",
                        help="override a config field, e.g. --set ITERATIONS=5")
    args = parser.parse_args(argv)

    extra: Dict[str, Any] = {}
    for item in args.set:
        key, _, raw = item.partition("=")
        try:
            value = json.loads(raw)
        except json.JSONDecodeError:
            value = raw
        extra[key] = value
    if args.quick:
        extra["QUICK_TEST"] = True
    return load_config(args.config, extra)


def config_as_json(cfg: Config) -> Dict[str, Any]:
    out = {}
    for f in fields(cfg):
        value = getattr(cfg, f.name)
        if isinstance(value, torch.dtype):
            value = str(value).replace("torch.", "")
        out[f.name] = value
    return out
