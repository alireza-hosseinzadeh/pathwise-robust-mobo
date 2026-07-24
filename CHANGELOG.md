# Changelog

## v2.2.0 (paper v9 companion)

- **Rep-UHVI union-target ablation** (`rep_uhvi`): new `PATH_UNION_TARGET`
  configuration key; `build_cached_path_decompositions` returns a single
  pseudo-path holding the nondominated union front of all historical
  representatives with mass one, so candidate scoring reduces to
  union-hypervolume improvement (Corollary "cost of the union target").
- **`dir_rep_ei_fixed`** registered: directional Chebyshev-improvement
  utility with fixed Sobol--Dirichlet directions, completing the crossed
  2x2x2 ablation grid (set utility x direction mechanism x budget).
- **Ablation-grid configurations** `configs/abl_grid_toy.json`,
  `configs/abl_grid_gmm2.json` define all eight grid cells (L=1 variants
  via `METHOD_OVERRIDES` with `BASE_METHOD`) plus `rep_uhvi` and `mars`;
  runner `scripts/run_ablation_grid.sh`.
- **All-family two-level configurations**
  `configs/canonical_<family>_twolevel.json` (25 init x 2 run seeds,
  methods restricted to the primary pair {mars, rep_ehvi}) for every
  benchmark family; runner `scripts/run_two_level_all.sh`.
- **`contours.radr.effective_dimension`**: participation-ratio estimate of
  the intrinsic contour dimension from the RADR scatter matrix, with
  `budget_from_effective_dimension` and the reserved configuration flag
  `RADR_BUDGET_FROM_EFFECTIVE_DIM` (min(r, M-1) budget heuristic of
  Theorem 1).
- **(D8) risk-neutral EHVR** `benchmark.evaluation.risk_neutral_ehvr`
  behind `EVAL_RISK_NEUTRAL` / `EVAL_RISK_NEUTRAL_REPS`: representatives
  are uniform subsamples of the exact outcome law; the report gains
  `ehvr_risk_neutral` and `price_of_robustness`.
- **Posterior credibility intervals**
  `benchmark.evaluation.posterior_measure_intervals`
  (`EVAL_POSTERIOR_INTERVAL_DRAWS`): mean/sd/central-90% interval of the
  surrogate-based EHVR over joint GP posterior draws; surrogate-quoted
  numbers are reported next to this interval.
- Registry now exposes **sixteen package-native methods** (twenty with the
  MARS-repository comparators).

## v2.1.0 (this release)

Theory release: the submodular lower bound of the paper (main text
Sec. "A non-asymptotic lower bound from submodularity"; proofs and
validation in the online supplement) and its executable validation
protocol. No changes to the benchmark loop, methods, configs, or archive
format: every v2.0.0 artefact remains byte-identical and valid.

**Theory module (`src/prmobo/theory/`).**
- `submodular.py`: exact hypervolume (2-D staircase + recursive M >= 3),
  vectorised 2-D HVI, the coupled-path `EHVRSetFunction` with exact
  marginals, exact total curvature on the positive ground set,
  machine-precision submodularity/monotonicity checks, greedy with
  forbidden sets, and the curvature factor `kappa_c(T)` with the
  per-horizon epsilon-greedy floor.
- `np_gp.py`: torch-free RBF-ARD GP (multistart MLE, jittered Cholesky)
  with per-objective information gain — the numpy backend needs no GPU
  and no torch.
- `bound.py`: the paper's constants verbatim — `beta_t`, the hypervolume
  Lipschitz constant `M*B^(M-1)`, and the information-gain error budget
  `r_T` (Srinivas et al. 2012 Lemma 5.4 + Azuma with the conservative
  2*sigma_f factor).
- `np_problems.py`: exact numpy transcriptions of the BoTorch robust toy
  problem and the 2/3/4-objective GMM family (verified against upstream
  formulas), with the canonical reference points and perturbation scales.
- `torch_backend.py`: `--backend prmobo` adapter that reuses the exact
  benchmark problems, perturbation laws, and reference points via
  `load_config`/`build_context`.
- `src/prmobo/__init__.py` now degrades gracefully without torch so the
  theory subpackage imports on bare numpy environments.

**Validation protocol (`scripts/run_bound_validation.py`).**
Three layers, written to `output/bound_validation/`:
BV-1 structural checks (0/400 submodularity violations expected — the MC
estimator is an exact mixture of coverage functions), BV-2 gain-envelope
calibration (geometric vs fitted Lipschitz constant with coverage), BV-3
measured and theoretical floors along greedy gain-UCB / gain-mean runs
against a disjoint greedy oracle, with a four-panel summary figure.
Shipped demo results: toy (8 seeds, T = 40) and gmm2 (6 seeds, T = 30) —
all measured floors hold at every (seed, t). Slurm entry point:
`slurm/bound_validation_cpu.slurm`.

**Tests.** `tests/test_theory_bound.py`: 12 tests covering exact
hypervolume against Monte Carlo, submodularity/monotonicity, curvature
identities, greedy vs brute-force optimum, the epsilon-greedy floor,
bound-constant monotonicity, GP interpolation/information gain, and an
end-to-end toy run.

## v2.0.0

Feature-complete release: q-batch, constraint-aware acquisition, and
multi-output surrogates, with q = 1 / masking / independent defaults
byte-identical to v1.2.1 so all released archives remain reproducible.

**Batch selection (q > 1).** `BATCH_SIZE` is live. Batches are selected by
exact sequential greedy (`benchmark/loop.py::propose_greedy_batch`): each of
the q inner steps solves the same differentiable q = 1 acquisition with the
batch-so-far appended to `X_baseline`, i.e. qNEHVI-style marginalisation of
unobserved pending points, so IFT/CG gradients through the contour solver
are untouched. The j-th greedy step perturbs the acquisition seed by `17*j`
for batch diversity of scalarisation-weight and Thompson-draw comparators.
Zeroth-order methods (`cma_es`, `diff_evolution`, `nsga2`) are inherently
one-ask-per-tell and raise a clear configuration error for q > 1; `random`
draws q Sobol points. New configs: `canonical_{toy,bc}_q{2,4,8}` (now truly
batched), `canonical_welded_beam_q{2,4}`, `canonical_disc_brake_q4`.

**Constrained protocols.** `CONSTRAINT_HANDLING = "masking"` (default) is
the unchanged hard-masking protocol supporting all 18 methods.
`"feasibility_weighted"` is its differentiable relaxation
(`acquisitions/feasibility.py`): the surrogate is fit jointly on the M raw
objectives and C constraint slacks (M + C outputs through the same
independent/ICM/PCA-LMC machinery and `InputPerturbation`); inside the
Rep-EHVI family every posterior realisation at every perturbed input is
soft-masked toward the reference point by its smooth feasibility
`prod_j sigmoid(s_j / (FEAS_TAU * scale_j))`, which equals hard masking as
`FEAS_TAU -> 0`; the nominal qNEHVI/qNParEGO baselines receive native
BoTorch `constraints` with `eta = FEAS_TAU` on scale-normalised slacks.
Risk-measure baselines (MARS family, expectation/IVaR/MVaR/worst-case
NEHVI, Exp-qNParEGO) are shape-incompatible with BoTorch constraint
weighting and remain first-class citizens of the masking protocol — the
same split robust_mobo itself uses. The EHVR evaluation layer is always the
exact hard-masked truth, identical across protocols (shared iteration-0
EHVR). New configs: `canonical_<p>_soft` for all nine constrained problems
plus `canonical_{bc,welded_beam}_soft_q4`.

**Multi-output surrogates.** `SURROGATE_TYPE = independent | icm | pca_lmc`
(the ICM multi-task GP and PCA-LMC adapters in `surrogates_multioutput.py`)
is exercised by new ablation configs `canonical_{toy,bc,gmm2}_{icm,pca_lmc}`
and composes with both constrained protocols (M + C outputs) and q-batch.

**Registry.** `MethodSpec` gains `constraint_aware` and `supports_batch`
capability flags; `Config.validate()` checks `BATCH_SIZE`,
`CONSTRAINT_HANDLING`, `FEAS_TAU`, `SURROGATE_TYPE` at load time.

**Problems/config catalogue.** Regenerated from the canonical spec table:
30 base problems (all 8 robust_mobo experiment_v1 functions, verified
verbatim against facebookresearch/robust_mobo, plus every instantiable
BoTorch multi-objective test function), the 24 experiment_v1 variants, the
pilot tier, and the 20 new v2 configs — 92 configs total.

**Tests.** `test_feasibility.py`, `test_qbatch_greedy.py`,
`test_constrained_soft.py` (soft-mask limits and gradients, BoTorch
constraint conventions, greedy conditioning on pending points, q = 1
equivalence to the direct single step, end-to-end soft runs recording
`Y_raw_final`/`slack_final`, capability gating both ways).

## v1.0.0

Consolidated, package-structured rewrite of the original single-file runner
(`rep_ehvi_runner_unconstrained_q1_fast.py`, 3.4k lines) with the following
substantive changes.

### Correctness
- **Implicit-function-theorem gradients** for the contour-representative and
  RADR inner solvers (`GRAD_MODE = cg` default; `neumann` and legacy
  `unroll` retained as ablations). Fixes the finite-difference-verified
  gradient bias (incl. sign flips) of the truncated unrolled estimator that
  was caused by the detached-quantile initialisation. See
  `scripts/check_gradients.py`.
- **Deterministic sampling-average approximation**: all path/index sampling
  goes through explicit `torch.Generator`s; no global-RNG mutation in the
  acquisition. Forward passes are exactly reproducible.
- **Straight-through value pinning** for the Neumann mode so forward values
  are identical across gradient modes.
- Fixed an in-place `fill_` autograd bug in the SparseRADR novelty scoring.
- **Method-invariant evaluation**: the EHVR metric always uses the
  benchmark-level configuration, so per-method overrides cannot leak into
  the evaluation layer.

### Performance
- **Instance-scope path caching** (qNEHVI-style): baseline posterior
  sampling, representative construction, and all box decompositions happen
  once per acquisition instance; `forward` touches only the candidate
  marginal and one batched HVI tensor op.
- **Unique-front aggregation** in both exact and MC EHVR (hypervolume
  computed once per distinct non-dominated front state).
- **Design-measure caching** in the evaluation layer: per-run evaluation
  cost drops from quadratic to linear in the number of iterations.
- Vectorised path-index sampling and batched cell-based HVI.

### New methods
- `rep_ehvi_si` — support-intersection representatives (Hausdorff-motivated,
  solver-free, differentiable soft-argmax over the realisable cloud).
- `dir_rep_ei` — direction-averaged Chebyshev improvement along
  (Sparse)RADR directions instead of hypervolume.
- `cma_es`, `diff_evolution`, `nsga2` — zeroth-order optimisers driven by
  the SMC robustness measure (one file per algorithm).
- `ivar_nehvi`, `worstcase_nehvi` — additional literature baselines
  (component-wise VaR; multi-output worst case).
- SMC survival-contour sampler (paper Algorithm 2) implemented and exposed
  for evaluation (`EVAL_CONTOUR_METHOD="smc"`) and as the zeroth-order
  fitness backbone.

### Benchmarking protocol
- **Method registry** + configuration-defined ablations
  (`METHOD_OVERRIDES` with `BASE_METHOD`).
- **Shared initial conditions**: saved archives; all methods and all
  per-method scripts start from identical evaluated designs (identical
  iteration-0 EHVR). `scripts/generate_initial_conditions.py`.
- **Per-method run scripts**: `scripts/run_<method>.py` for every
  registered method.
- **Two-level seeding protocol** (init seeds x run seeds) with a
  bias--variance decomposition report (sigma^2_init, sigma^2_run, ICC,
  cluster-robust paired tests, optional oracle bias/MSE).
- Union-hypervolume over-crediting diagnostic (D7) logged per iteration.
- **Standalone analysis tool** `scripts/analyze_results.py`: point it at an
  output folder to recompute all statistics and render the comparison plots.

## 1.1.0

- Configs rebuilt from a single canonical spec (`scripts/regen_configs.py`);
  problem-defining fields now match `facebookresearch/robust_mobo`
  `experiment_v1` verbatim: function names, alphas (bc 0.7, disc_brake 0.95,
  gmm4 0.9), reference points (gmm2/3/4, penicillin corrected), perturbation
  laws (disc_brake uniform delta), and initial-design sizes. All 28 configs
  pass an automated context-validation check.
- Four BoTorch multi-objective problems added under the robust protocol:
  `zdt1`, `dtlz2` (robust-adjusted reference −1.4), `vehicle_safety`,
  `car_side_impact`.
- Four native literature comparators added: `mars_ucb`, `mars_ts`,
  `qnparego_nominal`, `exp_qnparego` (18 registered methods).
- CSF3/Slurm tooling: per-seed job arrays with automatic dependent merge
  (`slurm/`, `scripts/submit_one_config.sh`, `scripts/merge_seeds.py`),
  pre-generated shared initial designs for seeds 0–49.
- Benchmark-loop robustness: chunked no-grad fallback candidate scoring;
  per-method exception guard.

## 1.2.0

- Complete configuration coverage: all 32 robust_mobo `experiment_v1`
  configurations (7 base families + 24 variants: batch q in {2,4,8},
  perturbation-set sizes n_w in {8..128}, GMM noise/heteroscedastic/
  correlated/multiplicative variants, the alpha grid) plus the complete
  BoTorch multi-objective catalogue (28 problems: DH1-4, DTLZ1-5/7,
  ZDT1-3, BNH, CONSTR, SRN, OSY, MW7, C2DTLZ2, BraninCurrin, WeldedBeam,
  and the previously added families) -- 57 canonical configs total.
- Canonical tier moved to 50 seeds x 50 iterations with the full-quality
  method parameters of the reference configuration (n_w=32, 256 MC
  samples, 4 representatives, 12 path samples, 4096-sample EHVR, 10
  optimizer restarts) written explicitly -- no setting relies on defaults.
- Backward compatibility: pre-1.1 config files (lowercase robust_mobo-style
  keys, `hv_n_w`, removed feature flags) now load with warnings.
- Slurm tooling hardened: grouped no-abort `submit_all.sh`
  (bases/variants/all), `preflight.sh` environment checker, clear
  in-job error when the conda env is missing, per-family wall-times for
  the heavier full-quality tasks.

## 1.2.1

- Jobscripts diagnose environment failures instead of dying silently: on
  activation failure they print existing conda envs and the exact fix; after
  activation they verify `import prmobo`. (Root cause of the observed
  8-second FAILED/1:0 array tasks: the default env "prmobo" did not exist.)
- `bootstrap_env.sh <envname>` can now install into an existing env (e.g.
  `bo`), paired with `export PRMOBO_ENV=<envname>`.
- Canonical method set expanded on every problem: all three MARS variants
  (NEI/UCB/TS), qNEHVI, Exp-NEHVI, qNParEGO, Exp-qNParEGO, NSGA-II, CMA-ES,
  and Sobol alongside Rep-EHVI (pilot-tier lists unchanged, matching the
  released archives). SMC methods verified under batch q>1 and constraints.
