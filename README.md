# prmobo — Path-wise Robust Multi-Objective Bayesian Optimization

Reference implementation for

> **Path-wise Robust Multi-Objective Bayesian Optimization under Input
> Noise: Survival-Contour Representatives and Path-Averaged Hypervolume.**

The package provides the Rep-EHVI acquisition with survival-contour
representative measures and IFT-based gradients, the path-averaged robust
hypervolume (EHVR) evaluation protocol, the SMC contour sampler, the
(Sparse)RADR direction machinery, a registry of 18 optimisation methods, a
paired benchmarking protocol with shared initial conditions, and a two-level
bias–variance analysis.

**v2.0.0 capabilities** (all composable, all preserving the differentiable
IFT/CG gradient path; q = 1 + masking + independent defaults reproduce the
v1.2.1 archives byte-for-byte):

| axis | options |
|------|---------|
| batch size | `BATCH_SIZE = q ≥ 1` — exact sequential greedy with pending-point conditioning (`benchmark/loop.py`) |
| constraints | `CONSTRAINT_HANDLING = "masking"` (all methods) or `"feasibility_weighted"` — differentiable soft masking / native BoTorch constraints (`acquisitions/feasibility.py`) |
| surrogate | `SURROGATE_TYPE = "independent"` \| `"icm"` \| `"pca_lmc"` (`surrogates_multioutput.py`) |

**New in v2.1.0 — the submodular lower bound.** EHVR is a monotone
submodular set function (each coupled-path front is a coverage function),
so greedy Rep-EHVI carries a non-asymptotic curvature-dependent floor with
a GP information-gain error budget (paper, Sec. "A non-asymptotic lower
bound from submodularity" + online supplement). `src/prmobo/theory/`
implements the exact set function, curvature, constants, and a torch-free
numpy GP backend; `scripts/run_bound_validation.py` runs the three-layer
BV-1/2/3 validation protocol and reproduces the supplement figure:

```bash
# no torch required (numpy backend):
python scripts/run_bound_validation.py --backend numpy --problem toy \
    --iterations 40 --seeds 8 --k-eval 128 --ground-set 101
# exact benchmark problems/perturbations (full env):
python scripts/run_bound_validation.py --backend prmobo --problem toy \
    --config configs/canonical_toy.json
python -m pytest tests/test_theory_bound.py -q   # 12 tests
```

## Installation

```bash
pip install -e ".[dev]"        # or: pip install -r requirements.txt
pytest                          # 60 tests, ~1 min on CPU
```

Requires Python ≥ 3.10, PyTorch ≥ 2.0, BoTorch ≥ 0.12 (developed on
torch 2.12.1 / botorch 0.18.1 / gpytorch 1.15.2).

## Methods

| name                | file                                            | idea |
|---------------------|-------------------------------------------------|------|
| `rep_ehvi`          | `acquisitions/rep_ehvi.py`                      | Path-averaged representative EHVI; survival-contour representatives with RADR directions, SparseRADR compression, IFT gradients (proposed method) |
| `rep_ehvi_fixed`    | (registry override)                             | Ablation: fixed Sobol–Dirichlet directions instead of RADR |
| `rep_ehvi_si`       | `acquisitions/support_intersection.py`          | **Support-intersection representatives**: Hausdorff-dimension argument ⇒ contour ∩ realisable support is a small finite set ⇒ solver-free differentiable soft-argmax over the cloud |
| `dir_rep_ei`        | `acquisitions/directional.py`                   | **Directional improvement**: average Chebyshev improvement along (Sparse)RADR directions instead of hypervolume; no box decompositions |
| `mars`              | `acquisitions/baselines.py`                     | MARS (Daulton et al., 2022): qLogNEI of VaR-of-Chebyshev-scalarisation — primary comparator |
| `mars_ucb`          | `acquisitions/baselines.py`                     | MARS-UCB (`ch-var-ucb`): qUCB of the same VaR-of-Chebyshev objective |
| `mars_ts`           | `acquisitions/baselines.py`                     | MARS-TS (`ref_ch-var-ts`): Thompson-style single-draw maximisation of the MARS objective |
| `qnparego_nominal`  | `acquisitions/baselines.py`                     | qLogNParEGO on the nominal model (noise-blind scalarised comparator) |
| `exp_qnparego`      | `acquisitions/baselines.py`                     | Exp-qNParEGO: qLogNParEGO on the input-noise expectation objective |
| `expectation_nehvi` | `acquisitions/baselines.py`                     | qLogNEHVI on the input-noise expectation (Bayes-risk / RMOBO-IU style) |
| `ivar_nehvi`        | `acquisitions/baselines.py`                     | qLogNEHVI on component-wise (independent) VaR |
| `worstcase_nehvi`   | `acquisitions/baselines.py`                     | qLogNEHVI on the multi-output worst case |
| `mvar_nehvi`        | `acquisitions/baselines.py`                     | qLogNEHVI on the expected MVaR point (tractable variant of Daulton et al.'s MVaR-NEHVI) |
| `qnehvi_nominal`    | `acquisitions/baselines.py`                     | Nominal qLogNEHVI ignoring input noise |
| `random`            | `acquisitions/baselines.py`                     | Scrambled-Sobol quasi-random |
| `cma_es`            | `acquisitions/zeroth_order/cma_es.py`           | **Zeroth-order**: CMA-ES on the SMC path-wise robust fitness |
| `diff_evolution`    | `acquisitions/zeroth_order/differential_evolution.py` | **Zeroth-order**: DE/rand/1/bin on the SMC fitness |
| `nsga2`             | `acquisitions/zeroth_order/nsga2.py`            | **Zeroth-order**: steady-state NSGA-II on SMC robust summary vectors |

The three zeroth-order methods are derivative-free and use the paper's SMC
survival-contour sampler (`contours/smc.py`) as their robustness measure.

**Benchmark problems**: the full `facebookresearch/robust_mobo`
`experiment_v1` suite (Toy 1D, GMM M=2/3/4, Constrained Branin–Currin,
Welded Beam, Disc Brake, Penicillin — settings verified verbatim against
the upstream repository) **plus every instantiable multi-objective test
function in the BoTorch catalogue** (BNH, CONSTR, SRN, OSY, MW7, C2-DTLZ2,
ZDT1–3, DTLZ1–5/7, DH1–4, Branin–Currin, Vehicle Safety, Car Side Impact) —
30 base problems, 92 configs under `configs/`.

**Constrained problems** support two protocols. `"masking"` (default):
infeasible realizations map to the reference point, so they carry zero
hypervolume and enter the GP data as penalized observations; every method
supported. `"feasibility_weighted"`: the differentiable relaxation — the GP
is fit jointly on objectives + slacks and constraint-aware acquisitions
soft-mask each posterior realization by its smooth feasibility probability
(→ hard masking as `FEAS_TAU → 0`); supported for the Rep-EHVI family and
the nominal qNEHVI/qNParEGO baselines (risk-measure comparators remain on
the masking protocol, as in robust_mobo itself). EHVR evaluation is always
the exact hard-masked truth in both protocols.

## Quick start

```bash
# All methods, one problem, full report:
python scripts/run_benchmark.py configs/benchmarks/toy_default.json

# Smoke test (every method, 2 iterations, <1 min):
bash scripts/run_smoke.sh
```

### Shared initial conditions & per-method scripts

Generate initial designs once; every method (and every separately launched
per-method script) then starts from the identical evaluated designs — so all
methods share the same iteration-0 EHVR by construction:

```bash
python scripts/generate_initial_conditions.py configs/benchmarks/toy_default.json --seeds 0 29
python scripts/run_mars.py     configs/benchmarks/toy_default.json
python scripts/run_rep_ehvi.py configs/benchmarks/toy_default.json
python scripts/run_rep_ehvi_si.py configs/benchmarks/toy_default.json
# ... one run_<method>.py per registered method
```

(If you skip the generation step, the archive is created lazily at a
deterministic default path, so independently launched scripts still share
identical initial data.)

### Two-level bias–variance protocol

Several initial-design seeds × several algorithm-run seeds per init:

```bash
python scripts/run_benchmark.py configs/benchmarks/toy_default.json \
    --set N_INIT_SEEDS=10 --set N_RUN_SEEDS=5
```

The report then includes, per method: grand mean with cluster-robust SE, the
variance decomposition `Var = σ²_init + σ²_run` (ANOVA estimators), the
initialisation share `ICC = σ²_init/(σ²_init+σ²_run)`, optional bias/MSE
against a configured `ORACLE_EHVR`, and the relative bias vs
`BASELINE_METHOD` with a cluster-robust one-sided paired t-test
(`bias_variance_summary.csv`).

### Post-hoc analysis of any output folder

```bash
python scripts/analyze_results.py output/toy_default
```

recomputes all paired statistics (one-sided t + Wilcoxon, Holm-corrected
iteration-wise tests, effect sizes, hitting times) and renders the
comparison plots (trajectories with SE bands, final-EHVR/AUC boxes, paired-
difference forest, significance-marked difference curves, attainment,
hitting times, union-HV gap, bias–variance bars, timing) into
`<folder>/analysis/`.

### Parallel execution on HPC

Initial-condition generation, the method runs, and the reporting are three
decoupled stages precisely so they can be scheduled as independent (array)
jobs; `scripts/hpc/slurm_example.sh` is a complete SLURM template.

1. **Stage 1 — initial conditions** (once):
   `python scripts/generate_initial_conditions.py CFG --seeds 0 29`
2. **Stage 2 — method runs** (fully parallel): one job per method × seed
   block. Each `run_<method>.py` job writes to its **own** folder
   (`CONFIG_NAME` gets the method suffix automatically); slice seeds with
   `--set SEED_OFFSET=$i --set N_SEEDS=1` (and, for the two-level design,
   `--set RUN_SEED_OFFSET=$r --set N_RUN_SEEDS=1`). Checkpoints are written
   atomically and jobs never share files, so any subset can run, fail, or be
   resubmitted independently.
3. **Stage 3 — reporting** (once): point the standalone analyzer at the
   parent folder — `python scripts/analyze_results.py output/…_jobs` — and it
   discovers all job subfolders, merges records on `(method, init, run)`
   cells, and produces the paired statistics and comparison plots.

### Ablations from configuration only

```jsonc
"METHODS": ["mars", "rep_ehvi", "rep_ehvi_unroll"],
"METHOD_OVERRIDES": {
  "rep_ehvi_unroll": { "BASE_METHOD": "rep_ehvi", "GRAD_MODE": "unroll" }
}
```

### Gradient verification

```bash
python scripts/check_gradients.py
#  mode      cosine    rel.err  sign agree
#  cg        ~1.00     small    1.00        <- exact IFT (default)
#  neumann   ~0.99     small    1.00
#  unroll    ~0.63     large    ...         <- legacy biased estimator
```

## Repository layout

```
src/prmobo/
  config.py                    single dataclass config + CLI/JSON loading
  problems.py                  problem contexts, perturbations, initial data
  models.py                    GP surrogates (+ ICM / PCA-LMC ablations)
  contours/                    survival machinery, solver, IFT, RADR,
                               SparseRADR, support-intersection, SMC
  hv/                          hypervolume, cached path decompositions, EHVR
  theory/                      submodular bound: exact EHVR set function,
                               curvature, GP info-gain constants, numpy
                               backend, validation (v2.1.0)
  acquisitions/                Rep-EHVI, SI, directional, baselines,
                               zeroth_order/{cma_es,de,nsga2}, registry
  benchmark/                   loop, evaluation (+caching), initial
                               conditions, reporting, bias–variance
  postprocessing/              plotting / GP-smoothing utilities
scripts/                       run_benchmark, run_<method> (13x),
                               generate_initial_conditions, analyze_results,
                               check_gradients, make_plots
configs/                       smoke / benchmarks / ablations
tests/                         60 tests incl. FD gradient verification
                               and the theory/bound suite
docs/                          code guide (LaTeX/PDF)
```

## Reproducing the paper

`configs/benchmarks/*.json` correspond to the experimental section;
`configs/ablations/*.json` to the gradient-mode and component ablations. All
randomness flows through explicit generators keyed by
`(init_seed, run_seed, iteration)`; `resolved_config.json` is written next
to every result set.

## Running at scale on Slurm clusters (CSF3)

`slurm/` and `scripts/submit_one_config.sh` implement per-seed job arrays
with an automatic dependent merge job -- one command per config submits all
50 seeds in parallel and reassembles the archive with full statistics when
they finish. See `README_CSF3.md` and `RUN_COMMANDS.txt`. Configs are
regenerated from the canonical spec table with `scripts/regen_configs.py`;
problem-defining fields follow `facebookresearch/robust_mobo` verbatim.
