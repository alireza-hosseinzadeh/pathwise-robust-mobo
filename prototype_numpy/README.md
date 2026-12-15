# PSHI prototype

Path-wise scalarised hypervolume improvement. NumPy and SciPy only; no torch,
no BoTorch. It runs on a laptop.

```bash
python -m venv .venv && source .venv/bin/activate     # optional
pip install numpy scipy matplotlib pytest
python -m pytest tests -q                             # 19 tests, ~30 s
python run_diagnostics.py                             # toy, all four stages
python run_diagnostics.py --problem gmm2 --seeds 3 --iterations 15
python run_diagnostics.py --problem gmm2_noise4x --stages compare --seeds 5 --iterations 25
```

The comparison stage saves one JSON per (method, seed) under
`output_<problem>/runs/` and won't redo a run it already has. So `--seeds 3`
followed by `--seeds 5` only runs the two new ones. `--first-seed` lets you
split seeds across sessions. Full defaults on toy take somewhere between 15
and 30 minutes.

## What's in the box

| file | what it does |
| --- | --- |
| `pshi/problems.py` | ToyRobust (d=1, M=2) and GMM (d=2, M=2..4), copied from the benchmark. Same perturbation law, same clamping. |
| `pshi/gp.py` | ARD-RBF GPs fitted by ML-II. Sample paths via an RFF prior plus a Matheron update. `diag()` evaluates path *s* at its own inputs only, which is what keeps memory flat. |
| `pshi/measures.py` | Exact hypervolume, the scalarisation identity, the realised-front mean/CVaR/VaR, the joint-MVaR hypervolume, Daulton's union-MVaR hypervolume (exact 2-D construction and the radial identity), exact one-step gains, `commutation_measures`. |
| `pshi/acquisitions.py` | The methods. See below. |
| `pshi/bo.py` | Grid and L-BFGS optimisers, the BO loop, per-iteration checkpoints. |
| `run_diagnostics.py` | The four stages. |
| `commutation_example.py` | The values of the paper's commutation example (supplement Figure S3), under independent draws and under the common shock, with the comonotone certificate. |
| `k_sweep.py` | The clairvoyant K sweep of PSHI-Q (supplement Table S3). |
| `tests/test_coupling.py` | Numerical checks of the common-shock results of supplement Section S4.6. |

## The methods

* `pshi_e`, `pshi_cvar`. Joint Monte Carlo: S sample paths, one perturbation per
  path and design. Fast. The baseline version of the idea.
* `pshi_q`, `pshi_cvar_q`. Same target, different estimator. The incumbent enters
  as a product of per-design CDFs, which is exact across designs, and each CDF is
  a quadrature over the noise on K shared Sobol nodes. Much more accurate per
  sample. Somewhat slower per call.
* `pshi_jcvar`, `pshi_jvar`. The risk is taken LAST, over builds, of the realised-front
  hypervolume: these target the realisable measure J exactly. `pshi_cvar` and `pshi_mvar`
  take the risk per direction (Q). Same cost. `check_q_vs_j.py` compares them clairvoyantly.
* `pshi_ucb`. The optimistic version from Theorem 8.5. Upper confidence outcomes
  for the candidate, lower for the incumbents, no sample paths at all.
* `mars_lite`. A re-implementation of MARS at equal cost. One random Chebyshev
  weight per iteration, VaR over K noise draws, noisy EI. Not the BoTorch code.
* `random`. What it says.

Pass `clairvoyant=True` to `AcqState.build` and the sample paths are replaced by
the true function. That isolates the estimator from the surrogate, which is
how Table 1 in the draft was made.

## What each stage tells you

* **identity**. Checks `HV = c_M * E_w[max scalarised]` numerically. Relative
  error should be under 1e-3.
* **oracle**. Picks three states along a PSHI trajectory and scores every
  acquisition against the true one-step gain of 64 Sobol candidates, on both
  measures. Rank correlation, top-5 precision, and how much of the best
  available gain each method's pick captured. This is the estimator-versus-
  surrogate diagnosis.
* **optimiser**. Exhaustive grid with refinement against 8-start L-BFGS. The
  relative shortfall. Near zero means the landscape is easy.
* **compare**. Short BO runs, all methods, scored on the realised-front mean
  and CVaR from the true function. Paired differences to MARS-lite, wall-clock,
  and a plot.

`results_preliminary/` holds numbers from my machine on toy. Treat them as a
smoke test.

## Things to keep in mind

Toy is one-dimensional, and random search is hard to beat in one dimension.
Use it for diagnostics. Use `gmm2` and `gmm2_noise4x` for a first real
comparison. And `mars_lite` is mine, not Daulton's; the comparison against the
reference implementation belongs on the cluster.

The comparison I most want to see: `pshi_q` against `pshi_e` at equal
path-evaluation budget on `gmm2_noise4x`. That is where the theory predicts
the largest gap, and where it could be wrong.
