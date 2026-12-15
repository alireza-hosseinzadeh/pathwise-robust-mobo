# Method revision notes (v2.4): from representatives to sample paths

## What the two campaigns established

Across 37 configurations with both methods at 50 seeds (2.1.1 + 2.2.1, 2-D
problems taken from 2.1.1 only), Rep-EHVI beats MARS on the representative
EHVR in 11, loses in 26, ranks first of all methods in 2, and wins 39% of
paired seeds. The rate metrics agree (AUC: MARS wins 25 of 37; time to 95% of
the best seed-final: MARS sooner on 24). The noise sweep on `gmm2` goes the
wrong way for the "robustness bites" hypothesis (tie at 0.05 and 0.1, −7.3%
and rank 7/8 at 0.2, where worst-case NEHVI wins). The ablations that only
2.1.1 completed say simpler is better: fixed directions ≥ learned, no-merge ≥
merge, no-sparse ≥ sparse, Neumann ≈ CG > unrolled. Cost is 40–100× MARS.

The paper's current tables come from a pilot of 3–6 seeds × 8–10 iterations
with 4 base samples and 5 paths per acquisition evaluation; every p ≥ 0.08.

## The redesign

Keep the measure and the theory; replace the acquisition.

* **Target**: the realised-front hypervolume `H(X; ξ) = HV({f(x_i + ξ_i)})`
  is a scalar random variable; robust value `V_ρ = ρ[H]` with ρ = mean
  (the paper's direct EHVR) or lower-tail CVaR at α. Every point is attained
  (the Hausdorff argument now works *for* the measure), only co-occurring
  outcomes are scored, and ρ is a coherent risk measure of a decision-relevant
  scalar — no survival contour and no multivariate quantile.
* **Acquisition** (`acquisitions/path_ehvi.py`): `S` posterior sample paths
  by pathwise conditioning, one perturbation per (sample, design); score a
  candidate by the mean (or CVaR increment) of its HVI against the realised
  front of each sample. Exact target consistency, no contour program, no IFT,
  no joint posterior over `n_base × N_W_MODEL` points, qLogNEHVI-style
  smoothing against the zero plateau, common random numbers across candidates
  and greedy steps. Registered as `path_ehvi`, `path_cvar_hvi`, `path_ts`,
  `path_ehvi_hard`.
* **Metric** (`evaluation.realized_front_risk`): the direct mean and CVaR of
  the realised-front hypervolume from exact outcomes, recorded as
  `ehvr_realized_mean` / `ehvr_realized_cvar` in every trajectory and summary;
  `recompute_metrics.py` adds them to the existing archives.
* **Representatives** stay as the decision-maker reporting layer (§8) and the
  realisability audit; RADR / SI / the sparsity gate move to the supplement.

## The pilot (`configs/pilot_*.json`, `scripts/submit_pilot.sh`)

Six problems × 20 seeds × 8 methods = 960 runs: the five clearest losses
(`dtlz4`, `dtlz7`, `zdt2`, `toy`, `gmm2_noise4x`) and the one clear win
(`constr`). Methods: `path_ehvi`, `path_cvar_hvi`, `path_ts`, `mars`,
`qnehvi_nominal`, `expectation_nehvi`, `worstcase_nehvi`, `rep_ehvi_fixed`.
`scripts/pilot_report.py` gives the paired comparison to MARS on all three
metrics with wall-clock per seed.

Decision rule: a full campaign is justified only if the path acquisitions are
at least on par with MARS on the *direct* target across the loss cases and
keep the `constr` win. If they are not, the criterion — not the estimator —
is the problem, and the paper should be reframed around the measure with the
acquisition presented as competitive-not-dominant.

## Open points to verify on CSF3 before trusting the pilot

* `get_matheron_path_model(..., ensemble_as_batch=True)` input contract:
  inputs carry the sample dimension at `-3` (`S × t × d` for the baseline,
  `b × S × 1 × d` for candidates); confirmed against BoTorch `main`, to be
  confirmed against the pinned 0.18.1 by `tests/test_path_ehvi.py` and one
  smoke run.
* `EVAL_REALIZED_DRAWS = 256` exact hypervolumes per evaluation: fast for
  M = 2, a few minutes per run for M = 4; lower it for `car_side_impact` if
  needed.
* The CVaR variant at α = 0.9 with S = 128 uses 13 samples in the tail; raise
  `PATH_ACQ_SAMPLES` to 256 if its acquisition landscape is rough.
