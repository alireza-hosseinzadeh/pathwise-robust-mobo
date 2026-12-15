# Methods, switches and evaluation columns

A method is chosen by its name in the `METHODS` list of a configuration. The names are
resolved in `src/prmobo/acquisitions/registry.py`.

## The methods of the paper by their names in the code

| name in the paper | `METHODS` name and setting |
| --- | --- |
| PSHI-J (the main method) | `pshi_jcvar` |
| PSHI-J (VaR) | `pshi_jvar` |
| PSHI-J<sub>cs</sub> (common shock) | `pshi_jcvar` with `PSHI_NOISE_COUPLING = "common"` (configurations `abl_pshi_common_*`) |
| PSHI-F (shared factor) | `pshi_jcvar_factor` with `PSHI_FACTOR_SHARE` (configurations `pilot_factor_f025_*`, `_f050_*`, `_f075_*`) |
| PSHI-CVaR, PSHI-MVaR | `pshi_cvar`, `pshi_mvar` |
| PSHI-U (the union rule) | `pshi_union` |
| PSHI-E (risk-neutral) | `pshi_e` |
| PSHI-τ (capped expectation) | `pshi_capped` (configurations `abl_pshi_capped_*`) |

## All methods

| name | what it is | class |
| --- | --- | --- |
| `pshi_jcvar`, `pshi_jvar` | PSHI-J: the risk is taken last, over builds, of the realized-front hypervolume (the realizable measure) | probabilistic robust |
| `pshi_cvar`, `pshi_mvar` | PSHI with the risk taken per direction (the certified bound and the joint-MVaR set) | probabilistic robust |
| `pshi_union` | the union rule of the MVaR yardstick used as an acquisition (ablation) | robust |
| `pshi_e` | the expectation form | stochastic |
| `pshi_capped` | PSHI-τ: the capped expectation E[min(H, τ)] of the realized-front hypervolume, the submodular form with a greedy guarantee. The cap comes from `PSHI_CAP_QUANTILE` and `PSHI_CAP_MULT` | probabilistic robust |
| `pshi_jcvar_factor` | PSHI-F: PSHI-J under the shared-factor noise model. The perturbation of design i is √λ·(shared draw) + √(1−λ)·(own draw) with share λ = `PSHI_FACTOR_SHARE`. λ = 0 is the independent form and λ = 1 the common-shock form, draw for draw. Gaussian laws only | probabilistic robust |
| `pshi_jcvar_robust` | the coupling-robust form: the smallest, over the shares `PSHI_ROBUST_SHARES`, of the PSHI-F gain relative to the incumbent's value at that share | probabilistic robust |
| `mars` | BoTorch's MARS (Daulton et al., 2022) | probabilistic robust |
| `mars_multi_norm`, `mars_multi`, `mars_hv_multi` | MARS with L weights per iteration, with MARS's own normalized Chebyshev scalarization, the raw-scale Chebyshev or the hypervolume scalarization. They are ablations of MARS's single-weight rule | probabilistic robust |
| `mars_ucb_chv`, `mars_ts_path` | MARS-UCB and MARS-TS after the released code of the MARS paper. The departures (a pathwise-conditioning path for TS and original-scale normalization for UCB) are listed in `acquisitions/mars_variants.py`. `mars_ucb` and `mars_ts` are the campaign's variants built on BoTorch's MARS objective | probabilistic robust |
| `qnehvi_nominal`, `expectation_nehvi`, `worstcase_nehvi`, `mvar_nehvi`, `ivar_nehvi`, `qnparego_nominal`, `exp_qnparego`, `random` | comparators built on BoTorch | nominal, stochastic or robust |
| `sparego_norm`, `rmobo_iu_al`, `bbox_inatsu_mm`, `ergo_mv`, `ergo2_ehvi` | re-implementations of sParEGO (normalized Tchebycheff), RMOBO-IU (conditional local active learning), Inatsu et al. (2024, maximin distance to the pessimistic front), ERGO and ERGO-II. Every departure from the published method is listed in the docstring of `acquisitions/literature.py` | robust or stochastic |
| `sparego`, `rmobo_iu`, `bbox_inatsu`, `mv_parego` | the forms that ran in the third campaign: variants of sParEGO (raw-scale Chebyshev), RMOBO-IU (alternating global uncertainty sampling) and Inatsu et al. (largest box volume), and the mean-minus-deviation scalarization that stands for Zhou et al. (2026) | robust or stochastic |
| `ergo2_mv` | the shared-draw moment NEHVI, a construction of this study: qNEHVI on mean + ε·std with one ε per Monte Carlo sample shared across designs, which is a common shock in outcome space. It ran under the name ERGO-II up to v2.9.4, but it is not ERGO-II | stochastic |
| `ergo2_mv_scalar`, `ergo2_mv_tail` | the same with one scalar ε per sample shared by every objective and design, either symmetric or drawn from the lower (1 − α) tail of the normal law. With the tail draw the Monte Carlo average is the CVaR of the hypervolume under a comonotone one-factor model | stochastic or robust |
| `path_ehvi`, `path_ehvi_cs` | path-wise EHVI with independent draws, and with one draw per sample path shared by every design. The second is the coupling of the conditional-Pareto-front method of Trappler et al., which these runs stand for | stochastic |
| `cma_es`, `diff_evolution`, `nsga2` | derivative-free references with oracle access, selecting on the path-wise measure | reference class |
| `rep_ehvi` and its variants | the representative-based acquisition of the earlier versions of the package | probabilistic robust |

## Switches

Ablation switches of the PSHI family are `PSHI_DIRECTIONS`, `PSHI_SCALARIZATION` (hypervolume
or chebyshev), `PSHI_DIRECTION_LAW` (sphere, sphere_sobol, simplex_sobol, simplex_stick,
simplex_stick_iw, dirichlet) and `PSHI_NOISE_COUPLING` (independent, common, factor with
`PSHI_FACTOR_SHARE`, or robust with `PSHI_ROBUST_SHARES`).

Three switches added in v2.9.7 default to the campaign's behavior. `PERTURBATION_CLAMP` clamps
the copies of the input-perturbation surrogate to the box, as the yardstick does.
`PATH_NOISE_COUPLING` sets the coupling of path-wise EHVI. `PATH_CALLABLE_DRAWS` gives
independent draws per design under a heteroscedastic law.

The many-objective study (v2.10.0 and v2.11.0) adds `NEHVI_PARTITION_ALPHA` (BoTorch's default
box-decomposition level for M objectives), `EVAL_MVAR_NORMALIZE` (the two radial MVaR yardsticks
on rescaled outcomes) and `PSHI_NORMALIZE` (PSHI's direction average on rescaled outcomes). Each
is off by default, so the paper's configurations run as before.

Independent perturbations, inside the acquisitions and in the evaluator, are pseudo-random
streams, one per design (`get_perturbations(..., base="pseudo")`). The shared draws stay on the
Sobol rows, so every common-shock number of the campaigns reproduces bit for bit. Up to v2.9.7
four Sobol constructions stood in for independent draws across designs and were not
independent: a strided view of one sequence inside the acquisitions, consecutive blocks of one
sequence in the `het_*` check runs, and one scrambled sequence per design in the evaluator and in
the fitness of CMA-ES and DE. Sequences with different seeds are correlated draw for draw, with
|ρ| of about 0.6 to 0.7 per coordinate. `CHANGELOG.md` gives the sizes and the runs that were
repeated, `scripts/prune_runs_for_rerun.py` lists and clears those runs,
`scripts/build_rescored_results.py` re-scores the archived collections, and `RUN_COMMANDS.txt`
gives the order of the steps on the cluster.

## Noise laws

`PERTURBATION_KWARGS` selects the law: `sobol-normal` (isotropic Gaussian with a per-coordinate
`std_dev`), `sobol-mvn`, `uniform`, the two heteroscedastic laws, and `sobol-normal-rank`
(Gaussian noise on a `rank`-dimensional subspace with a random or axis-aligned `basis`, used by
the controlled realizability experiment of `scripts/make_regime_configs.py`).

## Evaluation columns

Every final collection is scored on the path-wise CVaR, VaR and expectation of the
realized-front hypervolume under independent draws (`ehvr_realized_*`) and under a common shock
(`*_common`), on the hypervolume of the realized front's MVaR set (`ehvr_joint_mvar_hv`), on the
union-MVaR hypervolume of Daulton et al. (2022) (`ehvr_union_mvar_hv`) and on the path EHVR of
the earlier versions (`ehvr`). With `EVAL_FACTOR_SHARE` set, the collection is also scored under
the shared-factor model at that share (`ehvr_realized_mean_factor`,
`ehvr_realized_cvar_factor`). Shares 0 and 1 reproduce the independent and the common-shock
columns draw for draw. In `final_summary.csv` these columns carry the prefix `final_`.

## Comparators of Daulton et al. (2022), by their names in that paper

| Daulton et al. (2022) | `METHODS` name | notes |
|---|---|---|
| Sobol | `random` | scrambled Sobol |
| qNParEGO, qNEHVI | `qnparego_nominal`, `qnehvi_nominal` | nominal objectives |
| NSGA-II | `nsga2_nominal` | the nominal outcome as fitness. `nsga2` is the variant with oracle access to the path-wise measure |
| NEHVI-RFF | `nehvi_1path` | one sample path (pathwise conditioning), ray-identity HVI |
| Exp-qNParEGO, Exp-NEHVI-RFF | `exp_qnparego`, `expectation_nehvi_1path_crn` | `expectation_nehvi` is the exact-GP form. `expectation_nehvi_1path` is the campaign's form, which drew each candidate's perturbations by its position in the batch (`SINGLE_PATH_DRAWS`) |
| MARS-NEI, MARS-TS, MARS-UCB | `mars`, `mars_ts_path`, `mars_ucb_chv` | the released forms of TS and UCB. `mars_ts` and `mars_ucb` are the campaign's variants built on BoTorch's MARS objective |
| MVaR-NEHVI, MVaR-NEHVI-RFF | `mvar_nehvi`, `mvar_nehvi_1path_crn` | `mvar_nehvi` is BoTorch's `MVaR` objective on the exact surrogate and scores the mean of each design's MVaR set, where the original improves their union (Daulton et al., 2022, App. D.1). It runs on two objectives only, because the original is typically infeasible for three or more (their App. D). On CSF3 it exceeded the 32 GB of a four-core task before its first iteration on every two-objective problem, so the campaign carries the one-path form alone, which computes the union-MVaR gain. `mvar_nehvi_1path` is the campaign's form with position draws |
