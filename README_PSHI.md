# PSHI in the BoTorch framework: stage 1 (gated smoke run)

`pshi_jcvar`, `pshi_jvar` (risk last; the realisable measure), `pshi_cvar`, `pshi_mvar` (risk per direction) and `pshi_e` are acquisitions in `prmobo`, next to the real
BoTorch `MARS` (`botorch.acquisition.multi_objective.multi_output_risk_measures.MARS`
with `qLogNoisyExpectedImprovement`, registered as `mars`).

## Run stage 1

```bash
cd /net/scratch/$USER && unzip -q prmobo_csf3_package_v2_5_0.zip && cd prmobo_csf3_package_v2_5_0
cp -a ../prmobo_csf3_package_v2_4_0/output/shared_initial_conditions/. output/shared_initial_conditions/   # if you have them; shipped anyway
sbatch slurm/gate_pshi.slurm            # ~30-60 min on 4 cores
tail -n 30 slurm_logs/pshi_gate.*.out   # ends with "PSHI GATE PASSED" on success
```

What the gate does:
1. unit tests: the scalarisation identity and the gain kernel against exact
   hypervolume; every registered acquisition (including `pshi_e`, `pshi_cvar`
   and the real `mars`) built, optimised and called on a tiny toy problem;
2. two smoke runs of the real benchmark loop (`scripts/run_benchmark.py`) on
   toy and gmm2: `pshi_e`, `pshi_cvar`, `mars`, `qnehvi_nominal`, 2 seeds x 3
   iterations, with the realised-front metrics switched on;
3. checks: every method has both seeds, `final_ehvr` and
   `final_ehvr_realized_mean` finite, and the realised-front mean hypervolume
   monotone along every trajectory.

Send back `output/smoke_pshi_*/` and `slurm_logs/`. If the gate passes, stage 2
is one command:

```bash
python scripts/make_pshi_configs.py --seeds 20 --iterations 50    # every canonical problem, PSHI added
bash scripts/run_pipeline.sh                                       # the v2.3 validation gate (memory, ref points)
bash scripts/submit_all.sh all 10                                  # then the campaign
```

The stage-2 configs are not submitted by anything in this package; they are
generated only after you ask for them.


## After the v2.5.0 campaign finishes (add-on path, v2.5.2)

```bash
cd /net/scratch/$USER && unzip -q prmobo_csf3_package_v2_5_2.zip
cp -a prmobo_csf3_package_v2_5_0/output/. prmobo_csf3_package_v2_5_2/output/
cp prmobo_csf3_package_v2_5_0/PSHI_GATE_PASSED prmobo_csf3_package_v2_5_0/PSHI_STAGE2_VALIDATED prmobo_csf3_package_v2_5_2/
cd prmobo_csf3_package_v2_5_2
sbatch slurm/gate_pshi.slurm                  # re-gate: the new methods and metrics are exercised end to end
sbatch slurm/addon_metrics.slurm              # after the gate: re-score every archived run (union-MVaR, VaR, joint-MVaR)
bash scripts/stage2_addon.sh --mvar           # runs only the methods the archive lacks (pshi_mvar, pshi_jcvar, pshi_jvar)
python scripts/merge_seeds.py --all && python scripts/pilot_report.py --prefix pshi_ --baseline mars
```

`pilot_report.py --prefix pshi_` reports final values on every metric column present, so the same collections can be compared on Daulton's union-MVaR hypervolume and on the realised-front measures.


## Ablations (v2.5.3)

After the main campaign (which already contains `pshi_e`, `pshi_union` and
every metric column), the switch ablations are one command each:

```bash
python scripts/make_ablation_configs.py --seeds 20          # 8 problems x 6 variants, shared initial designs
for c in configs/abl_pshi_*.json; do bash scripts/submit_one_config.sh "$c" 10; done
python scripts/merge_seeds.py --all
python scripts/ablation_report.py --metric final_ehvr_realized_cvar
```

| ablation | what it isolates | where |
| --- | --- | --- |
| one direction versus $L$ | variance of the direction average | `abl_pshi_L1_*` |
| Chebyshev versus hypervolume scalarisation | the power $M$ and the weighting | `abl_pshi_cheb_*` |
| simplex versus sphere directions | the direction law of the identity | `abl_pshi_simplex_*`, `abl_pshi_dirichlet_*` |
| common-shock versus independent noise | the noise model (acquisition side) | `abl_pshi_common_*`; every run also carries `*_common` metric columns |
| expected versus robust | `pshi_e` against `pshi_jcvar` / `pshi_jvar` on both metric families | main campaign |
| union rule versus path-wise measure | `pshi_union` against `pshi_jcvar`; `final_ehvr_union_mvar_hv` against `final_ehvr_realized_cvar` | main campaign |


## Analysing a finished campaign (v2.5.4)

```bash
python scripts/analyse_campaign.py . output/_analysis      # medians, win counts, Wilcoxon p, figures
python scripts/find_incomplete.py --format sbatch          # resubmit seeds lost to cluster faults
```


## Stage 3 (v2.8.0): every remaining comparator

Run after the ablations, in the campaign folder that holds the results:

```bash
cd /net/scratch/$USER/prmobo_csf3_package_v2_6_0        # after copying output/ and the two token files from v2.5.4
sbatch slurm/gate_pshi.slurm                             # exercises mars_multi and mars_hv_multi end to end
PSHI_TIME=2-0 bash scripts/stage2_addon.sh --mvar         # only the missing methods run; 47 distinct problems
```
Each seed task now runs up to seventeen missing methods, dominated by the two multi-weight
MARS forms (about four MARS acquisitions each), so allow two days per task; finished
methods and iterations are skipped on resubmission, so a task that hits its limit is
simply resubmitted with the same command.

### Comparators of Daulton et al. (2022), by their names in that paper

| Daulton et al. (2022) | `METHODS` name | notes |
|---|---|---|
| Sobol | `random` | scrambled Sobol |
| qNParEGO, qNEHVI | `qnparego_nominal`, `qnehvi_nominal` | nominal objectives |
| NSGA-II | `nsga2_nominal` | nominal outcome as fitness; `nsga2` is the oracle path-wise variant |
| NEHVI-RFF | `nehvi_1path` | one sample path (pathwise conditioning), ray-identity HVI |
| Exp-qNParEGO, Exp-NEHVI-RFF | `exp_qnparego`, `expectation_nehvi_1path_crn` | `expectation_nehvi` is the exact-GP form; `expectation_nehvi_1path` is the campaign's form with position draws (v2.9.7) |
| MARS-NEI, MARS-TS, MARS-UCB | `mars`, `mars_ts_path`, `mars_ucb_chv` | after the released code (v2.9.7); `mars_ts` and `mars_ucb` are the campaign's variants |
| MVaR-NEHVI, MVaR-NEHVI-RFF | `mvar_nehvi`, `mvar_nehvi_1path_crn` | `mvar_nehvi` (mean of each MVaR set; two objectives only, over the memory budget) never completed an iteration; the one-path form computes the union-MVaR gain; `mvar_nehvi_1path` is the campaign's form with position draws (v2.9.7) |


## The experiments after the campaign (v2.9.2, v2.9.3)

Apply the overlay in the campaign folder only when `squeue --me` is empty, then
check nothing changed for the families already running:

```bash
cp ~/prmobo_v292_overlay.zip . && unzip -o -q prmobo_v292_overlay.zip
grep '^version' pyproject.toml                                                        # 2.9.3 or later
CUDA_VISIBLE_DEVICES="" python -m pytest tests/test_v292.py tests/test_direction_laws.py -q 2>&1 | tail -1   # 24 passed
python scripts/make_pshi_configs.py --seeds 20 --iterations 50 | tail -1            # 54 (v2.9.3: no mvar_nehvi; no sparego on _soft)
python scripts/make_ablation_configs.py --seeds 20 --iterations 50                  # 48, unchanged
```

Is the campaign finished? `campaign_status.py` says so per configuration and
prints the commands that remain (resubmissions re-run only missing work):

```bash
python scripts/campaign_status.py --stage --ablations          # exit 0 = complete and merged
```

The three new experiments, each a few configurations:

```bash
# 1. the controlled realizability experiment (one function, full-rank against rank-deficient noise)
python scripts/make_regime_configs.py --seeds 20 --iterations 50                    # reg_dtlz2_r1, reg_dtlz2_m3_r{1,2}, reg_vehicle_safety_r{1,2}
for c in configs/reg_*.json; do PRMOBO_TIME=4-0 bash scripts/submit_one_config.sh "$c" 10; done
python scripts/realizability_audit.py --all-regime                                  # login node, a minute: the audit of the paper's figure
# 2. PSHI-tau, the capped form with the greedy guarantee, on the ablation problems
python scripts/make_capped_configs.py --seeds 20 --iterations 50                    # abl_pshi_capped_<stem>, 8 configs
for c in configs/abl_pshi_capped_*.json; do bash scripts/submit_one_config.sh "$c" 10; done
# 3. the yardstick draw check: final collections re-scored at 2048 realisations, archives untouched
printf '%s\n' pshi_toy pshi_gmm2 pshi_gmm2_noise4x pshi_gmm3 pshi_dtlz4 pshi_penicillin pshi_bc pshi_gmm4 > rescore_list.txt
sbatch -a 0-7 slurm/rescore_draws.slurm
```

Afterwards: `python scripts/campaign_status.py --regime --capped`, then collect
`reg_*/final_summary.csv`, `abl_pshi_capped_*/final_summary.csv` and
`pshi_*/final_rescore_J2048.csv` with the campaign zips and read them out
locally with `report_regime_controlled.py`, `report_capped.py` and
`report_draws_check.py` (`--results <dir> --tex <file>`), which need only
pandas and scipy.


## ERGO-II proper (v2.9.5)

The comparator that ran as "ERGO-II" in the third campaign (`ergo2_mv`) is our
own shared-draw moment NEHVI, a Gaussian-moment reading of the mean-variance
objective; the published ERGO-II (Wauters, 2024) optimises the expected
hypervolume improvement of the mean-variance front. v2.9.5 adds that method as
`ergo2_ehvi` (see the module docstring of `acquisitions/literature.py` for the
two simplifications) and appends it to the 45 stage configs that admit MARS,
so running it is a regenerate-and-resubmit:

```bash
grep '^version' pyproject.toml                                                        # 2.9.5
python -m pytest tests/test_v295.py tests/test_v292.py -q 2>&1 | tail -1              # 19 passed
python scripts/make_pshi_configs.py --seeds 20 --iterations 50 | tail -1            # 54; ergo2_ehvi appended on the 45 that admit MARS
for c in $(grep -l '"ergo2_ehvi"' configs/pshi_*.json); do PRMOBO_TIME=4-0 bash scripts/submit_one_config.sh "$c" 10; done
```

Each resubmitted seed task resumes and runs only the missing method (about 10
minutes per seed at M = 2, a few hours at M = 3 and 4); the dependent merge job
refreshes `final_summary.csv`. `analysis/stage3_tables.py` picks the method up
by name and `report_common_suite.py` lists it among the comparators.

## The reference review (v2.9.7)

A review of the 17 references the paper compares against, and of the MARS
paper's released code, found that five campaign comparators are variants of the
published methods (`sparego`, `rmobo_iu`, `bbox_inatsu`, `mars_ucb`, `mars_ts`), that the multi-weight MARS ablation (`mars_multi`)
changed MARS's scalarisation as well as its number of weights, that the
stand-in for the conditional Pareto front method (`path_ehvi`) did not share
the draw that method shares, that the input-perturbation surrogate was queried
at unclamped copies while the yardstick clamps, and that under the two
heteroscedastic laws the realised-front acquisitions shared base draws among the
incumbents, and that the expectation and MVaR single-path forms drew each
candidate's perturbations by its position in the batch of candidates. v2.9.7
adds the published rules, the corrected forms and the switches; nothing that
ran changes (CHANGELOG). On the cluster:

```bash
grep '^version' pyproject.toml                                                        # 2.9.7
python scripts/make_pshi_configs.py --seeds 20 --iterations 50 | tail -1            # 54; nine new methods on 45 of them, two on the other 9
for c in $(grep -l '"mvar_nehvi_1path_crn"' configs/pshi_*.json); do PRMOBO_TIME=4-0 bash scripts/submit_one_config.sh "$c" 10; done
python scripts/make_v297_checks.py                                                  # 8 clamp_* and 3 het_* configurations
for c in configs/clamp_*.json configs/het_*.json; do PRMOBO_TIME=4-0 bash scripts/submit_one_config.sh "$c" 10; done
python scripts/campaign_status.py --stage --common --clamp --het                    # exit 0 = complete and merged
python scripts/report_v297_checks.py --results <dir> --tex v297_checks.tex          # local read-out
```

The decision rules of the two checks are in the docstring of
`scripts/make_v297_checks.py`, written before any run.

## The common-shock form on the whole suite (v2.9.4)

The third campaign's read-out (`analysis/stage3_tables.py`; the scripts behind
every table of the paper are in `analysis/`, see `analysis/README.md`) found
that the comparator ranking first under the common-shock yardstick, the
re-implemented ERGO-II, is the one whose acquisition shares one noise draw
across designs, and that the ablation's common-shock form of PSHI-J
(`PSHI_NOISE_COUPLING=common`) beats it on every ablation problem under that
yardstick while losing under independent draws. The full-suite run of that form
settles whether the coupling becomes the default acquisition:

```bash
grep '^version' pyproject.toml                                                        # 2.9.4
python scripts/make_ablation_configs.py --all-problems --variants common            # abl_pshi_common_<stem>, 54 configs; the 8 already run are rewritten identically
for c in configs/abl_pshi_common_*.json; do bash scripts/submit_one_config.sh "$c" 10; done   # 20-seed arrays; finished seeds are skipped
python scripts/campaign_status.py --common                                          # exit 0 = complete and merged
for f in configs/abl_pshi_common_*.json; do echo output/$(basename $f .json)/final_summary.csv; done > common_list.txt
zip results_common_v294.zip -@ < common_list.txt
```

Read it out locally next to the stage-3 results (the folder that holds the
`pshi_*` and `abl_pshi_common_*` summaries): `python scripts/report_common_suite.py
--results <dir> --tex common_suite.tex` prints the common-shock form against the
main method and the strongest comparators under both couplings, by regime, with
the Holm adjustment, and its average rank when inserted into the field.

## PSHI-J_cs: the name and the theory of the common-shock form (v2.9.6)

The paper calls the common-shock form PSHI-J_cs: `pshi_jcvar` run with
`PSHI_NOISE_COUPLING=common`, one perturbation per posterior sample path shared
by every evaluated design and by the candidate (configs `abl_pshi_common_*`);
PSHI-E_cs is the risk-neutral form computed the same way. Supplement Section
S4.6 states its guarantees: every result of the independent-draw form carries
over except the product-of-CDF form, which becomes one integral over the noise;
the optimistic variant keeps its convergence bound; no greedy ratio exists for
the risk-averse targets in general, but one does when every objective of every
design moves in the same direction with a scalar shock; and the direction-wise
comonotone value C is a lower bound on the path-wise CVaR under every coupling. Nothing changes for the
runs. The checks are in the prototype:

```bash
cd prototype_numpy && python -m pytest tests -q 2>&1 | tail -1               # 19 passed
python commutation_example.py --out /tmp/commutation_example.csv            # the ToyRobust example under both couplings
```
