## v2.11.2, the release for the paper, 14 December 2026

The code that runs the many-objective study on CSF3, with the configurations, initial designs,
per-seed results and analysis of the paper's experiments. Nothing that is computed changes.

- Two fixes that were installed on CSF3 as single files, so runs that started after them still
  record `prmobo_version` 2.11.1:
  - `scripts/run_benchmark.py` (25 November 2026): a run survives a short storage fault. A failed
    write to stdout or stderr is skipped and noted in `slurm_logs/io_errors.<job>_<task>.txt`, and a
    failed write of a checkpoint or report file is retried while the error is one that passes
    (read-only file system, I/O error, stale handle and the like), every `PRMOBO_IO_WAIT` seconds (20)
    up to `PRMOBO_IO_RETRIES` attempts (30). A short real run gave identical results with the old
    and the new script.
  - `src/prmobo/acquisitions/zeroth_order/base.py` (29 November 2026): `_archive_paths()` returns
    None under the path-wise and nominal signals. Only the SMC signal reads these path
    decompositions, and building them cost CMA-ES and DE tens of hours per run at five objectives
    and more. A run of both methods gave identical summaries, trajectories, designs and outcomes
    with and without the fix.
- `configs/` now holds the configurations of the reported runs of the third campaign (`pshi_*`,
  `abl_pshi_*`, `clamp_*`, `het_*`, `reg_*`, `pilot_factor_*`, 309 files copied from the campaign
  folder) next to the base configurations and the 388 configurations of the many-objective study.
  The ten n_w-sweep configurations of the second campaign are not among them (`results/README.md`).
- `output/shared_initial_conditions/` holds the initial designs of both studies. Their two caches
  of derived reference points have disjoint keys and are merged into one `reference_points.json`,
  as `reference_points._write_cache` merges them.
- `results/`: the per-seed summaries of the paper's runs (`results/README.md`).
- `analysis/reproduce_paper_numbers.py`: every table and quoted number of the experiments from
  `results/`, in one command. `analysis/verify_stage3_text.py` quotes the wording of 9 December 2026
  (95 checks). `analysis/many_campaign/` writes the facts of the supplement's section on the
  many-objective study.
- `figure_code/`: the figures of the paper and the supplement. Its `data/text_numbers.json` is the
  one the released summaries give. The earlier copy lacked seeds 14 and 16 of
  `pilot_factor_mvscalar_gmm4`, which changes only entries that no figure reads.
- `scripts/apply_time_limit.py`: the correction applied to the probe of the many-objective study
  before its configurations were made.
- `README.md`, `docs/METHODS.md`, `LICENSE` (MIT), `CITATION.cff` and `.gitignore`.
- Left out of the release: two early drafts of the paper (`prototype_numpy/paper/` and
  `docs/section_path_acquisition.tex`).

## v2.11.1, the Python of the CSF3 jobs, 23 November 2026

No numerical code changes: runs of 2.11.0 and 2.11.1 can be mixed, and a 2.11.0 folder can be
updated in place (`unzip -o`).

- Job scripts. Found on CSF3 on 23 November: the jobs of every campaign have run on the Python of
  the anaconda module (3.11.5) with the packages of the user site
  (`~/.local/lib/python3.11/site-packages`: torch 2.8.0, BoTorch 0.18.1, GPyTorch 1.15.2,
  linear_operator 0.6.1), not in the conda environment `prmobo`, which holds neither torch nor
  BoTorch. A job inherits the environment of the shell that submits it, and with `prmobo` active
  there, conda (23.7) took the job's `source activate prmobo` for a re-activation and left the
  module's Python first on the path. So the jobs depended on what the submitting shell had active,
  and moocore, installed into the environment, did not reach them. `slurm/python_env.sh` (new) is
  now sourced by all thirteen job scripts in place of `source activate`. By default it activates
  nothing, so a job gets the module's Python whatever the shell has active. `PRMOBO_ENV=<name>`
  selects a conda environment and clears the inherited conda state first. It prints the Python at
  the top of the job log and stops a job (exit code 3) whose Python lacks torch, BoTorch, GPyTorch
  or moocore (`PRMOBO_NEEDS` changes the list).
- `slurm/array_seed_cpu.slurm`, `merge_config.slurm`, `one_config_gpu.slurm`,
  `bound_validation_cpu.slurm`: the start-up check imports the package of this folder (`src/`).
  It used to accept any installed copy of prmobo, on CSF3 an editable install of version 1.0.0
  from another scratch folder.
- `scripts/probe_many.py`: the start marker of a probe task is written after its imports. A task
  on a Python without the packages left a marker and no row, which `--collect` reads as KILLED
  and `make_many_configs.py --probe` as a reason to drop the method. It now reads as NOT RUN.
- `scripts/bootstrap_env.sh`: clears the inherited conda state before it activates the
  environment and stops if `python` is then not the environment's. Without this, pip installed
  into the user site of the module's Python and reported success.
- `README_MANY.md` ("The Python the jobs use"), `RUN_COMMANDS_MANY.txt` (the header, steps 0b,
  1, 2 and 5): moocore is installed for the Python the jobs use.
- Wording. The ranges of the raw RE objectives are stated as they are: they differ by a factor of
  about 12,000 on RE6-3-1 (from 1.3e3 to 1.6e7) and 150 on RE9-7-1. 2.11.0 said "seven orders of
  magnitude" (`problems_many.py`, `README_MANY.md` and the entry below).
- `many_manifest.json`: `version` is the package version, and `configurations_as_of` names the
  version that last changed the configurations (2.11.0).
- `tests/test_many.py`: 69 tests (two new: the job scripts and the probe's start marker).

## v2.11.0, more many-objective problems, up to ten objectives, 23 November 2026

Eighteen more problems for the many-objective study, chosen for the paper's hypotheses, and two
changes to every configuration of the study. Nothing changes for the paper's configurations: the new
keys default to the paper's behaviour, and the rest of the test suite passes unchanged. 2.11.0
replaces 2.10.0 (README_MANY.md): do not mix runs of the two.

- Problems (`src/prmobo/problems_many.py`). `wfg1_mM` ... `wfg9_mM`: the WFG suite of Huband et al.
  (2006) with k = M - 1 and l = 4, a port of pymoo's (equal to 1e-10 at M = 5, 8 and 10, and its
  Pareto sets on the known fronts). `invdtlz1_mM`, `cvxdtlz2_mM`, `sdtlz2_mM`: inverted DTLZ1 (Jain
  and Deb, 2014), convex and scaled DTLZ2 (Deb and Jain, 2014; factor 2^(i-1)), equal to pymoo's.
  `re91`: RE9-7-1, the car cab design (nine objectives, seven inputs), from Tanabe and Ishibuchi's
  reference code with its four stochastic parameters at their means. `re61n`, `re91n`: the two RE
  problems with each objective mapped to [0, 1] by its range on the domain. The study runs at M = 5
  (WFG), 5 and 10 (the DTLZ variants), 9 (the car cab) and 10 (DTLZ2 and the polygon); re61n replaces
  re61, whose raw objective ranges differ by a factor of about 12,000.
- `acquisitions/nehvi_guards.py`: two guards for NEHVI beyond eight objectives. BoTorch 0.18.1's fused
  log-EHVI kernel handles at most eight objectives and raises beyond, so such calls run on BoTorch's
  pure-Python path, which computes the same value. And BoTorch's approximate box decomposition
  (alpha = 1e-2 from six objectives on) can leave a ten-objective front with no cell, which makes
  qLogNEHVI fail; such a decomposition is repeated with alpha divided by ten, down to 1e-6. Where
  BoTorch does not fail, nothing changes.
- `EVAL_MVAR_NORMALIZE` (config, default False): the union-MVaR and joint-MVaR yardsticks on outcomes
  rescaled by the collection's largest value above the reference point, multiplied back. The same
  quantity; on objectives of very different ranges the raw estimate is dominated by rare directions
  (relative SD at 256 directions on a 56-point Sobol collection at the study's reference points:
  VehicleSafety about 1,000%, CarSideImpact 53%, scaled DTLZ2 at M = 5 42%, and DTLZ7 at M = 5 79% too
  low on average, against 2 to 5% rescaled). True in every configuration of the study.
- `PSHI_NORMALIZE` (config, default False): PSHI's direction average on outcomes rescaled by the
  incumbent's extent above the reference point, fixed within an iteration. Every PSHI target scales
  by the same constant, so the method is the same with a smaller Monte Carlo error. The new family
  `norm` (`abl_pshi_norm_<p>`) runs PSHI-J with it on every main problem; the main field keeps the
  paper's raw scale.
- `scripts/make_many_configs.py`: 35 main problems, 388 configurations; the regime test also at
  M = 10 (ranks 1 to 9); fourteen ablation problems (the car cab, the polygon and DTLZ2 at ten, the
  inverted, convex and scaled fronts at five); the draw check up to eight objectives; reference points
  as lists; the noise rank and regime of every problem in many_manifest.json.
- `scripts/probe_many.py`: `--list --pending` lists only the pairs without a verdict on disk, and
  `--collect` covers every pair of the configurations and every verdict on disk.
- `scripts/report_many.py`: norm.csv, and the case of the theorems (r < M - 1, r = M - 1, r >= M) in
  problems.csv. `scripts/radial_scale_check.py` (new): the raw and rescaled error of the radial
  estimate on any configuration. `tests/test_many.py`: 67 tests.

## v2.10.0, the many-objective study, 22 November 2026

New problems with five to eight objectives and every experiment family of the paper on them. Nothing
changes for the paper's problems: every change is inert up to four objectives and with the paper's
configurations (tests/test_many.py checks the hypervolume path and the qNEHVI default bit for bit, and
the rest of the test suite passes unchanged). Run it in a folder of its own (README_MANY.md).

- Problems (`src/prmobo/problems_many.py`, resolved by `get_problem_from_name` before the optional
  MARS factory; new names only). `dtlz{1,2,3,5,7}_mM` were already BoTorch's DTLZ with d = M + 4. New:
  `dtlz4c_mM` (DTLZ4 as Deb et al. define it; BoTorch's DTLZ4 never applies the exponent, so the
  paper's `dtlz4` and `dtlz4_m3` stay DTLZ2), `c2dtlz2_mM` (C2-DTLZ2 of Jain and Deb, radius 0.5 for
  M > 3; BoTorch's uses other radii), `polygon_mM` (MaF8's distances to the vertices of a regular
  M-gon, on [-1.5, 1.5]^2; d = 2 < M, so the noise has rank 2) and `re61` (RE6-3-1, water resource
  planning, M = 6, with the violation max(0, -g) of the reference code). All match pymoo or the
  source formulas to rounding at M = 5 and 8.
- Exact hypervolume from five objectives on is moocore's (`hv/hypervolume.py`; `pip install moocore`,
  now in requirements.txt). BoTorch's DominatedPartitioning stays the backend up to four objectives,
  so the paper's numbers reproduce bit for bit; at five and six objectives the two agree to 1e-10
  relative, and at eight BoTorch's is infeasible (moocore: about 1 ms for a 56-point front).
- `NEHVI_PARTITION_ALPHA` (config; default None = nothing passed, as before): "botorch" gives every
  qNEHVI form BoTorch's default box-decomposition level for M objectives (exact up to four, 1e-3 at
  five, 1e-2 from six). ERGO-II keeps ERGO2_EHVI_ALPHA.
- `scripts/make_many_configs.py` (JSON only): the main field on 17 problems, seven variants of DTLZ2 at
  M = 5 (noise 2x and 4x, alpha 0.7 and 0.8, AR(1)-correlated, heteroscedastic, multiplicative), the
  feasibility-weighted C2-DTLZ2, the n_w sweep, the ablations (with a new L256), PSHI-J_cs on every
  problem, PSHI-tau, PSHI-F and the moment forms, and the controlled realizability test: 206
  configurations, 20 seeds and 50 iterations each, with lists per family in many_lists/. The main
  configs are the paper's stage configs (make_pshi_configs.py) plus NEHVI_PARTITION_ALPHA = "botorch",
  EVAL_FACTOR_SHARE = 0.5 (the factor yardstick live), EVAL_MVAR_DIRECTIONS = 2048 (the radial
  estimate of the union-MVaR yardstick has a relative error of about 8% per evaluation at M = 8 with
  256 directions, 3% with 2048, as 256 give at M = 3 and 4), the RMOBO-IU variant clamped and the het
  rule as METHOD_OVERRIDES, and a field of 40 (no mvar_nehvi, and the _crn single-path forms only).
- The paper's compute rule as a probe of its own (`scripts/probe_many.py`, `slurm/probe_many.slurm`,
  `scripts/submit_probe_many.sh`): one (config, method) pair per task, so an out-of-memory kill takes
  nothing else down; `make_many_configs.py --probe` drops what it rules out, from every family.
- `scripts/prepare_many.py` (reference points and initial designs before any run), `scripts/submit_many.sh`
  (a list at a time, skipping what has started), `scripts/report_many.py` (the read-out of every
  family, pandas and scipy), `tests/test_many.py` (38 tests), README_MANY.md and RUN_COMMANDS_MANY.txt.
- ERGO-II from M = 5 on (2M > 8 outcomes) runs on BoTorch's pure-Python log-EHVI path: BoTorch 0.18.1's fused
  C++ kernel, used whenever it compiles, stops at eight outcomes ("subset_size or m too large") instead of
  falling back. The two paths compute the same quantity (tested to 1e-6 at M = 3); up to M = 4 nothing changes.

## v2.9.8, PSHI-F results and tables, 2 November 2026

No change to the package's acquisitions or evaluator. The analysis of the PSHI-F runs of 1 November 2026
(RUN_COMMANDS step 8): 92 configurations, 1,840 seed runs (the last two on 3 November), 151 folders re-scored with the factor column.

- Results. The factor re-score reproduced every other column of the 151 folders to within 3.2e-16
  relative, so no number of the earlier tables moves. Of the four rules fixed before the runs, R2 is
  met (the coupling-robust form is not the worst of PSHI-J, PSHI-J-cs and PSHI-F on 7, 8, 7 and 7 of
  the eight pilot problems on the four yardsticks) and R1, R3 and R4 are not: PSHI-F at share 0.5 is
  within 2% of the better end on every yardstick on 3 of the eight pilot problems and on 30 of the 52
  suite problems (three quarters required), and the lower-tail moment NEHVI loses to the shared-draw
  form under the common shock on all eight problems (6 Holm-significant losses, median -25.8%; the
  scalar symmetric control loses on all seven where both ran). Scored under the share it assumes,
  PSHI-F beats PSHI-J on 31 of 51 problems (9 significant wins, no loss, median +0.1%) and PSHI-J-cs
  on 41 of 51 (21 and none, +2.3%), and inserted as a 41st method it ranks fifth on the factor
  yardstick (12.7), fourth under the common shock (11.6) and eleventh under independent draws (16.2).
  PSHI-J and PSHI-J-cs stay the recommended forms; PSHI-F is the form for a known share.
- `analysis/stage3_tables.py` reads the `pilot_factor_*` folders when present and writes the factor
  yardstick (`final_ehvr_realized_cvar_factor`) as a column of the rank tables (`tab_ranks_rows_f.tex`,
  `tab_ranks10_rows_f.tex`, `tab_ranks_all_rows_f.tex`), the PSHI-F and PSHI-J-cs rows inserted alone as
  a 41st method (`tab_ranks_f_row.tex`, `tab_ranks_cs_row_f.tex`, `tab_ranks_all_f_row.tex`,
  `tab_ranks_all_cs_row_f.tex`, `tab_regime_ranks_f_row.tex`), PSHI-F against the two ends and ten
  comparators on four yardsticks by regime block (`tab_f_suite_rows.tex`), the pilot on the eight
  ablation problems (`tab_factor_pilot_rows.tex`), and under `text_numbers.json["factor"]` the pairs,
  the field ranks, the rules R1 to R4 as `stage3_tables.py` reads them, the pilot medians, the minutes
  and the order of the three couplings on the 33,771 final collections with a positive value under all
  three (the factor value lies between the two ends on 87%). The pilot variants are keyed
  `pilot_<variant>` so that the three variants that share the method name `pshi_jcvar_factor` do not
  double-count seeds. `field_ranks.csv` gains the `cvar_f` column.
- `scripts/report_factor_pilot.py --json <file>` writes the verdicts and counts of R1 to R4 and the suite
  pairs; `analysis/verify_stage3_text.py --factor-json <file>` checks them against `stage3_tables.py`
  and checks every PSHI-F number of the paper and the supplement (94 checks, 0 failures on the manuscript of
  2 November 2026; `--results-prefactor <dir>` adds the check that the re-score changed no other column of
  the 151 folders).
- 3 November 2026, the 30-page edition: the manuscript was brought to EJOR's 30-page limit by moving the
  exact greedy step and the convergence bound (the former Section 9 with its proofs), the proofs of the
  obstruction theorems and the realizable representatives (the former Appendix A), the proofs of the two
  theorems on the risk-averse forms, the benchmark table and five sentences of protocol detail to the online
  supplement. No number changed; `verify_stage3_text.py` (94 checks) passes on the new edition after one
  fragment followed a merged sentence. The experiments are Section 9 of the paper now.
- 3 November 2026: the last two seed runs of `pilot_factor_mvscalar_gmm4` came in
  (`results_factor_gmm4.zip`), so every one of the 1,840 seed runs is in the tables. The scalar
  symmetric form is ahead of the campaign's shared-draw form under the common shock on 7 of the 8
  pilot problems (4 Holm-significant wins, no loss, median +4.5%), and the lower-tail form loses to it
  on all 8 (6 losses, -31.4%). No verdict changed. The "GMM4 pending" sentences are gone from the
  supplement, and the verifier's fragments follow.

## v2.9.8, PSHI-F for the paper, 31 October 2026 (evening)

No change to the package's acquisitions or evaluator. The runs that put PSHI-F into the paper.

- `scripts/make_factor_pilot_configs.py --suite` writes every variant of the pilot on the eight
  ablation problems and PSHI-F at share 0.5 on every other problem of the paper whose
  perturbation law is a zero-mean Gaussian: 92 configurations on 52 problems (the two DiscBrake
  problems have a uniform law, which the shared-factor model does not cover, and are skipped with
  that reason). It writes `factor_list.txt` (the configurations to submit) and
  `rescore298_factor.txt` (the folders whose collections need the factor column: `pshi_<stem>`,
  `abl_pshi_common_<stem>` and the `het_`, `clamp_` and `clamp_iu_` folders whose rows replace
  stage rows in the tables). `--all-problems` now means the 54 distinct problems of the paper:
  globbing `configs/pshi_*.json` also picked up the second campaign's duplicate configurations.
- Rule R4, added before any of these runs: R1 read on every problem on which PSHI-F at 0.5 ran
  (within 2% of the better of PSHI-J and PSHI-J-cs on every yardstick on at least three quarters
  of them, and ahead of the shared-draw moment NEHVI under the common shock on a majority with
  more Holm-significant wins than losses). R1 to R3 are unchanged and are read on the eight.
- `scripts/report_factor_pilot.py` reads R1 to R3 on the eight ablation problems only and R4 on
  the suite, replaces the stage rows of the realized-front forms by the `het_<stem>` rows (the rule
  of `analysis/stage3_tables.py`), and adds the path-wise EHVI with a common shock as a comparator.
- `tests/test_v298.py::test_factor_suite_configs` checks the plan, the configurations against the
  package's configuration loader, and that the script's list of Gaussian laws is the package's
  (32 tests).
- Checked locally before release: two-iteration runs of PSHI-F, the robust form and the
  lower-tail moment NEHVI on ToyRobust, and of PSHI-F on GMM2 with multiplicative noise and on the
  feasibility-weighted Branin-Currin, all write the factor columns. `build_rescored_results.py
  --factor-share 0.5 --replace-union --install` on a miniature campaign passes its checks and
  installs, and re-scoring a PSHI-F run reproduces its own factor values exactly.
- RUN_COMMANDS step 8 is the order on the cluster.

## v2.9.8, analysis update, 31 October 2026 (the complete campaign; one union-MVaR evaluator)

No change to the package's acquisitions or evaluator; analysis, checks and the manuscript only.

- Complete results: every rerun of v2.9.8 is in (the 12,700 runs of the affected methods on 110
  configurations, the clamped RMOBO-IU variant on 45 problems, the clamp check of the published
  RMOBO-IU on eight and the `het_*` runs), and the re-score is installed on every configuration
  (settings check: 4,858 runs of 227 configurations reproduced, 3,498 written by v2.9.7 and 1,360
  by v2.9.8; the independent-draw CVaR of the 32,543 collections written before v2.9.8 with a
  nonzero value moves by a median of 0.38%, 3.6% at the 90th percentile). The published RMOBO-IU
  meets the clamp rule on none of its eight problems (largest gain +6.4% on Penicillin, 17 of 20
  seeds, Holm-adjusted p = 0.14), so its runs stand.
- One evaluator for the union-MVaR column. `build_rescored_results.py --install` replaced the
  independent-draw columns of the runs that were not repeated and kept their union-MVaR values
  from the archive, since defect (b) does not touch a per-design quantity. The estimator changed
  all the same: v2.9.7 drew each design's sample from a scrambled Sobol sequence and v2.9.8 from
  a pseudo-random stream, and the hypervolume of a union of sampled MVaR sets is biased upward by
  the sampling error, more under pseudo-random draws (on the draw-check problems, at 256 draws the
  Sobol values are within 1% of the 2,048-draw ones except on ToyRobust, 8% low, while the
  pseudo-random ones are up to 18% high). Keeping the archive's values scored the repeated methods
  and the others with different estimators, which favoured the repeated methods (the re-score
  raises the union value of the runs that stand by a median factor of 1.003 over configurations,
  1.30 on ToyRobust, up to 1.20 on the DH and GMM problems and 2.4 on Branin-Currin, whose union
  values are near zero), and broke U_VaR <= Q_VaR on 18 collections with three or more
  objectives. New `scripts/install_union_v298.py` copies the re-score's union value
  (`new_ehvr_union_mvar_hv` of `rescore_check_v298.csv`) into `final_summary.csv` for every row
  written before v2.9.8, after checking the row match and that rows written by v2.9.8 already
  hold it (`final_summary_preunion.csv` keeps the summary once); with it U_VaR <= Q_VaR holds on
  every such collection. `build_rescored_results.py --replace-union` does the same from the
  archives. `report_draws_check.py` now takes the 256-draw union values from the re-score too.
  Every union-MVaR number of the manuscript changed with this; the path-wise and common-shock
  numbers did not.
- `analysis/report_now_v298.py --complete`: nothing held out, the replacement rules of
  `stage3_tables.py` applied, and the comparisons that `stage3_tables.py` does not compute (the
  published and corrected forms of the add-on against their variants, sParEGO, RMOBO-IU and the
  path-wise EHVI included, and against MARS; the common-shock form against every comparator by
  regime block; the clamp verdicts; the settings check; the size of the re-score).
- `analysis/stage3_tables.py` writes `problem_method_means.csv` (after the replacement rules) next
  to its tables, the share of collections whose common-shock premium exceeds the independent one
  among those where both are defined, the winner agreement of the two yardsticks over the whole
  field (`same_winner_field`, `kendall_median_field`; `same_winner` stays over the ten methods of
  the second campaign) and the commutation check on two objectives (`commutation_M2`: there the
  union score is exact and Q_VaR is estimated on 256 directions, whose error puts Q below U on
  1,624 of 22,474 collections, by a median of 2.5%; with three or more objectives both use the same
  directions and U <= Q holds on all 11,094).
- New `analysis/premium_vs_rival.py`: the common-shock form against the common-shock EHVI as a
  function of the problem's premium theta_cs, with the convention of the tables that a difference
  to a comparator at zero on every seed (the EHVI on MW7) counts as the largest (Spearman -0.05,
  p = 0.76, over 44 problems; on the 22 above the median premium the form is better on 11, 4
  Holm-significant wins and 3 losses).
- `analysis/verify_stage3_text.py` rewritten for the wording of 31 October: 78 checks of the
  paper and the supplement against the outputs above, all passing. An independent review of every
  results claim against the per-seed data led to corrections before release: the n_w timing ratio
  now compares MARS and PSHI-J within the same runs (3.5x and 2.5x at n_w = 8, not 4.8x and 0.7x,
  since wall-clock times of the same configuration differ by up to 4x across batches); the
  WeldedBeam feasibility-weighted comparison names nominal qNParEGO, the best method there; the
  noise-sweep table's premium is over all methods; the yardstick-agreement counts are over the whole
  field; and several claims were weakened to the strength of their evidence (the common-shock form
  is slightly behind the common-shock EHVI, not level with it; the pre-registered prediction is met
  by PSHI-J only). `analysis/verify_now_v298.py`
  (the interim numbers) is removed; `build_now_v298.py` and `affected_v298.py` stay for the record.
- The prose of the paper and the supplement was rewritten later on 31 October (long sentences split,
  every semicolon outside mathematics removed, no number or claim changed). The 16 sentence
  fragments of `verify_stage3_text.py` that the rewrite touched follow the new wording, and all 78
  checks pass.
- Figure code (Overleaf package): the five added methods of the rank figure are read from
  `text_numbers.json`, the Nemenyi critical difference uses the studentized range for k = 40,
  the shift counts are taken before clipping, and the labels of the rank figure no longer overlap.

## v2.9.8, analysis update, 27 October 2026 (the re-score read out; the clamp check; for-now numbers)

No change to the package's acquisitions or evaluator; analysis and checks only.

- The re-score without installation (`build_rescored_results.py`, 158 configurations) reproduced
  the stored values of every checked run (4,182 runs of 131 configurations, 3,498 written by the
  v2.9.7 evaluator and 684 by v2.9.8, relative tolerance 1e-9). On the 29,981 final collections
  of the methods whose runs stand, the independent-draw path-wise CVaR moves by a median of
  0.38% (3.8% at the 90th percentile); the common-shock and union-MVaR columns are unchanged.
  The 27 configurations whose every method is repeated (24 ablations and the three `het_*`)
  had no archived run left after the prune and report `missing`; 43 report `check failed`
  only because their pruned rows have not run again.
- The clamp check of v2.9.7, read with the corrected evaluator, meets its rule (fixed before
  the runs) for the RMOBO-IU variant: the clamped form is better, after the Holm adjustment over
  the 64 method-problem pairs, on ToyRobust (+7.1%, 20 of 20 seeds) and on GMM2 at four times
  the noise (+2.4%, 19 of 20); with the v2.9.7 evaluator it met it on ToyRobust only. So
  `rmobo_iu` is rerun with `PERTURBATION_CLAMP = true` on every problem (`clamp_iu_<stem>`, the
  37 problems outside the check; the eight of the check are `clamp_<stem>`), and those runs
  replace the reported ones. The published RMOBO-IU (`rmobo_iu_al`), which shares the first
  stage, is checked the same way on the eight problems (`clamp_al_<stem>`), with the rule fixed
  on 27 October before its runs and the Holm adjustment over its own eight pairs.
  `scripts/report_v297_checks.py` reads both, and `scripts/make_v297_checks.py --iu-all --al`
  writes both families (JSON only; it reads the existing stage configurations).
- `analysis/stage3_tables.py`: the n_w sweep copies (`pshi_*_nw*`) are no longer read as
  problems (they are the sweep, read by `nw_sweep.py`); the `het_*` runs replace the stage runs
  of the realised-front forms on the three heteroscedastic problems, and the clamped runs replace
  the stage runs of the RMOBO-IU variant, each once complete on every problem and seed.
- New, for the numbers that do not wait for the reruns: `analysis/affected_v298.py` (the pruned
  methods per configuration, from the configuration files), `analysis/build_now_v298.py` (the
  re-scored summaries with the pending runs held out), `analysis/report_now_v298.py` (every
  comparison of the manuscript among methods whose runs stand, and the table rows it can fill,
  with the definitions of `stage3_tables.py`) and `analysis/verify_now_v298.py` (the numbers of
  the text against its JSON).
- The draw check at 2,048 realisations (RUN_COMMANDS step 6) is rerun with the corrected
  evaluator: `rescore_draws.py` skips runs already in `final_rescore_J2048.csv`, so the
  v2.9.7 files are moved aside first (`final_rescore_J2048_v297.csv`), and
  `report_draws_check.py` takes the 256-draw side of the independent-draw mean and CVaR from
  `rescore_check_v298.csv`, because the archives keep the v2.9.7 values for the runs that were
  not repeated (`--archive-baseline` restores the old comparison).
- Terminology (30 October): objectives are maximized, so an MVaR set is a contour of the survival
  function z -> P(y >= z) (the multivariate value-at-risk of Prekopa applied to the losses -y);
  the manuscript and the package's notes now call it a survival contour and keep the word
  quantile for scalars. The code already did (`postprocessing/survival.py`, `contours/`).
- The manuscript's prose was edited on 27 October (sentences split, semicolons removed, no
  number or claim changed). The sentence fragments that `verify_now_v298.py` quotes follow the
  new wording; those of `verify_stage3_text.py` still quote the old wording and must be
  refreshed when `stage3_tables.py` is rerun on the complete results (note in its header).

## v2.9.8, 26 October 2026 (the independent draws; the shared-factor form; pilot and re-score tooling)

Four constructions that stood in for independent noise draws across designs were not
independent. All are fixed; the common-shock draws are untouched, so every common-shock
number of the campaigns reproduces bit for bit (`tests/test_v298.py`;
`scripts/draw_defects_v298.py` measures what follows from the package's own draws, not
from the campaign archives).

- Defect (a), inside the realised-front acquisitions under a tensor law. The incumbents'
  "independent" perturbations were one scrambled Sobol sequence of S n points viewed as
  S x n (`path_ehvi._joint_perturbations`), so design i took every n-th row, a strided
  subsequence that is not a sample of the law: at S = 256 the per-design means are off by
  up to 1.0 (n = 12), 1.3 (n = 30) and 0.9 (n = 62) standard deviations, and the
  per-design standard deviations range from 0.37 to 1.14 of the law's (GMM2, DTLZ2,
  Penicillin; the v2.9.8 streams give at most 0.22 and 0.88 to 1.18).
- Defect (a'), the het_* check runs (heteroscedastic laws, `PATH_CALLABLE_DRAWS =
  independent`, v2.9.7). Design i took the i-th block of S rows of one sequence: each block
  is a sample of the law, but blocks are correlated draw for draw (mean |rho| 0.998 in the
  first coordinate and 0.61 to 0.63 in the second).
- Defect (a''), the derivative-free references CMA-ES and DE. Their fitness, the
  realised-front gain over the archive, put design k on the Sobol sequence of seed
  s + 7919 k; such sequences are correlated draw for draw (mean |rho| 0.62 to 0.68 at their
  128 draws). NSGA-II ranks by per-design summaries and is not affected.
- Defect (b), the evaluator. The "independent" yardstick gave design i the scrambled Sobol
  sequence of seed s + 1000 i, and sequences of different seeds are correlated draw for
  draw (mean |rho| 0.61 to 0.72 per coordinate at 256 and 2,048 draws, against 0.04 to
  0.06 and 0.02 for pseudo-random streams). It scored a mixed coupling: on the initial
  collections of GMM2, DTLZ2 and Penicillin its path-wise CVaR lies off the
  independent-stream value (0.00522 against 0.00617 under independent streams and
  0.00908 under the common shock; 0.2343 against 0.2513 and 0.2688; 12,839 against
  12,777 and 12,815). Affected: every independent-draw column of the three campaigns
  (realised mean, CVaR and VaR, and the hypervolume of the realised front's MVaR set) and
  the 2,048-draw check. Not affected: the common-shock columns and the union-MVaR
  hypervolume (each design's own sample).
- The fix. `get_perturbations(..., base="pseudo")` (and `exact_perturbations`,
  `exact_noisy_outcomes`, `rank_deficient_perturbations`) draws the law from a
  pseudo-random generator seeded per call; the acquisitions give design i the stream of
  seed + 1000 i (`DESIGN_SEED_STRIDE`), so a design's draws do not change when a design is
  added; the evaluator and the derivative-free fitness do the same. Shared and
  common-shock draws stay on the Sobol rows (`base="sobol"`, the default).
- Which runs are repeated (`scripts/prune_runs_for_rerun.py`, module docstring): on the
  tensor-law configurations the realised-front PSHI forms under independent coupling
  (pshi_jcvar, pshi_jvar, pshi_cvar, pshi_mvar, pshi_union, pshi_e, pshi_capped),
  path_ehvi and both sParEGO forms; on the het_* configurations their realised-front forms;
  CMA-ES and DE everywhere. About 12,700 runs on 110 configurations of the families the
  paper reads (`--paper`: pshi_, abl_pshi_, reg_, het_, clamp_, without the generator's
  duplicate copies), the 24 ablation configurations that ran in an older folder of the
  campaign included (they run fresh in the main folder). Not repeated: the common-shock forms, the `_crn` single-path forms,
  `nehvi_1path` (it draws no perturbation), NSGA-II, the stage runs of the realised-front
  forms under heteroscedastic laws with shared base draws (superseded by het_*), and the
  position-draw single-path forms, which the `_crn` forms replace in every table
  (`--include-superseded` lists them). `--prune` backs up every checkpoint
  (`results_checkpoint_pre298.pkl`), removes the affected records, and writes a missing
  per-seed checkpoint from the merged archive so that a resubmitted task runs the pruned
  methods only. Tested end to end on a miniature campaign produced by the v2.9.7 package:
  list, prune, resubmit (other methods skipped), merge, re-score and install.
- The re-score (`scripts/build_rescored_results.py`, `slurm/rescore_v298.slurm`):
  evaluation only, from `X_final` at the campaign's seed and draws; replaces the
  independent-draw columns, keeps the common-shock and union-MVaR columns, adds the factor
  yardstick with `--factor-share`. Before installing it checks, on init seeds 0 and 1 of
  every method, that the evaluator that wrote each record reproduces its stored values
  (the v2.9.7 evaluator for untagged records, the v2.9.8 one for records tagged
  `prmobo_version`), and that every row of the stored summary has its run in the archive;
  it falls back to the run's `resolved_config.json` where `configs/<stem>.json` is gone
  (the n_w sweep folders), resumes from `rescore_check_v298.csv` after a time limit, and
  never installs when a check fails. Order on the cluster: prune and rerun first, then the
  installing re-score after the last merge (the merge rebuilds `final_summary.csv` from
  the archive's stored values).
- Every new run record carries `prmobo_version`; the per-iteration checkpoint now saves the
  factor-yardstick trajectories (a resumed run had a shorter factor trajectory; the final
  values were right). `slurm/run_tool.slurm` runs any of the package's Python tools as a
  batch job (`sbatch slurm/run_tool.slurm scripts/<tool>.py ...`).
- PSHI-F (`pshi_jcvar_factor`, `PSHI_NOISE_COUPLING = factor`): PSHI-J under the
  shared-factor noise model xi_i = sqrt(lambda) eta + sqrt(1 - lambda) eps_i, share
  lambda = `PSHI_FACTOR_SHARE` (0.5), eta the shared Sobol draw and eps_i design i's
  pseudo-random stream; share 0 is the independent form and share 1 the common-shock
  form, draw for draw, and each design keeps its marginal law (zero-mean Gaussian laws
  only; `require_gaussian_law`). The coupling-robust form (`pshi_jcvar_robust`,
  `PSHI_ROBUST_SHARES = (0, 0.5, 1)`) is the smallest, over the shares, of the PSHI-F gain
  divided by the incumbent's value at that share (`RobustCouplingPSHI`). The factor
  yardstick (`EVAL_FACTOR_SHARE`; columns `ehvr_realized_mean_factor`, `_cvar_factor`)
  scores a collection under the same model from the yardstick's own two draws, so share
  0 and 1 reproduce the independent and the common-shock columns.
- The scalar and lower-tail shared-draw moment NEHVI (`ergo2_mv_scalar`, `ergo2_mv_tail`):
  qNEHVI on mean + z std with one scalar z per Monte Carlo sample shared by every objective
  and design, symmetric or z = Phi^-1(U (1 - alpha)); under a comonotone one-factor model
  the hypervolume is nondecreasing in z, so the tail average is its CVaR (supplement,
  comonotone theorem), which the symmetric form is not. The campaign's `ergo2_mv` draws its
  multiples exactly as before.
- Pilot tooling. `scripts/make_factor_pilot_configs.py` writes `pilot_factor_<variant>_<stem>`
  for PSHI-F at shares 0.25, 0.5 and 0.75, the robust form and the two moment forms on
  the eight ablation problems with the campaign's seeds and the factor yardstick on;
  its docstring fixes three decision rules before the run, and
  `scripts/report_factor_pilot.py` prints the comparisons and the verdicts.
  `analysis/stage3_tables.py` labels the four methods (pilot only; the campaign tables
  reproduce byte for byte).
- Tests: `tests/test_v298.py` (31): the defects for the record, the pseudo-random streams
  (law, independence across designs, stability under added designs), the common-shock
  rows unchanged, the factor draws at the ends and in between, the heteroscedastic
  scaling, the uniform law rejected, the acquisition at the ends, differentiability, the
  robust minimum, the configuration checks, the factor yardstick at the ends, the tail
  multiples and the CVaR identity, the two moment forms, a resumed run's trajectories, the
  rerun selector and the derivative-free draws. The full suite passes (306, 1 skipped).

## v2.9.7, read-out of 25 October 2026 (no change to any run)

- The common-shock form on the whole suite (`abl_pshi_common_*`, 54 configurations,
  `pshi_jcvar` with `PSHI_NOISE_COUPLING=common`; the three heteroscedastic
  configurations ran with the fix below). `analysis/stage3_tables.py` reads it beside
  the field, with the field's own tables untouched: the paired comparisons with the
  independent form and nine comparators on the three yardsticks, in all and by regime
  (`tab_cs_suite_rows.tex`; `cs_suite.pairs` in `text_numbers.json`, with the sign-test
  p of each count), the two clauses of the rule fixed before the run
  (`cs_suite.rule`: both hold, 35/52 with Holm 21/4 against the independent form and
  24/44 with 17/13 against the shared-draw NEHVI, under the common shock), its
  average rank when inserted into the field as a 33rd method on the six yardsticks and
  by regime (`cs_suite.rank33`, `cs_suite.rank33_regime`; rows `tab_ranks_cs_row.tex`,
  `tab_ranks_all_cs_row.tex`, `tab_regime_ranks_cs_row.tex`), the regime pair rows
  (`tab_regime_cs_rows.tex`) and its median minutes per run. `scripts/report_common_suite.py`
  prints the same numbers on its own. Every table of 19 October reproduces byte for byte.
- `analysis/verify_stage3_text.py` (101 checks) locks the suite's numbers as the paper
  and the supplement quote them, and the rewordings of the 25 October trims (the ranks
  of the union-rule form, nominal qNEHVI and PSHI-E among ten are now quoted from the
  supplement's table only).
- The Penicillin re-score at 2,048 realizations was completed on the cluster
  (`rescore_draws.py` on the ten methods of the main comparison; 20 seeds of each). With
  all seeds the one flipped ordering of the independent-draw CVaR is PSHI-J (VaR)
  against MARS (0.06% apart at 256 realizations, 0.03% the other way at 2,048); the
  largest change of a mean is 0.32%, no verdict changes, and the path-averaged row's
  unchanged seed counts go from 61 to 60 of 72.
- The CarSideImpact and Penicillin rows of the realizability audit, run on the cluster
  (`realizability_audit.py --draws 8192`), reproduce the rows of the supplement; the
  optimized median of CarSideImpact is 0.000707 against 0.000693 on the workstation
  (both 0.0007 at the table's precision), from the floating point of the gradient search.

## v2.9.7, documentation of 19 October 2026 (no change to any run)

- `mvar_nehvi` is described as what it is: BoTorch's `MVaR` objective on the exact
  surrogate, scoring the mean of each design's MVaR set (`expectation=True`), where
  the MVaR-NEHVI of Daulton et al. (2022, App. D.1) improves the union of the sets.
  It runs on two objectives only because the original is typically infeasible for
  three or more (their App. D), not because it is defined for two only. It never completed an iteration in
  the campaign (memory), so no result changes (`baselines.py` docstring,
  `make_pshi_configs.py` comment, `README.md`, `README_PSHI.md`).
- `problems.py` notes that the benchmark definitions are BoTorch's and that its
  SRN, CONSTR, C2DTLZ2 and DiscBrake depart from their literature sources (listed
  in the supplement, Section S6.3). The problems that ran are unchanged.
- Reading out the runs of 19 October 2026 (no change to any run):
  - `report_draws_check.py` also reports the paired counts: for PSHI-J against each of
    the other nine main methods, on each problem, whether the number of seeds won and
    the 5% Wilcoxon verdict change between 256 and 2,048 realizations.
  - `report_regime_controlled.py` and `report_capped.py` write the LaTeX tables of the
    supplement (seeds won, both noise models, the paper's problem names). The printed
    "median diff" of `report_capped.py` is, as before, the relative difference of the
    seed means; `report_regime_controlled.py` now prints it as "difference of means".
  - `analysis/verify_stage3_text.py` locks the numbers of the tables with GMM4's
    resubmitted seed 3 (31,660 runs).
  - After an independent check of these numbers:
    - `report_draws_check.py` compares the methods of a problem on the seeds that all
      ten share and warns when a re-scoring job stopped early. On Penicillin it did
      (12 seeds of eight methods, 13 of two), and on the shared 12 seeds one ordering
      of the independent-draw CVaR flips (PSHI-CVaR and MARS, 0.06% apart at 256
      realizations). The other eight Penicillin seeds are still to be re-scored.
    - `report_regime_controlled.py` reads the arms against each other: the change of
      PSHI-J's per-seed relative gap over MARS from the full-rank arm, with a Wilcoxon
      test paired by seed, as the last column of its table (DTLZ2 at three objectives
      widens, p = 0.03 and 1e-4; DTLZ2 at two does not move; VehicleSafety at rank one
      moves toward MARS, p = 0.007). Problem names carry M only; d is in the caption.
    - `analysis/stage3_tables.py` also writes, per regime comparison, the median
      without the problems on which the comparator scores zero on every seed and the
      list of those problems (`median_nonzero`, `zero_comparator`; MW7 and SRN for
      MARS), and, where the per-problem premium is 1, the share of final collections
      whose worst tenth scores zero (`tail_zero_share`: 93% on MW7, 99% on SRN). No
      table changes.
    - `analysis/verify_stage3_text.py` (93 checks) locks the reworded sentences: ten
      methods ahead of PSHI-J under the common shock where r < M, the Nemenyi critical
      difference 7.5 to 7.6, the r >= M medians without the zero comparators, the
      MW7 and SRN shares, the Holm-adjusted counts of the ablations (whose stars are
      per-problem tests), and the r < M counts and medians of the abstract and the
      conclusion.
    - After a second independent check (wording only; no number changed):
      `analysis/stage3_tables.py` takes the Nemenyi q for k = 32 from the studentized
      range (3.780; Demsar's table stops at k = 10) where it used 3.77, which moves the
      common-shock critical difference from 7.54 to 7.56 (printed 7.6) and no rounding in
      the text (the rank figure of the supplement, `figure_code/make_paper_figures.py`, uses the same
      q and now labels its bar 7.6), and writes the cost of MARS relative to PSHI-J three ways
      (`cost_mars_over_J`: ratio of the median minutes 6.9, total compute 5.4, median of
      the per-problem ratios 5.2). The paper now says a fifth of the cost, where it said
      a seventh, and `verify_stage3_text.py` (94 checks) locks it.
  - The docstrings of `rank_deficient_perturbations` and `make_regime_configs.py` no
    longer say that the rank is the only difference between the arms: at the same
    standard deviation per spanning direction the total variance scales as r/d.

## v2.9.7 (the reference review: the published rules beside the campaign variants)

A review of the 17 references the paper compares against, and of the MARS
paper's released code, found five campaign comparators that depart from the
published method in a way that matters, two
mismatches between what the surrogate of some methods sees and what the yardstick
scores, two single-path comparators whose value at a candidate depended on its
position in the batch of candidates, and several descriptions that were imprecise. Nothing that ran changes
behaviour by default: every switch below defaults to the campaign's behaviour, and
every new method has a new registry name. The text corrections are in the paper.

- Three campaign forms are variants, not the published methods, and the published
  rule now runs beside each (`acquisitions/literature.py`, module docstring):
  - `rmobo_iu` alternates the Bayes-risk NEHVI with global uncertainty sampling on
    every other iteration. RMOBO-IU's second stage is conditional and local: only a
    proposal on the boundary or on an evaluated design is moved, to the nearby point
    that most reduces the Bayes-risk variance there (Qing et al., Sec. 3.3.2,
    Eq. 14). `rmobo_iu_al` does that (`RMOBO_EPS`, `RMOBO_DELTA_QUANTILE`,
    `RMOBO_AL_POINTS`; the loop calls the acquisition's `relocate` after optimising
    it).
  - `bbox_inatsu` picks the largest box volume, the size-based rule Inatsu et al.
    argue against, from 0.1/0.9 posterior quantiles. `bbox_inatsu_mm` uses their
    boxes (value at risk of the band edges mu -/+ 3 sigma, `BBOX_BETA_SQRT`) and their
    maximin L_inf distance to the pessimistic front (Lemma 3.1), on range-scaled
    objectives.
  - `sparego` scalarises the raw outcomes by min_m w_m (y_m - r_m), clamped at zero;
    sParEGO normalises by the estimated ideal and nadir and minimises the weighted
    Tchebycheff distance to the ideal, with weights 1/(d + eps) from a shuffled
    lattice of ten directions. `sparego_norm` does that (`SPAREGO_DIRECTIONS`,
    `SPAREGO_WEIGHT_EPS`); the known noise law still replaces the neighbourhood fit.
- MARS-UCB and MARS-TS (`mars_ucb`, `mars_ts`) were described as native; they are
  built on BoTorch's MARS objective and depart from the released code of the MARS
  paper. `mars_ucb` is the UCB (fixed beta = 2) of the value at risk; the released
  `ChVUCB` takes the value at risk of the scalarised per-objective UCBs with
  beta_t = sqrt(2 log(t^2 pi^2 / 0.6)). `mars_ts` uses one fixed quasi-Monte Carlo
  base sample, a deterministic function of the design but not a posterior sample
  path; the released TS maximises the MARS objective on one sample path.
  `mars_ucb_chv` and `mars_ts_path` (`acquisitions/mars_variants.py`) are the
  released forms, the path by pathwise conditioning in place of random Fourier
  features. `mars_ucb_chv` scalarises as the released code did,
  min_i w_i (u_i - lo_i) / (hi_i - lo_i) (BoTorch's helper of 2022, the form the
  released test checks); the current helper returns the weighted distance to the
  observed best, which sends a lopsided weight to the other end of the front.
  Both are cheap.
- The expectation and MVaR single-path forms (`expectation_nehvi_1path`,
  `mvar_nehvi_1path`, the RFF family of the MARS paper) drew, for a batch of `n`
  designs, `n_w * n` rows and gave each design its own subset of them, so under
  an additive law a candidate's value depends on its position in the batch the
  optimiser scores, and the raw-sample screening and the restarts compare
  candidates under different draws. In two states of 30 designs on each of GMM2,
  ZDT1, DTLZ2 and VehicleSafety the rank correlation between the values of 128
  candidates scored in one batch and one by one is 0.49 to 0.92 over 15 cases, and
  the best candidate differs in seven. The released code applies one fixed set of `n_w`
  perturbations to every design (BoTorch's `InputPerturbation`).
  `SINGLE_PATH_DRAWS` (default "position", the campaign's draws; "crn" the fixed
  set, for the evaluated designs and the candidate alike) and the methods
  `expectation_nehvi_1path_crn` and `mvar_nehvi_1path_crn`. They run on all 54
  problems, where the campaign's forms ran, and replace those forms in every
  table (`analysis/stage3_tables.py` does so once they have run everywhere).
  `mars_ts_path` uses the fixed set from the start. The nominal `nehvi_1path`
  draws no perturbation and is unaffected.
- `mars_multi_norm`: the multi-weight MARS ablation with MARS's own normalised
  scalarisation (BoTorch's `MARS` objective per weight). `mars_multi` scalarises the
  raw outcomes, so it changed the scalarisation as well as the number of weights.
- `path_ehvi_cs` (`PATH_NOISE_COUPLING=common`): the path-wise EHVI with one draw
  per sample path shared by every design and the candidate, the coupling of the
  conditional Pareto front method it stands for. `path_ehvi` draws independently.
- `PERTURBATION_CLAMP` (default false): clamp the input-perturbation surrogate's
  perturbed copies to the design box. The yardstick, the PSHI forms and the
  path-wise forms clamp; up to now the surrogate of MARS, the NEHVI risk forms and
  the other "perturbed" methods was queried at unclamped copies (BoTorch's
  `InputPerturbation` without `bounds`). For a design placed uniformly, 5 to 29%
  of the perturbed copies leave the box (median 20% over the 54 problems), up to
  99% at a corner.
- `scripts/implementation_diagnostics.py`: the numbers above, `--exposure` (the
  copies outside the box, per stage configuration) and `--position` (the
  single-path forms scored in one batch against one by one, both draw modes).
- `PATH_CALLABLE_DRAWS` (default "shared"): under the two heteroscedastic laws
  (gmm2_hetero, bc_hetero, gmm2_mul) the realised-front acquisitions drew the
  incumbents' noise from one base draw per sample path, scaled per design, which
  is a common shock among the incumbents, while the independent yardstick draws per
  design. "independent" matches the yardstick.
- Bug fix, common shock under a heteroscedastic law: the PSHI common branch scaled
  every design's shared draw by the first design's scale. It now shares the base
  draw and scales it by each design, as the common-shock yardstick does
  (`path_ehvi._shared_perturbations`). Under an additive law the draws are
  unchanged bit for bit (tested); the three heteroscedastic configurations of the
  common-shock suite (`abl_pshi_common_{bc_hetero,gmm2_hetero,gmm2_mul}`) must be
  rerun.
- `make_pshi_configs.py` appends `sparego_norm`, `rmobo_iu_al`, `bbox_inatsu_mm`,
  `mars_multi_norm`, `path_ehvi_cs`, `mars_ucb_chv`, `mars_ts_path`,
  `expectation_nehvi_1path_crn` and `mvar_nehvi_1path_crn` to the 45 stage configs
  that admit MARS (`path_ehvi_cs` not on CarSideImpact, like `path_ehvi`), and the
  last two to the 9 feasibility-weighted ones: resubmitting the stage family runs
  only them.
- `scripts/make_v297_checks.py`: the clamp check (`clamp_<stem>`, eight methods on
  eight problems with `PERTURBATION_CLAMP=true`) and the heteroscedastic check
  (`het_<stem>`, the realised-front forms with `PATH_CALLABLE_DRAWS=independent`),
  copies of the stage configs with one switch changed, with the decision rules
  fixed in the docstring. `scripts/report_v297_checks.py` reads all three out;
  `campaign_status.py --clamp --het`.
- Labels (`analysis/stage3_tables.py`): "sParEGO variant", "RMOBO-IU variant",
  "bounding-box variant", "MARS-UCB variant", "MARS-TS variant", "mean--deviation ParEGO" (it penalises the standard
  deviation), "path-wise EHVI" (it stands for the conditional Pareto front method,
  it is not that method), "MARS, L=4 raw Chebyshev"; the literature block holds
  the published rules and the variants, and "ours" has its own block. The
  Nemenyi distance handles a field larger than 32 methods.
- Docstrings: `literature.py` no longer says the methods have no public code
  (sParEGO, Inatsu et al., Zhou et al. and RAMBOAU release code; it is not used
  because it runs on its own surrogates and benchmarks), and names every departure;
  `mars_multi.py` and `hv_scalarize` say the Chebyshev form is unnormalised.
- Tests: `tests/test_v297.py` (24 tests: the clamp switch, the shared and
  independent draws, the lattice and weights of sParEGO and its scale invariance,
  RMOBO-IU's trigger, box and information gain against a 2x2 determinant, the
  maximin distance against brute force, the MARS members, the released MARS-UCB
  against a direct computation, the MARS-TS path as a function of the design alone,
  the two draw modes of the single-path family, both generators);
  `test_acq_smoke.py` covers the nine new methods.

## v2.9.6 (the common-shock form gets its name and its theory)

- Nothing changes for the cluster runs: no configuration file and no file under
  `src/` or `scripts/` changes, so the overlay can be applied at any time.
- The paper names the common-shock form PSHI-J_cs (`pshi_jcvar` with
  `PSHI_NOISE_COUPLING=common`, configs `abl_pshi_common_*`) and states its
  guarantees in supplement Section S4.6.
- `prototype_numpy/pshi/measures.py`: `commutation_measures(...,
  coupling="independent" | "common")`, and the comonotone certificate
  (`C_cvar_comonotone`, `C_mean_comonotone`): the direction-wise comonotone
  value, a lower bound on Q and J under every coupling (it need not be the
  value of any one coupling of the draws).
- `prototype_numpy/commutation_example.py` writes both couplings and C into the
  CSV that `figure_code/` reads (the figure is unchanged).
- `prototype_numpy/tests/test_coupling.py` (6 tests): the comonotone collapse
  (U = Q = J for the VaR, C = Q = J for the CVaR), the common shock as the
  pessimistic coupling under a comonotone shock, dominance of the comonotone
  maximum under any coupling, the chain U <= C <= Q <= J on ToyRobust under both
  couplings, the submodularity of C, and the no-ratio instance under the common
  shock for every alpha in (0, 1). The prototype suite is 19 tests.
- `analysis/stage3_tables.py`: `premium_common` in `text_numbers.json`, the risk
  premium under the common shock (median, problems below 0.10, problems at 1,
  how often the common-shock values fall below the independent ones).
  `analysis/verify_stage3_text.py` checks those numbers in the supplement and,
  with `--commutation figure_code/data/commutation_example.csv`, the ToyRobust
  example values quoted in both documents.

## v2.9.5 (ERGO-II proper; the shared-draw moment NEHVI gets its own name)

- `ergo2_ehvi`: ERGO-II as published (Wauters, 2024): noisy expected
  hypervolume improvement over the 2M objectives (perturbation mean of each
  objective, minus its perturbation variance), reference variance at 1.5 times
  the largest observed variance, Monte Carlo moments on the perturbation
  surrogate in place of the paper's second-order Taylor propagation, the
  reference front sampled from the posterior, approximate box decomposition
  beyond four outcomes (`ERGO2_EHVI_ALPHA`). The final-size probe on two cores
  takes 17 s per step on GMM2, 3 to 5 minutes at three objectives, 4 minutes on
  GMM4 and 8 minutes on CarSideImpact, all within the 30-minute rule.
  `make_pshi_configs.py` appends it to the 45 stage configs that admit MARS
  (not the feasibility-weighted ones), so regenerating the configs and
  resubmitting the stage family runs it and nothing else.
- `ergo2_mv` is NOT ERGO-II. It is our shared-draw moment NEHVI (qNEHVI on
  mean + eps * std with one eps per Monte Carlo sample shared by every design);
  the published ERGO-II optimizes the hypervolume of the mean-variance front.
  The registry name is kept so the stage-3 results stay addressable; every
  label, docstring and table now calls it by its own name.
- `prototype_numpy/commutation_example.py` writes the values of the paper's
  commutation example (Figure S3) and `prototype_numpy/k_sweep.py` the
  clairvoyant K sweep of PSHI-Q (Table S-ksweep); both are read by
  `figure_code/` and the supplement.
- `analysis/stage3_tables.py`: methods absent from the results are dropped
  from every table (so it runs before `ergo2_ehvi` has finished); the five
  comparators shown in Table 3 are the five best added ones under the common
  shock, computed rather than listed; `added_shown` in `text_numbers.json`.
- Tests: `tests/test_v295.py` (the moment objectives, the 2M reference point,
  the generator's placement of `ergo2_ehvi`); `test_acq_smoke.py` covers it.

## v2.9.4 (the paper's analysis scripts, and the common-shock form on the whole suite)

- `analysis/`: the scripts behind every table and number of Section 10 and of
  the supplement's results sections, which until now lived only in the
  manuscript package: `stage3_tables.py` (all tables of the third campaign and
  `text_numbers.json`), `verify_stage3_text.py` (checks the manuscript against
  it), `problem_method_means.py` (now with `--all-methods`, the data of
  Figure 2 for the whole field), `pairwise_holm.py`, `analyze_regimes.py`,
  `risk_premium.py`, `nw_sweep.py`, and the second campaign's
  `analyse_second_campaign.py` and `verify_text_numbers.py` for the record.
  See `analysis/README.md`.
- `scripts/make_ablation_configs.py`: `--all-problems` (every
  `configs/pshi_*.json`), `--variants` (a subset of the six) and
  `--configs-dir`. `--all-problems --variants common` writes the common-shock
  form of PSHI-J (`PSHI_NOISE_COUPLING=common`) on all 54 distinct problems;
  the eight the ablation already ran are rewritten identically and re-run
  nothing.
- `scripts/report_common_suite.py`: reads those runs next to the main campaign
  and reports the common-shock form against the main method and the strongest
  comparators under both couplings, with the Holm adjustment, by regime, and
  its rank when inserted into the field.
- Why: in the third campaign the comparator that ranks first under the
  common-shock yardstick, the re-implemented ERGO-II, is the one whose
  acquisition shares one noise draw across designs, and the ablation's
  common-shock form of PSHI-J beats it on every ablation problem under that
  yardstick (and loses under independent draws). The full-suite run decides
  whether the coupling becomes the default acquisition.
- Tests: `test_v292.py` covers the new generator options.

## v2.9.3 (two method lists corrected from the CSF3 logs)

- `make_pshi_configs.py`: `mvar_nehvi` (the exact MVaR-NEHVI of Daulton et
  al., 2022) is excluded under a memory budget, `OVER_MEMORY`. On CSF3 it ran
  out of memory (4 cores, about 32 GB) before finishing its first iteration
  on every two-objective problem it reached: 125 seed tasks in the week to
  10 October 2026, and no completed run on any of the 31 two-objective
  configurations. Methods run in list order, so it also blocked every method
  listed after it. Beyond two objectives it was already excluded; the
  one-path form `mvar_nehvi_1path` runs everywhere.
- `make_pshi_configs.py`: `sparego` is no longer listed for the nine
  feasibility-weighted (`_soft`) configurations. It fits its GP to the
  objectives only and ignores the constraint slacks, so the registry rejects
  it there; it failed on all 180 such tasks. It runs on the masking version
  of every constrained problem.
- Resumption is by method name, so regenerating the configs and resubmitting
  re-runs nothing that finished: the 31 two-objective configurations go on
  to the methods `mvar_nehvi` had blocked.
- Tests: `test_problem_factory.py` checks that no generated config lists
  `mvar_nehvi` and that every method of a `_soft` config is accepted by the
  registry under feasibility weighting.

## v2.9.2 (the experiments the risk-averse guarantees ask for)

Three additions the paper's new results (Theorems 8.5 and 8.6, supplement
Section S4) and its open points call for, plus the tooling to finish the
campaign cleanly. No existing configuration, method or metric changes;
`make_pshi_configs.py` and `make_ablation_configs.py` write exactly what they
wrote in v2.9.1, so resubmitting the stage-3 and ablation families with this
overlay in place re-runs nothing.

- PSHI-tau, `pshi_capped` (`acquisitions/pshi.py`, risk form `"capped"`):
  the capped expectation `E[min(H, tau)]` of the realised-front hypervolume,
  the submodular surrogate of the CVaR form (Theorem S4.1: a `(1 - 1/e)`
  greedy guarantee for every fixed cap, which the CVaR and VaR forms do not
  have, Theorem 8.5). The cap is `PSHI_CAP_MULT` times the lower
  `PSHI_CAP_QUANTILE`-quantile of the incumbent's per-build volumes (the
  level `ALPHA` unless the quantile is set), held fixed within an iteration;
  with no attainable incumbent the cap is lifted and the form is PSHI-E.
  `hv/scalarization.py`: `capped_mean`. `scripts/make_capped_configs.py`:
  `abl_pshi_capped[_q|_m2]_<stem>.json` on the eight ablation problems, paired
  with the campaign's own `pshi_jcvar` and `pshi_e`; `scripts/report_capped.py`.
- Rank-deficient implementation noise, `sobol-normal-rank` (`problems.py`):
  Gaussian noise whose support is a `rank`-dimensional subspace (`basis`
  `"random"`: a fixed orthonormal frame from `basis_seed`; `"axes"`: the
  first `rank` coordinates), the same standard deviation along every
  spanning direction as the isotropic law, exactly the isotropic law at
  full rank. `scripts/make_regime_configs.py`: the controlled realizability
  experiment, `reg_<stem>_r<k>.json` for `k = 1, ..., M - 1` on dtlz2,
  dtlz2_m3 and vehicle_safety (penicillin optional), ten methods, the
  existing `pshi_<stem>` results as the full-rank arm;
  `scripts/report_regime_controlled.py`.
- `scripts/realizability_audit.py`: the audit behind the paper's
  realizability figure, now in the package. MVaR vertices of a design's
  outcome sample (exact at M = 2; radial points pulled up to maximal points
  at M >= 3) are tested against the attainable set by optimising the
  perturbation inside the noise support (batched gradient descent; a
  random local search when the objective has no gradient). Reports the
  optimised distance and the fraction of vertices within 1% of the range of
  an attainable outcome. Full-rank noise: fraction ~1; r < M - 1: ~0;
  r = M - 1: in between. The nearest-sample distance of the old audit is
  reported alongside; it mixes the dimension of the support with the
  conservativeness of joint quantiles and should not be read on its own.
- The yardstick draw check: `scripts/rescore_draws.py` and
  `slurm/rescore_draws.slurm` score archived final collections with more
  realisations (default 2048 against the campaign's 256) and write
  `output/<stem>/final_rescore_J<draws>.csv` next to the archive, touching
  nothing; `scripts/report_draws_check.py` reads the rankings out
  (Proposition S4.5 is the bound this checks).
- `scripts/campaign_status.py`: one line per configuration (seeds done,
  merged runs against the expected count, csv rows, stale merges), the
  remaining resubmission and merge commands, exit code 0 only when
  everything is complete and merged. `scripts/submit_one_config.sh`: the
  wallclock can be set with `PRMOBO_TIME`.
- Tests: `tests/test_v292.py` (14 tests: the law's rank and scale, the
  capped identity `F_q = (1 - alpha) CVaR + alpha q`, submodularity of the
  capped objective on sampled builds, the acquisition's brackets and its
  reduction to PSHI-E, one iteration of PSHI-tau under rank-1 noise, both
  generators, the audit on a controlled pair); `pshi_capped` joins the
  smoke test. 221 passed, 1 skipped.

## v2.9.1 (direction laws of the scalarization identity)

- `hv/scalarization.py`: two more direction laws, `sphere_sobol` (scrambled
  Sobol points through the normal quantile function: the sphere law from a
  quasi-random set) and `simplex_stick` (Sobol points through the Dirichlet
  stick-breaking map, normalised), and `simplex_stick_iw`, the stick-breaking
  points with the importance weight `||u||_1^M / (sigma(S_+) (M-1)!)` of
  `direction_weights`, which turns the simplex law back into the sphere law
  so the identity stays exact under quasi-random points (the pushforward of
  the uniform simplex law onto the sphere has density proportional to
  `||u||_1^-M`). `PSHIAcquisition` applies the weight once, to the
  scalarised values, where it commutes with every later operation.
- `scripts/direction_law_experiment.py`: bias and variance of the
  hypervolume estimate under each law, the weighted law and the degree-one
  Chebyshev average, on fronts with a known exact hypervolume; the paper's
  direction-law table. Sphere laws and the weighted law are unbiased; the
  unweighted simplex laws are biased by an amount set by the front's shape
  (up to +96% at M=4 on a front that bulges towards the reference point);
  the weighted quasi-random law has the lowest error of the unbiased ones.
- `make_ablation_configs.py`: sixth variant `simplex_iw`
  (`PSHI_DIRECTION_LAW=simplex_stick_iw`); 48 ablation configs.
- `tests/test_direction_laws.py`: unit vectors on the orthant for every law,
  unit-mean weights, unbiasedness of the sphere and weighted laws against the
  exact hypervolume with the plain simplex law shown biased, and the
  acquisition under the new law.

## v2.9.0 (comparator audit against Daulton et al., 2022)

Every method Daulton et al. (2022) compare MARS against is now in the stage-3
campaign, under the same names as the paper's coverage table.

- `acquisitions/single_path.py`: `nehvi_1path`, `expectation_nehvi_1path`,
  `mvar_nehvi_1path`, the RFF family (NEHVI-RFF, Exp-NEHVI-RFF,
  MVaR-NEHVI-RFF) on one posterior sample path by pathwise conditioning,
  with the hypervolume improvement by the ray identity over `PSHI_DIRECTIONS`
  directions; the MVaR mode is the union-MVaR gain by the radial theorem, so
  it runs for any number of objectives (Daulton et al.'s inclusion-exclusion
  version is limited to small MVaR sets). `N_W_MODEL` perturbations per
  design; `PSHI_SAMPLES` is overridden to 1 by the registry.
- `nsga2_nominal`: NSGA-II on the nominal outcome (`ZO_SIGNAL="nominal"`),
  the non-robust evolutionary comparator of Daulton et al.
- `mars_ts` and `mars_ucb` join the default campaign method list.
- `make_pshi_configs.py` drops the exact `mvar_nehvi` on problems with more
  than two objectives (Daulton et al., 2022, Appendix D: infeasible there);
  its one-path form `mvar_nehvi_1path` runs everywhere.
- Gate and smoke configurations cover the six new names.
- `gmm2_mul` is back in the campaign. Up to v2.8.0 its perturbation law was
  `sobol-normal` with `scaled_mean` 1.0, which the framework adds rather
  than multiplies, so every design was shifted by one unit in normalised
  coordinates, clamped to the corner of the domain, and the robust
  hypervolume was zero for that reason and no other. The config is now the
  multiplicative law `x * xi`, `xi ~ N(1, 0.07^2)`, written as
  `heteroscedastic_linear_normal` with scale 0.07 (identical algebra), with
  the reference point [0.3752, 0.3548] of Daulton et al. (2022, Table 2).
  Smoke run: robust hypervolumes are positive after three iterations.
- DTLZ at three objectives: `dtlz{1,2,3,4,5,7}_m3` (`problems.py` parses
  `dtlzK_mM`, `d = M + 4`), six new canonical configs with the family's
  reference points extended to length three and validated. The campaign is
  now 54 configurations; the two-objective DTLZ configs are unchanged.
- Compute budget, the same for every method: a method runs on a problem only
  if one acquisition step at the final design size finished within 30 min on
  four cores in the pre-campaign probe. `path_ehvi` on `car_side_impact`
  (M=4, d=7) gave no result in 1800 s and is not run there
  (`OVER_BUDGET` in `make_pshi_configs.py`); every other probed pair
  finished in time. Probe times (s per step at the final size): the slowest
  completed steps were `mars_hv_multi` 1719 and `mars_multi` 1667 on
  `dtlz2_m3` (penicillin's whole probe took 1403 s), then the same two
  methods at four objectives, 1009 and 785.
- Ablations run on eight problems: `bc` (constrained) and `gmm4` (four
  objectives) join the six; `make_ablation_configs.py` writes 40 configs.
- `tests/test_problem_factory.py` (in the gate) covers the new names, the
  multiplicative law and the generator's problem list.
  It runs the generator in-process: a child interpreter started from pytest
  inherits `MKL_THREADING_LAYER=INTEL` (set by mkl-service when numpy loads
  in the parent) and aborts if torch has loaded libgomp first, which is what
  failed the first v2.9.0 gate on CSF3. The multiplicative-law test forces
  the CPU, since login nodes can report a GPU that is busy.
- `stress_probe.py --method-timeout` (default 1800 s): a method that does
  not build, fit and optimise within the limit is recorded as `TOO SLOW` and
  the probe moves on. The v2.8.0 probe on `pshi_gmm4` stopped after twelve
  methods and hit its 12 h wall time inside the exact `mvar_nehvi` at M=4
  (locally: `worstcase_nehvi` 37 s, `mvar_nehvi` killed at 3 GiB within
  minutes), which is also why the generator now drops it beyond two
  objectives. Expected probe output per config: one `ok` line per
  model-based method, `--` for model-free and ask-tell ones (27 and 5 for
  the four probed configs in v2.9.0).

# Changelog

## v2.8.0 (complete literature coverage)

- An audit of every method in the paper's related-work section against the registry found
  four in-scope methods without code. Added to `acquisitions/literature.py`, re-implemented
  from their descriptions: `ergo_mv` (ERGO, Wauters 2022), `mv_parego` (after Zhou et al.
  2026), `bbox_inatsu` (Inatsu et al. 2024, covering SABBa's box construction). Config:
  `MV_KAPPA` (1.0), `BBOX_CANDIDATES` (256), `BBOX_CREDIBLE` (0.1).
- `path_ehvi` (already in the package) joins the campaign as the representative of CPF
  (Trappler et al. 2025); `worstcase_nehvi` and `ivar_nehvi` represent Kania et al. (2023)
  and MO-E-EQI/RAMBOAU. The correspondence is Table 3 of the paper.
- Gate and smoke configs exercise all seven literature methods.

## v2.7.0 (literature comparators; path-wise signal for the derivative-free references)

- `acquisitions/literature.py`: `sparego`, `rmobo_iu`, `ergo2_mv`, re-implemented from
  their published descriptions (no public code exists); every simplification is stated
  in the module docstring and in the paper. Config: `SPAREGO_NEIGHBOURS` (64).
- The derivative-free references (`cma_es`, `diff_evolution`, `nsga2`) select with the
  path-wise measure by default (`ZO_SIGNAL = pathwise`): the exact marginal gain in the
  realised-front CVaR (`ZO_RISK`) from `ZO_EVAL_DRAWS` oracle realisations per design,
  memoised. `ZO_SIGNAL = smc` restores the survival-contour signal of the earlier work.
- `make_pshi_configs.py` now lists every comparator: the BoTorch family (`mvar_nehvi`,
  `ivar_nehvi`, `qnparego_nominal`, `exp_qnparego`, `random`), the multi-weight MARS forms,
  the three re-implementations and the three oracle references. On feasibility-weighted
  problems only the methods that support that constraint handling are listed.
- Gate: the smoke configs exercise the literature methods and two oracle references.

## v2.6.0 (multi-weight MARS; final-only re-scoring; distinct problems)

- `mars_multi`, `mars_hv_multi` (`acquisitions/mars_multi.py`): MARS with L weights per
  iteration and the average of the L log noisy expected improvements, with the Chebyshev
  or the hypervolume scalarisation; MARS's surrogate, value-at-risk and incumbent rule
  are kept. `MARS_MULTI_WEIGHTS` (4). Cost about L times MARS.
- `scripts/recompute_metrics.py --final-only` and `slurm/rescore_final.slurm`: score
  only each archived run's final collection, one array task per configuration; runs that
  already carry the new columns are skipped; finding no results is a failure.
- `scripts/make_pshi_configs.py` writes the 47 distinct problems only: the batch-size
  copies (it sets BATCH_SIZE = 1), the n_w sweep (irrelevant to the plain-surrogate PSHI
  family) and the two toy copies are excluded. Existing results for them are untouched.
- `scripts/stage2_addon.sh --mvar` honours `PSHI_TIME` (Slurm time limit per seed task).
- Quantile tail sizes are rounding-safe (`hv/scalarization.tail_size`).

## v2.5.4

- `scripts/analyse_campaign.py`: paired analysis of a finished campaign against MARS and against the nominal method on every metric column, with medians and counts (relative differences are unreliable where a baseline is near zero), plus the paper's campaign figures.
- Note from the first campaign: four seeds (disc_brake_nw64 tasks 13 and 17, dtlz5 tasks 17 and 18) died with `OSError: Read-only file system`, a cluster-side fault; `python scripts/find_incomplete.py --format sbatch` resubmits exactly those.

## v2.5.3 (ablations: noise coupling, direction law, scalarisation, union rule)

- `PSHI_NOISE_COUPLING = independent | common`: the common-shock model draws
  one perturbation per scenario shared by every design (acquisition side).
  The evaluation always records both models: `ehvr_realized_{mean,cvar}` under
  independent draws and `ehvr_realized_{mean,cvar}_common` under the shared
  draw, so a collection is scored under both from one run.
- `PSHI_DIRECTION_LAW = sphere | simplex_sobol | dirichlet`: the identity is
  exact only for the sphere; the simplex laws are the ParEGO/MARS weight laws.
- `PSHI_SCALARIZATION = hypervolume | chebyshev`: degree M with the identity,
  or the degree-one Chebyshev directional improvement (no `c_M`).
- `pshi_union`: the union rule of the MVaR yardstick as an acquisition (risk
  per design and per direction, then the maximum), for the union-versus-joint
  ablation. `PSHI_DIRECTIONS = 1` is the one-direction ablation.
- `scripts/make_ablation_configs.py` writes one config per (problem, variant)
  on the main campaign's shared initial designs; `scripts/ablation_report.py`
  pairs each variant against the main campaign's `pshi_jcvar` by seed.
- Scalarisation kernels moved to `prmobo.hv.scalarization` (shared by the
  acquisitions and the evaluation, one quantile convention: the lower
  alpha-quantile is the (floor((1-alpha)n)+1)-th smallest). Metric failures
  now warn instead of silently producing NaN.
- Gate: a third smoke config exercises every ablation switch at once.

## v2.5.2 (risk-last PSHI-J; the MARS yardstick as a metric)

- `pshi_jcvar`, `pshi_jvar`: the risk is taken LAST, over builds, of the
  realised-front hypervolume (the identity applied per build). These target
  the realisable measure J of the paper exactly; `pshi_cvar`/`pshi_mvar` take
  the risk per direction (Q). Same cost.
- Evaluation records `ehvr_union_mvar_hv`: the hypervolume of the union of
  per-design MVaR sets, the yardstick of Daulton et al. (2022), exact for
  M = 2 (sorted-sample boundary construction) and by the radial identity
  otherwise. Together with `ehvr_joint_mvar_hv`, `ehvr_realized_var`,
  `ehvr_realized_cvar` and `ehvr_realized_mean`, every final collection is now
  scored on the old yardstick and on the new measures side by side.
- The gate checks the new columns and the ordering U <= Q on every smoke run.
- `scripts/make_pshi_configs.py` lists the J forms first; the stage-2 add-on
  path (`scripts/stage2_addon.sh`) runs only the methods missing from an
  archive and re-scores every archived run with the new metrics.

## v2.5.1

- `pshi_mvar`: the joint, realisable MVaR form of PSHI (alpha-quantile per direction of the best realised scalarised value; targets the hypervolume of the MVaR set of the realised front exactly).
- Evaluation records `ehvr_realized_var` (VaR of the realised-front HV) and `ehvr_joint_mvar_hv` (hypervolume of the realised front's MVaR set, via the radial identity, `EVAL_MVAR_DIRECTIONS`=256); both in trajectories and final_summary.
- Smoke configs, gate and the stage-2 generator include `pshi_mvar`. To add it to a running campaign: `python scripts/make_pshi_configs.py` regenerates the configs with it; already-finished methods are skipped on resubmission.

## v2.5.0 (PSHI in the BoTorch framework; gated smoke run)

- `prmobo.acquisitions.pshi`: `pshi_e` and `pshi_cvar`, the path-wise
  scalarised hypervolume improvement on GP sample paths (hypervolume
  scalarisation of Zhang & Golovin 2020; exact positive part; common random
  numbers per iteration). Reuses the verified path model and perturbation
  helpers of `path_ehvi`. Config keys `PSHI_SAMPLES` (256), `PSHI_DIRECTIONS` (64).
- `tests/test_pshi.py`: the scalarisation identity and the gain kernel against
  exact hypervolume; `tests/test_acq_smoke.py` now builds and calls `pshi_e`
  and `pshi_cvar` alongside the real BoTorch `MARS`.
- `configs/smoke_pshi_{toy,gmm2}.json`, `scripts/gate_pshi.sh`,
  `slurm/gate_pshi.slurm`: the gated smoke run. `scripts/make_pshi_configs.py`
  generates the stage-2 configs (every canonical problem) once the gate passes.

## v2.4.0 (path-wise acquisition on GP sample paths; pilot)

Adds the redesigned acquisition described in `docs/method_revision_notes.md`
and `docs/section_path_acquisition.tex`, without changing any existing
method or metric.

- New `prmobo.acquisitions.path_ehvi`: `path_ehvi` (mean), `path_cvar_hvi`
  (lower-tail CVaR increment at ALPHA), `path_ts` (single sample path),
  `path_ehvi_hard` (no smoothing). Plain surrogate; perturbations applied
  inside the acquisition, one per (sample path, design); qLogNEHVI-style
  smoothing; common random numbers across candidates and greedy steps.
- New config keys `PATH_ACQ_SAMPLES`, `PATH_ACQ_SMOOTH`, `PATH_ACQ_TAU`,
  `PATH_ACQ_LOG`, `EVAL_REALIZED_RISK`, `EVAL_REALIZED_DRAWS`.
- New evaluation `realized_front_risk`: direct mean and CVaR of the
  realised-front hypervolume from exact outcomes, recorded per iteration as
  `ehvr_realized_mean` / `ehvr_realized_cvar` (trajectories.csv) and as
  `final_*` / `auc_*` columns (final_summary.csv). `recompute_metrics.py`
  adds them to existing archives. (`EVAL_RISK_NEUTRAL` was computed but
  never recorded in v2.2.1.)
- Pilot: `configs/pilot_{dtlz4,dtlz7,zdt2,toy,gmm2_noise4x,constr}.json`
  (20 seeds x 50 iterations x 8 methods), `scripts/submit_pilot.sh`,
  `scripts/pilot_report.py`. Status, merge and resubmission tools cover
  `pilot_*` configs.
- Tests: `tests/test_path_ehvi.py` (paired HVI exactness, smoothing limit,
  plateau gradient, CVaR tail, cell padding).
- Diagnostics: `scripts/diagnose_rep_ehvi.py` separates the criterion /
  estimator / optimiser hypotheses on one short trajectory per seed at
  laptop-scale settings (oracle one-step gains, estimator fidelity,
  optimiser gap, variance decomposition over S x R budgets, inner-solve
  sensitivity). See `docs/diagnostics.md`.

## v2.3.0 (v2.2.1 campaign recovery)

Three faults spoiled the v2.2.1 campaign. This release fixes all three, adds a
staged gate so none of them can recur silently, and adds the tooling to salvage
the existing results rather than recompute them.

### Fixed: reference points that nothing can dominate

`scripts/regen_configs.py` copied `problem.ref_point` straight from BoTorch.
For several problems that value is an upstream placeholder -- `BNH` and `SRN`
ship `[0, 0]`, which under the negation used here cannot be dominated by any
non-negative objective, so the hypervolume is identically zero by construction.
`OSY`, `WeldedBeam` and `DH1`-`DH4` carry values calibrated for the noise-free
problem that are not reached once input noise is applied over 50 iterations.
Around 5,600 runs completed correctly and reported a flat zero for every
method and every seed.

- New `prmobo.reference_points`: deterministic derivation of an attainable
  reference point from a seeded probe of the *perturbed* outcome cloud, cached
  to `output/shared_initial_conditions/reference_points.json`.
- New config keys `REFERENCE_POINT_MODE` (`config` | `auto` | `validate`),
  `REFERENCE_POINT_CHECK`, `REFERENCE_POINT_STRICT`, `REF_PROBE_DESIGNS`,
  `REF_PROBE_NOISE`, `REF_PROBE_MARGIN`, `REF_PROBE_SEED`.
- Sixteen configurations across nine problem families switched to `auto`;
  every other canonical config switched to `validate`.
- The attainability check runs in **every** mode and raises rather than
  returning well-formatted zeros. The resolved value and its provenance are
  recorded in `resolved_config.json` and `metric_health.json`.
- `regen_configs.py` no longer inherits the placeholder values.

### Fixed: the Sobol dimension cap

`SobolQMCNormalSampler` is limited to `q * o <= 21201`. The surrogate's
`InputPerturbation` transform expands `n_baseline` designs into
`n_baseline * N_W_MODEL` posterior points, so
`canonical_welded_beam_soft_q4` crossed the cap at `q * o = 21312` around
iteration 26 and lost all 50 seeds to the same exception.

- New `prmobo.utils.samplers.DimensionSafeNormalSampler`, a *subclass* of
  `SobolQMCNormalSampler` overriding only `_construct_base_samples`: below
  the cap it is bit-for-bit the parent; above it, seeded IID normal base
  samples of the same shape. Subclassing (not wrapping) keeps it compatible
  with the cached-Cholesky protocol the qNEHVI baselines rely on
  (`deepcopy`, `_update_base_samples`, `base_samples`, `isinstance`).
- All four acquisition modules rewired onto it.

### Fixed: unbounded peak memory and no memory request

2,390 of 4,125 array tasks were OOM-killed, nearly all inside `rep_ehvi` --
which is why so many configurations finished with a full set of seeds but only
the first three of eleven methods.

- Evidence, read from the 1,461 `rep_ehvi` run-state files the killed tasks
  left behind: at `N_W_MODEL = 32` the method died as early as iteration 1-13
  on `bc`, `car_side_impact` and `bc_q4` and by iteration 7-38 on `toy`,
  `gmm2`, `penicillin` and `vehicle_safety`; the `*_soft` and `nw96` families
  died at 44-49; `bc_nw8` and `bc_nw16` survived roughly ten times longer
  than `bc`. Memory accumulates across iterations and scales steeply with the
  perturbation-set size.
- `slurm/array_seed_cpu.slurm`: four cores by default (~32 GB on this
  partition) instead of two with no memory request at all;
  `MALLOC_ARENA_MAX=2`; `--requeue` and `--open-mode=append`; start/finish
  timestamps and attempt counter in the log.
- New `src/prmobo/utils/memory_tiers.py`: one table of cores per family
  (6 for `_q4`/`_q8`/`nw64`, 8 for `nw96`/`nw128`, 4 otherwise), mirrored by
  `scripts/submit_one_config.sh` and checked by a test. `PRMOBO_CORES`
  overrides it per submission.
- Per-iteration peak RSS recorded in every run record
  (`peak_rss_trajectory`), persisted across resumes, and printed at intervals
  and after every method.
- New `HVI_MAX_ELEMENTS`: `batched_hvi_against_cells` chunks over cells above
  the cap. The sum is separable, so results are bit-identical. At the sizes
  this benchmark reaches the broadcast is far below the cap; it is a safety
  net, not the fix.
- New `OPT_INIT_BATCH_LIMIT` decouples the `optimize_acqf` warm-start batch
  from `OPT_BATCH_LIMIT`. BoTorch reads `init_batch_limit` with
  `batch_limit` as the fallback, so the two were already equal; the knob
  defaults to 0 ("same") and exists for tuning only.

### Fixed: cross-configuration contamination on merge

`merge_seeds.py` matched seed directories with `output/<stem>_s*`, and
`canonical_bc_s*` also matches `canonical_bc_soft_s3` -- "soft" begins with an
"s". Seven archives absorbed 354 rows belonging to a different problem with a
different method list and a different constraint protocol.

- Strict digits-only matching in `merge_seeds.py` and `status.sh`.
- The merge now also drops any row whose method is not in the configuration
  being merged, so one re-merge repairs archives built by the old code.

### Added: staged validation gate

- `scripts/run_pipeline.sh` runs six checks of increasing cost, checkpointing
  each, and stops at the first failure with a specific diagnosis. It locates
  the conda environment itself.
- `scripts/stress_probe.py` builds every acquisition on a design set the size a
  real run *ends* with, reproducing the Sobol cap and any single oversized
  allocation in seconds, against the family's memory tier.
- `scripts/memory_probe.py` runs the real loop (real `N_W_MODEL` and
  `MC_SAMPLES_ACQ`) for five iterations of the methods that were killed, fits
  the per-iteration RSS growth and projects it to the full horizon against
  the tier. This is the stage that addresses the early deaths.
- `scripts/smoke_run.py` runs 2 seeds x 3 iterations end to end and asserts the
  metric is live, finite, and shares iteration 0 across methods.
- `scripts/gate.py` aggregates the stages, prints recorded tracebacks on
  failure, and writes `output/_gate/GATE_PASSED.json` on success.
- `scripts/submit_all.sh` refuses to submit without that token
  (`PRMOBO_FORCE=1` overrides).
- `slurm/gate.slurm` runs the whole pipeline on a compute node at the real
  memory tier.

### Added: recovery tooling

- `scripts/recompute_metrics.py` replays stored design trajectories against a
  corrected reference point and rewrites every summary file. Because the EHVR
  of iteration *t* depends only on the first `n_initial + t * batch_size`
  designs and a fixed seed, the zero-metric runs are **re-measured, not
  re-optimised**.
- `scripts/calibrate_reference_points.py` audits and pre-caches every
  reference point.
- `scripts/find_incomplete.py` emits Slurm array ranges for the tasks that
  still owe work, reading checkpoints without torch and honouring two-level
  run seeds; against the v2.2.1 archive: 2,527 of 4,213 tasks across 61
  configurations. `scripts/resubmit_incomplete.sh` submits exactly those
  (`--yes` for non-interactive use) and also requires the gate token.
- `scripts/run_status_report.py` reports method coverage and metric health,
  not just seed-directory counts.
- `RECOVERY.md` documents the whole path.
- New tests: `tests/test_v230_regressions.py`, `tests/test_config_invariants.py`.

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

