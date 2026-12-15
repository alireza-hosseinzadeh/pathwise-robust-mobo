# Analysis scripts of the paper

The scripts that turn the per-seed result summaries (`<results>/pshi_<name>/final_summary.csv`,
`<results>/abl_pshi_<variant>_<name>/final_summary.csv`, written by `scripts/merge_seeds.py`)
into every table and number of the experiments section of the manuscript and of the online supplement.
They need only numpy, pandas and scipy.

`reproduce_paper_numbers.py --work <empty folder>` runs all of them on the archives in `results/`, in
the order described below, and writes their outputs to `<work>/out`. With `--paper` and `--supplement`
(the manuscript's LaTeX sources) it also runs `verify_stage3_text.py`. `many_campaign/many_campaign_facts.py`
writes the facts of the supplement's section on the many-objective study from `many_campaign/data/`.

| script | what it writes |
| --- | --- |
| `stage3_tables.py --results <dir> --out <dir>` | every table of the third campaign (rank tables, regime split, per-problem values, every method against PSHI-J, ablations, noise sweep, the common-shock form, and the shared-factor form PSHI-F when `pilot_factor_*` folders are present: the factor-yardstick column of the rank tables, the PSHI-F rows inserted as a 41st method, Table S-f-suite, Table S-factor-pilot, the rules R1 to R4 and the coupling order) as LaTeX rows, and `text_numbers.json`, every number quoted in the text (the PSHI-F numbers under its key `factor`) |
| `report_now_v298.py --complete --results <dir> --checks <dir> --out <dir>` | the numbers `stage3_tables.py` does not compute: the published and corrected forms of the add-on against their variants and against MARS, the common-shock form against every comparator by regime block, the clamp verdicts, the settings check and the size of the re-score (`text_numbers_now.json` and LaTeX rows) |
| `premium_vs_rival.py --results <dir> --out <dir>` | the common-shock form against the common-shock EHVI as a function of the problem's risk premium (Discussion) |
| `verify_stage3_text.py --numbers text_numbers.json --now text_numbers_now.json --means problem_method_means.csv --premium premium_vs_rival.json --draws-tex draws_check.tex --results <dir> --paper paper_pshi.tex --supplement supplement_pshi.tex [--factor-json factor_verdicts.json]` | checks every number quoted in the paper's experiments, discussion, conclusion and abstract and in the supplement's results prose against the script outputs (94 checks; with `--factor-json` it also checks that `report_factor_pilot.py` and `stage3_tables.py` agree on the verdicts of the PSHI-F rules); exits with the number of failures |
| `problem_method_means.py --results <dir> [--all-methods]` | per-problem means of every method on every yardstick (the data file of Figures 2 and S6) |
| `pairwise_holm.py --results <dir>` | every method against MARS with the Holm adjustment (Table S8) |
| `analyze_regimes.py --means problem_method_means.csv` | ranks and paired counts by realizability regime |
| `risk_premium.py --results <dir>` | the risk premium of the final collections (Theorem 8.6) |
| `nw_sweep.py --results <campaign-2 dir>` | the n_w sweep of the second campaign (Table S16) |
| `analyse_second_campaign.py <results> <out>` | the tables of the second campaign (ten methods), kept for the record |
| `verify_text_numbers.py --results <dir>` | the second campaign's text numbers, kept for the record |

The reports of the add-on experiments live in `scripts/`: `report_regime_controlled.py`
(the `reg_*` configurations), `report_capped.py` (PSHI-tau), `report_draws_check.py`
(the yardstick at 2,048 realizations), `report_common_suite.py` (the common-shock
form on the whole suite) and `report_factor_pilot.py` (the shared-factor form: the rules R1 to R3 on the
eight ablation problems and R4 on the suite, with `--json` the verdicts for `verify_stage3_text.py`).
The results directory for the PSHI-F edition of the tables holds the campaign's folders with the factor
column installed by `build_rescored_results.py --factor-share 0.5 --replace-union --install` (every other
column is reproduced to within 3e-16 relative) together with the `pilot_factor_*` folders.

Definitions shared by all of them: two-sided Wilcoxon signed-rank test per problem, paired
by seed; Holm step-down over the problems of one comparison on one yardstick; relative
difference 100 (mean A - mean B) / |mean B|, median over problems; ranks among the methods
present on a problem, averaged over the problems where not every method scores zero;
Friedman test; Nemenyi critical difference q sqrt(k(k+1)/(6n)) with q = 3.164 (k = 10) and, for
larger k, the studentized range with large df divided by sqrt(2) (3.89 for k = 40).

Before any of them runs on the complete results of 31 October 2026, `scripts/install_union_v298.py
--results <dir>` puts the union-MVaR column of every summary on the v2.9.8 evaluator (the re-score
kept the archive's union values for the runs that were not repeated, which mixed two estimators of
that score; see the script and the CHANGELOG). The scripts `build_now_v298.py` and `affected_v298.py`
served the interim version of 28 October 2026 and are kept for the record.
