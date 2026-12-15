# pathwise-robust-mobo

Code, run configurations, per-seed results and analysis scripts for the paper

> **Probabilistic Robust Multi-Objective Bayesian Optimization via Path-wise Risk Measures of the Realized Front**
> Alireza Hosseinzadeh, Mauricio A. Álvarez and Richard Allmendinger, The University of Manchester.

The package is called `prmobo`. It implements the PSHI family of acquisition functions (PSHI-J is
the main method), the comparators of the paper, the benchmark problems with input noise, and the
evaluation of every final collection on the path-wise risk measures and on the union-MVaR
hypervolume. This release is version 2.11.2.

## What is in the repository

| folder or file | contents |
| --- | --- |
| `src/prmobo/` | the package: acquisitions, surrogates, problems, hypervolume and the benchmark loop |
| `configs/` | the configurations of the runs: those of the paper's third campaign (`pshi_*`, `abl_pshi_*`, `clamp_*`, `het_*`, `reg_*`, `pilot_factor_*`), those of the many-objective study, and the base configurations they are made from (842 files). `results/README.md` names the ten from an earlier campaign that are not here |
| `output/shared_initial_conditions/` | the shared initial designs of every problem, so that all methods start from the same evaluated designs |
| `results/` | the per-seed result summaries of the paper's runs, as four archives (see `results/README.md`) |
| `analysis/` | the scripts that compute every table and quoted number of the experiments from those summaries |
| `figure_code/` | the script that draws the figures of the paper and the supplement, with its data |
| `scripts/` | running, merging, re-scoring and reporting, and the generators of the configurations |
| `slurm/` | the job scripts used on the CSF3 cluster of the University of Manchester |
| `tests/` | the test suite of the package |
| `prototype_numpy/` | the NumPy prototype used for the clairvoyant diagnostics of the supplement |
| `docs/METHODS.md` | every method name, switch, noise law and evaluation column |
| `README_PSHI.md`, `README_CSF3.md`, `RUN_COMMANDS.txt` | how the campaigns of the paper were run on the cluster |
| `README_MANY.md`, `RUN_COMMANDS_MANY.txt`, `many_lists/`, `many_manifest.json` | the many-objective study |
| `CHANGELOG.md` | the history of the package, including every defect found and how the affected runs were repeated |

## Installation

Python 3.10 or later. The campaigns ran on Python 3.11 with torch 2.8.0, BoTorch 0.18.1,
GPyTorch 1.15.2 and linear_operator 0.6.1, and the many-objective study also uses moocore 0.3.2.

```bash
python -m venv .venv
source .venv/bin/activate            # on Windows: .venv\Scripts\activate
pip install torch==2.8.0 -r requirements.txt
pip install -e .
```

On Linux, the torch wheel on PyPI includes the CUDA libraries. Nothing in this package needs a GPU,
so the CPU build from PyTorch's own package index is a smaller alternative.

## Quick check

```bash
python -m pytest tests -q
python scripts/run_benchmark.py configs/smoke_pshi_toy.json
```

The second command runs 25 methods for 2 seeds and 3 iterations on the one-dimensional ToyRobust
problem, through the same loop as the campaigns.

## Reproducing the tables and numbers of the paper

The analysis needs only numpy, pandas and scipy, and no torch. From the repository root:

```bash
python analysis/reproduce_paper_numbers.py --work ../pshi_tables
```

The script unpacks the archives of `results/` into the given folder, puts every summary on one
evaluator of the union-MVaR yardstick, adds the shared-factor results, and runs the analysis
scripts. It writes the rows of every results table of the paper and the supplement as LaTeX, and
`text_numbers.json`, which holds every number that the text quotes. The run takes a few minutes.
With the LaTeX sources of the manuscript, `--paper paper_pshi.tex --supplement supplement_pshi.tex`
also checks every quoted number against these outputs. The individual steps and scripts are
described in `analysis/README.md`.

## Figures

```bash
python figure_code/make_paper_figures.py
```

This draws the nine data figures of the paper and the supplement into `figs/`. It reads
`figure_code/data/`. Two of those files, `problem_method_means.csv` and `text_numbers.json`, are
outputs of the analysis above. The other files come from `scripts/realizability_audit.py`,
`scripts/direction_law_experiment.py` and `prototype_numpy/commutation_example.py`, and from the
iteration records of the diagnostic runs shown in Figures S3 and S6.

## Running the experiments

A configuration file names the problem, its noise law, the methods, the number of seeds and
iterations, and the evaluation settings. A run executes every method of the configuration from the
same initial designs, seed by seed:

```bash
python scripts/run_benchmark.py configs/pshi_gmm2.json --set N_SEEDS=1
```

`--set KEY=VALUE` overrides any field of the configuration. The campaigns ran on a Slurm cluster
with one array task per seed (`scripts/submit_one_config.sh`, `slurm/array_seed_cpu.slurm`), a
merge job per configuration (`scripts/merge_seeds.py`), and a re-score of the final collections
(`scripts/build_rescored_results.py`). `README_PSHI.md`, `README_CSF3.md` and `RUN_COMMANDS.txt`
give the full sequence, including the checks that ran before each campaign. The job scripts in
`slurm/` load the modules of CSF3, so their first lines need changing on another cluster.

The configurations of the third campaign were generated by `scripts/make_pshi_configs.py`,
`make_ablation_configs.py`, `make_capped_configs.py`, `make_regime_configs.py`,
`make_v297_checks.py` and `make_factor_pilot_configs.py`. The ones used are in `configs/`.

## The many-objective study

The supplement describes a study on problems with five to ten objectives (`README_MANY.md`). It
runs on CSF3 with the code of this release. Its 388 configurations are in `configs/` and listed by
family in `many_lists/`, and its initial designs are in `output/shared_initial_conditions/`. Its
per-seed summaries will be added to `results/` when the runs are complete.

## Versions

The paper's main experiments ran with prmobo 2.9.8. Versions 2.10.0 and 2.11.0 added the
many-objective problems and settings. Each of these settings is off by default, and the test
suite checks that the hypervolume path and the default qNEHVI of the paper's configurations are
unchanged bit for bit. Version 2.11.2 is the code that runs the many-objective study: 2.11.1 plus
two fixes that change no computed number (`CHANGELOG.md`).

## License and citation

The code is released under the MIT license (`LICENSE`). If you use it, please cite the paper.
`CITATION.cff` holds the citation, and GitHub shows it under "Cite this repository".

```bibtex
@article{hosseinzadeh2026pathwise,
  title   = {Probabilistic Robust Multi-Objective Bayesian Optimization via Path-wise Risk Measures of the Realized Front},
  author  = {Hosseinzadeh, Alireza and {\'A}lvarez, Mauricio A. and Allmendinger, Richard},
  journal = {European Journal of Operational Research},
  note    = {Under review},
  year    = {2026}
}
```

## Acknowledgments

The authors gratefully acknowledge funding from UK Research and Innovation (UKRI) through the
Economic and Social Research Council (ESRC), under the ESRC Centre for Doctoral Training in Data
Analytics and Society, grant reference ES/P000401/1. The authors also thank Biopharm Services Ltd.
