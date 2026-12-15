# Diagnosing Rep-EHVI on a personal computer

`scripts/diagnose_rep_ehvi.py` separates the three hypotheses for why
Rep-EHVI trails MARS -- criterion, estimator, optimiser -- on one short
trajectory per seed, at settings that run on a laptop CPU.

## Install (once)

```bash
unzip prmobo_csf3_package_v2_4_0.zip && cd prmobo_csf3_package_v2_4_0
python -m venv .venv && source .venv/bin/activate       # Windows: .venv\Scripts\activate
pip install --upgrade pip
pip install torch --index-url https://download.pytorch.org/whl/cpu   # CPU wheel
pip install -r requirements.txt
python -m pytest tests -q                                # torch tests now run too
```

Nothing needs a GPU. The shared initial designs ship with the package under
`output/shared_initial_conditions/`.

## Run

```bash
# the paper's canonical illustration; ~10 min at the reduced defaults
python scripts/diagnose_rep_ehvi.py --problem toy

# the two other places worth looking
python scripts/diagnose_rep_ehvi.py --problem gmm2_noise4x           # highest noise; worst-case NEHVI wins there
python scripts/diagnose_rep_ehvi.py --problem dtlz4 --optimizer lbfgs # d = 6: the optimiser can be at fault

# closer to campaign budgets (slow; run overnight)
python scripts/diagnose_rep_ehvi.py --problem toy --full --iterations 15 --seeds 3
```

Results go to `output/diag_<problem>/` (`seed_*.json`, `summary.json`) and a
summary with a plain-language interpretation is printed.

## What it computes, and how to read it

Every iteration fits the surrogate on the current data and then, on that
**same state**:

| Quantity | Reads as |
| --- | --- |
| `*_true_gain` | true one-step EHVR gain of the pick of Rep-EHVI, MARS (and Path-EHVI), from exact outcomes |
| `oracle_best_gain` | best true gain over a fixed Sobol candidate set: the greedy oracle |
| `rep_gain_lt_mars_frac` | fraction of states where Rep-EHVI's pick gained less than MARS's. **> 0.6: Rep-EHVI fails at its own one-step objective, so the criterion is not the culprit.** < 0.4 with a worse final outcome: the criterion is myopic |
| `*_fidelity_spearman` | rank correlation between the acquisition and the true gain over the candidate set. **Low for Rep-EHVI = estimator hypothesis** |
| `rep_optimiser_gap_rel` | how much a plain candidate set beat the optimiser's maximiser. **> 5% often = optimiser hypothesis.** On d <= 2 with `--optimizer auto` the path is already a refined grid, so a gap there would be surprising |
| `contour_18_vs_200_*` | acquisition values at 18 fixed inner steps vs a converged solve, same seed. A few percent RMS difference means the IFT gradient is taken at an unconverged fixed point |
| variance table | Rep-EHVI rebuilt under 4 seeds at four (posterior samples S x paths R) budgets: ranking stability, signal-to-noise of candidate differences, fidelity, seconds. Shows whether paths or posterior samples buy more per second |

Two caveats. Budgets are reduced (`--full` restores campaign-scale
`MC_SAMPLES_ACQ`, `PATH_SAMPLES_ACQ`, `N_W_MODEL`), so absolute fidelity is
lower than in the campaign -- compare methods *relative* to each other. And
the trajectory is advanced with Rep-EHVI's picks, so the states are the ones
Rep-EHVI actually visits.
