# The many-objective study (prmobo 2.11.1)

The paper's experiments on problems with five to ten objectives: the same methods, the same protocol (20 seeds, 50 iterations, one design per iteration, the realized-front yardsticks) and every experiment family the paper runs. The commands, in order, are in `RUN_COMMANDS_MANY.txt`. This file says what runs and why.

Run it in a folder of its own on CSF3, next to the paper's campaign folder. Nothing in the paper's folder changes, and the status scripts there keep counting only the paper's configurations. The scripts put their own `src/` first on the path, so both folders can use the same Python. The only new dependency is moocore. "The Python the jobs use" below says which Python that is and how to install moocore for it.

**2.11.0 replaces 2.10.0.** It adds 18 problems (up to ten objectives) and changes two things for every configuration: the radial yardsticks are computed on rescaled outcomes, and RE6-3-1 runs on the unit scale (both explained below). So runs of 2.10.0 and 2.11.0 can't be mixed. If any 2.10.0 runs were started, stop them and start again from this package.

**2.11.1 changes no numerical code.** It changes how the job scripts choose their Python, when a probe task counts as started, and this documentation. Runs of 2.11.0 and 2.11.1 can be mixed, and a 2.11.0 folder can be updated in place (`unzip -o`).

## The problems

| stem | M | d | C | noise rank | what it adds | source |
|---|---|---|---|---|---|---|
| `dtlz1_m5`, `dtlz1_m8` | 5, 8 | 9, 12 | 0 | r = d >= M | linear front, many local fronts | Deb et al. (2005), BoTorch |
| `dtlz2_m5`, `dtlz2_m8`, `dtlz2_m10` | 5, 8, 10 | 9, 12, 14 | 0 | r = d >= M | concave front, the workhorse | Deb et al. (2005), BoTorch |
| `dtlz3_m5`, `dtlz3_m8` | 5, 8 | 9, 12 | 0 | r = d >= M | concave and multimodal | Deb et al. (2005), BoTorch |
| `dtlz4c_m5`, `dtlz4c_m8` | 5, 8 | 9, 12 | 0 | r = d >= M | strongly biased density on the front | Deb et al. (2005), the source's form |
| `dtlz5_m5`, `dtlz5_m8` | 5, 8 | 9, 12 | 0 | r = d >= M | built to have a degenerate front | Deb et al. (2005), BoTorch |
| `dtlz7_m5`, `dtlz7_m8` | 5, 8 | 9, 12 | 0 | r = d >= M | disconnected front, 16 and 128 regions | Deb et al. (2005), BoTorch |
| `c2dtlz2_m5`, `c2dtlz2_m8` | 5, 8 | 9, 12 | 1 | r = d >= M | feasible only near the corners and the center | Jain and Deb (2014), the source's form |
| `polygon_m5`, `polygon_m8`, `polygon_m10` | 5, 8, 10 | 2 | 0 | r = 2 < M - 1 | noise of rank 2 at every M | MaF8 of Cheng et al. (2017) |
| `re61n` | 6 | 3 | 0 | r = 3 < M - 1 | real-world (water resource planning), unit scale | RE6-3-1 of Tanabe and Ishibuchi (2020) |
| `re91n` (new) | 9 | 7 | 0 | r = 7 < M - 1 | real-world (car cab design), unit scale | RE9-7-1 of Tanabe and Ishibuchi (2020), after Deb and Jain (2014) |
| `invdtlz1_m5`, `invdtlz1_m10` (new) | 5, 10 | 9, 14 | 0 | r = d >= M | inverted simplex front | Jain and Deb (2014), pymoo's InvertedDTLZ1 |
| `cvxdtlz2_m5`, `cvxdtlz2_m10` (new) | 5, 10 | 9, 14 | 0 | r = d >= M | convex front | Deb and Jain (2014), pymoo's ConvexDTLZ2 |
| `sdtlz2_m5`, `sdtlz2_m10` (new) | 5, 10 | 9, 14 | 0 | r = d >= M | badly scaled objectives, ranges 1 to 2^(M-1) | Deb and Jain (2014), the factor of Jiang et al. (2026) |
| `wfg1_m5` ... `wfg9_m5` (new) | 5 | 8 | 0 | r = d >= M | the WFG suite (below) | Huband et al. (2006), pymoo's WFG |

`dtlz2_m10` and `polygon_m10` are new in 2.11.0 as well. In all, 35 main problems. The noise rank r is the dimension of the input noise, d for the full-dimensional Gaussian noise of the study. The paper's realizability theorems say that almost no MVaR threshold is the outcome of any draw when r < M - 1 (Theorem support), and the same for almost every risk level when r = M - 1 (Theorem generic). Its audit finds the thresholds attainable when r >= M.

### Why these

The DTLZ family is in the paper at M = 2 and 3, so the same functions at M = 5, 8 and 10 show the trend in M. BoTorch's DTLZ4 never applies its exponent (it is DTLZ2) and BoTorch's C2-DTLZ2 has other radii than the source, so the study uses the source's forms under new names (`dtlz4c`, `c2dtlz2_mM`), checked against pymoo. The paper's own `dtlz4`, `dtlz4_m3` and `c2dtlz2` keep BoTorch's definitions.

The problems added in 2.11.0 are there for the paper's hypotheses:

- **The realizability regime, r against M - 1.** The paper notes that its r < M result rests on three low-dimensional functions. Here five configurations of three more functions have r < M - 1: the polygon at M = 5, 8 and 10 (r = 2), RE6-3-1 (r = 3, M = 6) and the car cab design RE9-7-1 (r = 7, M = 9). The car cab is one rank below M - 1 = 8, closer to the case r = M - 1 of Theorem generic than any other problem of the study. DTLZ2 at M = 10 is its full-rank counterpart at the largest M, and the controlled regime test now runs there too, at every rank from 1 to 9.
- **The coupling and the tail risk.** Every configuration is scored under independent draws, the common shock and the shared factor at share 0.5, by the path-wise CVaR and the union yardstick, as before. Nothing problem-specific is needed for these.
- **How general the results are.** The inverted, convex and scaled forms of DTLZ1 and DTLZ2 are the classic many-objective variants of Deb and Jain (2014) and Jain and Deb (2014). Jiang, Huang and Li (2026) use exactly these, at M = 5 and 10, in their many-objective Bayesian optimization study, together with DTLZ1, DTLZ2, car side impact and car cab design. The WFG suite adds what DTLZ lacks: bias, non-separable and deceptive parameters, mixed and disconnected fronts, and objectives scaled by 2m.

The WFG problems run with k = M - 1 = 4 position and l = 4 distance parameters (d = 8), on z_i in [0, 2i]:

| problem | what its transformations do | front |
|---|---|---|
| WFG1 | linear shift and flat bias of the distance parameters, polynomial bias (power 0.02) of all, weighted sums | convex, mixed last objective |
| WFG2 | linear shift, then non-separable pairs of distance parameters | convex, disconnected last objective |
| WFG3 | as WFG2 | linear, built to be degenerate |
| WFG4 | multimodal shift of every parameter (30 hills) | concave |
| WFG5 | deceptive shift of every parameter | concave |
| WFG6 | linear shift, non-separable reduction of the groups | concave |
| WFG7 | position parameters biased by the ones after them, linear shift | concave |
| WFG8 | distance parameters biased by the ones before them, linear shift | concave |
| WFG9 | biased by the later parameters, deceptive position and multimodal distance parameters, non-separable reduction | concave |

The torch port is checked against pymoo's WFG at M = 5, 8 and 10 to 1e-10, at random points, at the corners and on a lattice through the kinks, and pymoo's Pareto sets lie on the known fronts.

The car cab design is the car side impact model of the paper's CarSideImpact, with every response as an objective: the weight and eight side-impact responses (the abdomen load, three viscous criteria, the mean rib deflection, the pubic force and the two velocities), each divided by its limit and floored at zero, exactly as in Tanabe and Ishibuchi's reference code. That code also draws four stochastic parameters at every evaluation: two material properties, N(0.345, 0.006^2) and N(0.192, 0.006^2), and the barrier's height and hitting position, both N(0, 10^2). The study fixes them at their means, so the problem is deterministic and the input noise is the only noise, as for every other problem. On the domain none of the nine objectives reaches its floor of zero, and the Jacobian has rank 7 everywhere a test looked.

### Noise, risk level and reference points

The inputs are perturbed by Gaussian noise with a standard deviation of 5% of each range, the paper's rule for the BoTorch problems (0.1 i for WFG's z_i in [0, 2i], and the paper's CarSideImpact values for the car cab, whose seven inputs are the same). The risk level is 0.9.

The reference points are the paper's family values extended to M coordinates (400, 1.4, 10,000, 10 and 1.1 for DTLZ1, 2, 3, 5 and C2-DTLZ2, negated), checked at run time. DTLZ4 in the source's form has DTLZ2's front, so it takes DTLZ2's value (1.4), and the two problems differ only in the bias. The DTLZ variants take their family's value: 400 for inverted DTLZ1 (dominated by 96 to 98% of the probe's outcomes at M = 5 and 10), 1.4 for convex DTLZ2 (43 to 47%), and 1.4 times 2^(i-1) for scaled DTLZ2 (78 to 84%). DTLZ2's 1.4 at M = 10 is dominated by 84%. WFG takes the usual value of its suite, 2m + 1 for objective m. DTLZ7's family value (15) is dominated by no outcome of the probe at five or eight objectives, so DTLZ7, the polygon and the two RE problems derive theirs from the problem (the paper's rule for the values that cannot be attained).

## Raw scales and the direction average

The hypervolume identity behind PSHI and behind the union-MVaR and joint-MVaR yardsticks holds on any scale. Its Monte Carlo estimate does not behave the same on every scale. With directions uniform on the sphere, the estimate is a mean of terms set by the objective with the smallest extent above the reference point, and when the extents differ a lot, almost all of the hypervolume comes from a few rare directions. A finite set of directions then misses it, and the estimate is noisy or far too low. The table measures this on one collection of 56 Sobol designs per problem, at the study's reference points: the relative error of one estimate over 30 sets of directions, on the raw outcomes and after rescaling each objective by the collection's largest value above the reference point. `scripts/radial_scale_check.py` prints these rows for any configuration file (it imports torch, so run it as a job).

| problem | M | extent ratio | raw, 64 directions (PSHI) | raw, 256 (the paper's evaluation) | rescaled, 256 |
|---|---|---|---|---|---|
| VehicleSafety (paper) | 3 | 922 | 4,200% | 1,050% (mean +157%) | 2.3% |
| CarSideImpact (paper) | 4 | 31 | 162% (mean +17%) | 53% (mean -11%) | 3.1% |
| Penicillin (paper) | 3 | 10 | 28% | 14% | 2.4% |
| DTLZ2 (paper) | 3 | 1.0 | 5.7% | 2.4% | 2.4% |
| DTLZ2 | 5 | 1.0 | 8.6% | 3.6% | 3.6% |
| DTLZ7 | 5 | 38 | 9% (mean -86%) | 21% (mean -79%) | 2.9% |
| scaled DTLZ2 | 5 | 16 | 63% | 42% | 3.6% |
| WFG1 | 5 | 18 | 64% (mean +10%) | 24% | 5.4% |
| RE6-3-1, unit scale | 6 | 1.3 | 9.3% | 5.8% | 5.3% |
| car cab, unit scale | 9 | 1.4 | 28% | 12% | 9.3% |
| DTLZ2 | 10 | 1.0 | 21% | 11% | 11% |
| polygon | 10 | 1.1 | 11% | 6.6% | 6.6% |

The extent ratio is the largest over the smallest extent of the collection above the reference point. The percentages are relative standard deviations of one estimate, with the mean error in brackets where it is above 10%. Where the extents are similar, rescaling changes nothing. Where they are not, the raw estimate is noisy (scaled DTLZ2, WFG1) or wrong by a factor (DTLZ7, whose last objective spans far more than the others), and rescaling repairs it. These are Sobol collections, not the final collections of a run, so they show the size of the effect and not its exact value in the campaign.

Three things follow from this in 2.11.0:

1. **The evaluation** computes the two radial yardsticks on the rescaled outcomes and multiplies back (`EVAL_MVAR_NORMALIZE = True`). The rescaled sets map onto the raw ones, so the quantity is the same and only its Monte Carlo error is smaller. A test checks that scaled DTLZ2 then gets exactly 2^10 times DTLZ2's values from the same draws, and that the raw estimate does not. The path-wise CVaR yardsticks are exact hypervolumes and don't change.
2. **The RE problems** run on the unit scale: each objective is mapped to [0, 1] by its smallest and largest value on the domain (`re61n`, `re91n`). Tanabe and Ishibuchi also normalize every objective of their suite before computing a hypervolume, by the ideal and nadir points of their approximated fronts. Those points can't be used here, because their reference code of RE9-7-1 draws its four stochastic parameters. The ranges of the raw objectives differ by a factor of about 12,000 on RE6-3-1 (from 1.3 x 10^3 to 1.6 x 10^7) and 150 on RE9-7-1. The map is increasing and affine, so the Pareto set, the derived reference point and every hypervolume (up to a constant) are unchanged. What changes is what a method that scalarizes the raw outcomes sees. `re61` and `re91` still give the raw forms.
3. **PSHI** is the paper's method and keeps the paper's raw scale in the main field. A new family, `norm`, runs PSHI-J with `PSHI_NORMALIZE = True` on every problem: the direction average on outcomes rescaled by the incumbent's extent above the reference point, fixed within an iteration. Every PSHI target scales by the same constant under this rescaling, so it is the same method with a smaller Monte Carlo error, and the comparison with the main field says how much of PSHI's result on a badly scaled problem is estimator noise.

The same holds for the paper's own raw-unit problems with three and four objectives. The first three rows of the table are the paper's VehicleSafety, CarSideImpact and Penicillin at the paper's reference points: there the union-MVaR yardstick of the paper (256 raw directions) and PSHI's acquisition (64 raw directions) are much noisier than on DTLZ2.

## What runs

`python scripts/make_many_configs.py` writes 388 configurations, with the paper's prefixes, so every tool of the package reads them as it reads the paper's:

| family | configs | what | methods |
|---|---|---|---|
| main | 35 | `pshi_<p>`: the field on every problem | 40 (fewer after the probe) |
| variants | 7 | `pshi_dtlz2_m5_<v>`: noise 2x and 4x, alpha 0.7 and 0.8, correlated (AR(1), the paper's gmm2_corr at d = 2), heteroscedastic, multiplicative | the field (`--variant-methods ten` for the paper's ten) |
| soft | 2 | `pshi_c2dtlz2_m<M>_soft`: feasibility weighting | the 16 that support it |
| nw | 5 | `pshi_dtlz2_m5_nw<k>`, k = 8, 16, 64, 96, 128 | MARS, expectation and worst-case NEHVI |
| ablation | 84 | `abl_pshi_<v>_<p>`: L1, cheb, simplex, dirichlet, simplex_iw, and L256 on 14 problems | PSHI-J |
| common | 44 | `abl_pshi_common_<p>`: PSHI-J_cs on every main, variant and soft problem | PSHI-J |
| norm | 35 | `abl_pshi_norm_<p>` (new): PSHI-J on rescaled outcomes, on every main problem | PSHI-J |
| capped | 42 | `abl_pshi_capped[_q,_m2]_<p>`: PSHI-tau, 14 problems | PSHI-tau |
| factor | 114 | `pilot_factor_<v>_<p>`: all six variants on 14 problems, f050 on the other 30 | PSHI-F and the moment forms |
| regime | 20 | `reg_dtlz2_m5_r1..4`, `reg_dtlz2_m8_r1..7`, `reg_dtlz2_m10_r1..9`: the controlled realizability test | the paper's ten |
| clamp | 0 (optional) | `--families ...,clamp`: the v2.9.7 clamp check on the 14 problems | 8 |

The fourteen ablation problems are the eight of 2.10.0 (`dtlz2_m5`, `dtlz2_m8`, `dtlz4c_m5`, `dtlz7_m5`, `polygon_m5`, `polygon_m8`, `re61n` and `c2dtlz2_m5`, the counterpart of the paper's eight) and six new ones: the car cab and the polygon at ten objectives (r < M - 1), DTLZ2 at ten (whether 64 directions still suffice, the L256 question), and the inverted, convex and scaled fronts at five, where the direction law and the degree of the scalarization should matter most. The draw check at 2,048 realizations runs on the ablation problems with up to eight objectives (eleven of them): at nine and ten one exact hypervolume of a spread front takes 0.5 to 4 s, so 2,048 per collection would take days. The realizability audit runs on the regime arms and on the problems with d < M.

The order of `main.txt` is the order to run in: the 17 problems of 2.10.0, then the car cab, the polygon and DTLZ2 at ten objectives, then the front shapes and the scale test, then WFG.

### Where the main configs differ from the paper's stage configs

`tests/test_many.py` builds the paper's `pshi_dtlz2_m3` with `make_pshi_configs.py` and checks that `pshi_dtlz2_m5` differs in these keys and no others:

- `NEHVI_PARTITION_ALPHA = "botorch"`. Every qNEHVI form (nominal, expectation, worst case, independent VaR, the RMOBO-IU forms and the shared-draw moment forms) uses BoTorch's default box decomposition for M objectives: exact up to four, as in the paper, 1e-3 at five and 1e-2 from six. That is how BoTorch recommends running EHVI with many objectives, and the exact decomposition grows too fast beyond four. ERGO-II keeps its own setting (`ERGO2_EHVI_ALPHA = 1e-3`, on 2M outcomes).
- `EVAL_FACTOR_SHARE = 0.5`. The shared-factor yardstick is scored during the run for every method. The paper added it afterwards by re-scoring.
- `EVAL_MVAR_DIRECTIONS = 2048` (the paper: 256). On a 56-point DTLZ2 front one radial estimate has a relative standard deviation of about 3% with 256 directions at M = 3 and 4, 4% at M = 5 and 8% at M = 8. With 2048 it's about 1.5% at M = 5 and 3% at M = 8 and 10.
- `EVAL_MVAR_NORMALIZE = True` (new; the paper: raw outcomes). Above.
- `METHOD_OVERRIDES`. The RMOBO-IU variant runs with the perturbed copies clamped to the box (the clamp rule of 27 October was met, so its clamped runs are the ones the paper reports), and under a law that scales with the design (the heteroscedastic and multiplicative variants) the realized-front forms draw each design's noise independently (the het rule).
- The field is the paper's list without `mvar_nehvi` (dropped beyond two objectives in the paper too) and without `expectation_nehvi_1path` and `mvar_nehvi_1path`, which their `_crn` forms replace in every table of the paper.

### NEHVI with more than eight objectives

Two things in BoTorch 0.18.1 stop every NEHVI form at nine and ten objectives, and `acquisitions/nehvi_guards.py` deals with both. Each acts only where BoTorch would otherwise fail, so nothing changes up to eight objectives or for any box decomposition that has cells.

- BoTorch speeds up log-EHVI with a C++ kernel (used whenever it compiles) that handles at most eight objectives. With more it stops with "subset_size or m too large" instead of falling back to its own pure-Python path, which computes the same quantity. The guard switches the kernel off for calls with more than eight objectives. A test checks at nine and ten that the guarded value is the Python path's and that the unguarded call raises. ERGO-II, with 2M outcomes, already took that path from M = 5 on in 2.10.0.
- From six objectives on, BoTorch's default box decomposition is approximate (alpha = 1e-2). It splits a cell that overlaps the front only while the cell holds more than that fraction of the volume, and it drops the overlapping cells it stops splitting. At ten objectives a cell rarely gets free of the front first, so a posterior sample of a front of a few dozen points can be left with no cell at all. Its improvement then counts as zero, and when no sample has a cell qLogNEHVI fails ("amax(): Expected reduction dim -1 to have non-zero size"). The local probe hit exactly this on DTLZ2 at M = 10. The guard repeats such a decomposition with alpha divided by ten, down to 1e-6. On that DTLZ2 case every sample got its cells at 1e-3 (386 cells at most), and scoring eight candidates took 6 s.

### The compute rule

As in the paper, a method runs on a problem only if one acquisition step at the final design size (56 designs) finishes within 30 minutes on four cores, within the memory of the tier the configuration runs at. `scripts/probe_many.py` runs that check with one (config, method) pair per Slurm task, so a method that runs out of memory takes nothing else with it. `make_many_configs.py --probe` then removes what it rules out from every configuration that derives from that problem, prints the list and keeps it in `many_manifest.json`. A method whose cost is another's (the scalar and tail moment forms and the shared-draw moment NEHVI, and PSHI-J on rescaled outcomes) shares its verdict.

## The Python the jobs use

On CSF3 the jobs use the Python of the anaconda module (`apps/binapps/anaconda3/2023.09`, Python 3.11.5). It finds torch 2.8.0, BoTorch 0.18.1, GPyTorch 1.15.2 and linear_operator 0.6.1 in the user site, `~/.local/lib/python3.11/site-packages`, and numpy 1.24.3, scipy 1.11.1 and pandas 2.0.3 in the module itself. No conda environment is activated. This is the Python every CSF3 campaign of the paper has run on.

That was found on 23 November 2026, and it was not what the job scripts said. Up to 2.11.0 they ran `source activate prmobo`. A job inherits the environment of the shell that submits it. With the environment `prmobo` active in that shell, conda took the job's activation for a re-activation and left the module's Python first on the path. The environment `prmobo` itself (Python 3.12) holds neither torch nor BoTorch. So the jobs worked only when they were submitted from a shell with `prmobo` active, and a package installed into that environment never reached them.

Since 2.11.1 every job script sources `slurm/python_env.sh` right after the module is loaded. By default it activates nothing, so the job gets the module's Python whatever the submitting shell has active. It prints the Python it uses at the top of the job's log, and it stops the job with exit code 3 when that Python lacks torch, BoTorch, GPyTorch or moocore.

To install a package for that Python, call pip through it, with `--user`:

```bash
PY=/opt/apps/apps/binapps/anaconda3/2023.09/bin/python
$PY -m pip install --user --dry-run "moocore>=0.1.4" | tail -1    # look first: it must not name numpy, scipy or torch
$PY -m pip install --user "moocore>=0.1.4"
```

A plain `pip install` in a shell with `prmobo` active goes into that environment and does not reach the jobs. To run the jobs in a conda environment that does hold the packages, export `PRMOBO_ENV=<name>` in the shell before submitting. `python_env.sh` then clears the inherited conda state and activates that environment.

The login-node steps (`make_many_configs.py`, `probe_many.py --list` and `--collect`, `campaign_status.py`) read JSON only and run on any Python 3.9 or later.

The seed and merge jobs also check that the package of this folder imports (`src/`). Up to 2.11.0 that check was answered by whatever copy of prmobo was installed for the Python, on CSF3 an old editable install from another scratch folder.

## Compute

The probe on CSF3 is the measurement that counts. As a first look, here is one acquisition step at the final design size (56 designs), measured on a 2-core, 7 GB test machine. A CSF3 seed task gets 4 cores and 32 GB.

| method | M = 5 (DTLZ2) | M = 8 (DTLZ2) | M = 9 (car cab) | M = 10 (DTLZ2) | M = 10 (polygon, d = 2) |
|---|---|---|---|---|---|
| PSHI-J | 28 s | 65 s | 71 s | 74 s | 6.4 min |
| PSHI, union form | 48 s | | 27 s | 106 s | 83 s |
| nominal qNEHVI | 42 s | 23 s | 93 s | 142 s (after the guard) | not done after 4 min (stopped there) |
| MARS | 9 s | did not fit in 7 GB | | | |
| multi-weight MARS | 49 s | | | | |
| expectation NEHVI | 72 s | did not fit in 7 GB | | | |
| worst-case NEHVI | 5.2 min | did not fit in 7 GB | | | |
| independent-VaR NEHVI | 3.6 min | | | | |
| shared-draw moment NEHVI | | did not fit in 7 GB | | | |
| sParEGO | | 4.5 s | 3.3 s | 9.9 s | 3.0 s |
| MVaR single path | | 11 s | 5.3 s | 10 s | 12 s |
| ERGO-II (2M outcomes, pure-Python path) | 5.0 min | | | | |
| path-wise EHVI | not done after 9 min (stopped there) | | | | |

On WFG4 at five objectives PSHI-J took 33 s and nominal qNEHVI 43 s, and on convex DTLZ2 at ten PSHI-J took 65 s.

Every method that ran to the end finished well inside the 30 minutes. Two were stopped before they finished. The nominal qNEHVI on the ten-objective polygon goes through the grid optimizer (two inputs), and each of its many grid points costs a ten-objective box decomposition per posterior sample, so the probe may rule it out there. The path-wise EHVI at M = 5 was already over the budget at M = 4 in the paper (CarSideImpact), so it may well be ruled out too. At M = 8 the input-perturbation surrogate samples a joint posterior over 56 x 32 perturbed designs and 8 outputs, a covariance of dimension 14,336 and 1.6 GB per copy. The test machine couldn't hold it, the 32 GB tier probably can, and the probe will say; at ten objectives the same covariance has dimension 17,920. The nominal qNEHVI is faster at M = 8 than at M = 5 because its box decomposition is coarser there (1e-2 against 1e-3). PSHI-J is slowest on the ten-objective polygon because its two inputs send it to the grid optimizer of the package (a grid with refinement for d <= 2).

A seed task runs its methods one after the other, so a seed of the main field (up to 40 methods) costs the sum. Every iteration also scores the collection: about 5 s for the realized-front yardsticks at M = 5 and 7 s at M = 8, and 10 s at M = 9 and 18 s at M = 10 on spread fronts, plus the radial and legacy terms (about 22, 31, 43 and 86 s for the whole evaluation, uncached). Expect one to two days on four cores per seed of the field at M = 5, several at M = 8, and up to a week at M = 10, so submit the whole-field lists (main and variants) with `PRMOBO_TIME=7-0`. A task that runs out of time loses nothing: resubmitted, it resumes from its last finished iteration. The single-method families (ablations, PSHI-J_cs, PSHI-J on rescaled outcomes, PSHI-tau, PSHI-F) take hours per seed. In all the study is 7,760 seed tasks: 700 main, 140 variants, 40 soft, 100 n_w sweep, 1,680 ablation, 880 PSHI-J_cs, 700 rescaled PSHI-J, 840 PSHI-tau, 2,280 factor and 400 regime. The main field on the 2.10.0 problems is still the place to start. The car cab, the polygon and DTLZ2 at ten objectives come next, because they carry the realizability question to the largest M.

## Reading the results

`scripts/report_many.py --results <dir> --manifest many_manifest.json --out many_report` reads every family and writes CSV tables: seed means and average ranks of the field per yardstick, PSHI-J against every method (Wilcoxon per problem, Holm across problems, as in `stage3_tables.py`), PSHI-J_cs and PSHI-J on rescaled outcomes against PSHI-J and the field, every ablation, PSHI-tau and PSHI-F variant against PSHI-J, the regime test by noise rank, and the n_w sweep. `problems.csv` gives each problem's regime (r < M or r >= M, the split of the paper's tables) and the case of the theorems (r < M - 1, r = M - 1 or r >= M). The paper's own read-out scripts (`report_capped.py`, `report_common_suite.py`, `report_factor_pilot.py`, ...) were written around the paper's problem names, so use them with care here.

## What changed in the package

In 2.10.0, new: `src/prmobo/problems_many.py`, `scripts/make_many_configs.py`, `scripts/probe_many.py`, `scripts/submit_probe_many.sh`, `scripts/prepare_many.py`, `scripts/submit_many.sh`, `scripts/report_many.py`, `slurm/probe_many.slurm`, `tests/test_many.py`, this file and `RUN_COMMANDS_MANY.txt`. Changed, inert for the paper: `problems.py` (the new names resolve first), `hv/hypervolume.py` (moocore from five objectives on, BoTorch's value bit for bit up to four), the `NEHVI_PARTITION_ALPHA` key, and ERGO-II on BoTorch's Python path with more than eight outcomes.

In 2.11.0, all inert for the paper's configurations:

- `src/prmobo/problems_many.py`: WFG1 to WFG9 (a port of pymoo's), inverted DTLZ1, convex and scaled DTLZ2, RE9-7-1, and the unit-scale forms `re61n` and `re91n`.
- `src/prmobo/acquisitions/nehvi_guards.py` (new), imported by `acquisitions/__init__.py`: NEHVI with more than eight objectives (the fused kernel and the empty box decomposition). Where BoTorch does not fail, nothing changes.
- `src/prmobo/config.py`, `benchmark/evaluation.py`: `EVAL_MVAR_NORMALIZE` (default False, the paper's evaluation).
- `src/prmobo/config.py`, `acquisitions/pshi.py`: `PSHI_NORMALIZE` (default False, the paper's method).
- `scripts/make_many_configs.py`: the 18 problems, the `norm` family, the regime test at ten objectives, the fourteen ablation problems, the draw check up to eight objectives, and the noise regime of every problem in `many_manifest.json`.
- `scripts/probe_many.py`: `--list --pending` lists only the pairs without a verdict, and `--collect` keeps every verdict on disk.
- `scripts/report_many.py`: `norm.csv` and the case of the theorems in `problems.csv`.
- `scripts/radial_scale_check.py` (new): the raw and rescaled error of the radial estimate on any configuration.
- `tests/test_many.py`: 67 tests (38 before).
- `pyproject.toml`, `src/prmobo/__init__.py` (version 2.11.0), `CHANGELOG.md`.

In 2.11.1, no numerical code:

- `slurm/python_env.sh` (new), sourced by all thirteen job scripts in place of `source activate`: the jobs choose their Python on purpose ("The Python the jobs use" above).
- `slurm/array_seed_cpu.slurm`, `merge_config.slurm`, `one_config_gpu.slurm`, `bound_validation_cpu.slurm`: the start-up check imports the package of this folder (`src/`).
- `scripts/probe_many.py`: the start marker of a probe task is written after its imports, so a job on a Python without the packages reads as NOT RUN and never as KILLED.
- `scripts/bootstrap_env.sh`: stops if the environment it activated is not the one `python` runs in.
- `src/prmobo/problems_many.py`, this file: the ranges of the raw RE objectives are stated as they are (a factor of about 12,000 on RE6-3-1, not seven orders of magnitude).
- `tests/test_many.py`: 69 tests.

## References

Cheng, R., Li, M., Tian, Y., Zhang, X., Yang, S., Jin, Y., Yao, X. (2017). A benchmark test suite for evolutionary many-objective optimization. Complex & Intelligent Systems 3(1), 67-81.
Deb, K., Jain, H. (2014). An evolutionary many-objective optimization algorithm using reference-point-based nondominated sorting approach, Part I: Solving problems with box constraints. IEEE Transactions on Evolutionary Computation 18(4), 577-601.
Deb, K., Thiele, L., Laumanns, M., Zitzler, E. (2005). Scalable test problems for evolutionary multiobjective optimization. In Evolutionary Multiobjective Optimization, Springer, 105-145.
Huband, S., Hingston, P., Barone, L., While, L. (2006). A review of multiobjective test problems and a scalable test problem toolkit. IEEE Transactions on Evolutionary Computation 10(5), 477-506.
Ishibuchi, H., Hitotsuyanagi, Y., Tsukamoto, N., Nojima, Y. (2010). Many-objective test problems to visually examine the behavior of multiobjective evolution in a decision space. PPSN XI, LNCS 6239, 91-100.
Jain, H., Deb, K. (2014). An evolutionary many-objective optimization algorithm using reference-point based nondominated sorting approach, Part II: Handling constraints and extending to an adaptive approach. IEEE Transactions on Evolutionary Computation 18(4), 602-622.
Jiang, C., Huang, J., Li, M. (2026). Do we really need to approach the entire Pareto front in many-objective Bayesian optimisation? arXiv:2604.09417.
Tanabe, R., Ishibuchi, H. (2020). An easy-to-use real-world multi-objective optimization problem suite. Applied Soft Computing 89, 106078.
