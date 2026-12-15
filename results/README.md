# Per-seed result summaries

These archives hold the per-seed results behind every table and number of the paper's
experiments. Each one unpacks to `output/<configuration>/`, the layout of a run folder, and
`analysis/reproduce_paper_numbers.py` unpacks and combines them in the right order.

| archive | contents |
| --- | --- |
| `results_v298.zip` | the complete third campaign after the v2.9.8 re-score: `final_summary.csv` of 217 configurations (`pshi_*`: the 54 problems with every method, `abl_pshi_*`: the ablations, PSHI-τ and the common-shock form on every problem, `reg_*`: the controlled realizability test, `clamp_*` and `het_*`: the checks of the comparators' implementation), the same for the ten configurations of the n_w sweep with their 200 per-seed folders, and `rescore_check_v298.csv` of each of these 227 configurations |
| `results_factor.zip` | the shared-factor results: the 151 summaries that the tables read, with the factor yardstick installed by `scripts/build_rescored_results.py --factor-share 0.5 --replace-union --install`, together with their re-score checks, and 91 of the 92 configurations of PSHI-F and the moment forms (`pilot_factor_*`) |
| `results_factor_gmm4.zip` | `pilot_factor_mvscalar_gmm4`, the 92nd, complete with its last two seeds |
| `draws_v298.zip` | the final collections of eight problems scored again at 2,048 draws (`final_rescore_J2048.csv`), for the check of the yardstick's sampling error |

`results_factor.zip` and `results_factor_gmm4.zip` are unpacked over `results_v298.zip`, after
`scripts/install_union_v298.py` has put the union-MVaR column of every summary on the v2.9.8
evaluator. `analysis/README.md` explains why.

## The files

`final_summary.csv` has one row per method and seed, where `seed` is 1000 times the seed of the
shared initial design plus the seed of the run. The `final_*` columns are the values of the final
collection on each yardstick: `final_ehvr_realized_cvar` is the path-wise CVaR of the
realized-front hypervolume under independent draws, `_common` the same under a common shock,
`_factor` under the shared-factor model at share 0.5, and `final_ehvr_union_mvar_hv` the
union-MVaR hypervolume of Daulton et al. (2022). `docs/METHODS.md` lists them all. The time
columns are in seconds.

`rescore_check_v298.csv` has one row per run of a re-scored configuration. It records the run's
fingerprint, the evaluator's settings and version, the newly computed values (`new_*`) and the
values stored by the run (`stored_*`).

## Configurations

The configuration of each folder is `configs/<configuration>.json`. The ten configurations of the
n_w sweep (`pshi_bc_nw<n>` and `pshi_disc_brake_nw<n>`) are the exception. They come from the
second campaign, where an earlier version of `scripts/make_pshi_configs.py` made them from
`configs/canonical_bc_nw<n>.json` and `configs/canonical_disc_brake_nw<n>.json`. Their own files
are not in this release.

## Checksums

The archives were collected on the cluster between 29 October and 3 November 2026. They were
repacked for this release without the file-system owner fields of the originals. Every member
keeps its name, bytes and time stamp.

| archive | bytes | sha256 of this file | sha256 of the archive as collected |
| --- | ---: | --- | --- |
| `results_v298.zip` | 11,811,126 | `733591118741b2b8ba927c3fdac6115e16c8067d688f78c237cc42d30c34fc70` | `940bc739fd7a65167db93b0263b8418c48825abcf6c4a90b7c9ecced527819f1` |
| `results_factor.zip` | 11,777,315 | `0765bf084928d625c00c4f1958f5d5ee9b2190c4d42982b03515ffef0665449a` | `96da10be7357e871edb5fe0c4d5b66e946baa31b55479d66d703b18b949b94ec` |
| `results_factor_gmm4.zip` | 3,818 | `7440683b2e656fb09295a153c71c1575a857b3ac3f6c05b7997b63abfd0e5d35` | `bd987a07bdc2a12d72b623109a29d62b10318396e289ff4b84202d5b223e2ca4` |
| `draws_v298.zip` | 869,211 | `d0e86918f1265a65186ff2397de1ef98b11b9d2092cb662fc8b1cc45eaee61ac` | `4992e2e25d963b5fb82059d7b0dd0d031bc15dd4ea4449679b64261bb862a713` |

## Still to come

The per-seed summaries of the many-objective study will be added here when its runs are
complete, with the configurations of any seed that was run again.
