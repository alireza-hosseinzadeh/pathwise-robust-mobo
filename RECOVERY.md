# Recovering the v2.2.1 campaign

This package fixes the three faults that spoiled the previous run and adds the
tooling to salvage what that run produced. **Almost nothing needs to be
recomputed from scratch.** Read this before submitting anything.

> **v2.4 note.** The recovery steps below are unchanged. Before resubmitting the
> outstanding canonical work, consider running the pilot of the redesigned
> acquisition instead (`docs/method_revision_notes.md`,
> `bash scripts/submit_pilot.sh`): the two campaigns already answer the
> Rep-EHVI-vs-MARS question, and 13,000 further runs of the same code will
> reproduce that answer.

## Install over your existing run directory

The results are the valuable part; keep them where they are.

```bash
cd /net/scratch/$USER
unzip -q prmobo_csf3_package_v2_4_0.zip
cp -a prmobo_csf3_package_v2_2_1/output/. prmobo_csf3_package_v2_4_0/output/
cp -a prmobo_csf3_package_v2_2_1/slurm_logs/. prmobo_csf3_package_v2_4_0/slurm_logs/
cd prmobo_csf3_package_v2_4_0
```

The new package ships without `output/`, apart from the shared
initial-condition archives, precisely so that this copy is safe. Copying the
logs across is optional but lets `run_status_report.py` attribute failures.

## What survived, and why

| Artefact | Count | What it buys you |
| --- | --- | --- |
| `results_checkpoint.pkl` per config | 20,857 completed runs | Finished methods are skipped on resubmission |
| `runstate_*.pkl` | 1,722 part-finished runs | A killed method resumes from its last iteration, not from scratch |
| `X_final` inside each run record | every completed run | The metric can be recomputed offline, with no re-optimisation |

That last row is the important one. The EHVR of iteration *t* is a
deterministic function of the first `n_initial + t x batch_size` designs and a
seed fixed by the initial design. It does not depend on the surrogate or the
acquisition. So a run measured against a broken reference point does not need
to be re-optimised — only re-measured.

## The short version

```bash
bash scripts/run_pipeline.sh      # validate everything, cheaply, in order
```

It runs six checks with increasing cost, checkpointing each one, and stops at
the first failure with a specific diagnosis. Nothing expensive is submitted
until all six pass: `scripts/submit_all.sh` now refuses to run without the
token the gate writes. Then:

```bash
python scripts/recompute_metrics.py --all --only-degenerate   # repair the metric
python scripts/merge_seeds.py --all                           # clear contamination
bash scripts/resubmit_incomplete.sh                           # finish the rest
```

The rest of this file explains each step. Every `python scripts/...` command
assumes the `prmobo` conda environment is active (`module load
apps/binapps/anaconda3/2023.09 && source activate prmobo`); `run_pipeline.sh`
finds the environment on its own.

## The staged validation

The point of staging is that the cheap checks catch the expensive mistakes.
Every stage writes a checkpoint under `output/_gate/`, so re-running skips what
already passed.

| Stage | Cost | Catches |
| --- | --- | --- |
| 1. preflight | seconds | missing environment, unparseable configs |
| 2. reference-point audit | ~2 min | a metric that would be identically zero |
| 3. stress probe | 10–30 min | the Sobol cap and single large allocations, at full size |
| 4. memory growth | 1–3 h | memory that accumulates across iterations |
| 5. smoke runs | 20–40 min | broken wiring, non-finite or dead metrics |
| 6. repair dry run | ~1 min | archives that cannot be re-measured |

**Stages 3 and 4 exist because a short test run would not have caught what
happened.** Reading the iteration counter out of the 1,461 `rep_ehvi` run-state
files that OOM-killed tasks left behind gives two different pictures:

| Pattern | Configurations | `rep_ehvi` died at iteration |
| --- | --- | --- |
| early, `N_W_MODEL = 32` | `bc`, `car_side_impact`, `bc_q4` | 1–13 |
| early, `N_W_MODEL = 32` | `toy`, `gmm2`, `penicillin`, `vehicle_safety` | 7–38 |
| late | `bnh_soft`, `srn_soft`, `disc_brake_nw96` | 44–49 |
| late | `bc_nw8`, `bc_nw16` | 17–49 |

The same problem at `N_W_MODEL = 8` or `16` survives roughly ten times longer
than at `32`. So memory both accumulates across iterations *and* scales
steeply with the perturbation-set size — and a three-iteration smoke run at
reduced Monte Carlo resolution sees neither the accumulation nor the real rate.

Stage 3 (`stress_probe.py`) skips the trajectory: it fabricates a design set of
exactly the size a run *finishes* with, fits the surrogate, builds every
acquisition and does one forward pass and one optimisation. That reproduces the
largest posterior and the largest sampler dimension of the campaign in seconds,
and catches the Sobol cap and any single oversized allocation.

Stage 4 (`memory_probe.py`) runs the *real* loop — real `N_W_MODEL`, real
`MC_SAMPLES_ACQ` — for five iterations of `rep_ehvi` on one seed, using the
per-iteration peak-RSS trajectory the loop now records, fits a line through it,
and projects to the full horizon against the memory tier the family will run at.
If the projection exceeds the tier, the gate closes and says by how much, with
the per-iteration numbers attached. Only the methods that were actually killed
are probed by default.

Stage 5 then runs two seeds and three iterations end to end at reduced Monte
Carlo resolution, leaving `N_W_MODEL`, `BATCH_SIZE` and the method list alone.

**An honest caveat.** I could not profile the code on this side; the memory
fix is therefore a larger request (four to eight cores per task instead of two)
plus a gate that *measures* the real growth before anything large is
submitted. If stage 4 closes the gate on some family, that is the gate doing
its job: raise the tier for that family or reduce `N_W_MODEL`/`MC_SAMPLES_ACQ`,
and use the per-iteration RSS printout in the log to locate the retention with
`tracemalloc`.

Run it on a compute node at the real memory tier if you prefer:

```bash
sbatch slurm/gate.slurm
python scripts/gate.py --status
```

## The recovery, in order

### 1. Audit the reference points (2 minutes)

```bash
bash scripts/preflight.sh
```

Preflight now ends with a reference-point audit that reports, per
configuration, what fraction of a probe of the perturbed outcome cloud manages
to dominate the reference point. **Zero means the metric is dead**: EHVR is
identically zero for every method and every seed, which is what happened to
nine problem families last time. The audit exits non-zero if any configuration
is in that state, so it cannot be missed.

Run it alone if you prefer:

```bash
python scripts/calibrate_reference_points.py --write-cache
```

`--write-cache` precomputes the derived values into
`output/shared_initial_conditions/reference_points.json`, so array tasks don't
each spend a few seconds on the same derivation. It is only a speed-up — the
derivation is deterministic, so every task arrives at the identical number
with or without it.

### 2. Repair the metric on runs you already have (~1 hour, no cluster)

```bash
python scripts/recompute_metrics.py --all --only-degenerate --dry-run   # look first
python scripts/recompute_metrics.py --all --only-degenerate             # then do it
```

This replays each stored design trajectory against the corrected reference
point and rewrites the trajectory, summary, aggregate and statistics files.
Roughly 5,600 runs across `bnh`, `srn`, `osy`, `welded_beam`, `dh1`–`dh4` and
`gmm2_mul` go from a flat zero to a real number without a single Bayesian
optimisation iteration being repeated. The previous checkpoint is preserved as
`results_checkpoint.pkl.premetric`.

It is safe to run on healthy archives too (drop `--only-degenerate`); they will
simply be re-measured against the same reference point and come out unchanged.

### 3. Re-merge to clear the cross-configuration contamination (seconds)

```bash
python scripts/merge_seeds.py --all
```

`merge_seeds.py` matched seed directories with `output/<stem>_s*`, and
`canonical_bc_s*` also matches `canonical_bc_soft_s3` — "soft" begins with an
"s". Seven archives absorbed 354 rows belonging to a different problem with a
different method list and a different constraint protocol. The matcher now
requires digits after `_s`, and the merge additionally drops any row whose
method is not in the configuration being merged, so a single re-merge repairs
archives built by the old code.

### 4. Resubmit only what is genuinely missing

```bash
python scripts/find_incomplete.py          # see the list
bash scripts/resubmit_incomplete.sh        # submit it (--yes to skip the prompt)
```

This resubmits individual array task IDs rather than whole configurations.
Completed methods are skipped, part-finished methods resume mid-run. Against
the v2.2.1 archive it lists **2,527 of 4,213 seed tasks across 61
configurations**; the other 27 configurations owe nothing. It reads the
checkpoints without torch, so it works on a login node. Expect the resubmission
to be far cheaper than the original campaign even so — the missing work is
concentrated in `rep_ehvi` and the methods that followed it in the loop, and
1,722 of those runs resume from a saved iteration.

### 5. Check, then build the tables

```bash
python scripts/run_status_report.py --incomplete-only
python make_paper_tables.py
```

`run_status_report.py` answers the question `status.sh` never did: not "how
many seed directories exist" but "does this configuration have every method at
every seed, with a metric that is not identically zero". Last time, fifty-seed
archives holding three of eleven methods looked healthy by the old measure.

## What changed underneath

**Memory.** The array job requested no memory at all and two cores, on the
strength of an early-iteration RSS measurement. 2,390 of 4,125 tasks were
OOM-killed, nearly all inside `rep_ehvi`, and the run-state evidence above shows
memory both accumulating across iterations and scaling with `N_W_MODEL`. Now:
four cores by default (≈32 GB on this partition), six for the `_q4`/`_q8`/`nw64`
families and eight for `nw96`/`nw128` — one table in
`src/prmobo/utils/memory_tiers.py`, mirrored by `submit_one_config.sh` and
checked by a test — plus `MALLOC_ARENA_MAX=2`. Peak RSS is recorded after every
iteration and printed at intervals, so a killed job leaves evidence, and the
gate's memory probe projects the real growth before submission. In code,
`HVI_MAX_ELEMENTS` chunks the hypervolume broadcast (a safety net — at these
sizes it is not the driver), and `OPT_INIT_BATCH_LIMIT` decouples the
`optimize_acqf` warm-start batch from `OPT_BATCH_LIMIT` (BoTorch already ties
them; the knob defaults to "same" and is there for tuning, not as a fix).

**The Sobol cap.** `SobolQMCNormalSampler` is limited to `q*o <= 21201`.
`canonical_welded_beam_soft_q4` crossed it at `q*o = 21312` around iteration 26
and lost all fifty seeds to the same exception. Samplers now fall back to IID
normal base samples above the cap, deciding once per acquisition from the
posterior shape so the choice stays deterministic and reproducible.

**The reference point.** `regen_configs.py` copied `problem.ref_point` from
BoTorch. For several problems that value is an upstream placeholder — `BNH` and
`SRN` ship `[0, 0]`, which under the negation used here cannot be dominated by
any non-negative objective. Those configurations now derive their reference
point from a deterministic probe of the perturbed outcome cloud, and *every*
configuration is checked for attainability at build time regardless of mode. A
reference point that would make the metric identically zero now raises instead
of producing well-formatted nothing.

## If you would rather not use derived reference points

`REFERENCE_POINT_MODE: "auto"` is a methodological choice and it is disclosed
in every `resolved_config.json`. If you prefer fixed published constants, run
the audit, take the `suggested_reference_point` it prints for each degenerate
configuration, paste those into `REFERENCE_POINT`, and set the mode back to
`"validate"`. The numbers will be identical — `"auto"` just removes the manual
step and the opportunity to mistype one.
