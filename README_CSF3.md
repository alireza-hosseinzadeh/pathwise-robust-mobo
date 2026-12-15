> **v2.9.6 (October 2026): the stage-3 campaign, the three post-campaign experiments, the common-shock form on the whole suite (PSHI-J_cs) and its theory checks, and ERGO-II proper.**
>
> The campaign folder on CSF3 is kept current with overlays (`unzip -o` of an
> overlay zip into the folder; nothing in `output/` is touched, and resuming is
> by method name, so finished runs are never recomputed). This full package is
> the same tree for a fresh install: unzip it, `bash scripts/bootstrap_env.sh`,
> then `sbatch slurm/gate_pshi.slurm` before anything is submitted. The
> generated configurations are included (`configs/pshi_*.json`, `abl_pshi_*.json`,
> `reg_*.json`); the generators write them again, identically:
> `make_pshi_configs.py --seeds 20 --iterations 50` (54), `make_ablation_configs.py`
> (48), `make_regime_configs.py` (5), `make_capped_configs.py` (8),
> `make_ablation_configs.py --all-problems --variants common` (54, v2.9.4; the
> paper's analysis scripts are in `analysis/`).
>
> What v2.9.3 changes for the running campaign: the exact `mvar_nehvi` is dropped
> everywhere (it exceeded the 32 GB of a four-core task before its first
> iteration on every two-objective problem: 125 tasks, and it blocked every
> method listed after it), and `sparego` is dropped from the nine
> feasibility-weighted `_soft` configurations (the registry rejects it there; 180
> failed method runs). Regenerating the configs and resubmitting therefore
> re-runs nothing and goes on to the methods that were blocked.
>
> Day to day: `python scripts/campaign_status.py --stage --ablations --regime --capped --common`
> prints one line per configuration and the resubmission and merge commands
> still owed; exit code 0 means complete and merged. The last section of
> `README_PSHI.md` has the commands for the three new experiments (the
> controlled realizability test, PSHI-tau, the yardstick draw check) and the
> realizability audit. Older notes below describe earlier versions and still
> hold for the mechanics (arrays, merges, memory tiers).

> **v2.4.0 — read `RECOVERY.md` first, then `docs/method_revision_notes.md`.**
>
> v2.4 adds the path-wise acquisition on GP sample paths (`path_ehvi`,
> `path_cvar_hvi`, `path_ts`), the realised-front risk metrics, and a six-problem
> pilot (`bash scripts/submit_pilot.sh`). Everything below about v2.3.0 still applies.
>
> This release fixes the three faults that spoiled the v2.2.1 campaign
> (unattainable reference points, the Sobol dimension cap, and unbounded peak
> memory with no memory request), plus a merge bug that mixed seven pairs of
> configurations together. It also adds a six-stage validation gate, including
> a probe that measures real per-iteration memory growth:
> `scripts/submit_all.sh` will not submit until `bash scripts/run_pipeline.sh`
> has passed. Your existing results stay usable — most of the damaged runs are
> re-measured offline rather than recomputed.

# prmobo on CSF3 — canonical 50-seed × 30-iteration experiments

Everything needed to run the canonical experimental design on CSF3 (Slurm).
Design: **one Slurm-array task = one seed of one config**, on CPU. A dependent
merge job combines the per-seed outputs into one archive and regenerates all
statistics. `make_paper_tables.py` then emits the paper's LaTeX tables.

## Why CPU arrays and not the GPU partition

Your earlier `gpuA` runs were slow for a structural reason, not a bug: this
pipeline is *sequential* Bayesian optimisation on GPs with ~30–40 training
points and 4–5 Monte-Carlo samples. Tensors that small cannot amortise CUDA
kernel-launch latency, so one A100 iteration is typically **slower** than two
AMD "Genoa" CPU cores — and a single GPU job runs the 50 seeds one after
another for days. Here, 50 one-seed CPU tasks run **simultaneously** on the
12,432-core `multicore` partition; a whole 50-seed config finishes in roughly
the wall-time of its single slowest seed (≈1–2 h for the heaviest configs).

## Quick start

```bash
# 1) one-time environment (login node; needs internet)
bash scripts/bootstrap_env.sh
bash scripts/preflight.sh          # must print all PASS before submitting

# 2) smoke test (pilot-tier zdt1: 5 seeds x 10 iterations, ~10 min total)
bash scripts/submit_one_config.sh configs/paper_zdt1.json

# 3) the real thing — everything, or one config at a time (see RUN_COMMANDS.txt)
bash scripts/submit_all.sh all     # or: (bases only) / variants
bash scripts/status.sh          # progress; squeue --me for the queue view

# 4) after all merge jobs finish
python make_paper_tables.py     # LaTeX fragments -> paper_gen/
```

Each `submit_one_config.sh` call queues **two** jobs: the seed array
(`seed_<cfg>`, tasks 0..N−1, default throttle 25 concurrent) and a dependent
`merge_<cfg>` job (`-d afterany`) that runs automatically when the array
finishes — no babysitting needed.

## What's in the box

| Path | Purpose |
| --- | --- |
| `configs/canonical_*.json` | The canonical design: **50 seeds × 50 iterations** (25×2×50 two-level), full-quality method parameters. 30 base problems (7 robust_mobo families + the complete BoTorch multi-objective catalogue) + 24 robust_mobo `experiment_v1` variants + 2 ablations + two-level = 57 configs. |
| `configs/paper_zdt1.json` | Pilot-tier config for smoke tests. |
| `slurm/array_seed_cpu.slurm` | Main jobscript: per-seed CPU task (`-p multicore -n 2`). |
| `slurm/merge_config.slurm` | Dependent merge + statistics job (`-p serial`). |
| `slurm/one_config_gpu.slurm` | Optional whole-config GPU job (fixed; not recommended — header explains). |
| `scripts/submit_one_config.sh` | Array + merge submission with per-config wall-times. |
| `scripts/submit_all.sh` / `status.sh` | Batch submission / progress table. |
| `scripts/merge_seeds.py` | Combine `output/<cfg>_s*` (+ any monolithic archive) → `output/<cfg>/`, regenerate all stats. Seconds; tolerates missing seeds. |
| `scripts/bootstrap_env.sh` | Conda env `prmobo` with CPU torch. |
| `slurm/bound_validation_cpu.slurm` | Submodular-bound validation (paper supplement): BV-1/2/3 protocol; NumPy backend needs no torch, `prmobo` backend reuses the exact benchmark problems. |
| `scripts/run_bound_validation.py`, `src/prmobo/theory/` | The v2.1.0 theory module (exact hypervolume, curvature, GP information-gain budget) and its CLI; `tests/test_theory_bound.py` covers it. |
| `output/shared_initial_conditions/*.pt` | **Pre-generated initial designs for seeds 0–49, all problems** — array tasks never write these, so no cache races, and comparisons are exactly paired. |
| `make_paper_tables.py` | Paper tables from `output/canonical_*` → `paper_gen/`. |
| `src/`, `tests/`, `pyproject.toml` | The `prmobo` package (18 methods, 11 problems) + test suite (`pytest -q`). |

## Resource choices (and how to change them)

* Partition: `multicore` (AMD Genoa, 8 GB/core, 7-day max). Each task takes
  2 cores (`-n 2`, the partition minimum) with `OMP_NUM_THREADS=2`; measured
  RSS is <1 GB, so default memory is ample.
* Wall-times set per config family by `submit_one_config.sh` — 1 day for
  toy/gmm2/components/two-level tasks, 8–12 h for the rest. Generous: most
  seeds finish in well under 2 h; short limits mainly help scheduling.
* Throttle: `%25` concurrent tasks per array by default —
  `bash scripts/submit_one_config.sh <cfg> 50` to raise it. Total footprint
  at defaults ≈ a few hundred cores, modest for this cluster.
* Prefer Intel 1-core tasks instead? Edit `slurm/array_seed_cpu.slurm` to
  `-p serial` / `-n 1` (that pool is 1,400 shared cores, so keep throttles low).

## If something fails

* A few array tasks died (node failure, time-out): find the missing seeds with
  `bash scripts/status.sh`, then resubmit only those task IDs —
  `sbatch -a 17,23,41 -t 1-0 slurm/array_seed_cpu.slurm configs/canonical_toy.json`
  — and rerun the merge: `sbatch slurm/merge_config.slurm canonical_toy`
  (or just `python scripts/merge_seeds.py canonical_toy` on the login node —
  it's light). Everything is checkpointed per method × seed; reruns skip
  completed work.
* Merge is safe to run at ANY time on partial results — the paper tables
  honestly reflect whatever n has completed.

## After the runs

`python make_paper_tables.py` writes `paper_gen/*.tex` (summary, final-HV,
AUC, per-method blocks, ablations, bias–variance, run-config) — drop the
`paper_gen` directory next to the manuscript as `gen/` and recompile.
`python scripts/analyze_results.py output/canonical_toy` renders the
trajectory/forest figures for any archive.
