#!/usr/bin/env python3
"""Is the campaign finished? One line per configuration, then the commands that remain.

For every configuration stem given (or every family selected with the flags)
the script reports: seeds with every method done (from the per-seed and the
merged checkpoints, the same rule as ``find_incomplete.py``), whether the
merged archive ``output/<stem>/`` exists, how many (seed, method) runs it
holds against the ``N_SEEDS x methods`` expected, how many rows
``final_summary.csv`` has, and whether the merge is STALE (a per-seed
checkpoint is newer than the merged archive, i.e. the merge job of a
resubmission did not run or ran too early).  The verdict at the end is the
list of commands still to run: resubmissions (only missing work is re-run;
finished methods are skipped and interrupted ones resume) and merges.

    python scripts/campaign_status.py --stage --ablations             # the stage-3 and ablation families
    python scripts/campaign_status.py --stage --ablations --regime --capped --common
    python scripts/campaign_status.py --stage --common --clamp --het          # v2.9.7
    python scripts/campaign_status.py pshi_gmm2 abl_pshi_L1_bc         # named stems
    python scripts/campaign_status.py --stage --quiet                  # only the verdict

Exit code 0 when everything listed is complete and merged, 1 otherwise, so it
can gate the collection step: ``python scripts/campaign_status.py --stage --ablations && zip ...``.
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import find_incomplete as fi  # noqa: E402  (same rule for "done" as the resubmission tool)


def family(patterns):
    out = []
    for pat in patterns:
        out += [Path(p).stem for p in glob.glob(str(ROOT / "configs" / pat))]
    return sorted(set(out))


def status(stem: str) -> dict:
    cfg = json.loads((ROOT / "configs" / f"{stem}.json").read_text())
    methods = list(cfg.get("METHODS") or [])
    n_seeds = int(cfg.get("N_INIT_SEEDS") or cfg.get("N_SEEDS") or 0)
    n_run = int(cfg.get("N_RUN_SEEDS") or 1) if cfg.get("N_INIT_SEEDS") is not None else 1
    expected = n_seeds * n_run * len(methods)
    missing, target, _ = fi.incomplete_seeds(stem)
    merged = ROOT / "output" / stem / "results_checkpoint.pkl"
    merged_runs = 0
    if merged.exists():
        # runs of the merged archive that belong to this config's method list and seed range
        keys = fi.completed_runs(merged)
        merged_runs = sum(1 for (s, r, m) in keys if m in methods and s < n_seeds and r < n_run)
    summary = ROOT / "output" / stem / "final_summary.csv"
    rows = 0
    if summary.exists():
        with open(summary) as fh:
            rows = sum(1 for _ in csv.DictReader(fh))
    newest_seed = max((d / "results_checkpoint.pkl").stat().st_mtime
                      for d in fi.seed_dirs(stem) if (d / "results_checkpoint.pkl").exists()) \
        if any((d / "results_checkpoint.pkl").exists() for d in fi.seed_dirs(stem)) else None
    stale = bool(merged.exists() and newest_seed is not None and newest_seed > merged.stat().st_mtime + 1.0)
    needs_merge = (not missing) and (not merged.exists() or stale or merged_runs < expected)
    return {"stem": stem, "n_seeds": n_seeds, "n_methods": len(methods), "expected": expected,
            "seeds_done": target - len(missing), "missing": missing, "merged": merged.exists(),
            "merged_runs": merged_runs, "summary_rows": rows, "stale": stale, "needs_merge": needs_merge,
            "complete": not missing and merged.exists() and not stale and merged_runs >= expected}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("stems", nargs="*")
    ap.add_argument("--stage", action="store_true", help="configs/pshi_*.json (the stage-3 campaign)")
    ap.add_argument("--ablations", action="store_true",
                    help="configs/abl_pshi_*_bc.json, *_gmm4.json and abl_pshi_simplex_iw_*.json")
    ap.add_argument("--regime", action="store_true", help="configs/reg_*.json (v2.9.2)")
    ap.add_argument("--capped", action="store_true", help="configs/abl_pshi_capped*.json (v2.9.2)")
    ap.add_argument("--common", action="store_true", help="configs/abl_pshi_common_*.json (the common-shock form on the whole suite, v2.9.4)")
    ap.add_argument("--clamp", action="store_true", help="configs/clamp_*.json (the clamp check, v2.9.7)")
    ap.add_argument("--het", action="store_true", help="configs/het_*.json (independent draws under heteroscedastic laws, v2.9.7)")
    ap.add_argument("--throttle", type=int, default=10)
    ap.add_argument("--quiet", action="store_true")
    a = ap.parse_args()
    stems = [s.removeprefix("configs/").removesuffix(".json") for s in a.stems]
    if a.stage:
        stems += family(["pshi_*.json"])
    if a.ablations:
        stems += family(["abl_pshi_*_bc.json", "abl_pshi_*_gmm4.json", "abl_pshi_simplex_iw_*.json"])
    if a.regime:
        stems += family(["reg_*.json"])
    if a.capped:
        stems += family(["abl_pshi_capped*.json"])
    if a.common:
        stems += family(["abl_pshi_common_*.json"])
    if a.clamp:
        stems += family(["clamp_*.json"])
    if a.het:
        stems += family(["het_*.json"])
    stems = sorted(set(stems))
    if not stems:
        raise SystemExit(__doc__)
    rows, errors = [], []
    for stem in stems:
        try:
            rows.append(status(stem))
        except Exception as err:  # noqa: BLE001
            errors.append(f"{stem}: {err!r}")
    if not a.quiet:
        print(f"{'configuration':<34}{'seeds':>9}{'methods':>8}{'merged runs':>13}{'csv rows':>9}  state")
        for r in rows:
            state = ("complete" if r["complete"] else
                     "RESUBMIT " + fi.as_ranges(r["missing"]) if r["missing"] else
                     "MERGE (stale)" if r["stale"] else
                     "MERGE (missing)" if not r["merged"] else
                     f"MERGE ({r['merged_runs']}/{r['expected']} runs)")
            print(f"{r['stem']:<34}{r['seeds_done']:>4}/{r['n_seeds']:<4}{r['n_methods']:>8}"
                  f"{r['merged_runs']:>6}/{r['expected']:<6}{r['summary_rows']:>9}  {state}")
    for e in errors:
        print("# " + e, file=sys.stderr)
    to_resubmit = [r for r in rows if r["missing"]]
    to_merge = [r for r in rows if r["needs_merge"]]
    done = [r for r in rows if r["complete"]]
    print(f"\n{len(done)}/{len(rows)} configurations complete and merged; "
          f"{sum(len(r['missing']) for r in to_resubmit)} seed tasks still owe work in {len(to_resubmit)} configurations; "
          f"{len(to_merge)} configurations need a merge.")
    if to_resubmit:
        print("\n# resubmit (only when squeue --me shows nothing for these stems):")
        for r in to_resubmit:
            print(f"bash scripts/submit_one_config.sh configs/{r['stem']}.json {a.throttle} '{fi.as_ranges(r['missing'])}'")
    if to_merge:
        print("\n# merge (fast; the merge job of the resubmission does the same thing):")
        for r in to_merge:
            print(f"sbatch slurm/merge_config.slurm {r['stem']}")
    sys.exit(0 if (not to_resubmit and not to_merge and not errors) else 1)


if __name__ == "__main__":
    main()
