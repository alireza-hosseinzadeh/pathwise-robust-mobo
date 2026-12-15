#!/usr/bin/env python3
"""Re-score archived final collections with the v2.9.8 evaluator (defect (b), CHANGELOG).

Up to v2.9.7 the "independent" yardstick gave design ``i`` the scrambled Sobol
sequence of seed ``s + 1000 i``. Scrambled Sobol sequences of different seeds are
strongly correlated draw for draw (mean |rho| of 0.6 to 0.7 per coordinate, random
sign), so one realisation's per-design draws were a mixed coupling, not independent.
The common-shock yardstick (one Sobol sequence shared by every design) and the
union-MVaR yardstick (each design's own marginal sample) were not affected. v2.9.8
gives every design its own pseudo-random stream (``exact_noisy_outcomes(..., base="pseudo")``).

This script re-scores every archived run's FINAL collection ``X_final`` with the
v2.9.8 evaluator at the campaign's seed (``200000 + 10000 * init_seed``, as in
``loop.run_one_method``) and number of draws (evaluation only, no Bayesian
optimisation) and writes, next to the archive,

    output/<stem>/rescore_check_v298.csv     per run: stored and new values, the check (also the resume cache)
    output/<stem>/final_summary_v298.csv     the corrected summary (same columns and row order)

and, with ``--install``, replaces ``final_summary.csv`` (the original is kept once as
``final_summary_pre298.csv``).

Replaced: ``final_ehvr_realized_mean``, ``_cvar``, ``_var`` and ``final_ehvr_joint_mvar_hv``
(joint realisations). Kept from the archive: the common-shock columns (their draws are
unchanged bit for bit) and the union-MVaR hypervolume (per design; ``--replace-union``
replaces it with the pseudo-random estimate). Added with ``--factor-share``: the factor
yardstick. The anytime columns ``auc_realized_mean`` and ``auc_realized_cvar`` are rebuilt
only with ``--trajectory`` (the collection after iteration t is the first
``n_initial + t * batch_size`` rows of ``X_final``) and are NaN otherwise.

Safety (an installation is refused, and the stem reported as failed, when any of these fails):
  * the settings check: on the runs with init seed below ``--verify-seeds`` (default 2;
    ``--verify-all`` for every run), the evaluator that produced the record must reproduce
    the stored independent-draw mean and CVaR to ``--rtol``: the v2.9.7 evaluator (one Sobol
    sequence per design) for records without a version tag, the v2.9.8 one for records
    written by v2.9.8 (``prmobo_version``). This confirms the configuration, the seed and the
    number of draws, whatever code version wrote the record;
  * the row check: every (method, seed) row of the stored ``final_summary.csv`` must have its
    run in the archive, so an installed summary never loses a row.
The configuration is ``<configs-dir>/<stem>.json``, else the run's own
``output/<stem>/resolved_config.json`` (the n_w sweep folders of the second campaign
have no configuration file in configs/ any more). Runs of methods outside the
configuration's METHODS are left out, as the merge leaves them out.

The script resumes: rows of ``rescore_check_v298.csv`` whose collection fingerprint,
draws and factor share match are reused, and the file is rewritten every 10 runs, so a
task that hits its time limit is resubmitted and continues. ``--fresh`` ignores the cache.

    python scripts/build_rescored_results.py pshi_gmm2 pshi_toy                       # a look, nothing installed
    python scripts/build_rescored_results.py pshi_gmm2 --install
    python scripts/build_rescored_results.py pshi_gmm2 --install --factor-share 0.5   # the pilot's factor column too

On CSF3 run it through ``slurm/rescore_v298.slurm`` (one configuration per array task),
never on a login node. Cost is dominated by exact function evaluations: about 30 s per
run on Penicillin and 15 s on CarSideImpact at 62 designs and 256 draws, well under a
second on the two-objective test functions.
"""
from __future__ import annotations

import argparse
import csv
import glob
import hashlib
import json
import math
import pickle
import re
import shutil
import sys
import time
from dataclasses import replace
from pathlib import Path
from typing import Dict, List, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import torch  # noqa: E402

from prmobo.benchmark.evaluation import realized_front_risk  # noqa: E402
from prmobo.benchmark.reporting import trapezoidal_auc  # noqa: E402
from prmobo.config import Config, load_config, update_config_from_dict  # noqa: E402
from prmobo.hv.hypervolume import hypervolume_general  # noqa: E402
from prmobo.hv.scalarization import cvar_lower  # noqa: E402
from prmobo.problems import build_context  # noqa: E402

RunKey = Tuple[int, int, str]
SUMMARY_COLUMNS = [
    "method", "seed", "initial_ehvr", "final_ehvr", "ehvr_gain", "auc", "final_union_hv_gap",
    "total_algorithm_time", "total_evaluation_time", "wallclock_total_method_time",
    "final_ehvr_realized_mean", "final_ehvr_realized_cvar", "auc_realized_mean", "auc_realized_cvar",
    "final_ehvr_realized_var", "final_ehvr_joint_mvar_hv", "final_ehvr_union_mvar_hv",
    "final_ehvr_realized_mean_common", "final_ehvr_realized_cvar_common",
    "final_ehvr_realized_mean_factor", "final_ehvr_realized_cvar_factor",
]
# evaluator key -> summary column
REPLACED = {"ehvr_realized_mean": "final_ehvr_realized_mean", "ehvr_realized_cvar": "final_ehvr_realized_cvar",
            "ehvr_realized_var": "final_ehvr_realized_var", "ehvr_joint_mvar_hv": "final_ehvr_joint_mvar_hv"}
UNION = {"ehvr_union_mvar_hv": "final_ehvr_union_mvar_hv"}
COMMON = {"ehvr_realized_mean_common": "final_ehvr_realized_mean_common",
          "ehvr_realized_cvar_common": "final_ehvr_realized_cvar_common"}
FACTOR = {"ehvr_realized_mean_factor": "final_ehvr_realized_mean_factor",
          "ehvr_realized_cvar_factor": "final_ehvr_realized_cvar_factor"}
NAN = float("nan")


# ---------------------------------------------------------------------------
# small helpers
# ---------------------------------------------------------------------------

def _f(v) -> float:
    try:
        return float(v)
    except (TypeError, ValueError):
        return NAN


def _finite(v) -> bool:
    return math.isfinite(_f(v))


def _close(a: float, b: float, rtol: float) -> bool:
    if not (_finite(a) and _finite(b)):
        return False
    return abs(a - b) <= rtol * max(abs(a), abs(b)) + 1e-12


def fingerprint(X: torch.Tensor) -> str:
    return hashlib.sha1(X.detach().cpu().double().numpy().tobytes()).hexdigest()[:16]


def eval_seed(init_seed: int) -> int:
    return 200_000 + 10_000 * int(init_seed)              # == loop.run_one_method


def _write_csv(path: Path, rows: List[Dict[str, object]], cols: List[str]) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({c: r.get(c, "") for c in cols})
    tmp.replace(path)


# ---------------------------------------------------------------------------
# archives and configuration
# ---------------------------------------------------------------------------

def checkpoint_files(results: Path, stem: str) -> List[Path]:
    """The merged archive and the per-seed archives of one configuration."""
    files = []
    merged = results / stem / "results_checkpoint.pkl"
    if merged.exists():
        files.append(merged)
    pattern = re.compile(rf"^{re.escape(stem)}_s\d+$")
    if results.is_dir():
        files += sorted(d / "results_checkpoint.pkl" for d in results.iterdir()
                        if d.is_dir() and pattern.match(d.name) and (d / "results_checkpoint.pkl").exists())
    return files


def unique_runs(results: Path, stem: str) -> Dict[RunKey, Dict[str, object]]:
    """Every run once, the merged archive first (as ``merge_seeds.py`` does)."""
    unique: Dict[RunKey, Dict[str, object]] = {}
    for f in checkpoint_files(results, stem):
        try:
            with open(f, "rb") as fh:
                recs = list(pickle.load(fh))
        except Exception as err:  # noqa: BLE001
            print(f"[{stem}] unreadable {f}: {err!r}")
            continue
        for r in recs:
            key = (int(r.get("init_seed", r.get("seed", 0))), int(r.get("run_seed", 0)), str(r["method"]))
            unique.setdefault(key, r)
    return unique


def load_stem_config(stem: str, configs: Path, results: Path) -> Tuple[Config, str]:
    path = configs / f"{stem}.json"
    if path.exists():
        return load_config(path), str(path)
    candidates = [results / stem / "resolved_config.json"]
    candidates += sorted(results.glob(f"{stem}_s*/resolved_config.json"))
    for rc in candidates:
        if rc.exists():
            data = json.loads(rc.read_text())
            cfg = Config()
            valid = {f for f in cfg.__dataclass_fields__}
            unknown = sorted(k for k in data if k.upper() not in valid)
            update_config_from_dict(cfg, {k: v for k, v in data.items() if k.upper() in valid})
            cfg.CONFIG_NAME = stem
            cfg.validate()
            if unknown:
                print(f"[{stem}] {rc.name}: ignored keys unknown to this version: {', '.join(unknown)}")
            return cfg, str(rc)
    raise FileNotFoundError(f"no {path} and no resolved_config.json under {results / stem}")


# ---------------------------------------------------------------------------
# the evaluators
# ---------------------------------------------------------------------------

def v297_independent(X: torch.Tensor, ctx, cfg: Config, seed: int) -> Dict[str, float]:
    """The v2.9.7 independent yardstick: design i on the Sobol sequence of seed + 1000 i."""
    J = max(2, int(cfg.EVAL_REALIZED_DRAWS))
    Y = torch.stack([ctx.exact_noisy_outcomes(x=X[i], n_noise=J, seed=seed + 1000 * i, base="sobol").detach()[:J]
                     for i in range(int(X.shape[0]))], dim=1)
    hv = torch.tensor([hypervolume_general(Y[j], ctx.ref_point) for j in range(J)], dtype=Y.dtype)
    return {"ehvr_realized_mean": float(hv.mean()), "ehvr_realized_cvar": float(cvar_lower(hv, float(ctx.alpha), dim=0))}


def prefix_sizes(record: Dict[str, object]) -> List[int]:
    """Collection sizes after every iteration, from the record alone."""
    n_final = int(record["X_final"].shape[0])
    n_iter = len(record["ehvr_trajectory"]) - 1
    q = int(record.get("batch_size", 1))
    n_initial = n_final - q * n_iter
    if n_initial <= 0:
        raise ValueError(f"inconsistent record: {n_final} designs, {n_iter} iterations of batch size {q}")
    return [n_initial + q * t for t in range(n_iter + 1)]


def evaluate_run(rec: Dict[str, object], key: RunKey, ctx, cfg: Config, args, verify: bool) -> Dict[str, object]:
    X = rec["X_final"].to(**ctx.tkwargs)
    seed = eval_seed(key[0])
    row: Dict[str, object] = {"method": key[2], "init_seed": key[0], "run_seed": key[1], "fingerprint": fingerprint(X),
                              "n_designs": int(X.shape[0]), "draws": int(cfg.EVAL_REALIZED_DRAWS),
                              "factor_share": "" if args.factor_share is None else f"{float(args.factor_share):g}",
                              "version": str(rec.get("prmobo_version") or "<=2.9.7")}
    with torch.no_grad():
        try:
            ev = realized_front_risk(X=X, ctx=ctx, cfg=cfg, seed=seed)
        except NotImplementedError as err:                    # the factor model needs a Gaussian law
            print(f"  {key}: factor yardstick skipped ({err})")
            ev = realized_front_risk(X=X, ctx=ctx, cfg=replace(cfg, EVAL_FACTOR_SHARE=None), seed=seed)
    for ek in list(REPLACED) + list(UNION) + list(FACTOR):
        row["new_" + ek] = _f(ev.get(ek, NAN))
    for ek, col in {**REPLACED, **UNION, **COMMON}.items():
        row["stored_" + ek] = _f(rec.get(col))
    if verify:
        if rec.get("prmobo_version"):                         # written by v2.9.8 or later: the new evaluator
            ref = {"ehvr_realized_mean": row["new_ehvr_realized_mean"], "ehvr_realized_cvar": row["new_ehvr_realized_cvar"]}
            row["verified_with"] = "v298"
        else:                                                 # written before v2.9.8: the v2.9.7 evaluator
            with torch.no_grad():
                ref = v297_independent(X, ctx, cfg, seed)
            row["verified_with"] = "v297"
        ok = all(_close(ref[k], row["stored_" + k], args.rtol) for k in ref)
        row["verify_ok"] = int(ok)
        row["verify_value_mean"], row["verify_value_cvar"] = ref["ehvr_realized_mean"], ref["ehvr_realized_cvar"]
    if args.trajectory:
        means, cvars = [], []
        light = replace(cfg, EVAL_FACTOR_SHARE=None)
        for n_t in prefix_sizes(rec):
            with torch.no_grad():
                ev_t = realized_front_risk(X=X[:n_t], ctx=ctx, cfg=light, seed=seed)
            means.append(ev_t["ehvr_realized_mean"]); cvars.append(ev_t["ehvr_realized_cvar"])
        row["auc_realized_mean"], row["auc_realized_cvar"] = trapezoidal_auc(means), trapezoidal_auc(cvars)
    return row


CHECK_COLUMNS = (["stem", "method", "init_seed", "run_seed", "fingerprint", "n_designs", "draws", "factor_share", "version"]
                 + ["new_" + k for k in list(REPLACED) + list(UNION) + list(FACTOR)]
                 + ["stored_" + k for k in list(REPLACED) + list(UNION) + list(COMMON)]
                 + ["verified_with", "verify_ok", "verify_value_mean", "verify_value_cvar", "auc_realized_mean", "auc_realized_cvar"])


# ---------------------------------------------------------------------------
# one configuration
# ---------------------------------------------------------------------------

def rescore_stem(stem: str, args: argparse.Namespace) -> str:
    results, configs = Path(args.results), Path(args.configs_dir)
    runs = unique_runs(results, stem)
    if not runs:
        print(f"[{stem}] no archived runs under {results} -- skipped")
        return "missing"
    out_dir = results / stem
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg, cfg_source = load_stem_config(stem, configs, results)
    draws = int(args.draws) if args.draws else int(cfg.EVAL_REALIZED_DRAWS)
    cfg = replace(cfg, EVAL_REALIZED_DRAWS=draws, EVAL_REALIZED_RISK=True, EVAL_REALIZED_COMMON=False,
                  EVAL_FACTOR_SHARE=(None if args.factor_share is None else float(args.factor_share)))
    ctx = build_context(cfg)
    allowed = set(cfg.METHODS or [])
    keys = sorted(k for k in runs if not allowed or k[2] in allowed)
    dropped = len(runs) - len(keys)
    print(f"[{stem}] {len(keys)} archived runs ({dropped} of methods outside METHODS left out); config {cfg_source}; "
          f"{draws} draws; {cfg.FUNCTION_NAME}, M={ctx.M}", flush=True)

    # the resume cache
    check_path = out_dir / "rescore_check_v298.csv"
    cache: Dict[RunKey, Dict[str, str]] = {}
    if check_path.exists() and not args.fresh:
        with open(check_path) as fh:
            for r in csv.DictReader(fh):
                cache[(int(r["init_seed"]), int(r["run_seed"]), r["method"])] = r
    share_tag = "" if args.factor_share is None else f"{float(args.factor_share):g}"

    rows: Dict[RunKey, Dict[str, object]] = {}
    t0, done_new = time.time(), 0
    for i, key in enumerate(keys, start=1):
        rec = runs[key]
        verify = args.verify_all or key[0] < args.verify_seeds
        c = cache.get(key)
        # a cached row is reused only for the same record: same collection, same writer
        # version and same stored value (a rerun can reproduce a collection exactly)
        if (c is not None and c.get("fingerprint") == fingerprint(rec["X_final"]) and int(c.get("draws", -1)) == draws
                and c.get("factor_share", "") == share_tag
                and c.get("version", "") == str(rec.get("prmobo_version") or "<=2.9.7")
                and (_f(c.get("stored_ehvr_realized_cvar")) == _f(rec.get("final_ehvr_realized_cvar"))
                     or not (_finite(c.get("stored_ehvr_realized_cvar")) or _finite(rec.get("final_ehvr_realized_cvar"))))
                and (not verify or c.get("verify_ok", "") != "")
                and (not args.trajectory or c.get("auc_realized_mean", "") != "")):
            rows[key] = dict(c)
            continue
        row = evaluate_run(rec, key, ctx, cfg, args, verify)
        row["stem"] = stem
        rows[key] = row
        done_new += 1
        if done_new % 10 == 0:
            _write_csv(check_path, [rows[k] for k in sorted(rows)], CHECK_COLUMNS)
        if i % 20 == 0 or i == len(keys):
            print(f"  {i}/{len(keys)} runs ({done_new} evaluated now, {time.time() - t0:.0f}s)", flush=True)
    _write_csv(check_path, [rows[k] for k in sorted(rows)], CHECK_COLUMNS)

    # the settings check
    checked = [r for r in rows.values() if str(r.get("verify_ok", "")) != ""]
    failed = [r for r in checked if int(float(r["verify_ok"])) != 1]
    by = {}
    for r in checked:
        by[r.get("verified_with", "?")] = by.get(r.get("verified_with", "?"), 0) + 1
    print(f"[{stem}] settings check: {len(checked) - len(failed)}/{len(checked)} runs reproduce their stored values "
          f"({', '.join(f'{v} {n}' for v, n in sorted(by.items()))})")
    for r in failed[:5]:
        print(f"  MISMATCH {r['method']} init {r['init_seed']}: stored cvar {_f(r['stored_ehvr_realized_cvar']):.10g}, "
              f"recomputed {_f(r['verify_value_cvar']):.10g} ({r.get('verified_with')})")
    if not checked:
        print(f"[{stem}] WARNING: no run was checked (no init seed below {args.verify_seeds})")

    # the corrected summary
    summary_rows = []
    for key in keys:
        rec, r = runs[key], rows[key]
        out = {c: rec.get(c, NAN) for c in SUMMARY_COLUMNS}
        out["auc"] = trapezoidal_auc(rec["ehvr_trajectory"])
        out["auc_realized_mean"] = _f(r.get("auc_realized_mean"))
        out["auc_realized_cvar"] = _f(r.get("auc_realized_cvar"))
        for ek, col in REPLACED.items():
            out[col] = _f(r["new_" + ek])
        if args.replace_union:
            out[UNION["ehvr_union_mvar_hv"]] = _f(r["new_ehvr_union_mvar_hv"])
        for ek, col in FACTOR.items():
            out[col] = _f(r["new_" + ek]) if args.factor_share is not None else _f(rec.get(col))
        summary_rows.append(out)
    stored = out_dir / "final_summary.csv"
    missing_rows = []
    if stored.exists():
        with open(stored) as fh:
            stored_keys = [(r["method"], int(float(r["seed"]))) for r in csv.DictReader(fh)]
        order = {k: j for j, k in enumerate(stored_keys)}
        have = {(str(o["method"]), int(o["seed"])) for o in summary_rows}
        missing_rows = [k for k in stored_keys if k not in have]
        summary_rows.sort(key=lambda o: order.get((str(o["method"]), int(o["seed"])), len(order)))
    out_path = out_dir / "final_summary_v298.csv"
    with open(out_path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(SUMMARY_COLUMNS)
        for o in summary_rows:
            w.writerow([o[c] for c in SUMMARY_COLUMNS])
    rel = [abs(_f(r["new_ehvr_realized_cvar"]) - _f(r["stored_ehvr_realized_cvar"])) / abs(_f(r["stored_ehvr_realized_cvar"]))
           for r in rows.values() if _finite(r["stored_ehvr_realized_cvar"]) and _f(r["stored_ehvr_realized_cvar"]) != 0
           and _finite(r["new_ehvr_realized_cvar"])]
    med = sorted(rel)[len(rel) // 2] if rel else NAN
    print(f"[{stem}] wrote {out_path.name} ({len(summary_rows)} rows); median |relative change| of the "
          f"independent-draw CVaR {100 * med:.2f}%")
    if missing_rows:
        print(f"[{stem}] ROW CHECK FAILED: {len(missing_rows)} rows of final_summary.csv have no run in the archive, "
              f"e.g. {missing_rows[:3]}")
    if failed or missing_rows:
        if args.install:
            print(f"[{stem}] NOT installed (see above)")
        return f"check failed ({len(failed)} settings, {len(missing_rows)} rows)"
    if args.install:
        if stored.exists() and not (out_dir / "final_summary_pre298.csv").exists():
            shutil.copy2(stored, out_dir / "final_summary_pre298.csv")
        shutil.copy2(out_path, stored)
        print(f"[{stem}] installed as final_summary.csv (original kept as final_summary_pre298.csv)")
        return "installed"
    return "rescored"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("stems", nargs="*")
    ap.add_argument("--results", default=str(ROOT / "output"), help="results directory (default: output/)")
    ap.add_argument("--configs-dir", default=str(ROOT / "configs"), help="configuration directory (default: configs/)")
    ap.add_argument("--draws", type=int, default=0, help="number of draws (default: the configuration's EVAL_REALIZED_DRAWS)")
    ap.add_argument("--factor-share", type=float, default=None, help="also score the factor yardstick at this share")
    ap.add_argument("--replace-union", action="store_true", help="replace the union-MVaR column too")
    ap.add_argument("--trajectory", action="store_true", help="rebuild the anytime columns from the prefix collections")
    ap.add_argument("--verify-seeds", type=int, default=2, help="check the settings on the runs with init seed below this")
    ap.add_argument("--verify-all", action="store_true", help="check the settings on every run")
    ap.add_argument("--rtol", type=float, default=1e-9)
    ap.add_argument("--fresh", action="store_true", help="ignore rescore_check_v298.csv and evaluate every run again")
    ap.add_argument("--install", action="store_true", help="replace output/<stem>/final_summary.csv when every check passes")
    args = ap.parse_args()
    stems = [s.removeprefix("configs/").removeprefix("output/").removesuffix(".json").rstrip("/") for s in args.stems]
    if not stems:
        raise SystemExit(__doc__)
    status = {}
    for stem in stems:
        try:
            status[stem] = rescore_stem(stem, args)
        except Exception as err:  # noqa: BLE001
            print(f"[{stem}] FAILED: {err!r}")
            status[stem] = f"error: {err!r}"
    print("=" * 70)
    for s, v in status.items():
        print(f"  {s:34s} {v}")
    if any(str(v).startswith(("error", "check failed")) for v in status.values()):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
