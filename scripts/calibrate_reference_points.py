#!/usr/bin/env python3
"""Derive and audit the EHVR reference point for every configuration.

Run this before submitting.  For each config it reports the reference point
that will actually be used, where that value came from, and what fraction of a
probe of the perturbed outcome cloud manages to dominate it.  A fraction of
zero means the metric would be identically zero for every method and every
seed -- the failure mode that cost the v2.2.1 campaign nine problem families.

    python scripts/calibrate_reference_points.py            # audit everything
    python scripts/calibrate_reference_points.py canonical_bnh
    python scripts/calibrate_reference_points.py --write-cache
    python scripts/calibrate_reference_points.py --json report.json

``--write-cache`` populates ``output/shared_initial_conditions/
reference_points.json`` up front, so the array tasks do not each spend a few
seconds deriving the same value.  It is purely a speed-up: the derivation is a
deterministic function of the problem, the perturbation law and three fixed
probe constants, so every task computes the identical number with or without
the cache.
"""
from __future__ import annotations

import argparse
import glob
import json
import sys
from pathlib import Path
from typing import Dict, List

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from prmobo import reference_points as rp  # noqa: E402
from prmobo.config import load_config  # noqa: E402
from prmobo.problems import build_context  # noqa: E402


def audit(stem: str, write_cache: bool) -> Dict[str, object]:
    cfg = load_config(ROOT / "configs" / f"{stem}.json")
    # Never let the audit itself abort on a bad reference point: the whole
    # point is to report every config, including the broken ones.
    cfg.REFERENCE_POINT_STRICT = False

    cfg.REFERENCE_POINT_CHECK = False
    ctx = build_context(cfg)
    ref = [float(v) for v in ctx.ref_point]
    info = rp.attainability(ctx, cfg, ref)

    row = {
        "config": stem,
        "problem": str(cfg.FUNCTION_NAME),
        "mode": str(cfg.REFERENCE_POINT_MODE),
        "source": str(getattr(cfg, "RESOLVED_REFERENCE_POINT_SOURCE",
                              "config")),
        "reference_point": ref,
        "dominating_fraction": round(float(info["fraction"]), 6),
        "degenerate": info["n_dominating"] == 0,
    }
    if row["degenerate"]:
        suggestion = rp.derive_reference_point(
            ctx, n_designs=int(cfg.REF_PROBE_DESIGNS),
            n_noise=int(cfg.REF_PROBE_NOISE),
            margin=float(cfg.REF_PROBE_MARGIN),
            seed=int(cfg.REF_PROBE_SEED),
        )
        row["suggested_reference_point"] = suggestion
    if write_cache and cfg.REFERENCE_POINT_MODE == "auto":
        rp.cached_reference_point(ctx, cfg)
    return row


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("stems", nargs="*")
    ap.add_argument("--write-cache", action="store_true")
    ap.add_argument("--json", metavar="PATH", default=None)
    args = ap.parse_args()

    stems = args.stems or sorted(
        Path(p).stem for p in glob.glob(str(ROOT / "configs" / "canonical_*.json")))
    stems = [s.removeprefix("configs/").removesuffix(".json") for s in stems]

    rows: List[Dict[str, object]] = []
    bad: List[Dict[str, object]] = []
    print(f"{'config':<36}{'source':<16}{'dominating':>11}  reference point")
    print("-" * 100)
    for stem in stems:
        try:
            row = audit(stem, write_cache=args.write_cache)
        except Exception as err:  # noqa: BLE001
            print(f"{stem:<36}ERROR  {err!r}")
            continue
        rows.append(row)
        flag = "  <-- DEGENERATE" if row["degenerate"] else ""
        print(f"{row['config']:<36}{row['source']:<16}"
              f"{row['dominating_fraction']:>10.2%}  "
              f"{row['reference_point']}{flag}")
        if row["degenerate"]:
            bad.append(row)

    print("-" * 100)
    print(f"{len(rows)} configs audited, {len(bad)} degenerate")
    for row in bad:
        print(f"  {row['config']}: nothing dominates "
              f"{row['reference_point']}; suggested "
              f"{row.get('suggested_reference_point')}")
    if bad:
        print("\nFix either by setting REFERENCE_POINT_MODE='auto' in those "
              "configs (recommended -- the value is then derived and recorded "
              "automatically) or by pasting the suggested value into "
              "REFERENCE_POINT.")

    if args.json:
        with open(args.json, "w") as fh:
            json.dump(rows, fh, indent=2)
        print(f"\nwritten: {args.json}")
    raise SystemExit(1 if bad else 0)


if __name__ == "__main__":
    main()
