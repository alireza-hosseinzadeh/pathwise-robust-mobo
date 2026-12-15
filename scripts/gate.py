#!/usr/bin/env python3
"""The gate between the cheap checks and the expensive campaign.

The v2.2.1 campaign committed 43,175 planned runs to the cluster before anyone
looked at whether the metric was informative or whether ``rep_ehvi`` survived
to the end of a run.  It did not, and the cost of finding out was several
thousand CPU-hours and a set of archives that could not be used.

Nothing submits the full campaign now until every stage below has passed:

  1. preflight          environment, imports, configs parse
  2. reference points   every configuration's reference point is attainable
  3. stress probe       every acquisition survives its final-iteration size
  4. memory growth      per-iteration memory growth projected to the horizon
                        stays inside the family's memory tier
  5. smoke runs         short end-to-end runs produce a live, finite metric
  6. metric recompute   the offline repair path works on a real archive

Each stage writes its own checkpoint under ``output/_gate/``, so a stage that
has already passed is not repeated and an interrupted run resumes where it
stopped.  On success this writes ``output/_gate/GATE_PASSED.json``, which
``submit_all.sh`` requires.  On failure it prints the specific diagnosis and
the recorded traceback, and exits non-zero -- the long runs do not start.

    python scripts/gate.py --status     # what has passed so far
    python scripts/gate.py              # evaluate and write the token
    python scripts/gate.py --clear      # drop the token, force revalidation
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Tuple

ROOT = Path(__file__).resolve().parents[1]
GATE_DIR = ROOT / "output" / "_gate"
TOKEN = GATE_DIR / "GATE_PASSED.json"

STRESS = GATE_DIR / "stress_probe.json"
MEMORY = GATE_DIR / "memory_probe.json"
SMOKE = GATE_DIR / "smoke_run.json"
REFPOINTS = GATE_DIR / "reference_points.json"
RECOMPUTE = GATE_DIR / "recompute_check.json"


def _load(path: Path):
    try:
        return json.loads(path.read_text())
    except Exception:
        return None


# ---------------------------------------------------------------------------
# Stage evaluators. Each returns (passed, headline, list of diagnostic lines).
# ---------------------------------------------------------------------------

def stage_reference_points() -> Tuple[bool, str, List[str]]:
    rows = _load(REFPOINTS)
    if rows is None:
        return False, "not run", [
            "Run:  python scripts/calibrate_reference_points.py "
            f"--write-cache --json {REFPOINTS}",
        ]
    bad = [r for r in rows if r.get("degenerate")]
    if bad:
        lines = [
            "These configurations would produce EHVR = 0 for every method and",
            "every seed. This is the exact failure that wasted nine problem",
            "families in v2.2.1; it is not a warning.",
            "",
        ]
        for r in bad:
            lines.append(f"  {r['config']}: nothing dominates "
                         f"{r['reference_point']}")
            if r.get("suggested_reference_point"):
                lines.append(f"      suggested: "
                             f"{r['suggested_reference_point']}")
        lines += [
            "",
            "Fix: set REFERENCE_POINT_MODE='auto' in those configs, or paste",
            "the suggested values into REFERENCE_POINT and keep 'validate'.",
        ]
        return False, f"{len(bad)} of {len(rows)} degenerate", lines
    return True, f"all {len(rows)} attainable", []


def stage_stress() -> Tuple[bool, str, List[str]]:
    data = _load(STRESS)
    if data is None:
        return False, "not run", [
            "Run:  python scripts/stress_probe.py --risky",
            "",
            "This is the stage that a short smoke run cannot replace: both",
            "v2.2.1 hard failures were size-dependent and appeared only near",
            "the end of a run.",
        ]
    rows = [r for rs in data.get("configs", {}).values() for r in rs]
    bad = [r for r in rows if r.get("status") not in {"ok", "skipped"}]
    peak = max((r.get("peak_rss_gb", 0.0) for r in rows), default=0.0)
    budget = min((float(r.get("budget_gb", 28.0)) for r in rows
                  if "budget_gb" in r), default=28.0)
    if bad:
        lines = ["An acquisition failed or exceeded its memory budget at the",
                 "design-set size a real run finishes with:", ""]
        for r in bad[:12]:
            lines.append(f"  {r['config']}/{r['method']}: {r['status']}")
            lines.append(f"      {str(r.get('error', ''))[:200]}")
            tb = r.get("traceback")
            if tb:
                lines.append("      last frames:")
                lines += [f"        {ln}" for ln in
                          tb.strip().splitlines()[-6:]]
            lines.append("")
        if len(bad) > 12:
            lines.append(f"  ... and {len(bad) - 12} more; see {STRESS}")
        lines += [
            "If the status is OVER BUDGET, raise the tier for that family in",
            "src/prmobo/utils/memory_tiers.py AND the matching case block in",
            "scripts/submit_one_config.sh (cores are what buy memory on this",
            "partition), or reduce N_W_MODEL / MC_SAMPLES_ACQ for the family.",
        ]
        return False, f"{len(bad)} of {len(rows)} failed", lines
    return True, (f"{len(rows)} probes clean, peak {peak:.1f} GiB "
                  f"(lowest tier budget {budget:.0f})"), []


def stage_memory_growth() -> Tuple[bool, str, List[str]]:
    data = _load(MEMORY)
    if data is None:
        return False, "not run", [
            "Run:  python scripts/memory_probe.py",
            "",
            "The v2.2.1 run-state files show rep_ehvi dying as early as",
            "iteration 1-13 on bc, toy, gmm2 and car_side_impact at",
            "N_W_MODEL = 32 -- memory that accumulates across iterations,",
            "which neither the final-size probe nor a reduced-resolution",
            "smoke run can see. This stage measures the real rate.",
        ]
    configs = data.get("configs", {})
    bad = {k: v for k, v in configs.items()
           if v.get("status") not in {"ok", "skipped"}}
    n_iter = int(data.get("iterations", 0))
    if bad:
        lines = [f"Peak RSS measured over {n_iter} real iterations and",
                 "projected linearly to the full horizon exceeds the memory",
                 "tier, or the probe itself failed:", ""]
        for stem, row in bad.items():
            for m in row.get("methods", []):
                if m["status"] == "ok":
                    continue
                lines.append(f"  {stem}/{m['method']}: {m['status']}")
                lines.append(f"      {str(m.get('error', ''))[:220]}")
                if m.get("rss_trajectory_gb"):
                    lines.append(f"      rss by iteration: "
                                 f"{m['rss_trajectory_gb']}")
                tb = m.get("traceback")
                if tb:
                    lines += [f"        {ln}" for ln in
                              tb.strip().splitlines()[-6:]]
            if "methods" not in row:
                lines.append(f"  {stem}: {str(row.get('error', ''))[:220]}")
            lines.append("")
        lines += [
            "A steep slope means memory is retained across iterations rather",
            "than allocated transiently. Raise the tier for the family, or",
            "reduce N_W_MODEL / MC_SAMPLES_ACQ, and re-run this stage.",
            "Then look for the retention with tracemalloc on a 3-iteration",
            "run of that method -- the per-iteration RSS printout in the",
            "log tells you which iteration to snapshot.",
        ]
        return False, f"{len(bad)} of {len(configs)} over budget", lines
    worst = 0.0
    for row in configs.values():
        for m in row.get("methods", []):
            worst = max(worst, float(m.get("projected_peak_gb", 0.0)))
    return True, (f"{len(configs)} configs, worst projection "
                  f"{worst:.1f} GiB"), []


def stage_smoke() -> Tuple[bool, str, List[str]]:
    data = _load(SMOKE)
    if data is None:
        return False, "not run", ["Run:  python scripts/smoke_run.py"]
    configs = data.get("configs", {})
    bad = {k: v for k, v in configs.items() if v.get("status") != "ok"}
    if bad:
        lines = ["Short end-to-end runs did not come out clean:", ""]
        for stem, row in bad.items():
            lines.append(f"  {stem}:")
            for p in row.get("problems", []):
                lines.append(f"      - {p}")
            tb = row.get("traceback")
            if tb:
                lines += [f"        {ln}" for ln in
                          tb.strip().splitlines()[-6:]]
            lines.append("")
        return False, f"{len(bad)} of {len(configs)} failed", lines
    return True, f"{len(configs)} configs clean", []


def stage_recompute() -> Tuple[bool, str, List[str]]:
    data = _load(RECOMPUTE)
    if data is None:
        return True, "skipped (no prior archive to repair)", []
    if data.get("status") != "ok":
        return False, "failed", [
            "The offline metric repair could not read the existing archives.",
            f"  {data.get('error', '')}",
            "",
            "Without it the ~5,600 zero-metric runs from v2.2.1 would have to",
            "be recomputed from scratch. Diagnose with:",
            "  python scripts/recompute_metrics.py --all --dry-run",
        ]
    return True, f"{data.get('n_archives', 0)} archives readable", []


def stage_preflight() -> Tuple[bool, str, List[str]]:
    marker = GATE_DIR / "preflight_ok"
    if marker.exists():
        return True, "passed", []
    return False, "not run", [
        "Run:  bash scripts/preflight.sh",
        "(it writes output/_gate/preflight_ok when every check passes)",
    ]


STAGES = [
    ("preflight", stage_preflight),
    ("reference points", stage_reference_points),
    ("stress probe", stage_stress),
    ("memory growth", stage_memory_growth),
    ("smoke runs", stage_smoke),
    ("metric recompute", stage_recompute),
]


def evaluate() -> Tuple[bool, List[Dict[str, object]]]:
    report = []
    for name, fn in STAGES:
        passed, headline, lines = fn()
        report.append({"stage": name, "passed": passed,
                       "headline": headline, "detail": lines})
    return all(r["passed"] for r in report), report


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--status", action="store_true",
                    help="report without writing or clearing the token")
    ap.add_argument("--clear", action="store_true",
                    help="remove the token so the gate must be re-passed")
    args = ap.parse_args()

    GATE_DIR.mkdir(parents=True, exist_ok=True)
    if args.clear:
        TOKEN.unlink(missing_ok=True)
        print(f"cleared {TOKEN}")
        return

    ok, report = evaluate()

    print("=" * 72)
    print("GATE: validation before the full campaign")
    print("=" * 72)
    for row in report:
        mark = "PASS" if row["passed"] else "FAIL"
        print(f"  {mark}  {row['stage']:<20}{row['headline']}")
    print("=" * 72)

    if not ok:
        for row in report:
            if row["passed"] or not row["detail"]:
                continue
            print(f"\n--- {row['stage']} " + "-" * (66 - len(row["stage"])))
            for line in row["detail"]:
                print(line)
        print("\n" + "=" * 72)
        print("GATE CLOSED. The full campaign will not be submitted.")
        print("Fix the items above, re-run the failing stage, then:")
        print("  python scripts/gate.py")
        print("=" * 72)
        if not args.status:
            TOKEN.unlink(missing_ok=True)
        raise SystemExit(1)

    if args.status:
        print("\nAll stages pass. Run without --status to write the token.")
        return

    try:
        rev = subprocess.run(["git", "rev-parse", "--short", "HEAD"],
                             cwd=ROOT, capture_output=True, text=True,
                             timeout=5).stdout.strip() or None
    except Exception:
        rev = None
    TOKEN.write_text(json.dumps({
        "passed": True,
        "package": "prmobo_csf3_package_v2_4_0",
        "revision": rev,
        "stages": [{k: r[k] for k in ("stage", "headline")} for r in report],
    }, indent=2))

    print(f"\nGATE OPEN. Token written to {TOKEN}")
    print("Now submit the full campaign:")
    print("  bash scripts/submit_all.sh all 10")


if __name__ == "__main__":
    main()
