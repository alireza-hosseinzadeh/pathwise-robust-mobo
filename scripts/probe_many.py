#!/usr/bin/env python3
"""The pre-campaign probe of the many-objective study, one (config, method) pair per process.

The paper's compute rule (make_pshi_configs.py): a method runs on a problem only if one
acquisition step at the final design size (build, fit, optimise) finishes within 30 minutes on
four cores, within the memory of the tier the configuration runs at. ``stress_probe.py`` checks
every method of a configuration in one process. Here each pair runs in a process of its own, so
a method that the out-of-memory killer stops takes nothing else with it, and a Slurm array runs
the pairs side by side (``slurm/probe_many.slurm``).

    python scripts/probe_many.py --list          # many_lists/probe_tasks_c{4,6,8}.txt, one "config method" per line
    python scripts/probe_many.py --list --pending   # only the pairs without a verdict on disk (v2.11.0)
    bash scripts/submit_probe_many.sh            # one array per memory tier
    python scripts/probe_many.py --collect       # output/_gate/probe_many_summary.json and a table
    python scripts/probe_many.py --task 17 --tasks many_lists/probe_tasks_c4.txt     # what one array task runs

``--list`` and ``--collect`` read JSON only (fine on a login node); ``--task`` imports torch and
belongs on a compute node. Per pair the task writes ``output/_gate/probe_many/<config>__<method>.json``,
the row of ``stress_probe.probe_one`` (status ok, TOO SLOW, OVER BUDGET or FAILED, seconds, peak
RSS). A pair that started and left no row was killed, out of memory or out of wall time:
``--collect`` records it as KILLED, which rules the method out like OVER BUDGET. A pair that never
started is NOT RUN; the summary is then marked incomplete and ``make_many_configs.py --probe``
refuses it unless ``--allow-incomplete`` was given here. Since v2.11.0 ``--collect`` covers every
pair of the configurations in ``--configs`` and every verdict already on disk, so a probe run in
parts (``--list --pending`` after new problems were added) collects into one summary. Since
v2.11.1 a task counts as started only once its imports have succeeded, so a job on a Python
without the packages reads as NOT RUN, never as KILLED.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
GATE = ROOT / "output" / "_gate"
ROWS = GATE / "probe_many"
SUMMARY = GATE / "probe_many_summary.json"
LISTS = ROOT / "many_lists"
# Model-free and ask-tell methods: stress_probe.py skips them ("--"); they are not probed.
UNPROBED = ("random", "nsga2", "cma_es", "diff_evolution", "nsga2_nominal")
EXCLUDING = ("TOO SLOW", "OVER BUDGET", "FAILED", "KILLED")


def cores_for(stem: str) -> int:
    """prmobo.utils.memory_tiers.cores_for, copied so that --list runs without torch
    (tests/test_many.py checks that the two agree)."""
    if "nw96" in stem or "nw128" in stem:
        return 8
    if "_q4" in stem or "_q8" in stem or "nw64" in stem:
        return 6
    return 4


def task_lists(configs_file: Path):
    """{cores: [(config, method), ...]} for the model-based methods of every listed config."""
    out = {}
    for stem in [s.strip() for s in configs_file.read_text().splitlines() if s.strip()]:
        cfg = json.loads((ROOT / "configs" / f"{stem}.json").read_text())
        for m in cfg["METHODS"]:
            if m not in UNPROBED:
                out.setdefault(cores_for(stem), []).append((stem, m))
    return out


def row_path(stem: str, method: str) -> Path:
    return ROWS / f"{stem}__{method}.json"


def run_task(index: int, tasks_file: Path, timeout: float) -> int:
    lines = [l.split() for l in tasks_file.read_text().splitlines() if l.strip()]
    stem, method = lines[index]
    ROWS.mkdir(parents=True, exist_ok=True)
    out = row_path(stem, method)
    if out.exists():
        print(f"{stem} {method}: already probed ({out})")
        return 0
    started = out.with_suffix(".started")

    sys.path.insert(0, str(ROOT / "src"))
    sys.path.insert(0, str(ROOT / "scripts"))
    import stress_probe as sp                                    # noqa: E402 (torch)
    from botorch.utils.sampling import draw_sobol_samples        # noqa: E402
    from prmobo.config import load_config                        # noqa: E402
    from prmobo.problems import build_context                    # noqa: E402
    from prmobo.utils.memory_tiers import budget_gb              # noqa: E402

    # v2.11.1: the start marker is written after the imports. A task on a Python without the
    # packages fails above and leaves neither a marker nor a row, so --collect reports the pair
    # as NOT RUN (the probe is incomplete) and not as KILLED, which would rule the method out.
    started.write_text(time.strftime("%Y-%m-%dT%H:%M:%S"))
    sp.METHOD_TIMEOUT = float(timeout)
    t0 = time.time()
    try:
        cfg = load_config(ROOT / "configs" / f"{stem}.json")
        ctx = build_context(cfg)
        n = sp.final_design_size(cfg)
        X = draw_sobol_samples(bounds=ctx.standard_bounds, n=n, q=1, seed=4242).squeeze(-2).to(**ctx.tkwargs)
        Y_raw, slack = ctx.eval_problem_raw(X)
        Y_masked = ctx.eval_problem(X)
        print(f"[{stem}] {method}: final design size {n}, N_W_MODEL {cfg.N_W_MODEL}, M {ctx.M}, d {ctx.dim}, "
              f"budget {budget_gb(stem):.0f} GiB, timeout {timeout:.0f} s", flush=True)
        row = sp.probe_one(stem, method, cfg, ctx, X, Y_masked, Y_raw, slack, budget_gb(stem))
    except Exception as err:  # noqa: BLE001  (setup, or a capability check that raises like the loop)
        row = {"config": stem, "method": method, "status": "FAILED", "seconds": round(time.time() - t0, 1),
               "error_type": type(err).__name__, "error": str(err)[:400], "traceback": traceback.format_exc()[-3000:]}
    row["cores"] = cores_for(stem)
    out.write_text(json.dumps(row, indent=1))
    started.unlink(missing_ok=True)
    detail = (f"{row.get('seconds')} s, {row.get('peak_rss_gb')} GiB" if row["status"] == "ok"
              else str(row.get("error", row.get("reason", "")))[:200])
    print(f"{stem} {method}: {row['status']} ({detail})", flush=True)
    return 0


def on_disk():
    """(config, method) of every row and every start marker under output/_gate/probe_many/."""
    found = set()
    for f in list(ROWS.glob("*__*.json")) + list(ROWS.glob("*__*.started")):
        stem, _, method = f.stem.partition("__")
        if stem and method:
            found.add((stem, method))
    return found


def collect(allow_incomplete: bool, configs_file: Path) -> int:
    pairs = []
    for f in sorted(LISTS.glob("probe_tasks_c*.txt")):
        pairs += [tuple(l.split()) for l in f.read_text().splitlines() if l.strip()]
    if configs_file.is_file():
        pairs += [p for ps in task_lists(configs_file).values() for p in ps]
    pairs = sorted(set(pairs) | on_disk())
    if not pairs:
        raise SystemExit("no many_lists/probe_tasks_c*.txt: run --list first")
    configs, counts = {}, {}
    for stem, method in pairs:
        out = row_path(stem, method)
        if out.exists():
            row = json.loads(out.read_text())
        elif out.with_suffix(".started").exists():
            row = {"status": "KILLED", "error": "started but left no result: out of memory or wall time (sacct says which)"}
        else:
            row = {"status": "NOT RUN"}
        row = {k: row.get(k) for k in ("status", "seconds", "peak_rss_gb", "budget_gb", "cores", "error") if k in row}
        configs.setdefault(stem.removeprefix("pshi_"), {})[method] = row
        counts[row["status"]] = counts.get(row["status"], 0) + 1
    complete = counts.get("NOT RUN", 0) == 0
    SUMMARY.parent.mkdir(parents=True, exist_ok=True)
    SUMMARY.write_text(json.dumps({"meta": {"pairs": len(pairs), "counts": counts, "complete": complete,
                                            "allow_incomplete": bool(allow_incomplete),
                                            "written": time.strftime("%Y-%m-%dT%H:%M:%S")},
                                   "configs": configs}, indent=1))
    for stem, rows in configs.items():
        bad = {m: r for m, r in rows.items() if r["status"] != "ok"}
        slow = max((r.get("seconds") or 0 for r in rows.values() if r["status"] == "ok"), default=0)
        print(f"pshi_{stem}: {sum(r['status'] == 'ok' for r in rows.values())}/{len(rows)} ok, slowest ok step {slow:.0f} s")
        for m, r in sorted(bad.items()):
            print(f"   {m:28s} {r['status']:12s} {str(r.get('error', ''))[:110]}")
    print(f"{len(pairs)} pairs: " + ", ".join(f"{k} {v}" for k, v in sorted(counts.items())))
    print(f"summary: {SUMMARY}" + ("" if complete else "  (INCOMPLETE: some pairs have not run)"))
    if not complete and not allow_incomplete:
        return 1
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--list", action="store_true", help="write many_lists/probe_tasks_c<cores>.txt")
    g.add_argument("--task", type=int, help="run one line of --tasks (the array index)")
    g.add_argument("--collect", action="store_true", help="write output/_gate/probe_many_summary.json")
    ap.add_argument("--configs", default=str(LISTS / "probe_configs.txt"), help="the configurations to probe")
    ap.add_argument("--tasks", default=str(LISTS / "probe_tasks_c4.txt"), help="the task file of --task")
    ap.add_argument("--method-timeout", type=float, default=1800.0, help="seconds per pair (the paper's 30 minutes)")
    ap.add_argument("--allow-incomplete", action="store_true", help="--collect: accept pairs that have not run")
    ap.add_argument("--pending", action="store_true",
                    help="--list: leave out the pairs with a verdict or a start marker on disk")
    a = ap.parse_args(argv)
    if a.list:
        lists = task_lists(Path(a.configs))
        if a.pending:
            done = on_disk()
            lists = {c: [p for p in ps if p not in done] for c, ps in lists.items()}
            print(f"--pending: {len(done)} pairs already have a verdict or a start marker and are left out")
        for f in LISTS.glob("probe_tasks_c*.txt"):
            f.unlink()
        for cores, pairs in sorted(lists.items()):
            f = LISTS / f"probe_tasks_c{cores}.txt"
            f.write_text("".join(f"{s} {m}\n" for s, m in pairs))
            print(f"{f}: {len(pairs)} pairs, {cores} cores each")
        return 0
    if a.task is not None:
        return run_task(int(a.task), Path(a.tasks), a.method_timeout)
    return collect(a.allow_incomplete, Path(a.configs))


if __name__ == "__main__":
    raise SystemExit(main())
