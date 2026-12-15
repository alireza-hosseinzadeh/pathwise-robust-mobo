"""Apply the probe's 30-minute limit to the measured time of each probed step (many-objective study).

The probe of the many-objective study (scripts/probe_many.py) runs one acquisition step per
(configuration, method) at the final design size and rules a method out where the step takes 30
minutes or more. The limit is a SIGALRM that raises MethodTimeout in scripts/stress_probe.py, and
MethodTimeout derives from Exception. The optimizer's fallback in benchmark/loop.py catches every
Exception, so a step whose alarm fired inside optimize_acqf went on with the candidate-set search
and was recorded as "ok" after 34 to 39 minutes. This script was run once on CSF3 after the probe
(24 November 2026): it sets every "ok" row of 1,800 s or more to TOO SLOW, keeps the rows as probed
in output/_gate/probe_many_raw/, and reports whether each log carries the timer message. It
changed 39 pairs, none of them a PSHI method. The configurations of the study (configs/, made by
make_many_configs.py --probe) were generated after it.

Run from the package folder, after the probe and before the configurations are made:

    python scripts/apply_time_limit.py
    python scripts/probe_many.py --collect > probe_collect.txt; tail -2 probe_collect.txt
    python scripts/make_many_configs.py --probe output/_gate/probe_many_summary.json

Running it twice changes nothing the second time. For a probe that has not run yet, the better fix
is in scripts/stress_probe.py: class MethodTimeout(BaseException).
"""
import glob, json, os, re, shutil

LIMIT = 1800.0
ROWS, RAW = "output/_gate/probe_many", "output/_gate/probe_many_raw"
where = {}
for f in glob.glob("many_lists/probe_tasks_c*.txt"):
    cores = re.search(r"_c(\d+)\.txt$", f).group(1)
    for i, p in enumerate(l.split() for l in open(f) if l.strip()):
        where[tuple(p)] = (cores, i)
logs = sorted(os.listdir("slurm_logs"))
changed = []
for f in sorted(glob.glob(f"{ROWS}/*__*.json")):
    row = json.load(open(f))
    if row.get("status") not in ("ok",) or (row.get("seconds") or 0) < LIMIT:
        continue
    os.makedirs(RAW, exist_ok=True)
    shutil.copy2(f, os.path.join(RAW, os.path.basename(f)))
    stem, method = row["config"], row["method"]
    caught = False
    if (stem, method) in where:
        cores, i = where[(stem, method)]
        for lf in logs:
            if re.fullmatch(rf"probe_many_c{cores}\.\d+_{i}\.(out|err)", lf):
                caught = caught or f"no result within {LIMIT:.0f} s" in open(f"slurm_logs/{lf}", errors="replace").read()
    row.update(status="TOO SLOW", status_as_probed="ok",
               error=f"one step took {row['seconds']:.0f} s, over the {LIMIT:.0f} s limit; the optimizer's "
                     "fallback caught the probe's timer, so the limit is applied to the measured time")
    with open(f, "w") as out:
        json.dump(row, out, indent=1)
    changed.append((stem, method, row["seconds"], caught))
for stem, method, s, caught in changed:
    print(f"  {stem:24s} {method:22s} {s / 60:5.1f} min   timer message in its log: {'yes' if caught else 'NO'}")
print(f"{len(changed)} pairs set to TOO SLOW (the rows as probed are kept in {RAW}/)")
own = sorted({m for _, m, _, _ in changed if m.startswith("pshi_")})
print("PSHI methods among them: " + (", ".join(own) if own else "none"))
