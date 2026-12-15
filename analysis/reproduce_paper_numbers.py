#!/usr/bin/env python3
"""Rebuild every table and quoted number of the paper's experiments from the released per-seed summaries.

    python analysis/reproduce_paper_numbers.py --work <empty folder>
    python analysis/reproduce_paper_numbers.py --work <empty folder> --paper paper_pshi.tex --supplement supplement_pshi.tex

Needs Python 3.9 or later with numpy, pandas and scipy (no torch). Run it from the repository root.

The steps are the ones of analysis/README.md, in this order:
  1. results/results_v298.zip is unpacked to <work>/campaign. It holds the merged per-seed summaries
     (output/<configuration>/final_summary.csv) of the complete third campaign, re-scored by v2.9.8,
     and the re-score checks (rescore_check_v298.csv).
  2. scripts/install_union_v298.py puts the union-MVaR column of every summary on the v2.9.8 evaluator.
     A copy of this state is kept as <work>/prefactor (the summaries before the factor re-score).
  3. results/results_factor.zip and results/results_factor_gmm4.zip are unpacked over it: the 151
     summaries with the factor yardstick installed and the 92 PSHI-F configurations (pilot_factor_*).
     results/draws_v298.zip adds the yardstick at 2,048 draws for the draw check.
  4. The analysis scripts write their tables and numbers to <work>/out: stage3_tables.py (every table of
     the third campaign and text_numbers.json), report_now_v298.py --complete, premium_vs_rival.py,
     report_draws_check.py, report_factor_pilot.py, the reports of the add-on experiments
     (report_regime_controlled.py, report_capped.py, report_common_suite.py, report_v297_checks.py)
     and nw_sweep.py.
  5. With --paper and --supplement (the LaTeX sources of the manuscript, which this repository does not
     hold), verify_stage3_text.py checks every number quoted in the text against these outputs and
     exits with the number of failed checks.
  6. The two data files of figure_code/ that these scripts write (problem_method_means.csv and
     text_numbers.json) are compared with the copies that figure_code/make_paper_figures.py reads.

Every step runs as its own process, and the script stops at the first step that fails.
"""
import argparse, filecmp, json, os, shutil, subprocess, sys, zipfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def run(args, cwd=None, allow=(0,)):
    print("$ " + " ".join(os.path.relpath(a, ROOT) if os.path.isabs(a) and a.startswith(ROOT) else a for a in args), flush=True)
    p = subprocess.run([sys.executable] + args, cwd=cwd or ROOT)
    if p.returncode not in allow:
        raise SystemExit(f"step failed with exit status {p.returncode}")
    return p.returncode


def unzip(name, dest):
    with zipfile.ZipFile(os.path.join(ROOT, "results", name)) as z:
        for info in z.infolist():
            target = os.path.normpath(os.path.join(dest, info.filename))
            if not target.startswith(os.path.normpath(dest) + os.sep):
                raise SystemExit(f"{name}: member outside the target folder: {info.filename}")
        z.extractall(dest)
        return len(z.infolist())


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--work", required=True, help="an empty or new folder for the unpacked results and the outputs")
    ap.add_argument("--paper", default="", help="paper_pshi.tex, to check the numbers quoted in the paper")
    ap.add_argument("--supplement", default="", help="supplement_pshi.tex, to check the numbers quoted in the supplement")
    a = ap.parse_args()
    work = os.path.abspath(a.work)
    if os.path.exists(work) and os.listdir(work):
        raise SystemExit(f"{work} is not empty")
    camp, pre, out = (os.path.join(work, d) for d in ("campaign", "prefactor", "out"))
    os.makedirs(out)
    A, S = os.path.join(ROOT, "analysis"), os.path.join(ROOT, "scripts")
    R = os.path.join(camp, "output")

    print(f"1. results_v298.zip: {unzip('results_v298.zip', camp)} files")
    print("2. union-MVaR column on the v2.9.8 evaluator")
    run([os.path.join(S, "install_union_v298.py"), "--results", R])
    shutil.copytree(camp, pre)
    print(f"3. results_factor.zip: {unzip('results_factor.zip', camp)} files, results_factor_gmm4.zip: "
          f"{unzip('results_factor_gmm4.zip', camp)} file, draws_v298.zip: {unzip('draws_v298.zip', camp)} files")

    print("4. tables and numbers")
    run([os.path.join(A, "stage3_tables.py"), "--results", R, "--out", out])
    run([os.path.join(A, "report_now_v298.py"), "--complete", "--results", R, "--checks", R, "--out", out])
    run([os.path.join(A, "premium_vs_rival.py"), "--results", R, "--out", out])
    run([os.path.join(S, "report_draws_check.py"), "--results", R, "--tex", os.path.join(out, "draws_check.tex")])
    run([os.path.join(S, "report_factor_pilot.py"), "--results", R, "--tex", os.path.join(out, "pilot.tex"),
         "--json", os.path.join(out, "factor_verdicts.json")])
    for script, tex in (("report_regime_controlled.py", "regctrl.tex"), ("report_capped.py", "capped.tex"),
                        ("report_common_suite.py", "common_suite.tex"), ("report_v297_checks.py", "v297_checks.tex")):
        run([os.path.join(S, script), "--results", R, "--tex", os.path.join(out, tex)])
    # nw_sweep.py writes tab_nw_rows.tex next to itself, so a copy of it runs in <work>/out
    shutil.copyfile(os.path.join(A, "nw_sweep.py"), os.path.join(out, "nw_sweep.py"))
    run([os.path.join(out, "nw_sweep.py"), "--results", R], cwd=out)

    status = 0
    if a.paper and a.supplement:
        print("5. the numbers quoted in the manuscript")
        status = run([os.path.join(A, "verify_stage3_text.py"),
                      "--numbers", os.path.join(out, "text_numbers.json"),
                      "--now", os.path.join(out, "text_numbers_now.json"),
                      "--means", os.path.join(out, "problem_method_means.csv"),
                      "--premium", os.path.join(out, "premium_vs_rival.json"),
                      "--draws-tex", os.path.join(out, "draws_check.tex"),
                      "--results", R, "--paper", os.path.abspath(a.paper),
                      "--supplement", os.path.abspath(a.supplement),
                      "--factor-json", os.path.join(out, "factor_verdicts.json"),
                      "--results-prefactor", os.path.join(pre, "output")], allow=range(256))
        print(f"   verify_stage3_text.py: {status} failed checks")
    else:
        print("5. skipped (give --paper and --supplement to check the manuscript's numbers)")

    print("6. the data files of figure_code/")
    for name in ("problem_method_means.csv", "text_numbers.json"):
        mine, theirs = os.path.join(out, name), os.path.join(ROOT, "figure_code", "data", name)
        if name.endswith(".json"):
            same = json.load(open(mine)) == json.load(open(theirs))
        else:
            same = filecmp.cmp(mine, theirs, shallow=False)
        print(f"   {name}: {'identical to' if same else 'DIFFERS from'} figure_code/data/{name}")
        status += 0 if same else 1
    print("done" if status == 0 else f"done, {status} problem(s)")
    sys.exit(min(status, 255))


if __name__ == "__main__":
    main()
