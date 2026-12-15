"""Numbers of Section S7.22 (how the many-objective campaign runs), written as LaTeX macros.

    python many_campaign_facts.py [--out ../../many_campaign_facts.tex]

Reads, in data/ next to this script:
  ops_facts.csv        operational facts recorded on CSF3 (macro, value, source), as collected on
                       30 November 2026 for the progress slides
  config_methods.csv   the method list of each of the 388 configurations after the probe
  main.txt             the 35 configurations of the main family
and writes many_campaign_facts.tex, which supplement_pshi.tex reads. Python standard library only.
"""
import argparse
import collections
import csv
import os

HERE = os.path.dirname(os.path.abspath(__file__))


def number(x):
    """LaTeX form of a count or a decimal, with a thin group separator above 999."""
    v = float(x)
    if v.is_integer():
        s = f"{int(v):,}".replace(",", "{,}")
    else:
        s = f"{v:g}"
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=os.path.join(HERE, "data"))
    ap.add_argument("--out", default=os.path.join(HERE, "..", "..", "many_campaign_facts.tex"))
    a = ap.parse_args()

    facts = {r["macro"]: r["value"] for r in csv.DictReader(open(os.path.join(a.data, "ops_facts.csv"), encoding="utf-8"))}
    pairs, ok, slow, killed = (int(facts[k]) for k in ("ProbePairs", "ProbeOk", "ProbeSlow", "ProbeKilled"))
    if ok + slow + killed != pairs:
        raise SystemExit(f"probe counts do not add up: {ok} + {slow} + {killed} != {pairs}")

    main_configs = [l.strip() for l in open(os.path.join(a.data, "main.txt"), encoding="utf-8") if l.strip()]
    n_methods = {r["config"]: int(r["n_methods"]) for r in csv.DictReader(open(os.path.join(a.data, "config_methods.csv"), encoding="utf-8"))}
    missing = [c for c in main_configs if c not in n_methods]
    if missing:
        raise SystemExit("configurations without a method list: " + ", ".join(missing))
    sizes = [n_methods[c] for c in main_configs]
    mode, mode_count = collections.Counter(sizes).most_common(1)[0]

    macros = {
        "manyProbePairs": number(pairs), "manyProbeOk": number(ok), "manyProbeSlow": number(slow),
        "manyProbeKilled": number(killed), "manyTimerPairs": number(facts["TimerPairs"]),
        "manyReadOnlySeeds": number(facts["ReadOnlySeeds"]),
        "manyZOBefore": number(facts["ZOAlgoBefore"]), "manyZOAfter": number(facts["ZOAlgoAfter"]),
        "manyMainConfigs": number(len(main_configs)), "manyFieldMin": number(min(sizes)),
        "manyFieldMax": number(max(sizes)), "manyFieldMode": number(mode), "manyFieldModeCount": number(mode_count),
    }
    with open(a.out, "w", encoding="utf-8") as fh:
        fh.write("% Numbers of Section S7.22, written by results_code/many_campaign/many_campaign_facts.py.\n")
        fh.write("% Do not edit by hand.\n")
        for k, v in macros.items():
            fh.write(f"\\newcommand{{\\{k}}}{{{v}}}\n")
    for k, v in macros.items():
        print(f"{k:22s} {v}")
    print(f"wrote {os.path.abspath(a.out)}")


if __name__ == "__main__":
    main()
