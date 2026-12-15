#!/usr/bin/env python3
"""Per configuration, the methods whose runs v2.9.8 repeats (the rule of scripts/prune_runs_for_rerun.py,
applied to the campaign's configuration files). Writes affected_v298.json: {stem: [methods]}."""
import glob, json, os, re, sys
src = open(sys.argv[1]).read()                      # scripts/prune_runs_for_rerun.py
ns = {}
exec("from typing import Dict, Set, List\nimport re\nSUPERSEDED_POSITION=set()\n" + src[src.index("PSHI_FORMS ="):src.index("def checkpoint_files")], ns)
out = {}
for f in sorted(glob.glob(os.path.join(sys.argv[2], "*.json"))):   # the configuration folder
    s = os.path.basename(f)[:-5]
    if not ns["PAPER_FAMILIES"].match(s) or ns["GENERATOR_SKIPS"].search(s): continue
    a = sorted(ns["affected_methods"](json.load(open(f))))
    if a: out[s] = a
json.dump(out, open("affected_v298.json", "w"), indent=1)
print(len(out), "configurations with affected methods")
