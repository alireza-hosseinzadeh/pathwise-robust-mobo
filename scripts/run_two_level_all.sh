#!/usr/bin/env bash
# Two-level (25 init x 2 run seeds) MARS-vs-Rep-EHVI variance protocol for
# every benchmark family; the Toy instance is the executed one in the paper.
set -euo pipefail
cd "$(dirname "$0")/.."
for cfg in configs/canonical_*_twolevel.json; do
  echo "== $cfg =="
  python -m prmobo.benchmark.run --config "$cfg" "$@"
done
