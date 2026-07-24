#!/usr/bin/env bash
# Crossed 2x2x2 ablation grid (set utility x direction mechanism x budget)
# plus the union-target ablation Rep-UHVI, on the Toy and GMM(2,2) problems.
set -euo pipefail
cd "$(dirname "$0")/.."
for cfg in configs/abl_grid_toy.json configs/abl_grid_gmm2.json; do
  python -m prmobo.benchmark.run --config "$cfg" "$@"
done
