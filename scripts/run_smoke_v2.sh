#!/usr/bin/env bash
# Five-minute smoke of every v2 axis (run from the repo root on a machine
# with torch/botorch installed, e.g. an interactive CSF3 session):
#   bash scripts/run_smoke_v2.sh
set -euo pipefail
PY=${PYTHON:-python}

echo "== unit tests (feasibility + q-batch + soft end-to-end) =="
$PY -m pytest tests/test_feasibility.py tests/test_qbatch_greedy.py \
    tests/test_constrained_soft.py -q

echo "== q=4 sequential greedy, toy =="
$PY scripts/run_benchmark.py configs/canonical_toy_q4.json --quick \
    --set METHODS='["rep_ehvi","qnehvi_nominal","random"]' \
    --set OUTPUT_DIR=output_smoke

echo "== feasibility-weighted, constrained Branin-Currin =="
$PY scripts/run_benchmark.py configs/canonical_bc_soft.json --quick \
    --set METHODS='["rep_ehvi","qnehvi_nominal"]' \
    --set OUTPUT_DIR=output_smoke

echo "== soft + q=4 combined =="
$PY scripts/run_benchmark.py configs/canonical_bc_soft_q4.json --quick \
    --set METHODS='["rep_ehvi"]' --set OUTPUT_DIR=output_smoke

echo "== ICM and PCA-LMC surrogates =="
$PY scripts/run_benchmark.py configs/canonical_gmm2_icm.json --quick \
    --set METHODS='["rep_ehvi","mars"]' --set OUTPUT_DIR=output_smoke
$PY scripts/run_benchmark.py configs/canonical_gmm2_pca_lmc.json --quick \
    --set METHODS='["rep_ehvi","mars"]' --set OUTPUT_DIR=output_smoke

echo "== masking-mode regression guard (q=1 default path) =="
$PY scripts/run_benchmark.py configs/canonical_bc.json --quick \
    --set METHODS='["mars","rep_ehvi"]' --set OUTPUT_DIR=output_smoke

echo "ALL SMOKE PASSES"
