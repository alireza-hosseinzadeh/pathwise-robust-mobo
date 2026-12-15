#!/bin/bash
# Sanity checks before submitting. Run on the login node from the package root.
#   bash scripts/preflight.sh
set -u
pass=0; fail=0
chk(){ if eval "$2" >/dev/null 2>&1; then echo "PASS  $1"; pass=$((pass+1));
       else echo "FAIL  $1  -- $3"; fail=$((fail+1)); fi }

chk "sbatch available"            "command -v sbatch" "not on a Slurm login node?"
chk "package root"                "test -f scripts/run_benchmark.py" "cd into the unzipped package first"
chk "anaconda module loads"       "module load apps/binapps/anaconda3/2023.09" "check 'module avail anaconda'"
module load apps/binapps/anaconda3/2023.09 2>/dev/null
ENV="${PRMOBO_ENV:-prmobo}"
chk "conda env '${ENV}' exists"   "conda env list | grep -q \"^${ENV} \\|/${ENV}\$\"" "run: bash scripts/bootstrap_env.sh (or export PRMOBO_ENV=<your env>)"
chk "prmobo imports in '${ENV}'"  "conda run -n ${ENV} python -c 'import prmobo, torch, botorch'" "run: bash scripts/bootstrap_env.sh"
chk "initial-design archives"     "test \$(ls output/shared_initial_conditions/*.pt 2>/dev/null | wc -l) -ge 30" "archives missing -- re-unzip the package"
chk "configs parse"               "conda run -n ${ENV} python - <<'PY'
import glob, json, sys
sys.path.insert(0, 'src')
from prmobo.config import parse_args_and_load_config
for p in sorted(glob.glob('configs/canonical_*.json'))[:5]:
    sys.argv=['x', p]; parse_args_and_load_config()
PY" "config parse error -- see message above"
chk "reporting AUC (numpy compat)"  "conda run -n ${ENV} python - <<'PY'
import sys
sys.path.insert(0, 'src')
from prmobo.benchmark.reporting import trapezoidal_auc
assert abs(trapezoidal_auc([0.0, 1.0, 2.0]) - 2.0) < 1e-12
PY" "numpy API mismatch in reporting -- is the trapezoid shim present?"

chk "sampler dimension guard"     "conda run -n ${ENV} python -c \"import sys; sys.path.insert(0, 'src'); from prmobo.utils.samplers import DimensionSafeNormalSampler, SOBOL_MAX_DIM; from botorch.sampling.normal import SobolQMCNormalSampler; assert SOBOL_MAX_DIM == 21201 and issubclass(DimensionSafeNormalSampler, SobolQMCNormalSampler)\"" "prmobo.utils.samplers missing or broken -- re-unzip the package"

# The reference-point audit is the check that would have caught the v2.2.1
# failure before 5,600 runs were spent producing zeros. It exits non-zero if
# any configuration's reference point cannot be dominated.
echo
echo "== reference-point audit =="
if conda run -n ${ENV} python scripts/calibrate_reference_points.py --write-cache; then
    echo "PASS  every configuration has an attainable reference point"
    pass=$((pass+1))
else
    echo "FAIL  at least one configuration would produce EHVR = 0 everywhere"
    echo "      -- see the list above; do NOT submit until it is empty"
    fail=$((fail+1))
fi

echo; echo "${pass} passed, ${fail} failed"
echo "(If earlier jobs FAILED in ~8s with ExitCode 1:0 in sacct, that is the"
echo " missing-env signature the checks above diagnose.)"
mkdir -p output/_gate
if [ ${fail} -eq 0 ]; then
    touch output/_gate/preflight_ok
    echo "Ready. Next: bash scripts/run_pipeline.sh"
else
    rm -f output/_gate/preflight_ok
fi
echo
