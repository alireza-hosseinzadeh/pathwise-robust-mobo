#!/bin/bash
# One-time environment setup. Run ON THE LOGIN NODE (it needs internet).
#
#   bash scripts/bootstrap_env.sh          # creates conda env "prmobo" (default)
#   bash scripts/bootstrap_env.sh bo       # installs into your EXISTING env "bo"
#                                          #   (then: export PRMOBO_ENV=bo before submitting,
#                                          #    or add it to your ~/.bashrc)
#
# Installs CPU-only PyTorch (recommended for this workload) unless the env
# already has a working torch, plus the pinned requirements and the prmobo
# package in editable mode.
#
# Note (v2.11.1): on CSF3 the job scripts do not use this environment unless
# PRMOBO_ENV names it. By default they use the Python of the anaconda module
# with the packages of the user site (README_MANY.md, "The Python the jobs use").
set -euo pipefail
module purge
module load apps/binapps/anaconda3/2023.09

ENV_NAME="${1:-${PRMOBO_ENV:-prmobo}}"
if conda env list | grep -qE "^${ENV_NAME} |/${ENV_NAME}$"; then
  echo "Using existing conda env '${ENV_NAME}'."
else
  echo "Creating conda env '${ENV_NAME}' (python 3.12)..."
  conda create -y -n "${ENV_NAME}" python=3.12
fi
# v2.11.1: with an environment already active in the calling shell, conda takes the activation
# below for a re-activation and leaves the module's Python first on the path. pip then installs
# into the user site of that Python (~/.local) and not into the environment, without a word. So
# the inherited conda state is cleared first, and the result is checked.
unset CONDA_PREFIX CONDA_SHLVL CONDA_DEFAULT_ENV CONDA_PROMPT_MODIFIER
source activate "${ENV_NAME}"
if [[ "$(python -c 'import os, sys; print(os.path.realpath(sys.prefix))')" != "$(realpath "${CONDA_PREFIX}")" ]]; then
  echo "ERROR: after activating '${ENV_NAME}', python is $(command -v python), not the environment's."
  echo "  Nothing was installed. See README_MANY.md, 'The Python the jobs use'."
  exit 3
fi

if python -c "import torch" 2>/dev/null; then
  echo "torch already present in '${ENV_NAME}' -- keeping it."
else
  pip install torch --index-url https://download.pytorch.org/whl/cpu
fi
pip install -r requirements.txt
pip install -e .

python - <<'PY'
import torch, botorch, gpytorch, prmobo
from prmobo.acquisitions.registry import available_methods
print("torch", torch.__version__, "| cuda:", torch.cuda.is_available())
print("botorch", botorch.__version__, "| gpytorch", gpytorch.__version__)
print("prmobo OK |", len(available_methods()), "methods registered")
PY
echo
echo "Environment '${ENV_NAME}' ready."
if [ "${ENV_NAME}" != "prmobo" ]; then
  echo "REMEMBER before every submission session:  export PRMOBO_ENV=${ENV_NAME}"
fi
echo "Next:  bash scripts/preflight.sh"
