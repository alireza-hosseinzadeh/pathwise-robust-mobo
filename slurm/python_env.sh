# Sourced by every job script of this folder, after the anaconda module is loaded (v2.11.1).
# It decides which Python the job uses and checks that this Python has the packages.
#
# Default: the Python of the anaconda module (3.11.5 on CSF3), which finds torch, BoTorch and
# GPyTorch in the user site, ~/.local/lib/python3.11/site-packages. Every CSF3 campaign of the
# paper has run on this Python. No conda environment is activated.
#
# PRMOBO_ENV=<name> activates that conda environment instead. A job inherits the environment
# of the shell that submitted it. With an environment active there, conda takes the activation
# below for a re-activation and leaves the module's Python first on the path. So the inherited
# conda state is cleared first, and the job then gets the environment's own Python.
#
# PRMOBO_NEEDS lists the packages the job needs (default: torch botorch gpytorch moocore). A
# job on a Python without them stops here with exit code 3, before it writes anything.
if [[ -n "${PRMOBO_ENV:-}" ]]; then
    unset CONDA_PREFIX CONDA_SHLVL CONDA_DEFAULT_ENV CONDA_PROMPT_MODIFIER
    if ! source activate "${PRMOBO_ENV}" 2>/dev/null; then
        echo "ERROR: the conda environment '${PRMOBO_ENV}' (PRMOBO_ENV) could not be activated."
        conda env list 2>/dev/null || true
        exit 3
    fi
fi
python - ${PRMOBO_NEEDS:-torch botorch gpytorch moocore} <<'PY' || exit 3
import importlib.util
import sys

missing = [m for m in sys.argv[1:] if importlib.util.find_spec(m) is None]
print(f"python: {sys.executable} {sys.version.split()[0]}", flush=True)
if missing:
    print(f"ERROR: this Python has no {', '.join(missing)}. README_MANY.md, 'The Python the jobs use', "
          "says how to install a package for it, or how to point the jobs at a conda environment.", flush=True)
    sys.exit(3)
PY
