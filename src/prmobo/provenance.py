"""Environment capture for result artifacts.

Records the library versions and git revision that produced a set of results,
so archived JSON can be matched against a reproduction attempt without relying
on the README.  Import-safe when torch is absent (the ``theory`` subpackage is
numpy-only), and never raises: a field that cannot be determined is reported as
``None`` rather than aborting a completed run.
"""

from __future__ import annotations

import platform
import subprocess
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Dict, Optional

_PACKAGES = ("torch", "botorch", "gpytorch", "numpy", "scipy", "pandas")


def _package_version(name: str) -> Optional[str]:
    try:
        return version(name)
    except PackageNotFoundError:
        return None


def _git_revision() -> Optional[str]:
    repo = Path(__file__).resolve().parents[2]
    try:
        out = subprocess.run(
            ["git", "-C", str(repo), "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            timeout=5,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return out.stdout.strip() or None


def environment_metadata() -> Dict[str, object]:
    """Return the versions and revision to embed alongside a result file."""
    from . import __version__

    return {
        "prmobo": __version__,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "git_revision": _git_revision(),
        "packages": {n: _package_version(n) for n in _PACKAGES},
    }
