"""Memory tiers by configuration family -- the single source of truth.

``scripts/submit_one_config.sh`` requests cores per family, and on the CSF3
multicore partition cores are what buy memory (about 8 GB each).  The probes
that guard the campaign need the same numbers so that "over budget" means
"would be OOM-killed at the tier it will actually run on".  Both read from
here; the shell script mirrors :func:`cores_for` and is checked against it by
``tests/test_config_invariants.py``.
"""

from __future__ import annotations

GB_PER_CORE = 8.0
# Headroom below the cgroup limit before a probe calls a method over budget.
# The kernel's own accounting, page cache and the Python heap's slack all
# live in that gap.
HEADROOM_GB = 4.0


def cores_for(stem: str) -> int:
    """Cores requested for ``stem``; mirrors the case block in the submitter."""
    if "nw96" in stem or "nw128" in stem:
        return 8
    if "_q4" in stem or "_q8" in stem or "nw64" in stem:
        return 6
    return 4


def budget_gb(stem: str, cores: int | None = None) -> float:
    """Peak RSS a task on ``stem`` may reach before it is at risk."""
    c = int(cores) if cores else cores_for(stem)
    return c * GB_PER_CORE - HEADROOM_GB
