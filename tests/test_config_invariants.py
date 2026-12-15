"""Configuration and packaging invariants -- no torch required.

These run on a bare login node, before the conda environment exists, which is
exactly when you want to know that a configuration would produce a flat zero.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------------------
# 3. The seed-directory glob (354 rows merged into the wrong configuration)
# ---------------------------------------------------------------------------

def test_seed_dir_pattern_rejects_sibling_configs():
    """"canonical_bc_s*" must not match "canonical_bc_soft_s3"."""
    pattern = re.compile(r"^canonical_bc_s\d+$")
    assert pattern.match("canonical_bc_s3")
    assert pattern.match("canonical_bc_s41")
    assert not pattern.match("canonical_bc_soft_s3")
    assert not pattern.match("canonical_bc_soft_q4_s7")
    assert not pattern.match("canonical_bc_nw16_s3")


def test_merge_seeds_uses_the_strict_pattern():
    source = (ROOT / "scripts" / "merge_seeds.py").read_text()
    assert "def seed_dirs" in source
    assert 'glob.glob(str(ROOT / "output" / f"{stem}_s*"))' not in source


# ---------------------------------------------------------------------------
# 4. Configuration invariants
# ---------------------------------------------------------------------------

def _configs():
    return sorted((ROOT / "configs").glob("canonical_*.json"))


def test_every_config_declares_a_reference_point_mode():
    for path in _configs():
        cfg = json.loads(path.read_text())
        assert cfg.get("REFERENCE_POINT_MODE") in {"config", "auto",
                                                   "validate"}, path.name


def test_unattainable_problems_derive_their_reference_point():
    """The nine families that produced EHVR = 0 for every run must no longer
    carry a hand-set reference point."""
    broken = {"bnh", "srn", "osy", "welded_beam", "dh1", "dh2", "dh3", "dh4"}
    for path in _configs():
        cfg = json.loads(path.read_text())
        if str(cfg.get("FUNCTION_NAME", "")).lower() in broken:
            assert cfg.get("REFERENCE_POINT") is None, path.name
            assert cfg["REFERENCE_POINT_MODE"] == "auto", path.name


def test_every_config_bounds_its_hvi_broadcast():
    for path in _configs():
        cfg = json.loads(path.read_text())
        assert int(cfg["HVI_MAX_ELEMENTS"]) > 0, path.name
        # 0 means "same as OPT_BATCH_LIMIT"; anything else must be sane.
        assert 0 <= int(cfg.get("OPT_INIT_BATCH_LIMIT", 0)) <= 64, path.name


def test_no_config_keeps_a_zero_reference_point():
    """[0, 0] under negation cannot be dominated by any non-negative
    objective; BNH and SRN shipped exactly that."""
    for path in _configs():
        cfg = json.loads(path.read_text())
        ref = cfg.get("REFERENCE_POINT")
        if ref is not None:
            assert any(abs(float(v)) > 0.0 for v in ref), path.name


# ---------------------------------------------------------------------------
# 5. Memory tiers: the Python table and the shell submitter must agree
# ---------------------------------------------------------------------------

def _shell_cores(stem: str) -> int:
    """Re-implement the case block in scripts/submit_one_config.sh."""
    import fnmatch
    src = (ROOT / "scripts" / "submit_one_config.sh").read_text()
    block = src[src.index("case \"${STEM}\" in", src.index("Cores per task")):]
    block = block[:block.index("esac")]
    for line in block.splitlines():
        line = line.strip()
        if not line or line.startswith("#") or ")" not in line:
            continue
        patterns, rest = line.split(")", 1)
        cores = int(rest.split("C=")[1].split(";")[0].strip())
        for pat in patterns.split("|"):
            if fnmatch.fnmatch(stem, pat.strip()):
                return cores
    raise AssertionError(f"no tier for {stem}")


def test_memory_tiers_match_the_submitter():
    # Load the module file directly: importing the package would pull in
    # torch, and this test must run on a bare login node.
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "memory_tiers", ROOT / "src" / "prmobo" / "utils" / "memory_tiers.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    cores_for = mod.cores_for
    for path in _configs():
        stem = path.stem
        assert cores_for(stem) == _shell_cores(stem), stem
