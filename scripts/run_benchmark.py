#!/usr/bin/env python3
"""Run the path-wise robust MOBO benchmark.

Usage:
    python scripts/run_benchmark.py configs/benchmarks/toy_default.json
    python scripts/run_benchmark.py configs/smoke/toy_smoke.json --quick
    python scripts/run_benchmark.py --set METHODS='["mars","rep_ehvi"]' \
        --set ITERATIONS=10
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from prmobo.benchmark.loop import run_benchmark  # noqa: E402
from prmobo.config import parse_args_and_load_config  # noqa: E402


def main() -> None:
    cfg = parse_args_and_load_config()
    run_benchmark(cfg)


if __name__ == "__main__":
    main()
