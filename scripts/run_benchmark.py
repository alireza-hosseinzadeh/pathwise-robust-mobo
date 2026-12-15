"""Run the path-wise robust MOBO benchmark.

Usage:
    python scripts/run_benchmark.py configs/benchmarks/toy_default.json
    python scripts/run_benchmark.py configs/smoke/toy_smoke.json --quick
    python scripts/run_benchmark.py --set METHODS='["mars","rep_ehvi"]' \
        --set ITERATIONS=10

v2.11.2: a run survives a short storage fault. On CSF3 the scratch file system has turned
read-only for moments under running jobs (OSError, errno 30), and seed tasks died on a print
to their Slurm log. A failed write to stdout or stderr is now skipped, and noted in
slurm_logs/io_errors.<job>_<task>.txt when that file can be written. A failed write of a
checkpoint or a report file is retried while the error is one that passes (read-only, I/O
error, stale handle and the like), every PRMOBO_IO_WAIT seconds (20) up to PRMOBO_IO_RETRIES
attempts (30), before the error is raised. Nothing that is computed changes.
"""
import errno
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TRANSIENT = {errno.EROFS, errno.EIO, errno.ESTALE, errno.EAGAIN, errno.EBUSY, errno.ETIMEDOUT,
             errno.ENOTCONN, errno.EINTR}
RETRIES = max(1, int(os.environ.get("PRMOBO_IO_RETRIES", "30")))
WAIT_S = float(os.environ.get("PRMOBO_IO_WAIT", "20"))


class TolerantStream:
    """stdout or stderr whose failed writes are skipped instead of ending the run."""

    def __init__(self, stream, name):
        self._stream, self._name, self._failures = stream, name, 0

    def write(self, text):
        try:
            return self._stream.write(text)
        except OSError as err:
            self._note(err)
            return len(text)

    def writelines(self, lines):
        for line in lines:
            self.write(line)

    def flush(self):
        try:
            self._stream.flush()
        except OSError as err:
            self._note(err)

    def _note(self, err):
        self._failures += 1
        if self._failures not in (1, 10, 100, 1000, 10000):
            return
        job = os.environ.get("SLURM_ARRAY_JOB_ID") or os.environ.get("SLURM_JOB_ID") or "local"
        task = os.environ.get("SLURM_ARRAY_TASK_ID", "0")
        try:
            with open(ROOT / "slurm_logs" / f"io_errors.{job}_{task}.txt", "a") as fh:
                fh.write(f"{time.strftime('%Y-%m-%dT%H:%M:%S')} {self._name}: write failed "
                         f"({self._failures} so far): {repr(err)}\n")
        except OSError:
            pass

    def __getattr__(self, name):
        return getattr(self._stream, name)


def retry_on_storage_fault(fn):
    """fn, called again while it fails with an OSError that passes."""

    def wrapped(*args, **kwargs):
        for attempt in range(1, RETRIES + 1):
            try:
                return fn(*args, **kwargs)
            except OSError as err:
                if err.errno not in TRANSIENT or attempt == RETRIES:
                    raise
                print(f"[io] {fn.__name__}: {repr(err)}; attempt {attempt} of {RETRIES} failed, "
                      f"next in {WAIT_S:.0f} s", file=sys.stderr, flush=True)
                time.sleep(WAIT_S)

    wrapped.__name__, wrapped.__doc__ = fn.__name__, fn.__doc__
    return wrapped


sys.stdout = TolerantStream(sys.stdout, "stdout")
sys.stderr = TolerantStream(sys.stderr, "stderr")
sys.path.insert(0, str(ROOT / "src"))

import prmobo.benchmark.loop as loop  # noqa: E402
from prmobo.config import parse_args_and_load_config  # noqa: E402

# The file writes of a run. They are module globals of loop.py, so the loop calls these.
for _name in ("save_results_checkpoint", "save_run_state", "clear_run_state",
              "write_trajectory_csv", "write_final_summary_csv", "write_aggregate_summary_csv",
              "write_statistical_analysis_csvs", "write_bias_variance_csvs"):
    if hasattr(loop, _name):
        setattr(loop, _name, retry_on_storage_fault(getattr(loop, _name)))


def main() -> None:
    cfg = parse_args_and_load_config()
    loop.run_benchmark(cfg)


if __name__ == "__main__":
    main()
