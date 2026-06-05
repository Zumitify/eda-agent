"""Isolated subprocess execution for generated analysis code.

The child process:
- runs ``sys.executable -I`` (isolated mode: no env vars, no user site)
- gets resource limits via ``resource.setrlimit`` (CPU, address space, fsize)
- works inside a scratch directory; charts go to ``<scratch>/charts``
- receives the dataset path and loads it as ``df`` before user code runs
- writes ``result`` back via a pickle file in the scratch dir

The parent enforces a wall-clock timeout with ``subprocess.run(timeout=...)``.
"""

from __future__ import annotations

import json
import pickle
import subprocess
import sys
import tempfile
import textwrap
import time
from pathlib import Path

import structlog

from eda_agent.models import ExecutionResult, SandboxConfig

log = structlog.get_logger()

MAX_CAPTURE = 20_000  # chars of stdout/stderr kept

# Template for the driver script that wraps user code inside the sandbox.
_DRIVER = """\
import json, pickle, sys

def _set_limits(cpu_seconds, memory_mb):
    try:
        import resource
        resource.setrlimit(resource.RLIMIT_CPU, (cpu_seconds, cpu_seconds))
        try:
            mem = memory_mb * 1024 * 1024
            resource.setrlimit(resource.RLIMIT_AS, (mem, mem))
        except (ValueError, OSError):
            pass  # RLIMIT_AS unsupported on some platforms (incl. macOS)
        resource.setrlimit(resource.RLIMIT_FSIZE, (64 * 1024 * 1024,) * 2)
    except ImportError:
        pass  # Windows: rely on wall-clock timeout only

PARAMS = json.loads(sys.argv[1])
_set_limits(PARAMS["cpu_seconds"], PARAMS["memory_mb"])

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np

CHART_DIR = PARAMS["chart_dir"]

if PARAMS["dataset"].endswith(".parquet"):
    df = pd.read_parquet(PARAMS["dataset"])
else:
    df = pd.read_csv(PARAMS["dataset"])
if PARAMS.get("sample_rows") and len(df) > PARAMS["sample_rows"]:
    df = df.sample(n=PARAMS["sample_rows"], random_state=0).reset_index(drop=True)

result = None
fig = None

# ---------------- user code ----------------
{user_code}
# --------------------------------------------

import os
charts = []
if fig is not None:
    p = os.path.join(CHART_DIR, "chart_fig.png")
    fig.savefig(p, dpi=110, bbox_inches="tight")
    charts.append(p)
for num in plt.get_fignums():
    f = plt.figure(num)
    if fig is not None and f is fig:
        continue
    p = os.path.join(CHART_DIR, f"chart_{{num:02d}}.png")
    f.savefig(p, dpi=110, bbox_inches="tight")
    charts.append(p)

def _picklable(value):
    try:
        return pickle.loads(pickle.dumps(value))
    except Exception:
        return repr(value)

with open(PARAMS["result_path"], "wb") as fh:
    pickle.dump({{"result": _picklable(result), "charts": charts}}, fh)
"""


class Executor:
    def __init__(self, config: SandboxConfig | None = None):
        self.config = config or SandboxConfig()

    def execute(
        self,
        source: str,
        dataset_path: str | Path,
        scratch_dir: str | Path | None = None,
        sample_rows: int | None = None,
    ) -> ExecutionResult:
        """Run ``source`` against the dataset in an isolated subprocess."""
        start = time.monotonic()
        own_scratch = scratch_dir is None
        scratch = Path(scratch_dir) if scratch_dir else Path(tempfile.mkdtemp(prefix="eda_sbx_"))
        scratch.mkdir(parents=True, exist_ok=True)
        chart_dir = scratch / "charts"
        chart_dir.mkdir(exist_ok=True)
        result_path = scratch / "result.pkl"
        driver_path = scratch / "driver.py"

        driver = _DRIVER.format(user_code=textwrap.indent(source, "") )
        driver_path.write_text(driver)

        params = json.dumps(
            {
                "cpu_seconds": self.config.cpu_seconds,
                "memory_mb": self.config.memory_mb,
                "dataset": str(Path(dataset_path).resolve()),
                "chart_dir": str(chart_dir),
                "result_path": str(result_path),
                "sample_rows": sample_rows,
            }
        )

        try:
            proc = subprocess.run(
                [sys.executable, "-I", str(driver_path), params],
                capture_output=True,
                text=True,
                timeout=self.config.timeout_s,
                cwd=str(scratch),
            )
        except subprocess.TimeoutExpired as e:
            return ExecutionResult(
                ok=False,
                stdout=(e.stdout or "")[:MAX_CAPTURE] if isinstance(e.stdout, str) else "",
                stderr=(e.stderr or "")[:MAX_CAPTURE] if isinstance(e.stderr, str) else "",
                elapsed_ms=int((time.monotonic() - start) * 1000),
                error=f"timed out after {self.config.timeout_s}s",
                error_type="Timeout",
            )

        elapsed_ms = int((time.monotonic() - start) * 1000)
        stdout = proc.stdout[:MAX_CAPTURE]
        stderr = proc.stderr[:MAX_CAPTURE]

        if proc.returncode != 0:
            return ExecutionResult(
                ok=False,
                stdout=stdout,
                stderr=stderr,
                elapsed_ms=elapsed_ms,
                error=_last_traceback_line(stderr) or f"exit code {proc.returncode}",
                error_type=_error_type(stderr) or "NonZeroExit",
            )

        result_value = None
        charts: list[str] = []
        if result_path.exists():
            try:
                with open(result_path, "rb") as fh:
                    payload = pickle.load(fh)
                result_value = payload.get("result")
                charts = payload.get("charts", [])
            except Exception as e:  # corrupt pickle — keep stdout anyway
                log.warning("sandbox.result_unpickle_failed", error=str(e))

        return ExecutionResult(
            ok=True,
            stdout=stdout,
            stderr=stderr,
            result=result_value,
            chart_paths=charts,
            elapsed_ms=elapsed_ms,
        )


def _last_traceback_line(stderr: str) -> str | None:
    lines = [l for l in stderr.strip().splitlines() if l.strip()]
    return lines[-1] if lines else None


def _error_type(stderr: str) -> str | None:
    last = _last_traceback_line(stderr)
    if last and ":" in last:
        head = last.split(":", 1)[0].strip()
        if head.isidentifier() or "." in head:
            return head
    if last == "Killed" or "MemoryError" in (last or ""):
        return "MemoryError"
    return None
