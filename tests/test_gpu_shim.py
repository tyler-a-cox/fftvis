"""Run the tests in ``tests/gpu_shim/`` with cupy/cufinufft shimmed onto numpy/finufft.

The shim replaces ``sys.modules`` entries, so those tests run in one pytest
subprocess. When this run is measured by coverage (``pytest --cov``), the
subprocess is run under ``coverage run --parallel-mode`` with the same
configuration and data file, and pytest-cov combines its data into the report.
"""

import os
import subprocess
import sys
from pathlib import Path

import pytest

import _gpu_shim

SHIM_TESTS = Path(__file__).resolve().parent / "gpu_shim"


def _coverage_prefix() -> list:
    """``coverage run`` arguments matching the active coverage session, if any."""
    try:
        import coverage
    except ImportError:  # pragma: no cover
        return []
    cov = coverage.Coverage.current()
    if cov is None:
        return []
    prefix = [
        "-m", "coverage", "run", "--parallel-mode",
        f"--data-file={os.path.abspath(cov.config.data_file)}",
    ]
    if cov.config.config_file:
        prefix.append(f"--rcfile={os.path.abspath(cov.config.config_file)}")
    if cov.config.source:
        prefix.append(f"--source={','.join(cov.config.source)}")
    if cov.config.branch:
        prefix.append("--branch")
    return prefix


@pytest.mark.skipif(
    _gpu_shim.real_gpu_stack_importable(),
    reason="a real cupy/cufinufft is installed; the CPU shim must not shadow it",
)
def test_gpu_shim_suite():
    """Every test in tests/gpu_shim/ passes under the CPU shim."""
    cmd = [
        sys.executable, *_coverage_prefix(), "-m", "pytest", str(SHIM_TESTS),
        "-p", "no:cacheprovider", "-p", "no:xdist", "-q", "-rfEs",
    ]
    proc = subprocess.run(
        cmd,
        env={**os.environ, "FFTVIS_GPU_SHIM": "1"},
        capture_output=True,
        text=True,
        timeout=1800,
    )
    if proc.returncode != 0:
        pytest.fail(
            "tests/gpu_shim failed under the CPU shim:\n"
            f"--- stdout ---\n{proc.stdout[-8000:]}\n--- stderr ---\n{proc.stderr[-4000:]}"
        )
    assert " passed" in proc.stdout, proc.stdout
