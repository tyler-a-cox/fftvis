"""Shared pytest configuration for the fftvis test suite."""

import os

import pytest

# tests/gpu_shim/ runs with fake cupy/cufinufft modules in sys.modules, so it is
# only collected in the dedicated subprocess started by tests/test_gpu_shim.py.
collect_ignore = []
if os.environ.get("FFTVIS_GPU_SHIM") != "1":
    collect_ignore.append("gpu_shim")


def _real_gpu_available() -> bool:
    """True only with a real cupy, a real cufinufft and at least one CUDA device."""
    try:
        import cupy
        import cufinufft
    except ImportError:
        return False
    if getattr(cupy, "__fftvis_cpu_shim__", False) or getattr(
        cufinufft, "__fftvis_cpu_shim__", False
    ):
        return False
    try:
        return cupy.cuda.runtime.getDeviceCount() > 0
    except Exception:
        return False


HAVE_REAL_GPU = _real_gpu_available()


def pytest_configure(config):
    config.addinivalue_line(
        "markers",
        "requires_gpu: needs a real cupy + cufinufft and a CUDA device",
    )


def pytest_collection_modifyitems(config, items):
    if HAVE_REAL_GPU:
        return
    skip_gpu = pytest.mark.skip(reason="needs cupy, cufinufft and a CUDA device")
    for item in items:
        if "requires_gpu" in item.keywords:
            item.add_marker(skip_gpu)
