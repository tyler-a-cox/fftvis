"""Tests for fftvis.gpu.nufft and fftvis.gpu.utils outside the CPU shim.

The parity cases run here only on a real GPU (``requires_gpu``); the same cases
run on every machine under the CPU shim via ``tests/test_gpu_shim.py``.
"""

import numpy as np
import pytest

from _gpu_nufft_cases import GPUNUFFTCases
from fftvis.gpu import nufft, utils


@pytest.mark.requires_gpu
class TestGPUNUFFTParity(GPUNUFFTCases):
    pass


no_gpu_stack = pytest.mark.skipif(
    utils.cp is not None and utils.cufinufft is not None,
    reason="cupy and cufinufft are installed",
)


@no_gpu_stack
@pytest.mark.parametrize(
    "call",
    [
        lambda: nufft.gpu_nufft2d(*[np.zeros(1)] * 2, np.ones(1, complex), *[np.zeros(1)] * 2, eps=1e-6),
        lambda: nufft.gpu_nufft3d(*[np.zeros(1)] * 3, np.ones(1, complex), *[np.zeros(1)] * 3, eps=1e-6),
        lambda: nufft.gpu_nufft2d_type1(
            *[np.zeros(1)] * 2, np.ones(1, complex), 4, np.zeros((2, 1), int), eps=1e-6
        ),
        lambda: utils.inplace_rot(np.eye(3), np.zeros((3, 1))),
    ],
    ids=["nufft2d", "nufft3d", "nufft2d_type1", "inplace_rot"],
)
def test_missing_gpu_stack_raises_import_error(call):
    with pytest.raises(ImportError, match=r"fftvis\[gpu-cuda12\]"):
        call()


def test_gpu_package_imports_without_gpu_stack():
    """fftvis.gpu stays importable on CPU-only installs; errors come at call time."""
    import fftvis.gpu

    assert fftvis.gpu.gpu_nufft2d_type1 is nufft.gpu_nufft2d_type1
