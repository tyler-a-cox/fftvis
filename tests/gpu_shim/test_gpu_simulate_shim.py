"""fftvis.gpu.gpu_simulate under the CPU shim: parity with fftvis.cpu.cpu_simulate."""

import numpy as np
from matvis.cpu.coords import CoordinateRotationERFA

from _gpu_simulate_cases import GPUMixedBeamCases, GPUSimulateCases


class ShimGPUCoordinateRotationERFA(CoordinateRotationERFA):
    """Stand-in for matvis's GPUCoordinateRotationERFA.

    The real class builds a CUDA kernel at import, so under the shim it is
    replaced by the ERFA rotator flagged ``requires_gpu``; with ``gpu=True`` it
    runs on the fake cupy (numpy). Subclassing registers it in
    ``CoordinateRotation._methods``.
    """

    requires_gpu = True


class TestGPUSimulateParityShim(GPUSimulateCases):
    def gpu_rotator(self, monkeypatch) -> str:
        import cupy
        import matvis.core.coords

        # matvis was imported before the shim, so it recorded cupy as missing.
        monkeypatch.setattr(matvis.core.coords, "HAVE_CUDA", True)
        monkeypatch.setattr(matvis.core.coords, "cp", cupy, raising=False)
        return ShimGPUCoordinateRotationERFA.__name__


class TestGPUMixedBeamsShim(GPUMixedBeamCases):
    pass


def test_shim_rotator_is_registered():
    from matvis.core.coords import CoordinateRotation

    rotator = CoordinateRotation._methods["ShimGPUCoordinateRotationERFA"]
    assert rotator.requires_gpu
    assert not np.any(
        [getattr(m, "requires_gpu", False) for n, m in CoordinateRotation._methods.items()
         if n != "ShimGPUCoordinateRotationERFA"]
    )
