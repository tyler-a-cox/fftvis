"""fftvis.gpu.beams under the CPU shim: parity with fftvis.cpu.beams."""

import sys

from _gpu_beam_cases import GPUBeamCases


class TestGPUBeamParityShim(GPUBeamCases):
    pass


def test_matvis_gpu_beams_is_the_real_module():
    """Order 1 runs matvis's own gpu_beam_interpolation, not a stand-in."""
    import matvis
    import matvis.gpu.beams

    assert not matvis.HAVE_GPU
    assert matvis.gpu.beams.__file__.endswith("matvis/gpu/beams.py")
    assert getattr(sys.modules["matvis.gpu"], "__fftvis_cpu_shim__", False)
