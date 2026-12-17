"""Four-way comparison in the main process: fftvis CPU always, the GPU codes on a real GPU.

The fftvis GPU cases also run on every machine under the CPU shim, via
``tests/gpu_shim/test_four_way_shim.py``.
"""

import matvis
import numpy as np
import pytest
from pyuvdata.analytic_beam import GaussianBeam

from _four_way_cases import FourWayCases, make_case, run
from _gpu_simulate_cases import _rel_err, dipole_uvbeam
from conftest import HAVE_REAL_GPU


class TestFourWay(FourWayCases):
    def skip_reason(self, impl):
        if impl == "fftvis_cpu":
            return None
        if not HAVE_REAL_GPU:
            return "needs cupy, cufinufft and a CUDA device"
        if impl == "matvis_gpu" and not matvis.HAVE_GPU:
            return "matvis was installed without GPU support"
        return None


@pytest.mark.parametrize("beam_name", ["dipole", "cst"])
def test_beams_resolve_jones_layout(beam_name):
    """The four-way beams tell J from J^T, unlike a Gaussian beam.

    A beam whose Jones matrix is read with the axis and feed indices swapped
    gives clearly different polarized visibilities, so an implementation with
    that layout bug fails the comparison. For a Gaussian beam the two agree.
    """
    case = make_case(beam_name, True, "flat")
    if beam_name == "dipole":
        # The analytic dipole, gridded so that its data can be transposed.
        case["beam"] = dipole_uvbeam(case["freqs"])
    ref = run("matvis_cpu", 2, case)
    case["beam"] = transpose_jones(case["beam"])
    assert _rel_err(run("matvis_cpu", 2, case), ref) > 1e-2

    gauss = make_case(beam_name, True, "flat")
    gauss["beam"] = GaussianBeam(sigma=0.3).to_uvbeam(
        freq_array=gauss["freqs"], beam_type="efield",
        axis1_array=np.linspace(0, 2 * np.pi, 181),
        axis2_array=np.linspace(0, np.pi / 2, 91),
    )
    gauss_ref = run("matvis_cpu", 2, gauss)
    gauss["beam"] = transpose_jones(gauss["beam"])
    assert _rel_err(run("matvis_cpu", 2, gauss), gauss_ref) < 1e-12


def transpose_jones(beam):
    """Copy of an efield UVBeam with J[axis, feed] replaced by J[feed, axis]."""
    beam = beam.copy()
    assert beam.data_array.shape[:2] == (2, 2)
    beam.data_array = beam.data_array.swapaxes(0, 1).copy()
    return beam
