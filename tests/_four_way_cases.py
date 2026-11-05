"""Four-way comparison: fftvis CPU, fftvis GPU and matvis GPU against matvis CPU.

matvis CPU (a direct sum, no NUFFT) is the reference. :class:`FourWayCases` is
collected twice through ``Test*`` subclasses, which say through
:meth:`FourWayCases.skip_reason` which implementations can run there:

* ``tests/test_four_way_comparison.py`` (main process): fftvis CPU always;
  fftvis GPU and matvis GPU only on a real GPU.
* ``tests/gpu_shim/test_four_way_shim.py`` (CPU shim): fftvis GPU only. matvis
  is imported before the shim and stays CPU-only there.

Beams: ``ShortDipoleBeam`` and the HERA CST efield ``UVBeam``. Their Jones
matrices are not normal (``J J^H != J^H J``), so reading the Jones matrix with
its (axis, feed) layout transposed changes the visibilities; with a Gaussian
or Airy beam (real and diagonal, so normal) it does not, which is how the
polarized layout bug of tyler-a-cox/fftvis#46 passed its tests.
``tests/test_four_way_comparison.py`` checks that these beams do resolve it.

Output axes differ: matvis returns ``(nfreqs, ntimes, nbls[, nfeed, nfeed])``,
fftvis ``(nfreqs, ntimes[, nfeed, nfeed], nbls)``. :func:`to_matvis_axes`
moves the fftvis baseline axis.
"""

import numpy as np
import pytest
from astropy import units as un
from astropy.coordinates import AltAz, SkyCoord
from pyuvdata.analytic_beam import ShortDipoleBeam

import matvis
from fftvis.wrapper import simulate_vis

from _gpu_beam_cases import FREQ as CST_FREQ, read_efield_beam
from _gpu_simulate_cases import (
    FREQS, TELESCOPE_LOC, TIMES, _rel_err, antennas, dipole_uvbeam, sky,
)

IMPLEMENTATIONS = ("fftvis_cpu", "fftvis_gpu", "matvis_gpu")
SOURCE_BUFFER = 0.75
# matvis 1.3.3's GPU simulate sizes its beam, tau and Z buffers as
# int(chunk_size * source_buffer), but its coordinate rotator ignores
# source_buffer for chunks of <= 1000 sources and returns chunk_size of them
# (matvis/gpu/gpu.py vs core/coords.py; the CPU simulate reads coords.nsrc_alloc
# and agrees). Below 1.0 the GPU path then fails on a shape mismatch. The buffer
# only sizes allocations, so 1.0 gives the same visibilities.
MATVIS_GPU_SOURCE_BUFFER = 1.0
# matvis CPU interpolates a gridded UVBeam through pyuvdata, which calls
# scipy.ndimage.map_coordinates with its default order=3; matvis GPU's
# gpu_beam_interpolation defaults to order=1. Without an explicit order the two
# matvis backends differ by 2e-4 to 6e-3; with the same order they agree to ~7e-14.
MATVIS_GPU_SPLINE_OPTS = {"order": 3}


def matvis_tolerance(precision):
    """Allowed relative l2 difference from the matvis direct sum.

    fftvis runs at its default NUFFT eps (1e-13 at precision 2, where the
    observed difference is ~6e-14). At precision 1 both codes accumulate in
    float32, and the observed difference is up to ~9e-6.
    """
    return 5e-5 if precision == 1 else 1e-11


def to_matvis_axes(vis):
    """fftvis ``(..., [feed, feed,] nbls)`` to matvis ``(nf, nt, nbls, ...)``."""
    return np.moveaxis(vis, -1, 2)


def make_beam(name, polarized, freqs):
    if name == "cst":
        return read_efield_beam()
    # pyuvdata cannot prepare an analytic ShortDipoleBeam for an unpolarized
    # simulation (see _gpu_simulate_cases), so that case grids it into a UVBeam.
    return ShortDipoleBeam() if polarized else dipole_uvbeam(freqs)


def make_case(beam_name, polarized, layout, seed=10):
    """Arguments shared by all four simulators."""
    rng = np.random.default_rng(seed)
    freqs = np.array([CST_FREQ]) if beam_name == "cst" else FREQS
    ants = antennas(rng, layout)
    ra, dec, fluxes = sky(rng, len(freqs))
    return dict(
        ants=ants, fluxes=fluxes, ra=ra, dec=dec, freqs=freqs, times=TIMES,
        telescope_loc=TELESCOPE_LOC, polarized=polarized,
        beam=make_beam(beam_name, polarized, freqs),
        baselines=[(i, j) for i in ants for j in ants if i < j],
    )


def zenith_source():
    """ICRS (ra, dec) of the zenith at the site at the first time."""
    zenith = SkyCoord(
        alt=90 * un.deg, az=0 * un.deg,
        frame=AltAz(obstime=TIMES[0], location=TELESCOPE_LOC),
    ).icrs
    return np.array([zenith.ra.rad]), np.array([zenith.dec.rad])


def run(impl, precision, case):
    """Simulate ``case`` with one implementation, in matvis's axis order."""
    case = dict(case)
    beam = case.pop("beam")
    baselines = case.pop("baselines")
    if impl.startswith("matvis"):
        use_gpu = impl == "matvis_gpu"
        return matvis.simulate_vis(
            beams=[beam], antpairs=np.array(baselines), precision=precision,
            source_buffer=MATVIS_GPU_SOURCE_BUFFER if use_gpu else SOURCE_BUFFER,
            use_gpu=use_gpu,
            beam_spline_opts=MATVIS_GPU_SPLINE_OPTS if use_gpu else None,
            coord_method="GPUCoordinateRotationERFA" if use_gpu else "CoordinateRotationERFA",
            **case,
        )
    vis = simulate_vis(
        backend=impl.split("_")[1], beam=beam, baselines=baselines,
        precision=precision, source_buffer=SOURCE_BUFFER, coord_method="CoordinateRotationERFA",
        **case,
    )
    assert isinstance(vis, np.ndarray)
    return to_matvis_axes(vis)


class FourWayCases:
    """Each implementation against matvis CPU on the same sky, beam and array."""

    def skip_reason(self, impl):
        """Why ``impl`` cannot run in this collection, or None if it can."""
        raise NotImplementedError

    def _require(self, impl):
        reason = self.skip_reason(impl)
        if reason:
            pytest.skip(reason)

    @pytest.mark.parametrize("impl", IMPLEMENTATIONS)
    @pytest.mark.parametrize("layout", ["flat", "tilted"])
    @pytest.mark.parametrize("precision", [1, 2])
    @pytest.mark.parametrize("polarized", [False, True])
    @pytest.mark.parametrize("beam_name", ["dipole", "cst"])
    def test_against_matvis_cpu(self, beam_name, polarized, precision, layout, impl):
        self._require(impl)
        case = make_case(beam_name, polarized, layout)
        ref = run("matvis_cpu", precision, case)
        vis = run(impl, precision, case)

        nfreqs, ntimes, nbls = len(case["freqs"]), len(TIMES), len(case["baselines"])
        assert ref.shape == (nfreqs, ntimes, nbls) + ((2, 2) if polarized else ())
        assert vis.shape == ref.shape
        assert vis.dtype == ref.dtype == (np.complex64 if precision == 1 else np.complex128)
        assert np.linalg.norm(ref) > 0
        assert _rel_err(vis, ref) < matvis_tolerance(precision)

    @pytest.mark.parametrize("impl", IMPLEMENTATIONS)
    @pytest.mark.parametrize("polarized", [False, True])
    def test_single_source_at_zenith(self, polarized, impl):
        self._require(impl)
        case = make_case("dipole", polarized, "flat")
        case["ra"], case["dec"] = zenith_source()
        case["fluxes"] = np.ones((1, len(case["freqs"])))
        ref = run("matvis_cpu", 2, case)
        vis = run(impl, 2, case)
        assert np.linalg.norm(ref) > 0
        assert _rel_err(vis, ref) < matvis_tolerance(2)

    @pytest.mark.parametrize("impl", IMPLEMENTATIONS)
    def test_zero_flux(self, impl):
        self._require(impl)
        case = make_case("dipole", True, "flat")
        case["fluxes"] = np.zeros_like(case["fluxes"])
        np.testing.assert_array_equal(run("matvis_cpu", 2, case), 0)
        np.testing.assert_array_equal(run(impl, 2, case), 0)
