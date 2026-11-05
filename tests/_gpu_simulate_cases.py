"""Parity checks of the GPU simulation engine against the CPU engine.

:class:`GPUSimulateCases` is collected twice through ``Test*`` subclasses: in
``tests/gpu_shim/test_gpu_simulate_shim.py`` (CPU shim) and in
``tests/test_gpu_simulate.py`` (marked ``requires_gpu``, real GPU). Both
engines are driven through :func:`fftvis.wrapper.simulate_vis`, so they see
the same prepared beams and arguments.

Beams: ``ShortDipoleBeam`` rather than a Gaussian, whose symmetry hides axis
and feed mistakes. pyuvdata cannot prepare an analytic ``ShortDipoleBeam`` for
an unpolarized simulation (``with_feeds`` leaves ``feed_angle`` at two entries,
and its power evaluation assumes two feeds), so unpolarized cases use the same
dipole gridded into a ``UVBeam``.
"""

import logging

import numpy as np
import pytest
from astropy.coordinates import EarthLocation
from astropy.time import Time
from pyuvdata.analytic_beam import ShortDipoleBeam

from fftvis.core.simulate import default_accuracy_dict
from fftvis.cpu.beams import CPUBeamEvaluator
from fftvis.wrapper import simulate_vis

from _gpu_beam_cases import FREQ as CST_FREQ, read_efield_beam

NSRC = 150
NANTS = 7
FREQS = np.array([100e6, 115e6, 130e6])
TIMES = Time(np.linspace(2459845.0, 2459845.05, 2), format="jd")
TELESCOPE_LOC = EarthLocation.from_geodetic(lat=-30.7215, lon=21.4283, height=1073.0)


def _rel_err(got, ref):
    return np.linalg.norm(got - ref) / np.linalg.norm(ref)


def tolerance(precision, eps=None):
    """Allowed relative l2 difference between the engines, tied to the NUFFT eps.

    The GPU wrappers raise eps to the dtype's machine epsilon (an explicit
    eps can be below it), so the bound uses the larger.
    """
    eps = default_accuracy_dict[precision] if eps is None else eps
    real_dtype = np.float32 if precision == 1 else np.float64
    return 100 * max(eps, float(np.finfo(real_dtype).eps))


def antennas(rng, layout="flat"):
    """Random (ungriddable) antenna positions in metres.

    ``flat``: in the ground plane. ``tilted``: in a tilted plane, so the array
    is coplanar but the rotation to the XY plane is not the identity.
    ``nonplanar``: random heights, so the 3D transform is used.
    """
    xy = rng.uniform(-15, 15, (NANTS, 2))
    if layout == "flat":
        z = np.zeros(NANTS)
    elif layout == "tilted":
        z = 0.2 * xy[:, 0] - 0.1 * xy[:, 1]
    else:
        z = rng.uniform(-2, 2, NANTS)
    return {i: np.array([xy[i, 0], xy[i, 1], z[i]]) for i in range(NANTS)}


def sky(rng, nfreqs, polarized_sky=False, nsrc=NSRC):
    """Random point sources; roughly half are above the horizon."""
    ra = rng.uniform(0, 2 * np.pi, nsrc)
    dec = np.arcsin(rng.uniform(-1, 0.5, nsrc))
    stokes_i = rng.uniform(0.5, 2.0, (nsrc, nfreqs))
    if not polarized_sky:
        return ra, dec, stokes_i
    fluxes = np.zeros((nsrc, nfreqs, 4))
    fluxes[..., 0] = stokes_i
    # Q, U, V well inside the I bound, so the coherency is physical.
    fluxes[..., 1:] = stokes_i[..., None] * rng.uniform(-0.3, 0.3, (nsrc, nfreqs, 3))
    return ra, dec, fluxes


def dipole_uvbeam(freqs):
    """The ShortDipoleBeam gridded into an efield UVBeam (unpolarized cases)."""
    return ShortDipoleBeam().to_uvbeam(
        freq_array=np.asarray(freqs),
        beam_type="efield",
        axis1_array=np.linspace(0, 2 * np.pi, 181),
        axis2_array=np.linspace(0, np.pi / 2, 91),
    )


def dipole(polarized, freqs=FREQS):
    return ShortDipoleBeam() if polarized else dipole_uvbeam(freqs)


def run_both(**kwargs):
    """simulate_vis on both backends with identical arguments."""
    kwargs.setdefault("times", TIMES)
    kwargs.setdefault("telescope_loc", TELESCOPE_LOC)
    cpu = simulate_vis(backend="cpu", **kwargs)
    gpu = simulate_vis(backend="gpu", **kwargs)
    assert isinstance(gpu, np.ndarray)
    assert gpu.shape == cpu.shape
    assert gpu.dtype == cpu.dtype
    assert np.linalg.norm(cpu) > 0
    return cpu, gpu


class _Spy:
    """Wrap a function and record that it was called."""

    def __init__(self, func):
        self.func = func
        self.calls = []

    def __call__(self, *args, **kwargs):
        self.calls.append((args, kwargs))
        return self.func(*args, **kwargs)

    def __get__(self, obj, objtype=None):
        # Bind like a function when it replaces a method on a class.
        if obj is None:
            return self
        return lambda *args, **kwargs: self(obj, *args, **kwargs)


class GPUSimulateCases:
    """Shared GPU-vs-CPU cases for GPUSimulationEngine."""

    #: Name of a coordinate rotator with ``requires_gpu``; see ``gpu_rotator``.
    def gpu_rotator(self, monkeypatch) -> str:
        return "GPUCoordinateRotationERFA"

    # --------------------------------------------------------- core parity
    @pytest.mark.parametrize("precision", [1, 2])
    @pytest.mark.parametrize("polarized", [False, True])
    def test_short_dipole(self, polarized, precision):
        rng = np.random.default_rng(1)
        ra, dec, fluxes = sky(rng, len(FREQS))
        cpu, gpu = run_both(
            ants=antennas(rng), fluxes=fluxes, ra=ra, dec=dec, freqs=FREQS,
            beam=dipole(polarized), polarized=polarized, precision=precision,
        )
        assert gpu.dtype == (np.complex64 if precision == 1 else np.complex128)
        assert _rel_err(gpu, cpu) < tolerance(precision)

    @pytest.mark.parametrize("eps,upsample_factor", [(1e-6, 2), (1e-9, 1.25)])
    def test_eps_and_upsample_factor(self, eps, upsample_factor):
        rng = np.random.default_rng(2)
        ra, dec, fluxes = sky(rng, len(FREQS))
        cpu, gpu = run_both(
            ants=antennas(rng), fluxes=fluxes, ra=ra, dec=dec, freqs=FREQS,
            beam=ShortDipoleBeam(), polarized=True, precision=2, eps=eps,
            upsample_factor=upsample_factor,
        )
        assert _rel_err(gpu, cpu) < tolerance(2, eps)

    @pytest.mark.parametrize("polarized", [False, True])
    def test_efield_uvbeam_linear_spline(self, polarized):
        """The CST beam, interpolated on the device at spline order 1."""
        rng = np.random.default_rng(3)
        freqs = np.array([CST_FREQ])
        ra, dec, fluxes = sky(rng, 1)
        cpu, gpu = run_both(
            ants=antennas(rng), fluxes=fluxes, ra=ra, dec=dec, freqs=freqs,
            beam=read_efield_beam(), polarized=polarized,
            beam_spline_opts={"order": 1},
        )
        assert _rel_err(gpu, cpu) < tolerance(2)

    @pytest.mark.parametrize("layout,transform", [
        ("tilted", "gpu_nufft2d"),
        ("nonplanar", "gpu_nufft3d"),
    ])
    @pytest.mark.parametrize("polarized", [False, True])
    def test_array_geometry(self, monkeypatch, layout, transform, polarized):
        from fftvis.gpu import gpu_simulate

        spy = _Spy(getattr(gpu_simulate, transform))
        monkeypatch.setattr(gpu_simulate, transform, spy)
        rng = np.random.default_rng(4)
        ra, dec, fluxes = sky(rng, len(FREQS))
        cpu, gpu = run_both(
            ants=antennas(rng, layout), fluxes=fluxes, ra=ra, dec=dec, freqs=FREQS,
            beam=dipole(polarized), polarized=polarized,
        )
        assert spy.calls, f"{transform} was not used"
        assert _rel_err(gpu, cpu) < tolerance(2)

    @pytest.mark.parametrize("polarized", [False, True])
    def test_source_chunks(self, monkeypatch, polarized):
        """Several source chunks, the first of them entirely below the horizon."""
        from fftvis.gpu import gpu_simulate

        spy = _Spy(gpu_simulate.GPUSimulationEngine._evaluate_vis_chunk)
        monkeypatch.setattr(gpu_simulate.GPUSimulationEngine, "_evaluate_vis_chunk", spy)
        rng = np.random.default_rng(5)
        ra, dec, fluxes = sky(rng, len(FREQS))
        # A third of the sources near the north pole never rise at this site.
        dec[: NSRC // 3] = np.deg2rad(85.0)
        cpu, gpu = run_both(
            ants=antennas(rng), fluxes=fluxes, ra=ra, dec=dec, freqs=FREQS,
            beam=dipole(polarized), polarized=polarized, min_chunks=3,
        )
        assert spy.calls[0][1]["nchunks"] == 3
        assert _rel_err(gpu, cpu) < tolerance(2)

    @pytest.mark.parametrize("precision", [1, 2])
    def test_polarized_sky(self, precision):
        rng = np.random.default_rng(6)
        ra, dec, fluxes = sky(rng, len(FREQS), polarized_sky=True)
        cpu, gpu = run_both(
            ants=antennas(rng), fluxes=fluxes, ra=ra, dec=dec, freqs=FREQS,
            beam=ShortDipoleBeam(), polarized=True, precision=precision,
        )
        assert _rel_err(gpu, cpu) < tolerance(precision)

    @pytest.mark.parametrize("polarized,polarized_sky", [
        (False, False), (True, False), (True, True),
    ])
    def test_two_beams(self, polarized, polarized_sky):
        """Distinct beams per antenna: cross pairs and flipped baselines."""
        rng = np.random.default_rng(7)
        freqs = np.array([CST_FREQ])
        ants = antennas(rng)
        beam_idx = np.array([0, 1, 1, 0, 1, 0, 0])
        # Check the case really has cross pairs and flipped baselines.
        _, _, flipped = CPUBeamEvaluator.prepare_beam_evaluation(
            antnums=list(ants), baselines=[(i, j) for i in ants for j in ants if i <= j],
            beam_idx=beam_idx,
        )
        assert any(any(f) for f in flipped.values())

        ra, dec, fluxes = sky(rng, 1, polarized_sky=polarized_sky)
        cpu, gpu = run_both(
            ants=ants, fluxes=fluxes, ra=ra, dec=dec, freqs=freqs,
            beam=[dipole(polarized, freqs), read_efield_beam()], beam_idx=beam_idx,
            baselines=[(i, j) for i in ants for j in ants if i <= j],
            polarized=polarized, beam_spline_opts={"order": 1},
        )
        assert _rel_err(gpu, cpu) < tolerance(2)

    # ------------------------------------------------------ engine behaviour
    def test_nprocesses_warning(self, caplog):
        rng = np.random.default_rng(8)
        ra, dec, fluxes = sky(rng, 1)
        kwargs = dict(
            ants=antennas(rng), fluxes=fluxes, ra=ra, dec=dec, freqs=FREQS[:1],
            beam=ShortDipoleBeam(), polarized=True, times=TIMES,
            telescope_loc=TELESCOPE_LOC, backend="gpu",
        )
        ref = simulate_vis(**kwargs)
        for extra in ({"nprocesses": 2}, {"force_use_ray": True}):
            caplog.clear()
            with caplog.at_level(logging.WARNING, logger="fftvis.gpu.gpu_simulate"):
                vis = simulate_vis(**kwargs, **extra)
            assert "are ignored" in caplog.text
            np.testing.assert_array_equal(vis, ref)
        caplog.clear()
        with caplog.at_level(logging.WARNING, logger="fftvis.gpu.gpu_simulate"):
            simulate_vis(**kwargs)
        assert "are ignored" not in caplog.text

    def test_memory_error(self, monkeypatch):
        from fftvis.gpu import gpu_simulate

        monkeypatch.setattr(gpu_simulate, "_free_device_memory", lambda: 1024)
        rng = np.random.default_rng(9)
        ra, dec, fluxes = sky(rng, len(FREQS))
        with pytest.raises(MemoryError, match="type-3 NUFFT grids are estimated"):
            simulate_vis(
                ants=antennas(rng, "nonplanar"), fluxes=fluxes, ra=ra, dec=dec,
                freqs=FREQS, beam=ShortDipoleBeam(), polarized=True, times=TIMES,
                telescope_loc=TELESCOPE_LOC, backend="gpu",
            )

    def test_grid_estimated_at_highest_frequency(self, monkeypatch):
        from fftvis.gpu import gpu_simulate

        spy = _Spy(gpu_simulate.estimate_type3_grid)
        monkeypatch.setattr(gpu_simulate, "estimate_type3_grid", spy)
        transforms = _Spy(gpu_simulate.gpu_nufft2d)
        monkeypatch.setattr(gpu_simulate, "gpu_nufft2d", transforms)
        rng = np.random.default_rng(10)
        ants = antennas(rng)
        ra, dec, fluxes = sky(rng, len(FREQS))
        freqs = FREQS[[1, 2, 0]]  # highest frequency neither first nor last
        simulate_vis(
            ants=ants, fluxes=fluxes, ra=ra, dec=dec, freqs=freqs,
            beam=ShortDipoleBeam(), polarized=True, times=TIMES,
            telescope_loc=TELESCOPE_LOC, backend="gpu",
        )
        assert spy.calls and transforms.calls
        uvw = spy.calls[0][0][1]
        longest = max(np.linalg.norm(ants[i] - ants[j]) for i in ants for j in ants)
        # |uvw| in wavelengths of the longest baseline at the highest frequency.
        assert np.max(np.linalg.norm(uvw, axis=0)) == pytest.approx(
            longest * FREQS.max() / 299792458.0, rel=1e-6
        )

    def test_gpu_rotator(self, monkeypatch):
        """A requires_gpu rotator is built with gpu=True and matches the CPU result."""
        from matvis.core.coords import CoordinateRotation

        name = self.gpu_rotator(monkeypatch)
        rotator = CoordinateRotation._methods[name]
        created = []
        original_init = rotator.__init__

        def recording_init(obj, *args, **kwargs):
            created.append(kwargs.get("gpu"))
            original_init(obj, *args, **kwargs)

        monkeypatch.setattr(rotator, "__init__", recording_init)
        rng = np.random.default_rng(11)
        ra, dec, fluxes = sky(rng, len(FREQS))
        kwargs = dict(
            ants=antennas(rng), fluxes=fluxes, ra=ra, dec=dec, freqs=FREQS,
            beam=ShortDipoleBeam(), polarized=True, times=TIMES,
            telescope_loc=TELESCOPE_LOC,
        )
        cpu = simulate_vis(backend="cpu", **kwargs)
        gpu = simulate_vis(backend="gpu", coord_method=name, **kwargs)
        assert created == [True]
        assert _rel_err(gpu, cpu) < tolerance(2)

    def test_gpu_rotator_with_polarized_sky_raises(self, monkeypatch):
        name = self.gpu_rotator(monkeypatch)
        rng = np.random.default_rng(12)
        ra, dec, fluxes = sky(rng, 1, polarized_sky=True)
        with pytest.raises(ValueError, match="polarized sky model"):
            simulate_vis(
                ants=antennas(rng), fluxes=fluxes, ra=ra, dec=dec, freqs=FREQS[:1],
                beam=ShortDipoleBeam(), polarized=True, times=TIMES,
                telescope_loc=TELESCOPE_LOC, backend="gpu", coord_method=name,
            )

    def test_not_implemented_paths(self):
        rng = np.random.default_rng(13)
        ra, dec, fluxes = sky(rng, 1)
        grid = {i: np.array([10.0 * (i % 3), 10.0 * (i // 3), 0.0]) for i in range(6)}
        kwargs = dict(
            fluxes=fluxes, ra=ra, dec=dec, freqs=FREQS[:1], beam=ShortDipoleBeam(),
            polarized=True, times=TIMES, telescope_loc=TELESCOPE_LOC, backend="gpu",
        )
        with pytest.raises(NotImplementedError, match="force_use_type3=True"):
            simulate_vis(ants=grid, **kwargs)
        # The same gridded array runs with the type-3 transform when asked.
        cpu = simulate_vis(ants=grid, **{**kwargs, "backend": "cpu"}, force_use_type3=True)
        gpu = simulate_vis(ants=grid, **kwargs, force_use_type3=True)
        assert _rel_err(gpu, cpu) < tolerance(2)

        with pytest.raises(NotImplementedError, match="eigenbeams"):
            simulate_vis(
                ants=antennas(rng), **kwargs,
                beam_coefs=np.ones((NANTS, 1, 1), dtype=complex),
            )
