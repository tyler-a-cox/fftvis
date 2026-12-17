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


def distinct_complex_beam(beam):
    """Copy of an efield UVBeam with a different, complex polarization response.

    The same construction as ``_distinct_complex_beam`` in
    tests/test_cpu_simulate.py of tyler-a-cox/fftvis#78.
    """
    other = beam.copy()
    other.data_array[:, 1] *= np.exp(0.6j)
    other.data_array[0] *= 0.8
    return other


def hex_grid(spacing=14.6):
    """A seven-element hexagonal array, griddable (type-1 transform)."""
    unit = [(-0.5, 1), (0.5, 1), (-1.0, 0), (0.0, 0), (1.0, 0), (-0.5, -1), (0.5, -1)]
    return {
        i: spacing * np.array([x, row * np.sqrt(3) / 2, 0.0])
        for i, (x, row) in enumerate(unit)
    }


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

    # -------------------------------------------------- gridded (type 1)
    @pytest.mark.parametrize("two_beams", [False, True])
    @pytest.mark.parametrize("polarized,polarized_sky", [
        (False, False), (True, False), (True, True),
    ])
    def test_gridded_type1(self, monkeypatch, polarized, polarized_sky, two_beams):
        """A gridded array uses the type-1 transform with one cached plan."""
        from fftvis.gpu import gpu_simulate, nufft

        type1 = _Spy(gpu_simulate.gpu_nufft2d_type1)
        type3 = _Spy(gpu_simulate.gpu_nufft2d)
        plans = _Spy(nufft.cufinufft.Plan)
        monkeypatch.setattr(gpu_simulate, "gpu_nufft2d_type1", type1)
        monkeypatch.setattr(gpu_simulate, "gpu_nufft2d", type3)
        monkeypatch.setattr(nufft.cufinufft, "Plan", plans)

        rng = np.random.default_rng(14)
        ants = hex_grid()
        ra, dec, fluxes = sky(rng, len(FREQS), polarized_sky=polarized_sky)
        kwargs = dict(ants=ants, fluxes=fluxes, ra=ra, dec=dec, freqs=FREQS,
                      polarized=polarized)
        if two_beams:
            # Distinct beams, so some type-1 baselines are flipped.
            beam0 = dipole_uvbeam(FREQS)
            kwargs.update(
                beam=[beam0, distinct_complex_beam(beam0)],
                beam_idx=np.array([ant % 2 for ant in ants]),
                baselines=[(a, b) for a in ants for b in ants if a <= b],
            )
        else:
            kwargs["beam"] = dipole(polarized)
        cpu, gpu = run_both(**kwargs)

        assert type1.calls and not type3.calls
        # One plan for every time, frequency and beam pair; released afterwards.
        assert len(plans.calls) == 1 < len(type1.calls)
        assert not nufft._TYPE1_PLANS
        assert _rel_err(gpu, cpu) < tolerance(2)

    @pytest.mark.parametrize("polarized", [False, True])
    def test_gridded_force_use_type3(self, monkeypatch, polarized):
        """force_use_type3 opts a gridded array out of the type-1 transform."""
        from fftvis.gpu import gpu_simulate

        type1 = _Spy(gpu_simulate.gpu_nufft2d_type1)
        type3 = _Spy(gpu_simulate.gpu_nufft2d)
        monkeypatch.setattr(gpu_simulate, "gpu_nufft2d_type1", type1)
        monkeypatch.setattr(gpu_simulate, "gpu_nufft2d", type3)
        rng = np.random.default_rng(15)
        ra, dec, fluxes = sky(rng, len(FREQS))
        kwargs = dict(ants=hex_grid(), fluxes=fluxes, ra=ra, dec=dec, freqs=FREQS,
                      beam=dipole(polarized), polarized=polarized)
        cpu, gpu = run_both(**kwargs, force_use_type3=True)
        assert type3.calls and not type1.calls
        assert _rel_err(gpu, cpu) < tolerance(2)
        # Type 1 and type 3 agree on the same array.
        gpu_type1 = simulate_vis(backend="gpu", times=TIMES,
                                 telescope_loc=TELESCOPE_LOC, **kwargs)
        assert type1.calls
        assert _rel_err(gpu_type1, gpu) < tolerance(2)

    # --------------------------------------------------------- eigenbeams
    @pytest.mark.parametrize("gridded", [False, True])
    @pytest.mark.parametrize("polarized_sky", [False, True])
    def test_eigenbeams(self, monkeypatch, polarized_sky, gridded):
        """beam_coefs with polarized, complex basis beams (type 3 and type 1)."""
        from fftvis.core.beam_basis import compute_beam_basis
        from fftvis.gpu import gpu_simulate

        basis = _Spy(gpu_simulate._compute_basis_visibilities)
        monkeypatch.setattr(gpu_simulate, "_compute_basis_visibilities", basis)

        rng = np.random.default_rng(16)
        freqs = np.array([CST_FREQ])
        dip = dipole_uvbeam(freqs)
        eigenbeams, coefs = compute_beam_basis(
            [dip, distinct_complex_beam(dip), read_efield_beam()],
            freq=CST_FREQ, polarized=True, threshold=1e-12,
        )
        # Off-diagonal basis pairs and complex weights are exercised.
        assert len(eigenbeams) >= 2 and np.iscomplexobj(coefs)
        ants = hex_grid() if gridded else antennas(rng)
        beam_coefs = coefs[np.array([ant % 3 for ant in ants]), :, None]

        ra, dec, fluxes = sky(rng, 1, polarized_sky=polarized_sky)
        cpu, gpu = run_both(
            ants=ants, fluxes=fluxes, ra=ra, dec=dec, freqs=freqs,
            beam=eigenbeams, beam_coefs=beam_coefs, polarized=True,
            baselines=[(a, b) for a in ants for b in ants],
            beam_spline_opts={"order": 1},
        )
        assert basis.calls
        assert bool(basis.calls[0][1]["use_type1"]) == gridded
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

    def test_bcrs_set_once(self, monkeypatch):
        """update_bcrs_every longer than the observation: BCRS is set once, up front."""
        from matvis.cpu.coords import CoordinateRotationERFA

        spy = _Spy(CoordinateRotationERFA._set_bcrs)
        monkeypatch.setattr(CoordinateRotationERFA, "_set_bcrs", spy)
        rng = np.random.default_rng(17)
        ra, dec, fluxes = sky(rng, 1)
        cpu, gpu = run_both(
            ants=antennas(rng), fluxes=fluxes, ra=ra, dec=dec, freqs=FREQS[:1],
            beam=ShortDipoleBeam(), polarized=True,
            coord_method="CoordinateRotationERFA",
            coord_method_params={"update_bcrs_every": 1e9},
        )
        # Both engines set it at index 0 before the first time step.
        assert sum(args[1:] == (0,) for args, _ in spy.calls) >= 2
        assert _rel_err(gpu, cpu) < tolerance(2)

    def test_eigenbeams_unpolarized_engine(self):
        """beam_coefs with unpolarized (power) basis beams, called on the engines.

        simulate_vis rejects beam_coefs with polarized=False, but both engines
        accept it: each basis pair is then a power-beam product.
        """
        from pyuvdata.beam_interface import BeamInterface

        from fftvis.core.beam_basis import compute_beam_basis
        from fftvis.cpu.cpu_simulate import CPUSimulationEngine
        from fftvis.gpu.gpu_simulate import GPUSimulationEngine

        rng = np.random.default_rng(18)
        freqs = np.array([CST_FREQ])
        dip = dipole_uvbeam(freqs)
        eigenbeams, coefs = compute_beam_basis(
            [dip, distinct_complex_beam(dip), read_efield_beam()],
            freq=CST_FREQ, polarized=False, threshold=1e-12,
        )
        assert len(eigenbeams) >= 2
        ants = antennas(rng)
        ra, dec, fluxes = sky(rng, 1)
        kwargs = dict(
            ants=ants, freqs=freqs, fluxes=fluxes, ra=ra, dec=dec, times=TIMES,
            telescope_loc=TELESCOPE_LOC, polarized=False,
            beam_list=[BeamInterface(b) for b in eigenbeams],
            beam_coefs=coefs[np.array([ant % 3 for ant in ants]), :, None],
            baselines=[(a, b) for a in ants for b in ants],
            beam_spline_opts={"order": 1},
        )
        cpu = CPUSimulationEngine().simulate(**kwargs)
        gpu = GPUSimulationEngine().simulate(**kwargs)
        assert isinstance(gpu, np.ndarray) and gpu.shape == cpu.shape
        assert np.linalg.norm(cpu) > 0
        assert _rel_err(gpu, cpu) < tolerance(2)

    def test_apparent_coherency_cast_to_complex_dtype(self):
        """The returned coherency has ``complex_dtype`` even if the buffer does not."""
        import cupy as cp

        from fftvis.gpu import gpu_simulate

        rng = np.random.default_rng(19)
        beam = cp.asarray(rng.uniform(0.1, 1.0, 5) + 0j)
        flux = cp.asarray(rng.uniform(0.5, 2.0, (5, 1)))
        out = gpu_simulate._compute_apparent_coherency(
            beam_evaluations=[beam], bi=0, bj=0, flux_here=flux, freqidx=0,
            polarized=False, polarized_sky_model=False, nfeeds=1, nsim_sources=5,
            complex_dtype=np.dtype(np.complex64),
            apparent_buf=cp.empty(5, dtype=np.complex128),
        )
        assert out.dtype == np.complex64 and out.shape == (1, 5)
        np.testing.assert_allclose(
            cp.asnumpy(out)[0], cp.asnumpy(beam * flux[:, 0]), rtol=1e-6
        )


# --------------------------------------------------------------------------
# tyler-a-cox/fftvis#78: mixed-beam polarization
# --------------------------------------------------------------------------
def _stokes(nsrc, polarized_sky, rng):
    """Stokes (4, 1, nsrc); Q, U, V zero unless polarized_sky (#78's ``_random_stokes``)."""
    stokes = np.zeros((4, 1, nsrc))
    stokes[0] = rng.uniform(1, 2, (1, nsrc))
    if polarized_sky:
        stokes[1:] = stokes[0] * rng.uniform(-0.3, 0.3, (3, 1, nsrc))
    return stokes


def _fluxes(stokes, polarized_sky):
    return np.transpose(stokes, (2, 1, 0)) if polarized_sky else stokes[0].T


class GPUMixedBeamCases:
    """The mixed-beam tests of tyler-a-cox/fftvis#78, run against the GPU engine."""

    @pytest.mark.parametrize("polarized_sky", [False, True])
    def test_sim_mixed_beams_vs_pyuvsim(self, polarized_sky):
        """Baselines between different beams match pyuvsim in both orientations."""
        from astropy import units as un
        from astropy.coordinates import Latitude, Longitude
        from matvis._test_utils import get_standard_sim_params
        from pyradiosky import SkyModel
        from pyuvdata import BeamInterface
        from pyuvsim import simsetup, uvsim
        from pyuvsim.telescope import BeamList

        params, _, uvbeams, _, uvdata = get_standard_sim_params(
            use_analytic_beam=False, polarized=True, nants=3, ntime=3
        )
        ants = params.pop("ants")
        beam0 = uvbeams.beam_list[0].beam
        beam1 = distinct_complex_beam(beam0)
        beam_idx = np.array([0, 1, 0])
        baselines = [(0, 1), (1, 0), (1, 2), (2, 1), (0, 2)]

        nsrc = len(params["ra"])
        stokes = _stokes(nsrc, polarized_sky, np.random.default_rng(3))
        sky_model = SkyModel(
            name=[str(i) for i in range(nsrc)],
            ra=Longitude(params["ra"], unit="rad"),
            dec=Latitude(params["dec"], unit="rad"),
            spectral_type="flat",
            stokes=stokes * un.Jy,
            frame="icrs",
        )
        uvd = uvsim.run_uvdata_uvsim(
            uvdata,
            BeamList([BeamInterface(beam0, beam_type="efield"),
                      BeamInterface(beam1, beam_type="efield")]),
            beam_dict={str(ant): int(bidx) for ant, bidx in zip(ants, beam_idx)},
            catalog=simsetup.SkyModelData(sky_model),
        )

        fvis = simulate_vis(
            ants=ants,
            fluxes=_fluxes(stokes, polarized_sky),
            ra=params["ra"],
            dec=params["dec"],
            freqs=params["freqs"],
            times=params["times"],
            beam=[beam0, beam1],
            beam_idx=beam_idx,
            baselines=baselines,
            telescope_loc=params["telescope_loc"],
            polarized=True,
            eps=1e-12,
            coord_method="CoordinateRotationAstropy",
            interpolation_function="az_za_simple",
            backend="gpu",
        )

        pyuvsim_vis = np.array([
            [[uvd.get_data(bl + (pol,))[:, 0] for pol in row]
             for row in (("xx", "xy"), ("yx", "yy"))]
            for bl in baselines
        ])
        fftvis_vis = np.transpose(fvis[0], (3, 1, 2, 0))
        np.testing.assert_allclose(
            fftvis_vis, pyuvsim_vis, atol=1e-8 * np.abs(pyuvsim_vis).max()
        )

    @pytest.mark.parametrize("polarized_sky", [False, True])
    def test_sim_mixed_beams_hermitian_type1_vs_type3(self, polarized_sky):
        """With different beams, V_ji = V_ij^H and type 1 agrees with type 3."""
        from matvis._test_utils import get_standard_sim_params

        params, _, uvbeams, *_ = get_standard_sim_params(
            use_analytic_beam=False, polarized=True, ntime=2
        )
        params.pop("ants")
        ants = hex_grid()

        beam0 = uvbeams.beam_list[0].beam
        baselines = [(a, b) for a in ants for b in ants if a != b]
        stokes = _stokes(len(params["ra"]), polarized_sky, np.random.default_rng(5))
        kwargs = dict(
            ants=ants,
            fluxes=_fluxes(stokes, polarized_sky),
            ra=params["ra"],
            dec=params["dec"],
            freqs=params["freqs"],
            times=params["times"].jd,
            beam=[beam0, distinct_complex_beam(beam0)],
            beam_idx=np.array([ant % 2 for ant in ants]),
            baselines=baselines,
            telescope_loc=params["telescope_loc"],
            polarized=True,
            eps=1e-12,
            backend="gpu",
        )
        vis_type1 = simulate_vis(**kwargs)
        vis_type3 = simulate_vis(**kwargs, force_use_type3=True)
        atol = 1e-9 * np.abs(vis_type3).max()
        np.testing.assert_allclose(vis_type1, vis_type3, atol=atol)

        index = {bl: i for i, bl in enumerate(baselines)}
        for (a, b), i in index.items():
            np.testing.assert_allclose(
                vis_type1[..., index[(b, a)]],
                np.swapaxes(vis_type1[..., i], 2, 3).conj(),
                atol=atol,
            )

    def test_complex_beams_polarized_sky_basis_matches_reference(self):
        """Complex, different beams and a polarized sky: eigenbeams match per-antenna."""
        from fftvis.core.beam_basis import compute_beam_basis

        # #78's sim_params fixture and _complex_dipole_beams (test_beam_basis.py).
        freq = 150e6
        ants = {0: np.array([0.0, 0.0, 0.0]), 1: np.array([14.6, 0.0, 0.0]),
                2: np.array([0.0, 14.6, 0.0])}
        rng = np.random.default_rng(42)
        nsrc = 30
        ra = rng.uniform(0, 2 * np.pi, nsrc)
        dec = rng.uniform(-np.pi / 4, np.pi / 4, nsrc)
        stokes_i = rng.uniform(0.5, 2.0, (nsrc, 1))[:, :, None]
        rng = np.random.default_rng(7)
        fluxes = np.concatenate(
            [stokes_i, stokes_i * rng.uniform(-0.3, 0.3, stokes_i.shape[:2] + (3,))],
            axis=-1,
        )
        az = np.linspace(0, 2 * np.pi, 181)
        za = np.linspace(0, np.pi / 2, 46)
        beam0 = ShortDipoleBeam().to_uvbeam(
            freq_array=np.array([freq]), beam_type="efield",
            axis1_array=az, axis2_array=za,
        )
        beam0.data_array = beam0.data_array * np.exp(-((za / 0.6) ** 2))[None, None, None, :, None]
        beam1 = beam0.copy()
        beam1.data_array[:, 1] *= np.exp(1j * za)[None, None, :, None]
        beam1.data_array[0] *= 0.8
        beam_list = [beam0, beam1]
        beam_idx = np.array([i % 2 for i in range(len(ants))])

        eigenbeams, coefs = compute_beam_basis(
            beam_list, freq=freq, polarized=True, threshold=1e-12
        )
        common = dict(
            ants=ants, freqs=np.array([freq]), ra=ra, dec=dec, fluxes=fluxes,
            times=np.array([2458119.5]),
            telescope_loc=EarthLocation(lat="-30d43m17.5s", lon="21d25m41.9s", height=1073.0),
            baselines=[(a, b) for a in ants for b in ants],
            polarized=True, eps=1e-10, backend="gpu",
        )
        vis_ref = simulate_vis(beam=beam_list, beam_idx=beam_idx, **common)
        vis_basis = simulate_vis(
            beam=eigenbeams, beam_coefs=coefs[beam_idx, :, np.newaxis], **common
        )
        np.testing.assert_allclose(
            vis_basis, vis_ref, atol=1e-8 * np.abs(vis_ref).max(),
        )
