"""Parity checks of fftvis.gpu.beams against fftvis.cpu.beams.

:class:`GPUBeamCases` is collected twice through ``Test*`` subclasses: in
``tests/gpu_shim/test_gpu_beams_shim.py`` (CPU shim) and in
``tests/test_gpu_beams.py`` (marked ``requires_gpu``, real GPU). cupy is only
imported inside the tests, so this module imports without a GPU stack.
"""

import warnings
from pathlib import Path

import numpy as np
import pytest
from pyuvdata import BeamInterface, UVBeam
from pyuvdata.analytic_beam import ShortDipoleBeam

from fftvis.cpu.beams import CPUBeamEvaluator

NSRC = 400
FREQ = 150e6
BEAM_FILE = Path(__file__).resolve().parent / "data" / "HERA_NicCST_150MHz.txt"

#: complex dtype and relative tolerance for each fftvis precision.
PRECISIONS = {1: (np.complex64, 1e-5), 2: (np.complex128, 1e-12)}


def _cp():
    import cupy

    return cupy


def _to_host(a):
    return _cp().asnumpy(a)


def _rel_err(got, ref):
    return np.linalg.norm(got - ref) / np.linalg.norm(ref)


def _jones(rng, nsrc, dtype):
    """Random complex 2x2 Jones matrices, (nax, nfeed, nsrc)."""
    return (rng.normal(size=(2, 2, nsrc)) + 1j * rng.normal(size=(2, 2, nsrc))).astype(dtype)


def _coherency(rng, nsrc, dtype):
    """Random Hermitian, non-diagonal coherency matrices, (2, 2, nsrc)."""
    c = _jones(rng, nsrc, dtype)
    return (c + np.conj(np.transpose(c, (1, 0, 2)))) / 2


def _swap_axis_feed(a):
    return np.ascontiguousarray(np.transpose(a, (1, 0, 2)))


def read_efield_beam():
    """The HERA CST beam, read as in tests/test_cpu_simulate.py but as an efield beam."""
    beam = UVBeam()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        beam.read_cst_beam(
            str(BEAM_FILE),
            beam_type="efield",
            frequency=[FREQ],
            telescope_name="HERA",
            feed_name="Dipole",
            feed_version="1.0",
            feed_pol=["x"],
            model_name="Test",
            model_version="1.0",
        )
    return beam


def beam_interface(beam, polarized):
    with warnings.catch_warnings():
        # An efield UVBeam asked for as a power beam warns that it is converted.
        warnings.simplefilter("ignore")
        return BeamInterface(beam, beam_type="efield" if polarized else "power")


def directions(rng, nsrc=NSRC):
    """Directions above the horizon, plus the grid's edges and the az wrap."""
    az = np.concatenate([rng.uniform(0, 2 * np.pi, nsrc - 4), [0.0, 2 * np.pi - 1e-9, 0.1, 6.2]])
    za = np.concatenate([rng.uniform(0, np.pi / 2, nsrc - 4), [0.0, 0.3, np.pi / 2, 0.0]])
    return az, za


class GPUBeamCases:
    """Shared GPU-vs-CPU cases for GPUBeamEvaluator."""

    # ------------------------------------------------------------- kernels
    @pytest.mark.parametrize("precision", [1, 2])
    def test_apparent_flux_polarized_beam(self, precision):
        from fftvis.gpu.beams import GPUBeamEvaluator

        cp = _cp()
        dtype, rtol = PRECISIONS[precision]
        rng = np.random.default_rng(10)
        beam = _jones(rng, NSRC, dtype)
        flux = rng.uniform(0.5, 2, NSRC)

        ref = beam.copy()
        CPUBeamEvaluator.get_apparent_flux_polarized_beam(ref, flux)

        got = cp.asarray(beam)
        GPUBeamEvaluator.get_apparent_flux_polarized_beam(got, cp.asarray(flux))
        assert got.dtype == dtype
        assert _rel_err(_to_host(got), ref) < rtol

        swapped = cp.asarray(_swap_axis_feed(beam))
        GPUBeamEvaluator.get_apparent_flux_polarized_beam(swapped, cp.asarray(flux))
        assert _rel_err(_to_host(swapped), ref) > 0.1

    @pytest.mark.parametrize("precision", [1, 2])
    def test_apparent_flux_polarized(self, precision):
        from fftvis.gpu.beams import GPUBeamEvaluator

        cp = _cp()
        dtype, rtol = PRECISIONS[precision]
        rng = np.random.default_rng(11)
        beam = _jones(rng, NSRC, dtype)
        coherency = _coherency(rng, NSRC, dtype)

        ref = beam.copy()
        CPUBeamEvaluator.get_apparent_flux_polarized(ref, coherency)

        got = cp.asarray(beam)
        GPUBeamEvaluator.get_apparent_flux_polarized(got, cp.asarray(coherency))
        assert got.dtype == dtype
        assert _rel_err(_to_host(got), ref) < rtol

        swapped = cp.asarray(_swap_axis_feed(beam))
        GPUBeamEvaluator.get_apparent_flux_polarized(swapped, cp.asarray(coherency))
        assert _rel_err(_to_host(swapped), ref) > 0.1

    def test_apparent_flux_polarized_on_flipped_view(self):
        """The CPU engine passes np.flip(buffer, axis=0); in place must write through."""
        from fftvis.gpu.beams import GPUBeamEvaluator

        cp = _cp()
        rng = np.random.default_rng(12)
        beam = _jones(rng, NSRC, np.complex128)
        coherency = _coherency(rng, NSRC, np.complex128)

        ref_buf = beam.copy()
        CPUBeamEvaluator.get_apparent_flux_polarized(np.flip(ref_buf, axis=0), coherency)

        buf = cp.asarray(beam)
        GPUBeamEvaluator.get_apparent_flux_polarized(cp.flip(buf, axis=0), cp.asarray(coherency))
        assert _rel_err(_to_host(buf), ref_buf) < 1e-12

    @pytest.mark.parametrize("precision", [1, 2])
    def test_apparent_flux_polarized_beam_pair(self, precision):
        from fftvis.gpu.beams import GPUBeamEvaluator

        cp = _cp()
        dtype, rtol = PRECISIONS[precision]
        rng = np.random.default_rng(13)
        beam_i = _jones(rng, NSRC, dtype)
        beam_j = _jones(rng, NSRC, dtype)
        flux = rng.uniform(0.5, 2, NSRC)

        ref = np.zeros_like(beam_i)
        CPUBeamEvaluator.get_apparent_flux_polarized_beam_pair(beam_i, beam_j, flux, ref)

        out = cp.zeros(beam_i.shape, dtype=dtype)
        GPUBeamEvaluator.get_apparent_flux_polarized_beam_pair(
            cp.asarray(beam_i), cp.asarray(beam_j), cp.asarray(flux), out
        )
        assert _rel_err(_to_host(out), ref) < rtol
        # A_i^H A_j is not Hermitian, so the (1, 0) element is not conj(0, 1).
        assert not np.allclose(ref[1, 0], np.conj(ref[0, 1]))

        swapped = cp.zeros(beam_i.shape, dtype=dtype)
        GPUBeamEvaluator.get_apparent_flux_polarized_beam_pair(
            cp.asarray(_swap_axis_feed(beam_i)), cp.asarray(_swap_axis_feed(beam_j)),
            cp.asarray(flux), swapped,
        )
        assert _rel_err(_to_host(swapped), ref) > 0.1

    @pytest.mark.parametrize("precision", [1, 2])
    def test_apparent_flux_polarized_pair(self, precision):
        from fftvis.gpu.beams import GPUBeamEvaluator

        cp = _cp()
        dtype, rtol = PRECISIONS[precision]
        rng = np.random.default_rng(14)
        beam_i = _jones(rng, NSRC, dtype)
        beam_j = _jones(rng, NSRC, dtype)
        coherency = _coherency(rng, NSRC, dtype)

        ref = np.zeros_like(beam_i)
        CPUBeamEvaluator.get_apparent_flux_polarized_pair(beam_i, beam_j, coherency, ref)

        out = cp.zeros(beam_i.shape, dtype=dtype)
        GPUBeamEvaluator.get_apparent_flux_polarized_pair(
            cp.asarray(beam_i), cp.asarray(beam_j), cp.asarray(coherency), out
        )
        assert _rel_err(_to_host(out), ref) < rtol

        swapped = cp.zeros(beam_i.shape, dtype=dtype)
        GPUBeamEvaluator.get_apparent_flux_polarized_pair(
            cp.asarray(_swap_axis_feed(beam_i)), cp.asarray(_swap_axis_feed(beam_j)),
            cp.asarray(coherency), swapped,
        )
        assert _rel_err(_to_host(swapped), ref) > 0.1

    def test_pair_kernels_reduce_to_same_beam_kernels(self):
        from fftvis.gpu.beams import GPUBeamEvaluator

        cp = _cp()
        rng = np.random.default_rng(15)
        beam = cp.asarray(_jones(rng, NSRC, np.complex128))
        flux = cp.asarray(rng.uniform(0.5, 2, NSRC))
        coherency = cp.asarray(_coherency(rng, NSRC, np.complex128))

        pair = cp.zeros_like(beam)
        GPUBeamEvaluator.get_apparent_flux_polarized_beam_pair(beam, beam, flux, pair)
        same = beam.copy()
        GPUBeamEvaluator.get_apparent_flux_polarized_beam(same, flux)
        assert _rel_err(_to_host(pair), _to_host(same)) < 1e-14

        GPUBeamEvaluator.get_apparent_flux_polarized_pair(beam, beam, coherency, pair)
        same = beam.copy()
        GPUBeamEvaluator.get_apparent_flux_polarized(same, coherency)
        assert _rel_err(_to_host(pair), _to_host(same)) < 1e-14

    # ------------------------------------------------------- evaluate_beam
    @staticmethod
    def _compare(beam, polarized, spline_opts=None, precision=2, device_coords=False):
        from fftvis.gpu.beams import GPUBeamEvaluator

        cp = _cp()
        dtype, rtol = PRECISIONS[precision]
        az, za = directions(np.random.default_rng(20))
        bi = beam_interface(beam, polarized)

        ref = CPUBeamEvaluator().evaluate_beam(
            bi, az.copy(), za.copy(), polarized, FREQ, spline_opts=spline_opts
        )
        evaluator = GPUBeamEvaluator(precision=precision)
        if device_coords:
            az, za = cp.asarray(az), cp.asarray(za)
        got = evaluator.evaluate_beam(
            bi, az, za, polarized, FREQ, spline_opts=spline_opts, check=True
        )

        assert isinstance(got, cp.ndarray)
        assert got.dtype == dtype
        assert got.shape == ref.shape
        assert got.shape == ((2, 2, NSRC) if polarized else (NSRC,))
        assert _rel_err(_to_host(got), ref) < rtol
        return evaluator, bi, got

    @pytest.mark.parametrize("polarized", [True, False])
    @pytest.mark.parametrize("precision", [1, 2])
    def test_evaluate_short_dipole(self, polarized, precision):
        self._compare(ShortDipoleBeam(), polarized, precision=precision)

    @pytest.mark.parametrize("polarized", [True, False])
    @pytest.mark.parametrize("spline_opts", [None, {"order": 1}, {"order": 3}])
    def test_evaluate_uvbeam(self, polarized, spline_opts):
        self._compare(read_efield_beam(), polarized, spline_opts)

    @pytest.mark.parametrize("spline_opts", [{"order": 1}, {"order": 3}])
    def test_evaluate_uvbeam_precision_1(self, spline_opts):
        self._compare(read_efield_beam(), True, spline_opts, precision=1)

    @pytest.mark.parametrize("spline_opts", [None, {"order": 1}, {"order": 3}])
    def test_evaluate_uvbeam_device_coordinates(self, spline_opts):
        """az/za already on the device, as a GPU coordinate rotator hands them over."""
        self._compare(read_efield_beam(), True, spline_opts, device_coords=True)

    def test_evaluate_uvbeam_spline_options(self):
        """Options beside ``order`` take the cupyx path and still match."""
        self._compare(read_efield_beam(), True, {"order": 1, "mode": "nearest"})
        self._compare(read_efield_beam(), True, {"order": 2, "cval": 0.5})

    def test_order_1_uses_matvis_kernel(self, monkeypatch):
        import matvis.gpu.beams as matvis_gpu_beams

        calls = []
        original = matvis_gpu_beams.gpu_beam_interpolation

        def spy(*args, **kwargs):
            calls.append(kwargs.get("order"))
            return original(*args, **kwargs)

        monkeypatch.setattr(matvis_gpu_beams, "gpu_beam_interpolation", spy)
        self._compare(read_efield_beam(), True, {"order": 1})
        assert calls == [1]
        self._compare(read_efield_beam(), True, {"order": 3})
        assert calls == [1]

    def test_repeat_beam_and_freq_does_not_reinterpolate(self, monkeypatch):
        from fftvis.gpu.beams import GPUBeamEvaluator

        calls = []
        original = UVBeam.interp

        def counting_interp(self, *args, **kwargs):
            calls.append(kwargs.get("freq_array"))
            return original(self, *args, **kwargs)

        monkeypatch.setattr(UVBeam, "interp", counting_interp)

        beam = read_efield_beam()
        bi = beam_interface(beam, True)
        evaluator = GPUBeamEvaluator()
        opts = {"order": 1}
        rng = np.random.default_rng(21)
        for _ in range(3):
            az, za = directions(rng)
            evaluator.evaluate_beam(bi, az, za, True, FREQ, spline_opts=opts)
        assert len(calls) == 1

        # Another frequency is staged separately; the first stays cached.
        other = FREQ + 0.5  # within freq_interp_tol, so the 150 MHz grid is reused
        evaluator.evaluate_beam(bi, az, za, True, other, spline_opts=opts)
        evaluator.evaluate_beam(bi, az, za, True, FREQ, spline_opts=opts)
        evaluator.evaluate_beam(bi, az, za, True, other, spline_opts=opts)
        assert len(calls) == 2

    def test_cache_is_fifo_and_holds_the_beam(self):
        from fftvis.gpu.beams import GPUBeamEvaluator

        evaluator = GPUBeamEvaluator(max_cached_beams=2)
        az, za = directions(np.random.default_rng(22), 16)
        beams = [beam_interface(read_efield_beam(), True) for _ in range(3)]
        for bi in beams:
            evaluator.evaluate_beam(bi, az, za, True, FREQ, spline_opts={"order": 1})

        cached = list(evaluator._beam_cache.values())
        assert [staged.beam for staged in cached] == beams[1:]
        assert all(staged.beam is key_beam for staged, key_beam in zip(cached, beams[1:]))

        evaluator.clear_cache()
        assert evaluator._beam_cache == {}

    def test_host_path_does_not_stage(self):
        from fftvis.gpu.beams import GPUBeamEvaluator

        evaluator, _, _ = self._compare(read_efield_beam(), True, None)
        assert evaluator._beam_cache == {}
        evaluator, _, _ = self._compare(ShortDipoleBeam(), True, {"order": 1})
        assert evaluator._beam_cache == {}
        assert isinstance(evaluator, GPUBeamEvaluator)

    def test_logs_interpolation_path_once(self, caplog):
        from fftvis.gpu.beams import GPUBeamEvaluator

        evaluator = GPUBeamEvaluator()
        bi = beam_interface(read_efield_beam(), True)
        az, za = directions(np.random.default_rng(23), 16)
        with caplog.at_level("INFO", logger="fftvis.gpu.beams"):
            for opts in ({"order": 1}, {"order": 1}, None, None, {"order": 1}):
                evaluator.evaluate_beam(bi, az, za, True, FREQ, spline_opts=opts)
        messages = [r.getMessage() for r in caplog.records if r.name == "fftvis.gpu.beams"]
        assert len(messages) == 2
        assert "on the device" in messages[0]
        assert "on the host" in messages[1]

    @pytest.mark.parametrize("spline_opts", [None, {"order": 1}])
    def test_check_rejects_invalid_values(self, spline_opts):
        from fftvis.gpu.beams import GPUBeamEvaluator

        beam = read_efield_beam()
        beam.data_array[:] = np.nan
        bi = beam_interface(beam, True)
        az, za = directions(np.random.default_rng(24), 16)
        evaluator = GPUBeamEvaluator()
        evaluator.evaluate_beam(bi, az, za, True, FREQ, spline_opts=spline_opts)
        with pytest.raises(ValueError, match="invalid value"):
            evaluator.evaluate_beam(bi, az, za, True, FREQ, spline_opts=spline_opts, check=True)

    def test_prepare_beam_evaluation_matches_cpu(self):
        from fftvis.gpu.beams import GPUBeamEvaluator

        antnums = [0, 1, 2]
        baselines = [(0, 1), (1, 2), (2, 0), (0, 0)]
        beam_idx = np.array([0, 1, 1])
        assert GPUBeamEvaluator.prepare_beam_evaluation(antnums, baselines, beam_idx) == (
            CPUBeamEvaluator.prepare_beam_evaluation(antnums, baselines, beam_idx)
        )

    def test_evaluate_uvbeam_az_za_simple(self):
        """az_za_simple (RectBivariateSpline) has no device twin, so it runs on the host."""
        from fftvis.gpu.beams import GPUBeamEvaluator

        az, za = directions(np.random.default_rng(25))
        bi = beam_interface(read_efield_beam(), True)
        ref = CPUBeamEvaluator().evaluate_beam(
            bi, az.copy(), za.copy(), True, FREQ, interpolation_function="az_za_simple"
        )
        evaluator = GPUBeamEvaluator()
        got = evaluator.evaluate_beam(
            bi, az, za, True, FREQ, interpolation_function="az_za_simple"
        )
        assert _rel_err(_to_host(got), ref) < 1e-12
        assert evaluator._beam_cache == {}

    def test_device_path_selection(self):
        from types import SimpleNamespace

        from fftvis.gpu.beams import GPUBeamEvaluator

        use = GPUBeamEvaluator._use_device_interp
        az_za = SimpleNamespace(_isuvbeam=True, beam=SimpleNamespace(pixel_coordinate_system="az_za"))
        healpix = SimpleNamespace(_isuvbeam=True, beam=SimpleNamespace(pixel_coordinate_system="healpix"))
        analytic = SimpleNamespace(_isuvbeam=False, beam=None)
        order = {"order": 3}

        assert use(az_za, order, "az_za_map_coordinates")
        assert not use(az_za, None, "az_za_map_coordinates")
        assert not use(az_za, {"mode": "nearest"}, "az_za_map_coordinates")
        assert not use(az_za, order, "az_za_simple")
        assert not use(healpix, order, "az_za_map_coordinates")
        assert not use(analytic, order, "az_za_map_coordinates")
