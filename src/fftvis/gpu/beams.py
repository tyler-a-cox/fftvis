"""
GPU-specific beam evaluation implementation for fftvis.

:class:`GPUBeamEvaluator` returns what :class:`~fftvis.cpu.beams.CPUBeamEvaluator`
returns -- the same shapes and values, in pyuvdata's ``(nax, nfeed, nsrc)``
order for polarized beams and the power-beam response ``(nsrc,)`` otherwise --
as cupy arrays of the complex dtype set by ``precision``.

Interpolation backend
---------------------
pyuvdata only interpolates on the host. A gridded ``az_za`` UVBeam can instead
be interpolated on the device, and that reproduces the CPU result when the CPU
would itself use :func:`scipy.ndimage.map_coordinates` at a known spline order:
``interpolation_function="az_za_map_coordinates"`` with ``beam_spline_opts``
setting ``order``. Then

* ``order=1`` (and no other options) uses matvis's ``gpu_beam_interpolation``;
* anything else uses :func:`cupyx.scipy.ndimage.map_coordinates` (the same
  spline algorithm, prefilter included, as ``scipy.ndimage``) on the real and
  imaginary parts.

Everything else (analytic beams, healpix beams, ``az_za_simple``, no ``order``)
is evaluated on the host with the CPU evaluator and uploaded.

Staged device grids are cached per ``(beam, frequency)``, so pyuvdata's
frequency interpolation runs once per frequency rather than once per call.
"""

import logging
from typing import Dict, Optional

import numpy as np
from pyuvdata.beam_interface import BeamInterface

from ..core.beams import BeamEvaluator
from ..cpu.beams import CPUBeamEvaluator
from .utils import cp, require_gpu

logger = logging.getLogger(__name__)


def _to_host(a):
    """Return ``a`` as a numpy array, copying it off the device if needed."""
    if cp is not None and isinstance(a, cp.ndarray):
        return cp.asnumpy(a)
    return np.asarray(a)


class _StagedBeam:
    """A beam's frequency-interpolated grid on the device.

    ``data`` has shape ``(nax, nfeed, nza, naz)`` and is complex, with the
    azimuth axis extended across the wrap the way pyuvdata extends it. A
    direction's pixel coordinates are ``((za - za_min) / dza, (az - az_min) / daz)``,
    the affine map pyuvdata's ``az_za_map_coordinates`` applies.
    """

    def __init__(self, beam, data, az_min, daz, za_min, dza):
        # Holding the beam keeps its id() from being reused while cached.
        self.beam = beam
        self.data = data
        self.az_min = az_min
        self.daz = daz
        self.za_min = za_min
        self.dza = dza


class GPUBeamEvaluator(BeamEvaluator):
    """GPU implementation of beam evaluation."""

    def __init__(self, precision: int = 2, max_cached_beams: int = 64, **kwargs):
        """
        Initialize the evaluator.

        Parameters
        ----------
        precision : int
            1 for complex64 beam values, 2 for complex128.
        max_cached_beams : int
            Number of staged ``(beam, frequency)`` grids kept on the device;
            the oldest is evicted first.
        """
        super().__init__(**kwargs)
        if precision not in (1, 2):
            raise ValueError(f"precision must be 1 or 2, got {precision}")
        self.precision = precision
        self.max_cached_beams = max(int(max_cached_beams), 1)
        self._beam_cache: Dict[tuple, _StagedBeam] = {}
        self._logged_paths = set()

    def _beam_dtype(self) -> np.dtype:
        """Complex dtype of the beam values, from ``precision``."""
        return np.dtype(np.complex64 if self.precision == 1 else np.complex128)

    def clear_cache(self):
        """Drop every staged beam grid."""
        self._beam_cache.clear()

    # ------------------------------------------------------------------
    # Beam evaluation
    # ------------------------------------------------------------------
    @staticmethod
    def _use_device_interp(beam, spline_opts, interpolation_function) -> bool:
        """Whether interpolating on the device reproduces the CPU evaluator."""
        if not getattr(beam, "_isuvbeam", False):
            return False
        if getattr(beam.beam, "pixel_coordinate_system", None) != "az_za":
            return False
        if interpolation_function != "az_za_map_coordinates":
            return False
        return bool(spline_opts) and "order" in spline_opts

    def _log_path(self, on_device: bool, order=None):
        """Log the interpolation path the first time it is taken."""
        if on_device in self._logged_paths:
            return
        self._logged_paths.add(on_device)
        if on_device:
            logger.info("Beam interpolation: on the device (spline order %s).", order)
        else:
            logger.info(
                "Beam interpolation: pyuvdata on the host, then uploaded. Use a "
                "gridded az_za UVBeam and set beam_spline_opts={'order': ...} to "
                "interpolate on the device."
            )

    def _stage_beam(self, beam: BeamInterface, freq: float) -> _StagedBeam:
        """Interpolate ``beam`` to ``freq`` and put its grid on the device.

        Cached per ``(beam, frequency, dtype)``, with FIFO eviction.
        """
        dtype = self._beam_dtype()
        key = (id(beam), float(freq), dtype)
        staged = self._beam_cache.get(key)
        if staged is not None and staged.beam is beam:
            return staged

        # The frequency interpolation BeamInterface.compute_response does.
        uvb = beam.beam.interp(
            freq_array=np.atleast_1d(freq),
            interpolation_function="az_za_map_coordinates",
            new_object=True,
            run_check=False,
        )
        data, phi, theta = uvb._prepare_coordinate_data(uvb.data_array)
        # Drop the (single) frequency axis. The grid goes up as complex even
        # for a power beam, since matvis takes a square root of real input.
        staged = _StagedBeam(
            beam,
            cp.asarray(data[:, :, 0].astype(dtype)),
            az_min=phi.min(),
            daz=(phi.max() - phi.min()) / (phi.size - 1),
            za_min=theta.min(),
            dza=(theta.max() - theta.min()) / (theta.size - 1),
        )

        while len(self._beam_cache) >= self.max_cached_beams:
            self._beam_cache.pop(next(iter(self._beam_cache)))
        self._beam_cache[key] = staged
        logger.debug(
            "Staged beam grid %s at %.6g Hz on the device (%d cached).",
            tuple(staged.data.shape), freq, len(self._beam_cache),
        )
        return staged

    @staticmethod
    def _interp_on_device(staged: _StagedBeam, planes, az, za, spline_opts):
        """Interpolate planes of a staged grid at az/za.

        Parameters
        ----------
        staged : _StagedBeam
            Staged beam grid.
        planes : cp.ndarray
            The ``(nax, nfeed, nza, naz)`` part of ``staged.data`` to use.
        az, za : cp.ndarray
            Directions, in radians.
        spline_opts : dict
            ``map_coordinates`` options, including ``order``.

        Returns
        -------
        cp.ndarray
            Shape ``(nax, nfeed, nsrc)``.
        """
        opts = dict(spline_opts)
        order = int(opts.pop("order"))

        if order == 1 and not opts:
            from matvis.gpu.beams import gpu_beam_interpolation

            # matvis maps za to za / dza, i.e. assumes the grid starts at
            # za = 0, so za is shifted by the grid's za_min first.
            out = gpu_beam_interpolation(
                planes[None],
                np.array([staged.daz]),
                np.array([staged.dza]),
                np.array([staged.az_min]),
                az,
                za - staged.za_min,
                order=1,
            )
            # matvis returns (nbeam, nfeed, nax, nsrc).
            return out[0].transpose(1, 0, 2)

        from cupyx.scipy import ndimage

        # Real and imaginary parts are interpolated separately; complex
        # support in cupyx's map_coordinates has varied across releases. Splines
        # are linear, so this is equivalent, and a complex cval splits the same way.
        cval = complex(opts.pop("cval", 0.0))
        real_dtype = planes.real.dtype
        coords = cp.stack([
            ((za - staged.za_min) / staged.dza).astype(real_dtype),
            ((az - staged.az_min) / staged.daz).astype(real_dtype),
        ])
        nax, nfeed = planes.shape[:2]
        out = cp.empty((nax, nfeed, az.size), dtype=planes.dtype)
        for ax in range(nax):
            for fd in range(nfeed):
                plane = planes[ax, fd]
                re = ndimage.map_coordinates(
                    cp.ascontiguousarray(plane.real), coords, order=order,
                    cval=cval.real, **opts,
                )
                im = ndimage.map_coordinates(
                    cp.ascontiguousarray(plane.imag), coords, order=order,
                    cval=cval.imag, **opts,
                )
                out[ax, fd] = re + 1j * im
        return out

    def evaluate_beam(
        self,
        beam: BeamInterface,
        az,
        za,
        polarized: bool,
        freq: float,
        check: bool = False,
        spline_opts: Optional[Dict] = None,
        interpolation_function: str = "az_za_map_coordinates",
    ):
        """
        Evaluate the beam pattern at the given coordinates on the GPU.

        Mirrors :meth:`fftvis.cpu.beams.CPUBeamEvaluator.evaluate_beam`.

        Parameters
        ----------
        beam : BeamInterface
            Beam object to evaluate.
        az : np.ndarray or cp.ndarray
            Azimuth coordinates in radians.
        za : np.ndarray or cp.ndarray
            Zenith angle coordinates in radians.
        polarized : bool
            Whether to evaluate the polarized beam.
        freq : float
            Frequency to evaluate the beam at in Hz.
        check : bool, optional
            Whether to check for invalid beam values.
        spline_opts : dict, optional
            Options for spline interpolation. Setting ``order`` lets a gridded
            az_za UVBeam be interpolated on the device.
        interpolation_function : str, optional
            The interpolation function to use.

        Returns
        -------
        cp.ndarray
            Beam values, shape ``(nax, nfeed, nsrc)`` if polarized, else
            ``(nsrc,)``.
        """
        require_gpu()

        # Saved for matvis compatibility, as the CPU evaluator does.
        self.polarized = polarized
        self.freq = freq
        self.spline_opts = spline_opts or {}

        on_device = self._use_device_interp(beam, spline_opts, interpolation_function)
        self._log_path(on_device, (spline_opts or {}).get("order"))

        if on_device:
            staged = self._stage_beam(beam, freq)
            # Unpolarized: the CPU evaluator keeps axis 0, feed/pol 0 only.
            planes = staged.data if polarized else staged.data[:1, :1]
            interp_beam = self._interp_on_device(
                staged, planes, cp.asarray(az), cp.asarray(za), spline_opts
            )
            if not polarized:
                interp_beam = interp_beam[0, 0]
        else:
            host = CPUBeamEvaluator.evaluate_beam(
                self,
                beam,
                _to_host(az),
                _to_host(za),
                polarized,
                freq,
                check=False,
                spline_opts=spline_opts,
                interpolation_function=interpolation_function,
            )
            interp_beam = cp.asarray(host)

        interp_beam = cp.ascontiguousarray(interp_beam, dtype=self._beam_dtype())

        if check:
            sm = cp.sum(interp_beam)
            if not bool(cp.isfinite(sm)):
                raise ValueError("Beam interpolation resulted in an invalid value")

        return interp_beam

    # Host-side bookkeeping over antenna numbers and baselines.
    prepare_beam_evaluation = staticmethod(CPUBeamEvaluator.prepare_beam_evaluation)

    # ------------------------------------------------------------------
    # Apparent-flux kernels
    #
    # cupy counterparts of the numba kernels in fftvis.cpu.beams, with the
    # same index convention: A[a, p, s] is the response of feed p to sky
    # axis a for source s, and the products contract over a.
    # ------------------------------------------------------------------
    @staticmethod
    def get_apparent_flux_polarized_beam(beam, flux):
        """Compute ``A^H A * flux`` in place.

        Parameters
        ----------
        beam : cp.ndarray
            Beam values, shape ``(nax, nfeed, nsrc)`` with ``nax == nfeed``.
            Overwritten with the result.
        flux : cp.ndarray
            Source fluxes, shape ``(nsrc,)``.
        """
        beam[:] = cp.einsum("aps,aqs->pqs", beam.conj(), beam) * flux

    @staticmethod
    def get_apparent_flux_polarized(beam, coherency):
        """Compute ``A^H C A`` in place.

        Parameters
        ----------
        beam : cp.ndarray
            Beam values, shape ``(2, 2, nsrc)``. Overwritten with the result.
        coherency : cp.ndarray
            Source coherency matrices, shape ``(2, 2, nsrc)``.
        """
        tmp = cp.einsum("aps,aqs->pqs", beam.conj(), coherency)
        beam[:] = cp.einsum("pbs,bqs->pqs", tmp, beam)

    @staticmethod
    def get_apparent_flux_polarized_beam_pair(beam_i, beam_j, flux, out):
        """Compute ``A_i^H A_j * flux`` for a baseline between two beams.

        Parameters
        ----------
        beam_i, beam_j : cp.ndarray
            Beam values, shape ``(nax, nfeed, nsrc)``.
        flux : cp.ndarray
            Source fluxes, shape ``(nsrc,)``.
        out : cp.ndarray
            Output array, shape ``(nfeed, nfeed, nsrc)``.
        """
        out[:] = cp.einsum("aps,aqs->pqs", beam_i.conj(), beam_j) * flux

    @staticmethod
    def get_apparent_flux_polarized_pair(beam_i, beam_j, coherency, out):
        """Compute ``A_i^H C A_j`` for a baseline between two beams.

        Parameters
        ----------
        beam_i, beam_j : cp.ndarray
            Beam values, shape ``(2, 2, nsrc)``.
        coherency : cp.ndarray
            Source coherency matrices, shape ``(2, 2, nsrc)``.
        out : cp.ndarray
            Output array, shape ``(2, 2, nsrc)``.
        """
        tmp = cp.einsum("aps,aqs->pqs", beam_i.conj(), coherency)
        out[:] = cp.einsum("pbs,bqs->pqs", tmp, beam_j)
