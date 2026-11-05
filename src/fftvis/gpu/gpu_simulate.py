"""
GPU-specific simulation implementation for fftvis.

This module mirrors :mod:`fftvis.cpu.cpu_simulate` function for function: the
setup in ``simulate`` (including the gridded-array check), the time → source
chunk → frequency → beam pair loop in ``_evaluate_vis_chunk``, and the helpers
``_evaluate_beam_list``, ``_compute_apparent_coherency``, ``_run_nufft`` (with
the same axis flips) and ``_compute_basis_visibilities`` (eigenbeams), with
numpy replaced by cupy and finufft by cufinufft.

Deliberate differences from the CPU engine
------------------------------------------
* **One device, no Ray.** ``nprocesses``, ``nthreads`` and ``force_use_ray``
  are accepted for signature compatibility; a warning is logged when they ask
  for more than one process. ``trace_mem`` and ``enable_memory_monitor`` are
  ignored.
* **The output is allocated once**, on the device, as
  ``(ntimes, nbls, nfeeds, nfeeds, nfreqs)``, and copied to the host at the end.
* **Coordinate rotation follows ``coord_method``.** A rotator whose class sets
  ``requires_gpu`` (matvis's ``GPUCoordinateRotationERFA``) is built with
  ``gpu=True`` and keeps its arrays on the device; any other rotator runs on the
  host and each source chunk is uploaded. A device rotator cannot be used with
  a polarized sky: matvis's ``CoordinateRotation.select_chunk`` indexes the
  host ``skycoords`` RA/Dec arrays with the device ``above_horizon`` index
  array. That combination raises a ``ValueError`` up front.
* **The type-3 grid is sized before the first transform** (see
  :func:`estimate_type3_grid`), and a grid that would not fit in free device
  memory raises ``MemoryError``. The type-1 grid (gridded arrays) is
  ``n_modes**2`` and is not checked.
* **Type-1 transforms reuse one cached cufinufft plan** per simulation (see
  :func:`fftvis.gpu.nufft.gpu_nufft2d_type1`); the cache is cleared when
  ``simulate`` returns, like the staged beam grids.
"""

import logging
import math
import time
from typing import Literal, Union

import numpy as np
from astropy import units as un
from astropy.coordinates import EarthLocation, SkyCoord
from astropy.time import Time
from matvis import coordinates
from matvis.core.coords import CoordinateRotation
from pyuvdata import UVBeam
from pyuvdata.beam_interface import BeamInterface

from .. import utils
from ..core.antenna_gridding import check_antpos_griddability
from ..core.simulate import SimulationEngine, default_accuracy_dict
from ..cpu import utils as cpu_utils
from .beams import GPUBeamEvaluator
from .nufft import clear_plan_cache, gpu_nufft2d, gpu_nufft2d_type1, gpu_nufft3d
from . import utils as gpu_utils
from .utils import cp, require_gpu

logger = logging.getLogger(__name__)

# Module-level evaluator, mirroring the CPU engine's `_cpu_beam_evaluator`.
_gpu_beam_evaluator = GPUBeamEvaluator()

# finufft constants (include/cufinufft/defs.h at v2.4.1).
_MAX_NSPREAD = 16
_ARRAYWIDCEN_GROWFRAC = 0.1
# cufinufft's default gpu_maxbatchsize heuristic: min(n_trans, 8).
_MAX_BATCH = 8
# Device memory a type-3 plan takes beyond its grids and cuFFT work area (point
# arrays, sort indices, cuFFT plan, module load): 16-70 MB measured on an RTX
# 3090 with cufinufft 2.5.1 at 2e4 sources.
_TYPE3_OVERHEAD_BYTES = 128 * 2**20


def _nspread(eps: float, upsample_factor: float, real_dtype) -> int:
    """finufft's kernel width for ``eps`` (``setup_spreader`` in spreadinterp.cpp)."""
    eps = max(float(eps), float(np.finfo(real_dtype).eps))
    if upsample_factor == 2.0:
        ns = math.ceil(-math.log10(eps / 10.0))
    else:
        ns = math.ceil(-math.log(eps) / (math.pi * math.sqrt(1.0 - 1.0 / upsample_factor)))
    return min(max(2, ns), _MAX_NSPREAD)


def _next235even(n: int) -> int:
    """Smallest even integer >= ``n`` with no prime factors above 5."""
    if n <= 2:
        return 2
    n += n % 2
    while True:
        m = n
        for p in (2, 3, 5):
            while m % p == 0:
                m //= p
        if m == 1:
            return n
        n += 2


def _array_half_width(lo: float, hi: float) -> float:
    """finufft's ``arraywidcen`` half-width (the centre is folded in when small)."""
    w = (hi - lo) / 2
    c = (hi + lo) / 2
    if abs(c) < _ARRAYWIDCEN_GROWFRAC * w:
        w += abs(c)
    return w


def estimate_type3_grid(
    topo,
    uvw,
    dim: int,
    upsample_factor: float = 2.0,
    eps: float = 1e-12,
    n_trans: int = 1,
    complex_dtype=np.complex128,
) -> tuple:
    """
    Estimate the device memory of cufinufft's type-3 grids.

    finufft sizes each dimension of the type-3 fine grid from the product of
    the source and target half-widths (``set_nhg_type3`` in
    ``include/cufinufft/utils.h``)::

        nf = next235even(2 * upsampfac * S * X / pi + nspread + 1)

    and runs the transform through an inner type-2 plan with ``nf`` modes,
    whose own fine grid is ``upsampfac`` times larger again. The type-3 grid
    is allocated for a batch of ``min(n_trans, 8)`` transforms, the inner grid
    for one: ``cufinufft_makeplan_impl`` sets the plan's ``gpu_maxbatchsize``
    to ``max(gpu_maxbatchsize, 1)``, and ``setpts`` builds the inner plan from
    a copy of those options (``include/cufinufft/impl.h`` at v2.5.1). The
    inner plan's cuFFT work area is 0 or one inner grid depending on the grid
    shape (measured on an RTX 3090: 0 for 512x512x288, exactly one grid for
    720x720x360), so one more inner grid is reserved for it. A non-coplanar
    array with long baselines can need a grid far larger than the
    visibilities: this is the main out-of-memory risk on the device, and an
    allocation failure inside cufinufft 2.5.1 aborts the process (the plan is
    freed twice), so this errs on the large side.

    Adapted from ``estimate_type3_grid`` in the upstream ``gpu_new`` branch,
    which leaves out the factor 2, the kernel width and the inner grid.

    Parameters
    ----------
    topo : array_like
        Source coordinates, shape ``(3, nsrc)``, already scaled by ``2*pi``.
    uvw : array_like
        Baseline coordinates in wavelengths, shape ``(3, nbls)``, at the
        frequency to check (the highest one gives the largest grid). The
        half-width used is ``max(|uvw|)``, which bounds every baseline subset
        and its sign flips.
    dim : int
        Transform dimensionality (2 or 3).
    upsample_factor : float
        finufft's ``upsampfac``.
    eps : float
        Requested accuracy; sets the kernel width.
    n_trans : int
        Number of transforms per call (``nfeeds**2``).
    complex_dtype : np.dtype
        Complex dtype of the transform.

    Returns
    -------
    modes : list of int
        Size of the type-3 fine grid per dimension.
    nbytes : int
        Estimated device bytes of one type-3 plan: the type-3 grid for one
        batch, the inner type-2 grid, a bound on its cuFFT work area, and a
        fixed overhead.
    """
    complex_dtype = np.dtype(complex_dtype)
    real_dtype = np.float32 if complex_dtype == np.complex64 else np.float64
    ns = _nspread(eps, upsample_factor, real_dtype)
    modes, inner_modes = [], []
    for d in range(dim):
        x = _array_half_width(float(topo[d].min()), float(topo[d].max()))
        s = float(abs(uvw[d]).max())
        # set_nhg_type3's guards for a zero width.
        if x == 0.0:
            x, s = (1.0, 1.0) if s == 0.0 else (1.0 / s, s)
        else:
            s = max(s, 1.0 / x)
        nf = max(int(2.0 * upsample_factor * s * x / math.pi + ns + 1), 2 * ns)
        nf = _next235even(nf)
        modes.append(nf)
        # Inner type-2 plan (set_nf_type12).
        inner_modes.append(_next235even(max(math.ceil(upsample_factor * nf), 2 * ns)))
    batch = min(int(n_trans), _MAX_BATCH)
    ncells = math.prod(modes) * batch + 2 * math.prod(inner_modes)
    return modes, ncells * complex_dtype.itemsize + _TYPE3_OVERHEAD_BYTES


def _free_device_memory() -> int:
    """Free device memory in bytes, counting blocks cached by cupy's memory pool."""
    free = int(cp.cuda.Device().mem_info[0])
    return free + int(cp.get_default_memory_pool().free_bytes())


def _check_type3_grid(topo, uvw_max, is_coplanar, upsample_factor, eps, nfeeds, complex_dtype):
    """Raise MemoryError if the type-3 grids would not fit in free device memory."""
    modes, nbytes = estimate_type3_grid(
        topo,
        uvw_max,
        2 if is_coplanar else 3,
        upsample_factor=upsample_factor,
        eps=eps,
        n_trans=nfeeds**2,
        complex_dtype=complex_dtype,
    )
    free = _free_device_memory()
    logger.debug(
        "Estimated type-3 grid %s (~%.2f GB); %.2f GB free",
        modes, nbytes / 1024**3, free / 1024**3,
    )
    if nbytes > free:
        raise MemoryError(
            f"The type-3 NUFFT grids are estimated at {nbytes / 1024**3:.2f} GB "
            f"(fine grid {modes}, at the highest frequency) but only "
            f"{free / 1024**3:.2f} GB of device memory is free. The grid grows "
            "with the product of the source spread and the longest baseline in "
            "wavelengths, per dimension; a non-coplanar array (3D transform) is "
            "the usual cause. Try upsample_factor=1.25, a coplanar array, or "
            "fewer/shorter baselines."
        )
    return modes, nbytes


def _evaluate_beam_list(
    beam_list: list,
    az,
    za,
    polarized: bool,
    freq: float,
    beam_spline_opts: dict,
    interpolation_function: str,
    complex_dtype: np.dtype,
) -> list:
    """Evaluate every beam in beam_list at the given az/za positions.

    GPU counterpart of :func:`fftvis.cpu.cpu_simulate._evaluate_beam_list`.

    Parameters
    ----------
    beam_list : list
        List of beam objects (UVBeam or BeamInterface).
    az, za : np.ndarray or cp.ndarray
        Azimuth and zenith angle arrays (radians), shape (nsrc,).
    polarized : bool
        Whether to evaluate polarized beam components.
    freq : float
        Frequency in Hz.
    beam_spline_opts : dict or None
        Options passed to the spline interpolator.
    interpolation_function : str
        Name of the interpolation function to use.
    complex_dtype : np.dtype
        Complex dtype to cast the result to if needed.

    Returns
    -------
    list of cp.ndarray
        One evaluated beam array per beam in beam_list. Shape is
        (nfeeds, nfeeds, nsrc) for polarized, (nsrc,) otherwise.
    """
    beam_evaluations = []
    for beam in beam_list:
        be = _gpu_beam_evaluator.evaluate_beam(
            beam,
            az,
            za,
            polarized,
            freq,
            spline_opts=beam_spline_opts,
            interpolation_function=interpolation_function,
        )
        beam_evaluations.append(
            be if be.dtype == complex_dtype else be.astype(complex_dtype)
        )
    return beam_evaluations


def _compute_apparent_coherency(
    beam_evaluations: list,
    bi: int,
    bj: int,
    flux_here,
    freqidx: int,
    polarized: bool,
    polarized_sky_model: bool,
    nfeeds: int,
    nsim_sources: int,
    complex_dtype: np.dtype,
    apparent_buf,
):
    """Compute beam-weighted sky coherency for a single beam pair.

    GPU counterpart of
    :func:`fftvis.cpu.cpu_simulate._compute_apparent_coherency`, with the same
    branches and axis flips. Writes into *apparent_buf* and returns it reshaped
    to (nfeeds**2, nsrc) for the NUFFT.

    For a baseline whose first antenna uses beam ``bi`` and second antenna uses
    beam ``bj``, the polarized apparent coherency is ``A_bj^H C A_bi`` (A is the
    Jones matrix indexed [sky component, feed]).

    Parameters
    ----------
    beam_evaluations : list of cp.ndarray
        Pre-evaluated beams, one per unique beam in beam_list.
    bi, bj : int
        Indices into beam_evaluations for the beams of the first and second
        antenna of the baseline.
    flux_here : cp.ndarray
        Source flux array, shape (nsrc, nfreqs) or (nsrc, nfreqs, nfeeds, nfeeds).
    freqidx : int
        Frequency index into flux_here.
    polarized : bool
        Whether the simulation is polarized.
    polarized_sky_model : bool
        Whether the sky model is itself polarized.
    nfeeds : int
        Number of feed dimensions (1 or 2).
    nsim_sources : int
        Number of simulated sources in this chunk.
    complex_dtype : np.dtype
        Complex dtype to ensure the output array matches.
    apparent_buf : cp.ndarray
        Pre-allocated work buffer, shape (nfeeds, nfeeds, nsrc) or (nsrc,).

    Returns
    -------
    cp.ndarray
        Apparent coherency shaped (nfeeds**2, nsrc).
    """
    is_cross_pair = bi != bj

    if polarized and polarized_sky_model:
        logger.debug(
            "Using polarized sky model. Computing apparent flux for polarized sources."
        )
        coherency = cp.transpose(flux_here[:, freqidx], (1, 2, 0))
        if is_cross_pair:
            apparent_buf[:] = 0
            apparent_coherency = apparent_buf
            _gpu_beam_evaluator.get_apparent_flux_polarized_pair(
                beam_i=cp.flip(beam_evaluations[bj], axis=0),
                beam_j=cp.flip(beam_evaluations[bi], axis=0),
                coherency=coherency,
                out=apparent_coherency,
            )
        else:
            # The CPU engine copies into the buffer and mutates a flipped view
            # of it, leaving f(flip(A)) as seen through that view. Flipping into
            # the buffer first gives the same array without writing through a
            # negative-strided view on the device.
            apparent_buf[:] = cp.flip(beam_evaluations[bi], axis=0)
            apparent_coherency = apparent_buf
            _gpu_beam_evaluator.get_apparent_flux_polarized(apparent_coherency, coherency)

    elif polarized:
        logger.debug(
            "Using polarized beam. Computing apparent flux for unpolarized sources."
        )
        if is_cross_pair:
            logger.debug("Processing cross pair")
            apparent_buf[:] = 0
            apparent_coherency = apparent_buf
            _gpu_beam_evaluator.get_apparent_flux_polarized_beam_pair(
                beam_i=beam_evaluations[bj],
                beam_j=beam_evaluations[bi],
                flux=flux_here[:, freqidx],
                out=apparent_coherency,
            )
        else:
            apparent_buf[:] = beam_evaluations[bi]
            apparent_coherency = apparent_buf
            _gpu_beam_evaluator.get_apparent_flux_polarized_beam(
                apparent_coherency, flux_here[:, freqidx]
            )

    else:
        logger.debug(
            "Using unpolarized beam. Computing apparent flux for unpolarized sources."
        )
        cp.multiply(beam_evaluations[bi], beam_evaluations[bj], out=apparent_buf)
        cp.sqrt(apparent_buf, out=apparent_buf)

        apparent_buf *= flux_here[:, freqidx]
        apparent_coherency = apparent_buf

    # Reshape to (nfeeds**2, nsrc) for the NUFFT
    apparent_coherency = cp.reshape(apparent_coherency, (nfeeds**2, nsim_sources))

    if apparent_coherency.dtype != complex_dtype:
        apparent_coherency = apparent_coherency.astype(complex_dtype)

    return apparent_coherency


def _run_nufft(
    apparent_coherency,
    topo,
    uvw,
    bls,
    flipped,
    bls_idxs,
    use_type1: bool,
    is_coplanar: bool,
    tx,
    ty,
    type1_n_modes: int,
    eps: float,
    n_threads: int,
    upsample_factor: float,
    nfeeds: int,
):
    """Dispatch to the appropriate GPU NUFFT and return shaped visibilities.

    GPU counterpart of :func:`fftvis.cpu.cpu_simulate._run_nufft`.

    Parameters
    ----------
    apparent_coherency : cp.ndarray
        Beam-weighted sky coherency, shape (nfeeds**2, nsrc).
    topo : cp.ndarray
        Topocentric source coordinates, shape (3, nsrc).
    uvw : cp.ndarray
        Frequency-scaled baseline vectors, shape (3, nbls) (type-3 path only).
    bls : cp.ndarray
        Integer gridded baseline indices, shape (2, nbls) (type-1 path only).
    flipped : cp.ndarray or None
        Boolean mask of baselines to evaluate as their reversed baseline: these
        are computed at -UVW and returned as the Hermitian conjugate (over
        feeds) of that result, using V_ij = V_ji^H. None when no baseline of
        this pair is reversed (which skips two ``cp.where`` passes).
    bls_idxs : cp.ndarray or slice
        Indices of the baselines this beam pair contributes to.
    use_type1 : bool
        Use type-1 NUFFT (gridded array).
    is_coplanar : bool
        Use 2D instead of 3D NUFFT.
    tx, ty : cp.ndarray
        Frequency-scaled topo[0/1] (type-1 path only).
    type1_n_modes : int
        Grid size for type-1 transform.
    eps, n_threads, upsample_factor : float / int
        NUFFT accuracy and performance parameters. ``n_threads`` is ignored.
    nfeeds : int
        Number of feed dimensions.

    Returns
    -------
    cp.ndarray
        Visibilities shaped (nbls_here, nfeeds, nfeeds).
    """
    if use_type1:
        bls_here = bls[:, bls_idxs]
        if flipped is not None:
            bls_here = cp.where(flipped, -bls_here, bls_here)
        _vis_here = gpu_nufft2d_type1(
            tx,
            ty,
            apparent_coherency,
            n_modes=type1_n_modes,
            index=bls_here,
            eps=eps,
            n_threads=n_threads,
            upsample_factor=upsample_factor,
        )
    else:
        _uvw = uvw[:, bls_idxs]
        if flipped is not None:
            _uvw = cp.where(flipped, -_uvw, _uvw)
        if is_coplanar:
            _vis_here = gpu_nufft2d(
                topo[0],
                topo[1],
                apparent_coherency,
                _uvw[0],
                _uvw[1],
                eps=eps,
                n_threads=n_threads,
                upsample_factor=upsample_factor,
            )
        else:
            _vis_here = gpu_nufft3d(
                topo[0],
                topo[1],
                topo[2],
                apparent_coherency,
                _uvw[0],
                _uvw[1],
                _uvw[2],
                eps=eps,
                n_threads=n_threads,
                upsample_factor=upsample_factor,
            )

    # The baseline count of the transform's output also covers a slice index.
    nbls_here = _vis_here.shape[-1]
    _vis_here = _vis_here.reshape(nfeeds, nfeeds, nbls_here)

    # Flipped baselines: conjugate transpose over the feed axes (V_ij = V_ji^H)
    if flipped is not None:
        _vis_here = cp.where(flipped, cp.conj(cp.swapaxes(_vis_here, 0, 1)), _vis_here)

    return cp.swapaxes(_vis_here, 2, 0)


def _compute_basis_visibilities(
    beam_evaluations: list,
    flux_here,
    ant1_idxs,
    ant2_idxs,
    beam_coefs,
    freqidx: int,
    topo,
    uvw,
    bls,
    tx,
    ty,
    nbls: int,
    nfeeds: int,
    nsim_sources: int,
    complex_dtype: np.dtype,
    use_type1: bool,
    is_coplanar: bool,
    type1_n_modes: int,
    eps: float,
    n_threads: int,
    upsample_factor: float,
    polarized: bool = False,
    polarized_sky_model: bool = False,
):
    """Compute the coefficient-weighted basis visibilities for all baselines.

    GPU counterpart of
    :func:`fftvis.cpu.cpu_simulate._compute_basis_visibilities`, which
    documents the measurement equation. The loop over ``k <= l``, the
    coefficient weights (second antenna conjugated) and the off-diagonal pairs
    evaluated at every baseline ``b`` and at ``-b`` (giving
    ``V_tilde[l, k](b) = V_tilde[k, l](-b)^H``) are the same as on the CPU.

    Parameters
    ----------
    beam_evaluations : list of cp.ndarray
        Evaluated basis beams, length nbasis.
    flux_here : cp.ndarray
        Source flux, shape ``(nsrc, nfreqs)`` or ``(nsrc, nfreqs, nfeeds, nfeeds)``.
    ant1_idxs, ant2_idxs : cp.ndarray
        Antenna indices for each baseline, each shape ``(nbls,)``.
    beam_coefs : cp.ndarray
        Per-antenna basis coefficients, shape ``(nant, nbasis, nfreqs)``.
    freqidx : int
        Frequency index into flux_here and beam_coefs.
    topo, uvw, bls, tx, ty : cp.ndarray
        Coordinates for :func:`_run_nufft`.
    nbls : int
        Total number of baselines.
    nfeeds : int
        Number of feed dimensions (1 or 2).
    nsim_sources : int
        Number of simulated sources.
    complex_dtype : np.dtype
        Complex dtype for accumulation.
    use_type1, is_coplanar : bool
        NUFFT mode flags.
    type1_n_modes : int
        Grid size for type-1 transform.
    eps, n_threads, upsample_factor : float / int
        NUFFT accuracy and performance parameters.
    polarized : bool
        Whether basis beams have polarization structure.
    polarized_sky_model : bool
        Whether the sky model carries full coherency.

    Returns
    -------
    cp.ndarray
        Visibilities summed over basis pairs, shape ``(nbls, nfeeds, nfeeds)``.
    """
    nbasis = len(beam_evaluations)

    vis_out = cp.zeros((nbls, nfeeds, nfeeds), dtype=complex_dtype)

    # Diagonal pairs run every baseline once and reverse none of them, so a
    # slice (a view) replaces the CPU engine's arange (a gather on the device)
    # and the flip machinery is skipped. Off-diagonal pairs run every baseline
    # followed by every baseline evaluated as its reverse.
    diag_bls_idxs = slice(0, nbls)
    all_bls = cp.arange(nbls)
    offdiag_bls_idxs = cp.concatenate([all_bls, all_bls])
    offdiag_flipped = cp.concatenate(
        [cp.zeros(nbls, dtype=bool), cp.ones(nbls, dtype=bool)]
    )

    if polarized:
        _apparent_buf = cp.empty((nfeeds, nfeeds, nsim_sources), dtype=complex_dtype)
    else:
        _apparent_buf = cp.empty(nsim_sources, dtype=complex_dtype)

    # As on the CPU: the right (ant2) coefficients are conjugated.
    ant1_c = beam_coefs[ant1_idxs, :, freqidx]          # c_ik    (nbls, K)
    ant2_c = beam_coefs[ant2_idxs, :, freqidx].conj()   # c_jl^*  (nbls, K)

    for k in range(nbasis):
        for l in range(k, nbasis):
            phi_kl = _compute_apparent_coherency(
                beam_evaluations=beam_evaluations,
                bi=k,
                bj=l,
                flux_here=flux_here,
                freqidx=freqidx,
                polarized=polarized,
                polarized_sky_model=polarized_sky_model,
                nfeeds=nfeeds,
                nsim_sources=nsim_sources,
                complex_dtype=complex_dtype,
                apparent_buf=_apparent_buf,
            )

            off_diag = l != k
            vis = _run_nufft(
                apparent_coherency=phi_kl,
                topo=topo,
                uvw=uvw,
                bls=bls,
                flipped=offdiag_flipped if off_diag else None,
                bls_idxs=offdiag_bls_idxs if off_diag else diag_bls_idxs,
                use_type1=use_type1,
                is_coplanar=is_coplanar,
                tx=tx,
                ty=ty,
                type1_n_modes=type1_n_modes,
                eps=eps,
                n_threads=n_threads,
                upsample_factor=upsample_factor,
                nfeeds=nfeeds,
            )  # (nbls, nfeeds, nfeeds), or (2 * nbls, ...) for off-diagonal pairs

            vis_out += (ant1_c[:, k] * ant2_c[:, l])[:, None, None] * vis[:nbls]
            if off_diag:
                vis_out += (ant1_c[:, l] * ant2_c[:, k])[:, None, None] * vis[nbls:]

    return vis_out


class GPUSimulationEngine(SimulationEngine):
    """GPU implementation of the simulation engine."""

    def simulate(
        self,
        ants: dict,
        freqs: np.ndarray,
        fluxes: np.ndarray,
        beam_list: list[Union[UVBeam, BeamInterface]],
        ra: np.ndarray,
        dec: np.ndarray,
        times: Union[np.ndarray, Time],
        telescope_loc: EarthLocation,
        baselines: list[tuple] = None,
        beam_idx: np.ndarray = None,
        precision: int = 2,
        polarized: bool = False,
        eps: float = None,
        upsample_factor: Literal[1.25, 2] = 2,
        beam_spline_opts: dict = None,
        flat_array_tol: float = 1e-6,
        interpolation_function: str = "az_za_map_coordinates",
        nprocesses: int | None = 1,
        nthreads: int | None = None,
        coord_method: Literal[
            "CoordinateRotationAstropy",
            "CoordinateRotationERFA",
            "GPUCoordinateRotationERFA",
        ] = "CoordinateRotationERFA",
        coord_method_params: dict | None = None,
        force_use_ray: bool = False,
        force_use_type3: bool = False,
        trace_mem: bool = False,
        enable_memory_monitor: bool = False,
        nchunks: int = 1,
        source_buffer=1.0,
        beam_coefs: np.ndarray = None,
    ) -> np.ndarray:
        """
        Simulate visibilities using GPU implementation.

        The signature matches
        :meth:`fftvis.cpu.cpu_simulate.CPUSimulationEngine.simulate`, and so
        does the returned host array. ``nprocesses``, ``nthreads``,
        ``force_use_ray``, ``trace_mem`` and ``enable_memory_monitor`` are
        accepted and ignored (see the module docstring).

        Parameters
        ----------
        beam_coefs : np.ndarray, optional
            Per-antenna basis coefficients, shape ``(nant, K, nfreqs)``. When
            provided, beam_list is interpreted as K basis beams rather than
            per-antenna beams, as in the CPU engine.

        See base class for all other parameter descriptions.

        Raises
        ------
        ValueError
            For a device coordinate rotator combined with a polarized sky.
        MemoryError
            If the type-3 grid would not fit in free device memory.
        """
        require_gpu()

        if nprocesses != 1 or force_use_ray:
            logger.warning(
                "The GPU engine runs on a single device without Ray; "
                f"nprocesses={nprocesses} and force_use_ray={force_use_ray} are ignored."
            )

        # Get sizes of inputs
        nbeam = len(beam_list)
        nant = len(ants)

        nfeeds = 2 if polarized else 1

        if precision == 1:
            real_dtype = np.float32
            complex_dtype = np.complex64
        else:
            real_dtype = np.float64
            complex_dtype = np.complex128

        _gpu_beam_evaluator.precision = precision

        if eps is None:
            eps = default_accuracy_dict[precision]

        if ra.dtype != real_dtype:
            ra = ra.astype(real_dtype)
        if dec.dtype != real_dtype:
            dec = dec.astype(real_dtype)
        if freqs.dtype != real_dtype:
            freqs = freqs.astype(real_dtype)

        beam_idx = utils.validate_beam_idx(beam_idx, beam_coefs, nbeam, nant)

        # Get the redundant groups
        if baselines is None:
            reds = utils.get_pos_reds(ants, include_autos=True)
            baselines = [red[0] for red in reds]

        # Prepare source catalog for the given fluxes
        coherency, polarized_sky_model = cpu_utils.prepare_source_catalog(
            fluxes, polarized_beam=polarized
        )
        if coherency.dtype != complex_dtype:
            coherency = coherency.astype(complex_dtype)

        # Flatten antenna positions
        antnums = list(ants.keys())
        antkey_to_idx = dict(zip(ants.keys(), range(len(ants))))
        antvecs = np.array([ants[ant] for ant in ants], dtype=real_dtype)

        # If the array is flat within tolerance, we can check for griddability
        if np.abs(antvecs[:, -1]).max() > flat_array_tol or force_use_type3:
            is_gridded = False
        else:
            is_gridded, gridded_antpos, basis_matrix = check_antpos_griddability(ants)

        # Rotate antenna positions to XY plane if not gridded
        if not is_gridded:
            rotation_matrix = utils.get_plane_to_xy_rotation_matrix(antvecs)
            rotation_matrix = np.ascontiguousarray(rotation_matrix.T)
            rotated_antvecs = np.dot(rotation_matrix, antvecs.T)
            rotated_ants = {ant: rotated_antvecs[:, antkey_to_idx[ant]] for ant in ants}
            rotation_matrix = rotation_matrix.astype(real_dtype)

            bls = np.array([rotated_ants[bl[1]] - rotated_ants[bl[0]] for bl in baselines])[
                :, :
            ].T

            # Check if the array is flat within tolerance
            is_coplanar = np.all(np.less_equal(np.abs(bls[2]), flat_array_tol))

            # Divide the baseline vectors by the speed of light to convert to seconds
            bls /= utils.speed_of_light
            bls = bls.astype(real_dtype)

        else:
            logger.info(
                "Using gridded coordinates for the array. Type 1 transform will be used."
            )
            # Compute the baseline vectors in the gridded coordinate system
            bls = np.array([
                gridded_antpos[bl[1]] - gridded_antpos[bl[0]]
                for bl in baselines]
            ).T
            bls = np.round(bls).astype(int)

            # Find the maximum extent of the array in gridded coordinates
            n_modes = 2 * int(np.round(np.max(np.abs(bls)))) + 1

            # Scale the basis to seconds, like the baselines of the type-3 path
            basis_matrix *= 1 / utils.speed_of_light
            basis_matrix = basis_matrix.astype(real_dtype)

            # Assume the array is coplanar for gridded coordinates
            is_coplanar = True
            rotation_matrix = np.eye(3, dtype=real_dtype)

        # Check if the times array is a numpy array
        if isinstance(times, np.ndarray):
            times = Time(times, format="jd")

        chunk_size = int(np.ceil(dec.size / nchunks))

        coord_method = CoordinateRotation._methods[coord_method]
        coord_method_params = dict(coord_method_params or {})

        # matvis's device rotators launch kernels on the arrays the base class
        # allocates, so they need gpu=True. Other rotators stay on the host
        # unless the caller asked for gpu=True explicitly.
        if getattr(coord_method, "requires_gpu", False):
            coord_method_params["gpu"] = True
        coord_on_gpu = bool(coord_method_params.get("gpu", False))

        if coord_on_gpu and polarized_sky_model:
            raise ValueError(
                f"coord_method={coord_method.__name__!r} with gpu=True cannot be "
                "used with a polarized sky model: matvis's "
                "CoordinateRotation.select_chunk indexes the host SkyCoord RA/Dec "
                "arrays with a device index array. Use a host rotator such as "
                "coord_method='CoordinateRotationERFA'."
            )

        coord_mgr = coord_method(
            flux=coherency,
            times=times,
            telescope_loc=telescope_loc,
            skycoords=SkyCoord(ra=ra * un.rad, dec=dec * un.rad, frame="icrs"),
            precision=precision,
            source_buffer=source_buffer,
            chunk_size=chunk_size,
            **coord_method_params,
        )

        if getattr(coord_mgr, "update_bcrs_every", 0) > (times[-1] - times[0]).to(un.s):
            coord_mgr._set_bcrs(0)  # pragma: no cover

        init_time = time.time()

        try:
            vis = self._evaluate_vis_chunk(
                time_idx=slice(None),
                freq_idx=slice(None),
                beam_list=beam_list,
                coord_mgr=coord_mgr,
                rotation_matrix=rotation_matrix,
                antnums=antnums,
                baselines=baselines,
                bls=bls,
                freqs=freqs,
                complex_dtype=complex_dtype,
                nfeeds=nfeeds,
                beam_idx=beam_idx,
                polarized=polarized,
                polarized_sky_model=polarized_sky_model,
                eps=eps,
                upsample_factor=upsample_factor,
                beam_spline_opts=beam_spline_opts,
                interpolation_function=interpolation_function,
                n_threads=1,
                is_coplanar=is_coplanar,
                use_type1=is_gridded,
                basis_matrix=basis_matrix if is_gridded else None,
                type1_n_modes=n_modes if is_gridded else None,
                nchunks=nchunks,
                beam_coefs=beam_coefs,
            )
            vis = cp.asnumpy(vis)
        finally:
            # Staged beam grids and type-1 plans hold device memory; don't keep
            # them between runs.
            _gpu_beam_evaluator.clear_cache()
            clear_plan_cache()

        logger.info(f"Main loop evaluation time: {time.time() - init_time}")

        # Reshape to expected output format
        return (
            np.transpose(vis, (4, 0, 2, 3, 1))
            if polarized
            else np.moveaxis(vis[..., 0, 0, :], 2, 0)
        )

    def _evaluate_vis_chunk(
        self,
        time_idx: slice,
        freq_idx: slice,
        beam_list: list[Union[UVBeam, BeamInterface]],
        coord_mgr: CoordinateRotation,
        rotation_matrix: np.ndarray,
        antnums: list,
        baselines: list[tuple],
        bls: np.ndarray,
        freqs: np.ndarray,
        complex_dtype: np.dtype,
        nfeeds: int,
        beam_idx: np.ndarray = None,
        polarized: bool = False,
        polarized_sky_model: bool = False,
        eps: float = None,
        upsample_factor: Literal[1.25, 2] = 2,
        beam_spline_opts: dict = None,
        interpolation_function: str = "az_za_map_coordinates",
        n_threads: int = 1,
        is_coplanar: bool = False,
        use_type1: bool = False,
        basis_matrix: float = None,
        type1_n_modes: int = None,
        trace_mem: bool = False,
        nchunks: int = 1,
        beam_coefs: np.ndarray = None,
    ):
        """
        Evaluate a chunk of visibility data on the GPU.

        Mirrors
        :meth:`fftvis.cpu.cpu_simulate.CPUSimulationEngine._evaluate_vis_chunk`,
        but indexes the output with chunk-local time and frequency indices, so
        any ``time_idx`` / ``freq_idx`` slice is safe.

        Returns
        -------
        cp.ndarray
            Device array of shape (nt_here, nbls, nfeeds, nfeeds, nf_here).

        See base class for all other parameter descriptions.
        """
        require_gpu()

        nbls = bls.shape[1]
        ntimes = len(coord_mgr.times)
        nfreqs = len(freqs)

        nt_here = len(coord_mgr.times[time_idx])
        nf_here = len(freqs[freq_idx])
        vis = cp.zeros(
            dtype=complex_dtype, shape=(nt_here, nbls, nfeeds, nfeeds, nf_here)
        )

        coord_mgr.setup()

        use_basis = beam_coefs is not None

        if use_basis:
            # Per-baseline antenna indices and the coefficients, on the device
            # once; _compute_basis_visibilities gathers rows per frequency.
            ant1_idxs = cp.asarray([antnums.index(bl[0]) for bl in baselines])
            ant2_idxs = cp.asarray([antnums.index(bl[1]) for bl in baselines])
            beam_coefs_gpu = cp.asarray(beam_coefs)
        else:
            (
                unique_beam_pairs,
                beam_pair_to_bls_idxs,
                beam_pair_to_flipped,
            ) = _gpu_beam_evaluator.prepare_beam_evaluation(
                antnums=antnums,
                baselines=baselines,
                beam_idx=beam_idx,
            )
            # Put the per-pair index arrays on the device once. A pair with no
            # flipped baselines gets None, so _run_nufft skips the conjugation.
            gpu_bls_idxs = {
                bp: cp.asarray(np.asarray(idxs, dtype=np.int64))
                for bp, idxs in beam_pair_to_bls_idxs.items()
            }
            gpu_flipped = {}
            for bp, flipped in beam_pair_to_flipped.items():
                flipped = np.asarray(flipped, dtype=bool)
                gpu_flipped[bp] = cp.asarray(flipped) if flipped.any() else None

        is_rotation_identity = np.allclose(rotation_matrix, np.eye(3))

        # Real baselines in seconds (type 3) or integer grid offsets (type 1).
        bls_gpu = cp.asarray(bls)
        # Baselines at the highest frequency of this chunk, for the grid check.
        uvw_max = None if use_type1 else bls * freqs[freq_idx].max()

        for time_index, ti in enumerate(range(ntimes)[time_idx]):
            coord_mgr.rotate(ti)

            for chunk in range(nchunks):
                topo, flux, nsim_sources = coord_mgr.select_chunk(chunk, ti)

                topo = topo[:, :nsim_sources]
                flux = flux[:nsim_sources]

                if nsim_sources == 0:
                    continue

                # Pre-allocate apparent coherency work buffer (standard path only)
                if not use_basis:
                    if polarized:
                        _apparent_buf = cp.empty(
                            (nfeeds, nfeeds, nsim_sources), dtype=complex_dtype
                        )
                    else:
                        _apparent_buf = cp.empty(nsim_sources, dtype=complex_dtype)

                # Host or device arrays, following the coordinate rotator;
                # GPUBeamEvaluator takes either.
                az, za = coordinates.enu_to_az_za(
                    enu_e=topo[0], enu_n=topo[1], orientation="uvbeam"
                )

                # Uploads for a host rotator; no-ops for a device one.
                topo = cp.asarray(topo)
                flux = cp.asarray(flux)

                if not is_rotation_identity:
                    gpu_utils.inplace_rot(rotation_matrix, topo)

                if basis_matrix is not None:
                    gpu_utils.inplace_rot(basis_matrix.T, topo)

                topo *= 2 * np.pi

                # Size the type-3 grid for this chunk before any transform.
                if not use_type1:
                    _check_type3_grid(
                        topo, uvw_max, is_coplanar, upsample_factor, eps, nfeeds,
                        complex_dtype,
                    )

                for freq_index, freqidx in enumerate(range(nfreqs)[freq_idx]):
                    freq = freqs[freqidx]

                    if use_type1:
                        # Frequency-scaled source coordinates, shared by all pairs.
                        uvw = None
                        tx = topo[0] * freq
                        ty = topo[1] * freq
                    else:
                        uvw = bls_gpu * freq
                        tx = ty = None

                    beam_evaluations = _evaluate_beam_list(
                        beam_list=beam_list,
                        az=az,
                        za=za,
                        polarized=polarized,
                        freq=freq,
                        beam_spline_opts=beam_spline_opts,
                        interpolation_function=interpolation_function,
                        complex_dtype=complex_dtype,
                    )

                    # -------------------------------------------------------
                    # Basis visibility path
                    # -------------------------------------------------------
                    if use_basis:
                        vis_basis = _compute_basis_visibilities(
                            beam_evaluations=beam_evaluations,
                            flux_here=flux,
                            ant1_idxs=ant1_idxs,
                            ant2_idxs=ant2_idxs,
                            beam_coefs=beam_coefs_gpu,
                            freqidx=freqidx,
                            topo=topo,
                            uvw=uvw,
                            bls=bls_gpu,
                            tx=tx,
                            ty=ty,
                            nbls=nbls,
                            nfeeds=nfeeds,
                            nsim_sources=nsim_sources,
                            complex_dtype=complex_dtype,
                            use_type1=use_type1,
                            is_coplanar=is_coplanar,
                            type1_n_modes=type1_n_modes,
                            eps=eps,
                            n_threads=n_threads,
                            upsample_factor=upsample_factor,
                            polarized=polarized,
                            polarized_sky_model=polarized_sky_model,
                        )
                        vis[time_index, :, :, :, freq_index] += vis_basis
                        continue

                    # -------------------------------------------------------
                    # Standard beam-pair path
                    # -------------------------------------------------------
                    for (bi, bj) in unique_beam_pairs:
                        bls_idxs = gpu_bls_idxs[(bi, bj)]
                        flipped = gpu_flipped[(bi, bj)]

                        apparent_coherency = _compute_apparent_coherency(
                            beam_evaluations=beam_evaluations,
                            bi=bi,
                            bj=bj,
                            flux_here=flux,
                            freqidx=freqidx,
                            polarized=polarized,
                            polarized_sky_model=polarized_sky_model,
                            nfeeds=nfeeds,
                            nsim_sources=nsim_sources,
                            complex_dtype=complex_dtype,
                            apparent_buf=_apparent_buf,
                        )

                        _vis_here = _run_nufft(
                            apparent_coherency=apparent_coherency,
                            topo=topo,
                            uvw=uvw,
                            bls=bls_gpu,
                            flipped=flipped,
                            bls_idxs=bls_idxs,
                            use_type1=use_type1,
                            is_coplanar=is_coplanar,
                            tx=tx,
                            ty=ty,
                            type1_n_modes=type1_n_modes,
                            eps=eps,
                            n_threads=n_threads,
                            upsample_factor=upsample_factor,
                            nfeeds=nfeeds,
                        )

                        # Basic indexing first gives a view of this (time,
                        # frequency) plane; the baseline scatter then writes
                        # through it. This avoids mixing scalars and an index
                        # array in one cupy subscript.
                        vis[time_index, :, :, :, freq_index][bls_idxs] += _vis_here

        return vis
