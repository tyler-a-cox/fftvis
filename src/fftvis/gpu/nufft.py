"""
GPU-specific non-uniform FFT implementation for fftvis.

Thin wrappers around ``cufinufft`` that mirror the CPU wrappers in
:mod:`fftvis.cpu.nufft`, so the two simulation engines can be compared
directly. Requires ``cufinufft>=2.4.1``, the first release with the GPU type-3
transforms (``cufinufft.nufft2d3`` / ``nufft3d3``).

Differences from the CPU wrappers:

* ``n_threads`` is accepted for signature compatibility and ignored.
* ``nthreads`` and ``showwarn`` are CPU-only finufft options; cufinufft rejects
  them, so they are never passed.
* ``modeord`` has no effect on a type-3 transform, so it is only passed to the
  type-1 transform, where fftvis relies on FFT-style ordering to select modes
  with signed indices.
* Coordinates are cast to float32 when the weights are complex64 (precision=1)
  and to float64 otherwise, since cufinufft requires the point and strength
  precisions to match.
"""

from typing import Literal

import numpy as np

from .utils import cp, cufinufft, require_gpu


def _real_dtype(weights) -> np.dtype:
    """Real dtype matching the precision of the (complex) weights."""
    return np.dtype(np.float32) if weights.dtype == np.complex64 else np.dtype(np.float64)


def _clamp_eps(eps: float, real_dtype) -> float:
    """Raise ``eps`` to the machine epsilon of ``real_dtype``.

    cufinufft does the same clamp internally, but at v2.4.1 a type-3 plan
    created with a too-small tolerance can report the warning code from
    ``makeplan``, which the Python interface raises as an error. fftvis's
    precision=1 default (1e-6) is above float32 epsilon, but an explicit
    ``eps`` need not be.
    """
    return max(float(eps), float(np.finfo(real_dtype).eps))


def _to_device(arrays, dtype) -> list:
    """Return contiguous device copies (or views) of ``arrays`` with ``dtype``."""
    return [cp.ascontiguousarray(cp.asarray(a, dtype=dtype)) for a in arrays]


def gpu_nufft2d(
    x,
    y,
    weights,
    u,
    v,
    eps: float,
    n_threads: int = 1,
    upsample_factor: Literal[1.25, 2] = 2,
):
    """
    Perform a 2D type-3 non-uniform FFT on the GPU.

    Parameters
    ----------
    x : cp.ndarray
        X coordinates of source positions.
    y : cp.ndarray
        Y coordinates of source positions.
    weights : cp.ndarray
        Weights of sources (typically beam-weighted fluxes), of shape (nsrc,)
        or (n_trans, nsrc). Several transforms (e.g. all four polarization
        products) are done in one call when ``n_trans > 1``.
    u : cp.ndarray
        U coordinates for baselines.
    v : cp.ndarray
        V coordinates for baselines.
    eps : float
        Desired accuracy of the transform.
    n_threads : int
        Unused on the GPU; accepted for compatibility with
        :func:`fftvis.cpu.nufft.cpu_nufft2d`.
    upsample_factor : default = 2
        Upsampling factor for the non-uniform FFT.

    Returns
    -------
    cp.ndarray
        Visibility data, of shape (nbls,) or (n_trans, nbls).
    """
    require_gpu()
    weights = cp.ascontiguousarray(cp.asarray(weights))
    real_dtype = _real_dtype(weights)
    x, y, u, v = _to_device((x, y, u, v), real_dtype)
    return cufinufft.nufft2d3(
        x,
        y,
        weights,
        u,
        v,
        eps=_clamp_eps(eps, real_dtype),
        upsampfac=float(upsample_factor),
    )


def gpu_nufft3d(
    x,
    y,
    z,
    weights,
    u,
    v,
    w,
    eps: float,
    upsample_factor: int = 2,
    n_threads: int = 1,
):
    """
    Perform a 3D type-3 non-uniform FFT on the GPU.

    Parameters
    ----------
    x : cp.ndarray
        X coordinates of source positions.
    y : cp.ndarray
        Y coordinates of source positions.
    z : cp.ndarray
        Z coordinates of source positions.
    weights : cp.ndarray
        Weights of sources (typically beam-weighted fluxes), of shape (nsrc,)
        or (n_trans, nsrc).
    u : cp.ndarray
        U coordinates for baselines.
    v : cp.ndarray
        V coordinates for baselines.
    w : cp.ndarray
        W coordinates for baselines.
    eps : float
        Desired accuracy of the transform.
    upsample_factor : default = 2
        Upsampling factor for the non-uniform FFT.
    n_threads : int
        Unused on the GPU; accepted for compatibility with
        :func:`fftvis.cpu.nufft.cpu_nufft3d`.

    Returns
    -------
    cp.ndarray
        Visibility data, of shape (nbls,) or (n_trans, nbls).
    """
    require_gpu()
    weights = cp.ascontiguousarray(cp.asarray(weights))
    real_dtype = _real_dtype(weights)
    x, y, z, u, v, w = _to_device((x, y, z, u, v, w), real_dtype)
    return cufinufft.nufft3d3(
        x,
        y,
        z,
        weights,
        u,
        v,
        w,
        eps=_clamp_eps(eps, real_dtype),
        upsampfac=float(upsample_factor),
    )


# Type-1 plan cache.
#
# A type-1 plan is fixed by (n_modes, n_trans, eps, dtype, upsampfac), all of
# which are constant over a simulation; the number of non-uniform points is not
# part of the plan. One plan therefore serves every time, chunk and frequency,
# with only ``setpts`` and ``execute`` per call, which keeps the cuFFT plan and
# workspace for the upsampled grid out of the inner loop. (A type-3 plan cannot
# be reused this way: its internal grid is sized from both point sets, which
# change with time and frequency.)
_TYPE1_PLANS: dict = {}

#: Set to False to use the one-shot functional interface for type 1 instead.
USE_PLAN_CACHE = True


def clear_plan_cache() -> None:
    """Release cached cufinufft plans and their device workspaces."""
    _TYPE1_PLANS.clear()


def _type1_plan(n_modes: int, n_trans: int, eps: float, dtype, upsample_factor: float):
    """Return the cached 2D type-1 plan for these settings, building it if needed."""
    key = (
        int(n_modes),
        int(n_trans),
        float(eps),
        np.dtype(dtype).name,
        float(upsample_factor),
    )
    plan = _TYPE1_PLANS.get(key)
    if plan is None:
        plan = cufinufft.Plan(
            1,
            (int(n_modes), int(n_modes)),
            n_trans=int(n_trans),
            eps=float(eps),
            dtype=np.dtype(dtype).name,
            modeord=1,
            upsampfac=float(upsample_factor),
        )
        _TYPE1_PLANS[key] = plan
    return plan


def gpu_nufft2d_type1(
    x,
    y,
    weights,
    n_modes: int,
    index,
    eps: float,
    upsample_factor: int = 2,
    n_threads: int = 1,
):
    """
    Perform a 2D non-uniform FFT of type 1 on the GPU.

    Parameters
    ----------
    x : cp.ndarray
        X coordinates of source positions.
    y : cp.ndarray
        Y coordinates of source positions.
    weights : cp.ndarray
        Weights of sources (typically beam-weighted fluxes), of shape (nsrc,)
        or (n_trans, nsrc).
    n_modes : int
        Number of fourier modes returned in the Type 1 NUFFT. The resulting
        transform will be of shape (..., n_modes, n_modes) prior to indexing.
        This value should be at least as large as the maximum difference between the
        largest and smallest index values in the index array.
    index : np.ndarray or cp.ndarray
        Integer array of shape (2, nbls) selecting modes from the 2D transform.
        Indices may be negative: with ``modeord=1`` the zero mode comes first,
        so signed indices wrap to the right modes.
    eps : float
        Desired accuracy of the transform.
    upsample_factor : default = 2
        Upsampling factor for the non-uniform FFT.
    n_threads : int
        Unused on the GPU; accepted for compatibility with
        :func:`fftvis.cpu.nufft.cpu_nufft2d_type1`.

    Returns
    -------
    cp.ndarray
        Visibility data, of shape (nbls,) or (n_trans, nbls).
    """
    require_gpu()
    weights = cp.ascontiguousarray(cp.asarray(weights))
    real_dtype = _real_dtype(weights)
    x, y = _to_device((x, y), real_dtype)
    eps = _clamp_eps(eps, real_dtype)

    if USE_PLAN_CACHE:
        n_trans = 1 if weights.ndim == 1 else weights.shape[0]
        plan = _type1_plan(n_modes, n_trans, eps, weights.dtype, upsample_factor)
        plan.setpts(x, y)
        model = plan.execute(weights)
    else:
        model = cufinufft.nufft2d1(
            x,
            y,
            weights,
            (int(n_modes), int(n_modes)),
            eps=eps,
            modeord=1,
            upsampfac=float(upsample_factor),
        )

    index = cp.asarray(index)
    return model[..., index[0], index[1]]
