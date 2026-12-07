"""
CPU-specific non-uniform FFT implementation for fftvis.

This module provides CPU-specific NUFFT functionality using the finufft library.
"""

import numpy as np
import finufft
from typing import Literal

from ..core.simulate import default_accuracy_dict


_SUPPORTS_ALLOW_TOL_TOO_SMALL = np.lib.NumpyVersion(finufft.__version__) >= "2.6.0"


def _accuracy_options(eps: float | None, weights: np.ndarray) -> dict:
    """Resolve the default for the transform dtype and preserve explicit tolerances."""
    if eps is not None:
        return {"eps": eps}

    if weights.dtype == np.complex64:
        options = {"eps": default_accuracy_dict[1]}
        # Type-3 transforms can have a geometry-dependent error floor above 1e-6.
        # Before 2.6, FINUFFT continued when the requested tolerance was too small.
        if _SUPPORTS_ALLOW_TOL_TOO_SMALL:
            options["allow_tol_too_small"] = 1
        return options

    return {"eps": default_accuracy_dict[2]}


def cpu_nufft2d(
    x: np.ndarray,
    y: np.ndarray,
    weights: np.ndarray,
    u: np.ndarray,
    v: np.ndarray,
    eps: float | None,
    n_threads: int = 1,
    upsample_factor: Literal[1.25, 2] = 2,
) -> np.ndarray:
    """
    Perform a 2D non-uniform FFT on the CPU.

    Parameters
    ----------
    x : np.ndarray
        X coordinates of source positions.
    y : np.ndarray
        Y coordinates of source positions.
    weights : np.ndarray
        Weights of sources (typically beam-weighted fluxes).
    u : np.ndarray
        U coordinates for baselines.
    v : np.ndarray
        V coordinates for baselines.
    eps : float or None
        Desired accuracy of the transform. Use None for the dtype-dependent default.
    upsample_factor : default = 2
        Upsampling factor for the non-uniform FFT.
    n_threads : int
        Number of threads to use.

    Returns
    -------
    np.ndarray
        Visibility data.
    """
    return finufft.nufft2d3(
        x,
        y,
        weights,
        np.ascontiguousarray(u),
        np.ascontiguousarray(v),
        modeord=0,
        nthreads=n_threads,
        showwarn=0,
        upsampfac=upsample_factor,
        **_accuracy_options(eps, weights),
    )


def cpu_nufft3d(
    x: np.ndarray,
    y: np.ndarray,
    z: np.ndarray,
    weights: np.ndarray,
    u: np.ndarray,
    v: np.ndarray,
    w: np.ndarray,
    eps: float | None,
    upsample_factor: int = 2,
    n_threads: int = 1,
) -> np.ndarray:
    """
    Perform a 3D non-uniform FFT on the CPU.

    Parameters
    ----------
    x : np.ndarray
        X coordinates of source positions.
    y : np.ndarray
        Y coordinates of source positions.
    z : np.ndarray
        Z coordinates of source positions.
    weights : np.ndarray
        Weights of sources (typically beam-weighted fluxes).
    u : np.ndarray
        U coordinates for baselines.
    v : np.ndarray
        V coordinates for baselines.
    w : np.ndarray
        W coordinates for baselines.
    eps : float or None
        Desired accuracy of the transform. Use None for the dtype-dependent default.
    upsample_factor : default = 2
        Upsampling factor for the non-uniform FFT.
    n_threads : int
        Number of threads to use.

    Returns
    -------
    np.ndarray
        Visibility data.
    """
    return finufft.nufft3d3(
        x,
        y,
        z,
        weights,
        np.ascontiguousarray(u),
        np.ascontiguousarray(v),
        np.ascontiguousarray(w),
        modeord=0,
        nthreads=n_threads,
        showwarn=0,
        upsampfac=upsample_factor,
        **_accuracy_options(eps, weights),
    )

def cpu_nufft2d_type1(
    x: np.ndarray,
    y: np.ndarray,
    weights: np.ndarray,
    n_modes: int,
    index: np.ndarray,
    eps: float | None,
    upsample_factor: int = 2,
    n_threads: int = 1,
) -> np.ndarray:
    """
    Perform a 2D non-uniform FFT of type 1 on the CPU.

    Parameters
    ----------
    x : np.ndarray
        X coordinates of source positions.
    y : np.ndarray
        Y coordinates of source positions.
    weights : np.ndarray
        Weights of sources (typically beam-weighted fluxes).
    n_modes : int
        Number of fourier modes returned in the Type 1 NUFFT. The resulting
        transform will be of shape (..., n_modes, n_modes) prior to indexing.
        This value should be at least as large as the maximum difference between the 
        largest and smallest index values in the index array.
    index : np.ndarray
        2D array of indices to select specific modes from the 2D transform.
        The shape of index should be (2, n_modes).
    eps : float or None
        Desired accuracy of the transform. Use None for the dtype-dependent default.
    upsample_factor : default = 2
        Upsampling factor for the non-uniform FFT.
    n_threads : int
        Number of threads to use.

    Returns
    -------
    np.ndarray
        Visibility data.
    """
    # Model is a 2D array of shape (n_modes, n_modes)
    model = finufft.nufft2d1(
        x,
        y,
        weights,
        n_modes,
        modeord=1,
        nthreads=n_threads,
        showwarn=0,
        upsampfac=upsample_factor,
        **_accuracy_options(eps, weights),
    )

    # Select specific indices from the model
    return model[..., index[0], index[1]]
