"""GPU utility functions for fftvis."""

try:
    import cupy as cp
    import cufinufft
except ImportError:
    cp = None
    cufinufft = None


def require_gpu():
    """Raise an informative ImportError if cupy or cufinufft is not installed."""
    if cp is None or cufinufft is None:
        raise ImportError(
            "The fftvis GPU backend needs cupy and cufinufft>=2.4.1. Install them "
            "with `pip install fftvis[gpu-cuda12]` (or `fftvis[gpu-cuda11]` for "
            "CUDA 11)."
        )


def inplace_rot(rot, b):
    """
    GPU implementation of in-place rotation of coordinates.

    Parameters
    ----------
    rot : cp.ndarray or np.ndarray
        3x3 rotation matrix. It is cast to the dtype of ``b`` and moved to the
        device if needed.
    b : cp.ndarray
        Device array of shape (3, n) containing coordinates to rotate. It is
        overwritten with ``rot @ b``.
    """
    require_gpu()
    rot = cp.asarray(rot, dtype=b.dtype)
    # The product is formed in a temporary before it is written back, so input
    # and output aliasing is safe.
    b[:] = rot @ b
