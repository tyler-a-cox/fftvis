"""Self-checks of the CPU shim in tests/_gpu_shim.py."""

import numpy as np
import pytest

import _gpu_shim


def test_shim_is_active():
    import cufinufft
    import cupy
    import cupyx.scipy.ndimage
    import matvis

    assert _gpu_shim.is_installed()
    assert getattr(cufinufft, _gpu_shim.SHIM_MARKER)
    assert cupy.asnumpy(cupy.arange(3)).tolist() == [0, 1, 2]
    assert cupyx.scipy.ndimage.map_coordinates is not None
    # matvis was imported before the fake cupy, so it stays in CPU mode.
    assert not matvis.HAVE_GPU


def test_shim_rejects_cpu_only_options():
    import cufinufft

    x = np.zeros(3)
    c = np.ones(3, np.complex128)
    with pytest.raises(TypeError, match="Invalid option 'nthreads'"):
        cufinufft.nufft2d3(x, x, c, x, x, nthreads=1)
    with pytest.raises(TypeError, match="Invalid option 'showwarn'"):
        cufinufft.nufft2d3(x, x, c, x, x, showwarn=0)


def test_shim_enforces_cufinufft_dtypes():
    import cufinufft

    x32 = np.zeros(3, np.float32)
    with pytest.raises(TypeError, match="correct dtype"):
        cufinufft.nufft2d3(x32, x32, np.ones(3, np.complex128), x32, x32)
    # Plan defaults to single precision, as in cufinufft.
    plan = cufinufft.Plan(3, 2)
    assert plan.dtype == np.complex64
    with pytest.raises(TypeError, match="Expected complex64 or complex128"):
        cufinufft.Plan(1, (4, 4), dtype="float64")
    with pytest.raises(ValueError, match="single number"):
        cufinufft.Plan(3, (4, 4))
    with pytest.raises(ValueError, match="Invalid n_modes"):
        cufinufft.Plan(1, 4.5)
    with pytest.raises(ValueError, match="Only dimensions"):
        cufinufft.Plan(1, (2, 2, 2, 2))


def test_shim_int_n_modes_means_1d():
    """As in cufinufft, an int n_modes is a 1D transform; 2D needs a tuple."""
    import cufinufft

    assert cufinufft.Plan(1, 8, dtype="complex128").dim == 1


def test_install_is_idempotent():
    _gpu_shim.install()
    assert _gpu_shim.is_installed()


def test_install_refuses_to_shadow_a_real_gpu_stack(monkeypatch):
    monkeypatch.setattr(_gpu_shim, "is_installed", lambda: False)
    monkeypatch.setattr(_gpu_shim, "real_gpu_stack_importable", lambda: True)
    with pytest.raises(RuntimeError, match="refusing to shadow"):
        _gpu_shim.install()


def test_install_refuses_after_fftvis_gpu_import(monkeypatch):
    import fftvis.gpu  # noqa: F401

    monkeypatch.setattr(_gpu_shim, "is_installed", lambda: False)
    with pytest.raises(RuntimeError, match="before importing fftvis.gpu"):
        _gpu_shim.install()


def test_real_gpu_stack_detection_ignores_the_shim():
    assert not _gpu_shim.real_gpu_stack_importable()
