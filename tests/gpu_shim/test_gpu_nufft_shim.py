"""fftvis.gpu.nufft under the CPU shim: parity with the CPU wrappers, and the
arguments the wrappers hand to cufinufft."""

import numpy as np
import pytest

import _gpu_shim
from _gpu_nufft_cases import NBLS, NSRC, N_MODES, GPUNUFFTCases
from fftvis.gpu import nufft

# Options that are CPU-only (nthreads, showwarn) or meaningless for type 3 (modeord).
FORBIDDEN_TYPE3_OPTS = {"nthreads", "showwarn", "modeord"}


class TestGPUNUFFTParityShim(GPUNUFFTCases):
    pass


@pytest.fixture
def calls():
    nufft.clear_plan_cache()
    _gpu_shim.calls.clear()
    yield _gpu_shim.calls
    nufft.clear_plan_cache()


def _inputs(complex_dtype, ndim, weights_shape=(NSRC,)):
    rng = np.random.default_rng(0)
    points = [rng.uniform(-1, 1, NSRC) for _ in range(ndim)]
    targets = [rng.uniform(-20, 20, NBLS) for _ in range(ndim)]
    weights = (rng.normal(size=weights_shape) + 0j).astype(complex_dtype)
    return points, weights, targets


@pytest.mark.parametrize("precision,complex_dtype,real_dtype", [
    (1, np.complex64, np.float32),
    (2, np.complex128, np.float64),
])
@pytest.mark.parametrize("ndim", [2, 3])
def test_type3_arguments(calls, precision, complex_dtype, real_dtype, ndim):
    points, weights, targets = _inputs(complex_dtype, ndim, (4, NSRC))
    func = nufft.gpu_nufft2d if ndim == 2 else nufft.gpu_nufft3d
    func(*points, weights, *targets, eps=1e-4, upsample_factor=1.25, n_threads=8)

    call = calls[0]
    assert call["func"] == f"nufft{ndim}d3"
    assert call["eps"] == 1e-4
    assert call["kwargs"] == {"upsampfac": 1.25}
    assert not FORBIDDEN_TYPE3_OPTS & set(call["kwargs"])
    plan = calls[1]
    assert plan["func"] == "Plan" and plan["nufft_type"] == 3
    assert plan["n_trans"] == 4 and plan["dtype"] == complex_dtype


def test_eps_clamped_to_machine_epsilon(calls):
    """An eps below float32 epsilon (6e-8, fftvis's old precision=1 default) is raised to it."""
    points, weights, targets = _inputs(np.complex64, 2)
    nufft.gpu_nufft2d(*points, weights, *targets, eps=6e-8)
    assert calls[0]["eps"] == float(np.finfo(np.float32).eps)

    calls.clear()
    points, weights, targets = _inputs(np.complex128, 2)
    nufft.gpu_nufft2d(*points, weights, *targets, eps=1e-13)
    assert calls[0]["eps"] == 1e-13


@pytest.mark.parametrize("use_plan_cache", [True, False])
def test_type1_arguments(calls, monkeypatch, use_plan_cache):
    monkeypatch.setattr(nufft, "USE_PLAN_CACHE", use_plan_cache)
    rng = np.random.default_rng(0)
    x, y = rng.uniform(-np.pi, np.pi, (2, NSRC))
    weights = np.ones((4, NSRC), np.complex64)
    index = rng.integers(-N_MODES // 2, N_MODES // 2, size=(2, NBLS))

    out = nufft.gpu_nufft2d_type1(x, y, weights, N_MODES, index, eps=1e-5, upsample_factor=2)
    assert out.shape == (4, NBLS)

    plan = next(c for c in calls if c["func"] == "Plan")
    assert plan["nufft_type"] == 1
    assert plan["n_modes"] == (N_MODES, N_MODES)
    assert plan["n_trans"] == 4
    assert plan["dtype"] == np.complex64
    assert plan["kwargs"] == {"modeord": 1, "upsampfac": 2.0}
    assert calls[0]["func"] == ("Plan" if use_plan_cache else "nufft2d1")
