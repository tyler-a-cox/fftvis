"""Parity checks of fftvis.gpu.nufft against fftvis.cpu.nufft.

:class:`GPUNUFFTCases` is collected twice through ``Test*`` subclasses: in
``tests/gpu_shim/test_gpu_nufft_shim.py`` (CPU shim) and in
``tests/test_gpu_nufft.py`` (marked ``requires_gpu``, real GPU). cupy is only
imported inside the tests, so this module imports without a GPU stack.
"""

import numpy as np
import pytest

from fftvis.cpu.nufft import cpu_nufft2d, cpu_nufft2d_type1, cpu_nufft3d

NSRC = 300
NBLS = 120
N_MODES = 32

#: (real dtype, complex dtype, eps) for fftvis precision 1 and 2.
PRECISIONS = {
    1: (np.float32, np.complex64, 1e-5),
    2: (np.float64, np.complex128, 1e-12),
}


def _cp():
    import cupy

    return cupy


def _to_host(a):
    return _cp().asnumpy(a)


def _rel_err(got, ref):
    """Relative l2 error, the measure finufft's ``eps`` bounds."""
    return np.linalg.norm(got - ref) / np.linalg.norm(ref)


def _sources(rng, nsrc, real_dtype, ndim):
    """Direction cosines in [-1, 1] (type 3)."""
    return [rng.uniform(-1, 1, nsrc).astype(real_dtype) for _ in range(ndim)]


def _baselines(rng, real_dtype, ndim):
    """Baseline coordinates (times 2 pi) in wavelengths.

    finufft sizes the type-3 grid from the product of the source and target
    spreads, per dimension. With sources in [-1, 1], +-100 wavelengths is a
    ~800-point grid side: fine in 2D, but ~5e8 cells (several GB) in 3D, so 3D
    uses +-10 wavelengths. float32 also uses +-10: the achievable error grows
    with the same spread product, and at +-100 in 2D it is ~5e-5, above
    precision 1's eps (finufft >= 2.6 refuses such an eps).
    """
    max_wavelengths = 100 if ndim == 2 and real_dtype == np.float64 else 10
    return [
        (2 * np.pi * rng.uniform(-max_wavelengths, max_wavelengths, NBLS)).astype(real_dtype)
        for _ in range(ndim)
    ]


def _weights(rng, shape, complex_dtype):
    return (rng.normal(size=shape) + 1j * rng.normal(size=shape)).astype(complex_dtype)


def _type1_inputs(rng, nsrc, real_dtype, complex_dtype, n_trans=None):
    """Points in [-pi, pi) and signed mode indices for a type-1 transform."""
    x, y = (rng.uniform(-np.pi, np.pi, nsrc).astype(real_dtype) for _ in range(2))
    shape = (nsrc,) if n_trans is None else (n_trans, nsrc)
    weights = _weights(rng, shape, complex_dtype)
    index = rng.integers(-N_MODES // 2, N_MODES // 2, size=(2, NBLS))
    return x, y, weights, index


class GPUNUFFTCases:
    """GPU NUFFT wrappers agree with their CPU twins."""

    @pytest.fixture(autouse=True)
    def _fresh_plan_cache(self):
        from fftvis.gpu import nufft

        nufft.clear_plan_cache()
        yield
        nufft.clear_plan_cache()

    def _gpu_inputs(self, *arrays):
        """Coordinates go to the GPU as float64; the wrapper casts to the weights' precision."""
        cp = _cp()
        return [cp.asarray(a.astype(np.float64)) for a in arrays]

    def _tol(self, eps):
        return 100 * eps

    @pytest.mark.parametrize("precision", [1, 2])
    @pytest.mark.parametrize("weights_shape", [(NSRC,), (4, NSRC)])
    def test_nufft2d_matches_cpu(self, precision, weights_shape):
        from fftvis.gpu.nufft import gpu_nufft2d

        real_dtype, complex_dtype, eps = PRECISIONS[precision]
        rng = np.random.default_rng(1)
        x, y = _sources(rng, NSRC, real_dtype, 2)
        u, v = _baselines(rng, real_dtype, 2)
        weights = _weights(rng, weights_shape, complex_dtype)

        ref = cpu_nufft2d(x, y, weights, u, v, eps=eps)
        gx, gy, gu, gv = self._gpu_inputs(x, y, u, v)
        got = gpu_nufft2d(gx, gy, _cp().asarray(weights), gu, gv, eps=eps)

        assert got.shape == ref.shape == weights_shape[:-1] + (NBLS,)
        assert got.dtype == complex_dtype
        assert _rel_err(_to_host(got), ref) < self._tol(eps)

    @pytest.mark.parametrize("precision", [1, 2])
    @pytest.mark.parametrize("weights_shape", [(NSRC,), (4, NSRC)])
    def test_nufft3d_matches_cpu(self, precision, weights_shape):
        from fftvis.gpu.nufft import gpu_nufft3d

        real_dtype, complex_dtype, eps = PRECISIONS[precision]
        rng = np.random.default_rng(2)
        x, y, z = _sources(rng, NSRC, real_dtype, 3)
        u, v, w = _baselines(rng, real_dtype, 3)
        weights = _weights(rng, weights_shape, complex_dtype)

        ref = cpu_nufft3d(x, y, z, weights, u, v, w, eps=eps)
        gx, gy, gz, gu, gv, gw = self._gpu_inputs(x, y, z, u, v, w)
        got = gpu_nufft3d(gx, gy, gz, _cp().asarray(weights), gu, gv, gw, eps=eps)

        assert got.shape == ref.shape == weights_shape[:-1] + (NBLS,)
        assert got.dtype == complex_dtype
        assert _rel_err(_to_host(got), ref) < self._tol(eps)

    def test_nufft2d_upsample_factor(self):
        """A non-default upsampling factor is passed through."""
        from fftvis.gpu.nufft import gpu_nufft2d

        real_dtype, complex_dtype, eps = PRECISIONS[2]
        rng = np.random.default_rng(3)
        x, y = _sources(rng, NSRC, real_dtype, 2)
        u, v = _baselines(rng, real_dtype, 2)
        weights = _weights(rng, (NSRC,), complex_dtype)

        ref = cpu_nufft2d(x, y, weights, u, v, eps=1e-9, upsample_factor=1.25)
        gx, gy, gu, gv = self._gpu_inputs(x, y, u, v)
        got = gpu_nufft2d(
            gx, gy, _cp().asarray(weights), gu, gv, eps=1e-9, upsample_factor=1.25
        )
        assert _rel_err(_to_host(got), ref) < self._tol(1e-9)

    def test_n_trans_matches_single_transforms(self):
        """All four polarization products in one call equal four separate calls."""
        from fftvis.gpu.nufft import gpu_nufft2d, gpu_nufft3d

        real_dtype, complex_dtype, eps = PRECISIONS[2]
        rng = np.random.default_rng(4)
        x, y, z = self._gpu_inputs(*_sources(rng, NSRC, real_dtype, 3))
        u, v, w = self._gpu_inputs(*_baselines(rng, real_dtype, 3))
        weights = _cp().asarray(_weights(rng, (4, NSRC), complex_dtype))

        batched_2d = _to_host(gpu_nufft2d(x, y, weights, u, v, eps=eps))
        batched_3d = _to_host(gpu_nufft3d(x, y, z, weights, u, v, w, eps=eps))
        for i in range(4):
            single_2d = _to_host(gpu_nufft2d(x, y, weights[i], u, v, eps=eps))
            single_3d = _to_host(gpu_nufft3d(x, y, z, weights[i], u, v, w, eps=eps))
            assert _rel_err(batched_2d[i], single_2d) < self._tol(eps)
            assert _rel_err(batched_3d[i], single_3d) < self._tol(eps)

    @pytest.mark.parametrize("precision", [1, 2])
    @pytest.mark.parametrize("use_plan_cache", [True, False])
    @pytest.mark.parametrize("n_trans", [None, 4])
    def test_type1_matches_cpu(self, precision, use_plan_cache, n_trans, monkeypatch):
        from fftvis.gpu import nufft

        monkeypatch.setattr(nufft, "USE_PLAN_CACHE", use_plan_cache)
        real_dtype, complex_dtype, eps = PRECISIONS[precision]
        rng = np.random.default_rng(5)
        x, y, weights, index = _type1_inputs(rng, NSRC, real_dtype, complex_dtype, n_trans)

        ref = cpu_nufft2d_type1(x, y, weights, N_MODES, index, eps=eps)
        gx, gy = self._gpu_inputs(x, y)
        got = nufft.gpu_nufft2d_type1(
            gx, gy, _cp().asarray(weights), N_MODES, index, eps=eps
        )

        assert got.shape == ref.shape
        assert got.dtype == complex_dtype
        assert _rel_err(_to_host(got), ref) < self._tol(eps)
        assert len(nufft._TYPE1_PLANS) == (1 if use_plan_cache else 0)

    def test_type1_plan_reused_across_source_counts(self):
        """One cached plan serves chunks with different numbers of sources."""
        from fftvis.gpu import nufft

        real_dtype, complex_dtype, eps = PRECISIONS[2]
        rng = np.random.default_rng(6)
        plans = set()
        for nsrc in (NSRC, 57, 2 * NSRC, NSRC):
            x, y, weights, index = _type1_inputs(rng, nsrc, real_dtype, complex_dtype, 4)
            ref = cpu_nufft2d_type1(x, y, weights, N_MODES, index, eps=eps)
            gx, gy = self._gpu_inputs(x, y)
            got = nufft.gpu_nufft2d_type1(
                gx, gy, _cp().asarray(weights), N_MODES, index, eps=eps
            )
            assert _rel_err(_to_host(got), ref) < self._tol(eps)
            plans.update(id(p) for p in nufft._TYPE1_PLANS.values())
        assert len(nufft._TYPE1_PLANS) == 1
        assert len(plans) == 1

    def test_type1_plan_cache_keys(self):
        """Changing a plan parameter builds a new plan; clear_plan_cache drops them all."""
        from fftvis.gpu import nufft

        rng = np.random.default_rng(7)
        settings = [
            (2, None, 1e-12, 2),
            (2, 4, 1e-12, 2),        # n_trans
            (2, None, 1e-8, 2),      # eps
            (1, None, 1e-5, 2),      # dtype
            (2, None, 1e-8, 1.25),   # upsampfac (vs. the eps row)
            (2, None, 1e-12, 2),     # repeat of the first: cache hit
        ]
        for precision, n_trans, eps, upsampfac in settings:
            real_dtype, complex_dtype, _ = PRECISIONS[precision]
            x, y, weights, index = _type1_inputs(rng, NSRC, real_dtype, complex_dtype, n_trans)
            gx, gy = self._gpu_inputs(x, y)
            nufft.gpu_nufft2d_type1(
                gx, gy, _cp().asarray(weights), N_MODES, index, eps=eps,
                upsample_factor=upsampfac,
            )
        assert len(nufft._TYPE1_PLANS) == 5
        nufft.clear_plan_cache()
        assert nufft._TYPE1_PLANS == {}

    @pytest.mark.parametrize("dtype", [np.float32, np.float64])
    def test_inplace_rot(self, dtype):
        from fftvis.gpu.utils import inplace_rot

        cp = _cp()
        rng = np.random.default_rng(8)
        rot = np.linalg.qr(rng.normal(size=(3, 3)))[0]
        coords = rng.normal(size=(3, 50)).astype(dtype)
        expected = rot.astype(dtype) @ coords

        b = cp.asarray(coords)
        inplace_rot(rot, b)  # rot stays float64 on the host
        assert b.dtype == dtype
        np.testing.assert_allclose(
            _to_host(b), expected, rtol=1e-5 if dtype == np.float32 else 1e-12
        )
