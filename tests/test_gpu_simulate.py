"""GPUSimulationEngine: the parity cases on a real GPU, and host-only behaviour.

The parity cases run here only on a real GPU (``requires_gpu``); the same cases
run on every machine under the CPU shim via ``tests/test_gpu_shim.py``.
"""

import numpy as np
import pytest

from _gpu_simulate_cases import GPUMixedBeamCases, GPUSimulateCases
from fftvis.core.simulate import SimulationEngine
from fftvis.gpu import gpu_simulate, utils
from fftvis.gpu.gpu_simulate import GPUSimulationEngine, estimate_type3_grid


@pytest.mark.requires_gpu
class TestGPUSimulateParity(GPUSimulateCases):
    pass


@pytest.mark.requires_gpu
class TestGPUMixedBeams(GPUMixedBeamCases):
    pass


def test_gpu_simulation_engine_init():
    """Test that GPUSimulationEngine initializes correctly."""
    engine = GPUSimulationEngine()
    assert isinstance(engine, SimulationEngine)


def test_simulate_without_gpu_stack(monkeypatch):
    monkeypatch.setattr(utils, "cp", None)
    with pytest.raises(ImportError, match="cupy and cufinufft"):
        GPUSimulationEngine().simulate(
            ants={}, freqs=np.array([1e8]), fluxes=np.ones((1, 1)), beam_list=[],
            ra=np.zeros(1), dec=np.zeros(1), times=np.array([2459845.0]),
            telescope_loc=None,
        )


# ------------------------------------------------------------ grid estimate
def _topo_and_uvw(half_width=2 * np.pi, uvw_max=10.0):
    topo = np.array([[-half_width, half_width]] * 3)
    uvw = np.array([[-uvw_max / 2, uvw_max]] * 3)
    return topo, uvw


def test_estimate_type3_grid_matches_finufft_formula():
    """nf = next235even(2 * sigma * S * X / pi + ns + 1), worked by hand.

    X = 2 pi, S = 10, sigma = 2, eps = 1e-12 -> ns = 13, so
    nf = next235even(int(80 + 14)) = 96, inner type-2 grid 192. In single
    precision eps is raised to float32 e_mach, so ns = 8 and
    nf = next235even(int(80 + 9)) = 90, inner grid 180. The type-3 grid is
    batched, the inner grid is not, and a second inner grid is reserved for
    cuFFT's work area.
    """
    overhead = gpu_simulate._TYPE3_OVERHEAD_BYTES
    topo, uvw = _topo_and_uvw()
    modes, nbytes = estimate_type3_grid(topo, uvw, 2, 2.0, 1e-12, 4, np.complex128)
    assert modes == [96, 96]
    assert nbytes == (96**2 * 4 + 2 * 192**2) * 16 + overhead

    modes3, nbytes3 = estimate_type3_grid(topo, uvw, 3, 2.0, 1e-12, 1, np.complex64)
    assert modes3 == [90, 90, 90]
    assert nbytes3 == (90**3 + 2 * 180**3) * 8 + overhead


def test_estimate_type3_grid_uses_max_abs_target():
    """The target half-width is max|uvw|, which bounds sign-flipped subsets."""
    topo, _ = _topo_and_uvw()
    one_sided = np.array([[0.0, 10.0]] * 2)
    symmetric = np.array([[-10.0, 10.0]] * 2)
    assert estimate_type3_grid(topo, one_sided, 2)[0] == estimate_type3_grid(topo, symmetric, 2)[0]


def test_estimate_type3_grid_zero_width():
    """set_nhg_type3's guards: X = 0 uses X = 1/S; X = S = 0 uses 1, 1."""
    topo = np.zeros((3, 4))
    # int(4 * 10 * 0.1 / pi + 14) = 15 -> at least 2 * ns = 26 -> 30.
    assert estimate_type3_grid(topo, np.full((3, 2), 10.0), 2)[0] == [30, 30]
    assert estimate_type3_grid(topo, np.zeros((3, 2)), 2)[0] == [30, 30]


@pytest.mark.requires_gpu
@pytest.mark.parametrize("uvw_max,n_trans,complex_dtype", [
    (10.0, 1, np.complex128),  # inner grid 192x192x108: no cuFFT work area
    (20.0, 4, np.complex128),  # batched type-3 grid, unbatched inner grid
    (30.0, 4, np.complex64),   # inner grid 500x500x256: work area of one grid
    (40.0, 1, np.complex128),  # 720x720x360: work area of one grid, ~6.4 GB in all
])
def test_estimate_type3_grid_bounds_device_allocation(uvw_max, n_trans, complex_dtype):
    """The estimate is at least what one cufinufft type-3 plan takes on the device.

    Measured as the drop in free device memory across ``Plan`` + ``setpts``
    (cufinufft allocates with cudaMalloc, outside cupy's pool).
    """
    cp, cufinufft = utils.cp, utils.cufinufft
    rng = np.random.default_rng(0)
    real_dtype = np.float32 if complex_dtype == np.complex64 else np.float64
    eps = 1e-6 if complex_dtype == np.complex64 else 1e-12
    l = rng.uniform(-1, 1, 20_000)
    m = rng.uniform(-1, 1, 20_000) * np.sqrt(1 - l**2)
    topo = 2 * np.pi * np.stack([l, m, np.sqrt(np.maximum(0, 1 - l**2 - m**2)) - 1])
    uvw = rng.uniform(-uvw_max, uvw_max, (3, 500))
    _, nbytes = estimate_type3_grid(
        topo, uvw, 3, eps=eps, n_trans=n_trans, complex_dtype=complex_dtype
    )
    points = [cp.asarray(a, dtype=real_dtype) for a in (*topo, *uvw)]
    cp.get_default_memory_pool().free_all_blocks()
    device = cp.cuda.Device()
    device.synchronize()
    free_before = device.mem_info[0]
    if free_before < 1.25 * nbytes:
        # A failed cufinufft allocation aborts the process; don't try it.
        pytest.skip(f"needs {1.25 * nbytes / 1e9:.1f} GB of free device memory")
    # upsampfac as gpu_nufft3d passes it; cufinufft's default (0) picks its own.
    plan = cufinufft.Plan(
        3, 3, n_trans=n_trans, eps=eps, dtype=np.dtype(complex_dtype).name, upsampfac=2.0
    )
    plan.setpts(*points)
    device.synchronize()
    used = free_before - device.mem_info[0]
    del plan
    assert used <= nbytes < 3 * used


def test_estimate_type3_grid_batches_at_most_eight():
    topo, uvw = _topo_and_uvw()
    assert (
        estimate_type3_grid(topo, uvw, 2, n_trans=16)[1]
        == estimate_type3_grid(topo, uvw, 2, n_trans=8)[1]
    )


@pytest.mark.parametrize("eps,sigma,real_dtype,expected", [
    (1e-6, 2.0, np.float64, 7),
    (1e-6, 1.25, np.float64, 10),
    (1e-20, 2.0, np.float64, 16),  # eps raised to e_mach, then clipped to 16
    (1e-12, 2.0, np.float32, 8),   # eps raised to float32 e_mach
    (0.5, 2.0, np.float64, 2),
])
def test_nspread(eps, sigma, real_dtype, expected):
    assert gpu_simulate._nspread(eps, sigma, real_dtype) == expected


@pytest.mark.parametrize("n,expected", [(1, 2), (2, 2), (7, 8), (14, 16), (94, 96), (26, 30), (98, 100)])
def test_next235even(n, expected):
    assert gpu_simulate._next235even(n) == expected
