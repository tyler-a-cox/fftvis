"""Device description, a memory-bandwidth probe, and the NUFFT's memory limit.

Port of ``tests/test_gpu_performance_analysis.py`` from the original GPU branch
(tyler-a-cox/fftvis#46). Kept: the device information, the bandwidth probe and
the sweep that grows the source count of a 3D type-3 NUFFT until the device
runs out of memory. Dropped: the "theoretical analysis" and "optimization
recommendations" tests, which only logged fixed text with speedup figures that
nothing measured.

The sweep also prints the engine's own estimate of cufinufft's type-3 grid
(``fftvis.gpu.gpu_simulate.estimate_type3_grid``) next to the free device
memory. The type-3 grid is sized by the spread of the source and target
points, not by their number, so it stays fixed as the sweep adds sources;
``--uvw-max`` (the baseline half-width in wavelengths) scales it, which is how
to check the estimate against the size at which cufinufft fails to allocate.

    python profiling/gpu_device_limits.py
"""

import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from _bench_common import cp, gpu_available, print_table, synchronize, system_info  # noqa: E402
from fftvis.gpu.gpu_simulate import estimate_type3_grid  # noqa: E402
from fftvis.gpu.nufft import gpu_nufft3d  # noqa: E402

SOURCE_COUNTS = [1000, 5000, 10_000, 50_000, 100_000, 200_000, 500_000, 1_000_000, 5_000_000]


def bandwidth_gb_s(nelem=10_000_000, repeats=10) -> float:
    """Device memory bandwidth of ``c = a + b`` in float32 (two reads, one write)."""
    a = cp.random.rand(nelem, dtype=cp.float32)
    b = cp.random.rand(nelem, dtype=cp.float32)
    c = a + b
    synchronize()
    start = time.perf_counter()
    for _ in range(repeats):
        c = a + b  # noqa: F841
    synchronize()
    return 3 * nelem * 4 * repeats / (time.perf_counter() - start) / 1e9


def memory_sweep(source_counts, nbl=100, eps=1e-6, uvw_max=100.0):
    """Grow the sources of one 3D type-3 NUFFT until the device runs out of memory."""
    rng = np.random.default_rng(0)
    pool = cp.get_default_memory_pool()
    rows = []
    for nsrc in source_counts:
        pool.free_all_blocks()
        free = int(cp.cuda.Device().mem_info[0])
        row = {"sources": nsrc, "free_gb": free / 1e9}
        try:
            x, y = (cp.asarray(rng.uniform(-0.5, 0.5, nsrc)) for _ in range(2))
            z = cp.asarray(rng.uniform(-0.1, 0.1, nsrc))
            weights = cp.asarray(rng.random(nsrc) + 0j)
            u, v, w = (cp.asarray(rng.uniform(-uvw_max, uvw_max, nbl)) for _ in range(3))
            _, grid_bytes = estimate_type3_grid(
                cp.asnumpy(cp.stack([x, y, z])), cp.asnumpy(cp.stack([u, v, w])), 3, eps=eps,
            )
            row["est_grid_gb"] = grid_bytes / 1e9
            synchronize()
            start = time.perf_counter()
            gpu_nufft3d(x, y, z, weights, u, v, w, eps=eps)
            synchronize()
            row.update(status="ok", time_ms=1e3 * (time.perf_counter() - start),
                       pool_used_gb=pool.used_bytes() / 1e9)
        except cp.cuda.memory.OutOfMemoryError:
            row["status"] = "out of memory"
            rows.append(row)
            break
        except Exception as err:  # cufinufft reports allocation failures as RuntimeError
            row["status"] = f"{type(err).__name__}: {err}"[:60]
            rows.append(row)
            break
        rows.append(row)
    print_table(rows)
    return rows


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--nbl", type=int, default=100, help="baselines in the memory sweep")
    parser.add_argument("--eps", type=float, default=1e-6)
    parser.add_argument("--max-sources", type=int, default=SOURCE_COUNTS[-1])
    parser.add_argument("--uvw-max", type=float, default=100.0,
                        help="baseline half-width in wavelengths (sets the grid size)")
    args = parser.parse_args(argv)

    if not gpu_available():
        sys.exit("No CUDA device with cupy and cufinufft.")
    for key, value in system_info().items():
        print(f"{key:>28}: {value}")
    print(f"{'bandwidth_gb_s':>28}: {bandwidth_gb_s():.1f}")

    print("\n== 3D type-3 NUFFT memory sweep ==")
    print("(cufinufft allocates its grids with cudaMalloc, outside cupy's pool, so")
    print(" pool_used_gb counts only the inputs and output.)")
    memory_sweep([n for n in SOURCE_COUNTS if n <= args.max_sources], nbl=args.nbl, eps=args.eps,
                 uvw_max=args.uvw_max)


if __name__ == "__main__":
    main()
