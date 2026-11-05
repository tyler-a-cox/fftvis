"""GPU vs CPU speedup of fftvis: the bare NUFFT, then whole simulations.

Port of ``tests/test_gpu_speedup_analysis.py`` from the original GPU branch
(tyler-a-cox/fftvis#46), updated to the current API: the NUFFT wrappers from
``fftvis.cpu.nufft`` / ``fftvis.gpu.nufft`` and whole simulations through
``fftvis.simulate_vis`` with ``backend="cpu"`` / ``"gpu"``. Each case also
reports the relative difference between the backends.

Needs a CUDA device with cupy and cufinufft installed::

    python profiling/gpu_speedup.py                 # all sections
    python profiling/gpu_speedup.py nufft --quick   # one section, small sizes
"""

import argparse
import sys
from pathlib import Path

import numpy as np
from pyuvdata.analytic_beam import AiryBeam, ShortDipoleBeam

sys.path.insert(0, str(Path(__file__).resolve().parent))

from _bench_common import (  # noqa: E402
    TELESCOPE_LOC, best_time, cp, gpu_available, observation_times, print_table,
    rel_err, system_info,
)
from fftvis import simulate_vis  # noqa: E402
from fftvis.cpu.nufft import cpu_nufft3d  # noqa: E402
from fftvis.gpu.nufft import gpu_nufft3d  # noqa: E402

#: (sources, baselines) for the bare 3D type-3 NUFFT.
NUFFT_CASES = [(100, 100), (1000, 100), (10_000, 100), (100_000, 100), (1000, 1000), (10_000, 1000)]
#: (sources, antennas, times) for whole simulations.
SIM_CASES = [(100_000, 10, 1), (500_000, 10, 1), (10_000, 100, 10), (1000, 1000, 10)]
#: The single larger simulation of the old "time breakdown" test.
BREAKDOWN_CASE = (10_000, 30, 5)


def bench_nufft(cases, runs, eps, precision):
    """The 3D type-3 transform alone, data already on the device for the GPU."""
    rng = np.random.default_rng(0)
    real = np.float32 if precision == 1 else np.float64
    cplx = np.complex64 if precision == 1 else np.complex128
    rows = []
    for nsrc, nbl in cases:
        x, y = (rng.uniform(-0.5, 0.5, nsrc).astype(real) for _ in range(2))
        z = (np.sqrt(np.maximum(0, 1 - x**2 - y**2)) - 1).astype(real)
        u, v, w = (rng.uniform(-100, 100, nbl).astype(real) for _ in range(3))
        weights = (rng.standard_normal(nsrc) + 1j * rng.standard_normal(nsrc)).astype(cplx)

        cpu_s, vis_cpu = best_time(lambda: cpu_nufft3d(x, y, z, weights, u, v, w, eps=eps), runs)
        dev = [cp.asarray(a) for a in (x, y, z, weights, u, v, w)]
        gpu_s, vis_gpu = best_time(lambda: gpu_nufft3d(*dev, eps=eps), runs)
        rows.append({
            "sources": nsrc, "baselines": nbl, "cpu_ms": 1e3 * cpu_s, "gpu_ms": 1e3 * gpu_s,
            "speedup": cpu_s / gpu_s, "rel_diff": rel_err(vis_gpu, vis_cpu),
        })
    print_table(rows)
    return rows


def _simulation(nsrc, nants, ntimes, polarized, precision, eps, rng):
    ants = {i: np.array([*rng.uniform(-10 * nants**0.5, 10 * nants**0.5, 2), 0.0]) for i in range(nants)}
    return dict(
        ants=ants,
        freqs=np.array([150e6]),
        fluxes=rng.uniform(0.5, 2.0, (nsrc, 1)),
        ra=rng.uniform(0, 2 * np.pi, nsrc),
        dec=np.arcsin(rng.uniform(-1, 1, nsrc)),
        times=observation_times(ntimes),
        telescope_loc=TELESCOPE_LOC,
        beam=ShortDipoleBeam() if polarized else AiryBeam(diameter=14.0),
        polarized=polarized,
        precision=precision,
        eps=eps,
        nprocesses=1,
    )


def bench_simulations(cases, runs, eps, precision, polarized):
    """Whole simulate_vis calls, host input and output, on each backend."""
    rng = np.random.default_rng(1)
    rows = []
    for nsrc, nants, ntimes in cases:
        kwargs = _simulation(nsrc, nants, ntimes, polarized, precision, eps, rng)
        row = {"sources": nsrc, "antennas": nants, "baselines": nants * (nants - 1) // 2 + 1,
               "times": ntimes}
        cpu_s, vis_cpu = best_time(lambda: simulate_vis(backend="cpu", **kwargs), runs)
        row["cpu_s"] = cpu_s
        try:
            gpu_s, vis_gpu = best_time(lambda: simulate_vis(backend="gpu", **kwargs), runs)
        except MemoryError as err:  # the engine's type-3 grid check
            print(f"  {nsrc} sources, {nants} antennas: {err}")
            row.update(gpu_s=float("nan"), speedup=float("nan"))
        else:
            row.update(gpu_s=gpu_s, speedup=cpu_s / gpu_s, rel_diff=rel_err(vis_gpu, vis_cpu))
        rows.append(row)
    print_table(rows)
    return rows


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("sections", nargs="*", choices=["nufft", "breakdown", "sizes"],
                        help="sections to run (default: all)")
    parser.add_argument("--runs", type=int, default=3, help="timed runs per case (best is kept)")
    parser.add_argument("--precision", type=int, choices=[1, 2], default=1)
    parser.add_argument("--eps", type=float, default=1e-6)
    parser.add_argument("--polarized", action="store_true",
                        help="polarized simulations with a ShortDipoleBeam (default: unpolarized Airy)")
    parser.add_argument("--quick", action="store_true", help="small sizes, for a smoke test")
    args = parser.parse_args(argv)
    sections = args.sections or ["nufft", "breakdown", "sizes"]

    if not gpu_available():
        sys.exit("No CUDA device with cupy and cufinufft; nothing to compare.")
    for key, value in system_info().items():
        print(f"{key:>28}: {value}")

    shrink = (lambda cases: [tuple(max(2, n // 100) for n in c) for c in cases]) if args.quick else (lambda c: c)
    common = dict(runs=args.runs, eps=args.eps, precision=args.precision)
    if "nufft" in sections:
        print("\n== 3D type-3 NUFFT, CPU vs GPU ==")
        bench_nufft(shrink(NUFFT_CASES), **common)
    if "breakdown" in sections:
        print("\n== One moderate simulation ==")
        bench_simulations(shrink([BREAKDOWN_CASE]), polarized=args.polarized, **common)
    if "sizes" in sections:
        print("\n== Source-heavy and baseline-heavy simulations ==")
        bench_simulations(shrink(SIM_CASES), polarized=args.polarized, **common)


if __name__ == "__main__":
    main()
