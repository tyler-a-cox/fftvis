"""Scaling sweeps: matvis, fftvis CPU and fftvis GPU over sources, times, frequencies and antennas.

Port of the sweeps in ``docs/tutorials/benchmark.ipynb`` from the original GPU
branch (tyler-a-cox/fftvis#46), as a script. The sweep values and fixed
parameters are the notebook's. Each configuration is timed on every available
backend (best of ``--runs``) and compared against matvis (relative l2
difference). Results are written as CSV; ``--plot`` also saves a figure per
sweep if matplotlib is installed.

Changes from the notebook: GPU memory is released through cupy's memory pool
between runs instead of the notebook's repeated cleanup; a type-3 grid too
large for the device (the engine raises MemoryError before allocating) is
recorded as NaN; the sky is a HEALPix grid if healpy is installed, otherwise
the same number of uniformly random directions.

    python profiling/benchmark_sweeps.py sources --out sources.csv
    python profiling/benchmark_sweeps.py all --backends fftvis_cpu fftvis_gpu --plot
    python profiling/benchmark_sweeps.py hera --precision 1 --eps 1e-6 --out hera_p1.csv
"""

import argparse
import csv
import sys
from pathlib import Path

import numpy as np
from pyuvdata.analytic_beam import AiryBeam

sys.path.insert(0, str(Path(__file__).resolve().parent))

from _bench_common import (  # noqa: E402
    TELESCOPE_LOC, best_time, cp, gpu_available, observation_times, print_table,
    rel_err, system_info,
)
import matvis  # noqa: E402
from fftvis import simulate_vis  # noqa: E402

BACKENDS = ("matvis", "fftvis_cpu", "fftvis_gpu")

#: name -> (varied parameter, values, fixed parameters); the notebook's values.
SWEEPS = {
    "sources": ("nside", [8, 16, 32, 64, 96, 128, 160, 192, 224, 256],
                dict(ntimes=10, nfreqs=10, nants=15)),
    "times": ("ntimes", [5, 10, 20, 40, 80, 120, 160, 200, 240],
              dict(nside=32, nfreqs=10, nants=15)),
    "freqs": ("nfreqs", [5, 10, 20, 40, 80, 120, 160, 200, 240],
              dict(nside=32, ntimes=10, nants=15)),
    "ants": ("nants", [7, 15, 25, 37, 50, 61, 75, 91, 110],
             dict(nside=32, ntimes=10, nfreqs=10)),
}
#: The notebook's three large configurations.
LARGE = [
    dict(nside=64, ntimes=50, nfreqs=50, nants=37),
    dict(nside=96, ntimes=30, nfreqs=30, nants=25),
    dict(nside=128, ntimes=20, nfreqs=20, nants=15),
]
#: HERA-like full hexagons (4 and 7 rings: 37 and 127 antennas, no split core)
#: with 12k, 49k and 197k sources, 4 times and 4 frequencies.
HERA = [
    dict(nside=nside, ntimes=4, nfreqs=4, nants=nants, split_core=False)
    for nants in (37, 127) for nside in (32, 64, 128)
]


def antennas(nants: int, split_core: bool = True) -> dict:
    """The first ``nants`` antennas of a hexagonal array (hera_sim)."""
    from hera_sim.antpos import hex_array

    hex_num = 2
    while True:
        antpos = hex_array(hex_num, split_core=split_core, outriggers=0)
        if len(antpos) >= nants:
            return {i: np.asarray(antpos[i]) for i in range(nants)}
        hex_num += 1


def sky(nside: int, freqs: np.ndarray, seed: int = 42):
    """12 nside^2 sources with flux U(0, 1) and spectral index -0.8."""
    rng = np.random.default_rng(seed)
    nsrc = 12 * nside**2
    try:
        import healpy as hp

        colat, ra = hp.pix2ang(nside, np.arange(nsrc))
        dec = np.pi / 2 - colat
    except ImportError:
        ra = rng.uniform(0, 2 * np.pi, nsrc)
        dec = np.arcsin(rng.uniform(-1, 1, nsrc))
    flux = rng.uniform(0, 1, nsrc)
    return ra, dec, flux[:, None] * (freqs[None, :] / freqs[0]) ** -0.8


def run_config(nside, ntimes, nfreqs, nants, backends, runs, precision, eps, split_core=True):
    freqs = np.linspace(100e6, 120e6, nfreqs)
    times = observation_times(ntimes)
    ra, dec, fluxes = sky(nside, freqs)
    ants = antennas(nants, split_core)
    baselines = [(i, j) for i in ants for j in ants if i <= j]
    beam = AiryBeam(diameter=14.0)
    common = dict(ants=ants, fluxes=fluxes, ra=ra, dec=dec, freqs=freqs,
                  telescope_loc=TELESCOPE_LOC, polarized=False, precision=precision)

    calls = {
        "matvis": lambda: matvis.simulate_vis(
            beams=[beam], times=times, antpairs=np.array(baselines), **common),
        "fftvis_cpu": lambda: simulate_vis(
            backend="cpu", beam=beam, times=times, baselines=baselines, eps=eps,
            nprocesses=1, **common),
        "fftvis_gpu": lambda: simulate_vis(
            backend="gpu", beam=beam, times=times, baselines=baselines, eps=eps, **common),
    }
    row = dict(nside=nside, nsources=len(ra), ntimes=ntimes, nfreqs=nfreqs, nants=nants,
               nbls=len(baselines))
    vis = {}
    for name in backends:
        try:
            row[name], vis[name] = best_time(calls[name], runs, warmup=0)
        except MemoryError as err:
            print(f"  {name}: {err}")
            row[name] = float("nan")
        if name == "fftvis_gpu":
            cp.get_default_memory_pool().free_all_blocks()
    if "matvis" in vis:
        for name in vis:
            if name != "matvis":
                row[f"{name}_vs_matvis"] = row["matvis"] / row[name]
                row[f"{name}_rel_diff"] = rel_err(vis[name], vis["matvis"])
    if "fftvis_cpu" in vis and "fftvis_gpu" in vis:
        row["gpu_vs_cpu"] = row["fftvis_cpu"] / row["fftvis_gpu"]
    return row


def plot(name, param, rows, backends, path):
    import matplotlib.pyplot as plt

    x_key = {"nside": "nsources", "nants": "nbls"}.get(param, param)
    fig, (ax_t, ax_s) = plt.subplots(1, 2, figsize=(12, 4.5))
    for b in backends:
        ax_t.plot([r[x_key] for r in rows], [r.get(b, np.nan) for r in rows], "o-", label=b)
    for key in ("fftvis_cpu_vs_matvis", "fftvis_gpu_vs_matvis", "gpu_vs_cpu"):
        if any(key in r for r in rows):
            ax_s.plot([r[x_key] for r in rows], [r.get(key, np.nan) for r in rows], "o-", label=key)
    if name == "sources":
        ax_t.set_xscale("log")
        ax_s.set_xscale("log")
    ax_t.set_yscale("log")
    ax_s.axhline(1, color="k", ls="--", lw=0.8)
    ax_t.set(xlabel=x_key, ylabel="time (s)", title=f"{name}: execution time")
    ax_s.set(xlabel=x_key, ylabel="speedup", title=f"{name}: speedup")
    ax_t.legend()
    ax_s.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("sweeps", nargs="+", choices=[*SWEEPS, "large", "hera", "all"])
    parser.add_argument("--backends", nargs="+", choices=BACKENDS, default=list(BACKENDS))
    parser.add_argument("--runs", type=int, default=2, help="timed runs per backend (best is kept)")
    parser.add_argument("--precision", type=int, choices=[1, 2], default=2)
    parser.add_argument("--eps", type=float, default=1e-10)
    parser.add_argument("--max-points", type=int, default=None,
                        help="only the first N values of each sweep (for a quick run)")
    parser.add_argument("--out", type=Path, default=Path("benchmark_sweeps.csv"))
    parser.add_argument("--plot", action="store_true", help="save <out stem>_<sweep>.png per sweep")
    args = parser.parse_args(argv)

    backends = list(args.backends)
    if "fftvis_gpu" in backends and not gpu_available():
        print("No CUDA device with cupy and cufinufft; skipping fftvis_gpu.")
        backends.remove("fftvis_gpu")
    for key, value in system_info().items():
        print(f"{key:>28}: {value}")

    names = [*SWEEPS, "large"] if "all" in args.sweeps else args.sweeps
    all_rows = []
    for name in names:
        if name == "large":
            param, configs = "nants", LARGE
        elif name == "hera":
            param, configs = "nants", HERA
        else:
            param, values, fixed = SWEEPS[name]
            configs = [{**fixed, param: v} for v in values]
        configs = configs[: args.max_points]
        print(f"\n== {name} ==")
        rows = []
        for cfg in configs:
            print(f"  {cfg}")
            rows.append({"sweep": name, **run_config(
                **cfg, backends=backends, runs=args.runs, precision=args.precision, eps=args.eps)})
        print_table(rows)
        all_rows += rows
        if args.plot and name not in ("large", "hera"):
            plot(name, param, rows, backends, args.out.with_name(f"{args.out.stem}_{name}.png"))

    fields = []
    for row in all_rows:
        fields += [k for k in row if k not in fields]
    with open(args.out, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        writer.writerows(all_rows)
    print(f"\nWrote {args.out}")


if __name__ == "__main__":
    main()
