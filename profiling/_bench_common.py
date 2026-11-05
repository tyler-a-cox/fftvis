"""Helpers shared by the benchmark scripts in this directory.

The scripts are run by hand (``python profiling/<script>.py --help``); pytest
does not collect them (their names do not match ``test_*.py``).
"""

import platform
import time

import numpy as np
import psutil
from astropy.coordinates import EarthLocation
from astropy.time import Time

from fftvis.gpu.utils import cp, cufinufft

TELESCOPE_LOC = EarthLocation.from_geodetic(lat=-30.7215, lon=21.4283, height=1073.0)


def gpu_available() -> bool:
    """Whether cupy, cufinufft and a CUDA device are present."""
    if cp is None or cufinufft is None:
        return False
    try:
        return cp.cuda.runtime.getDeviceCount() > 0
    except Exception:
        return False


def synchronize():
    """Wait for queued device work, so wall-clock timings include it."""
    if gpu_available():
        cp.cuda.Device().synchronize()


def best_time(func, runs: int, warmup: int = 1):
    """Best wall-clock time of ``runs`` calls of ``func`` after ``warmup`` calls.

    Returns ``(seconds, last_result)``. The device is synchronized around each
    call so that asynchronous GPU work is counted.
    """
    result = None
    for _ in range(warmup):
        result = func()
        synchronize()
    timings = []
    for _ in range(runs):
        synchronize()
        start = time.perf_counter()
        result = func()
        synchronize()
        timings.append(time.perf_counter() - start)
    return min(timings), result


def to_host(a):
    if cp is not None and isinstance(a, cp.ndarray):
        return cp.asnumpy(a)
    return np.asarray(a)


def rel_err(got, ref) -> float:
    got, ref = to_host(got), to_host(ref)
    norm = np.linalg.norm(ref)
    return float(np.linalg.norm(got - ref) / norm) if norm else float(np.linalg.norm(got))


def system_info() -> dict:
    """Host and device description for the benchmark record."""
    info = {
        "platform": platform.platform(),
        "processor": platform.processor(),
        "python": platform.python_version(),
        "cpu_cores": psutil.cpu_count(logical=False),
        "cpu_threads": psutil.cpu_count(logical=True),
        "ram_gb": round(psutil.virtual_memory().total / 1024**3, 1),
    }
    if gpu_available():
        info["cupy"] = cp.__version__
        info["cufinufft"] = cufinufft.__version__
        for i in range(cp.cuda.runtime.getDeviceCount()):
            props = cp.cuda.runtime.getDeviceProperties(i)
            name = props["name"]
            info[f"gpu{i}"] = name.decode() if isinstance(name, bytes) else name
            info[f"gpu{i}_memory_gb"] = round(props["totalGlobalMem"] / 1024**3, 1)
            info[f"gpu{i}_compute_capability"] = f"{props['major']}.{props['minor']}"
    return info


def print_table(rows: list):
    """Print a list of dicts as an aligned text table."""
    if not rows:
        return
    headers = list(rows[0])
    for row in rows[1:]:
        headers += [h for h in row if h not in headers]
    cells = [[_fmt(row.get(h, "")) for h in headers] for row in rows]
    widths = [max(len(h), *(len(c[i]) for c in cells)) for i, h in enumerate(headers)]
    print("  ".join(h.rjust(w) for h, w in zip(headers, widths)))
    print("  ".join("-" * w for w in widths))
    for c in cells:
        print("  ".join(v.rjust(w) for v, w in zip(c, widths)))


def _fmt(value) -> str:
    if isinstance(value, float):
        if np.isnan(value):
            return "-"
        return f"{value:.3g}"
    return str(value)


def observation_times(ntimes: int) -> Time:
    """``ntimes`` samples spread over 0.1 day, as in the old benchmark notebook."""
    return Time(np.linspace(2459845, 2459845 + 0.1 * ntimes / 288, ntimes), format="jd")
