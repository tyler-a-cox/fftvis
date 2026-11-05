"""CPU stand-ins for ``cupy``, ``cupyx.scipy.ndimage`` and ``cufinufft``.

:func:`install` puts fake modules into ``sys.modules`` that are backed by
numpy, ``scipy.ndimage`` and finufft, so the GPU backend can run on a machine
without CUDA. This does not test GPU behaviour (it cannot catch a cupy
indexing gap or a kernel bug); it tests the port's logic against the CPU code.

The fake ``cufinufft`` repeats the argument checks real cufinufft makes before
it reaches the device (see ``python/cufinufft/cufinufft/_plan.py`` and
``_simple.py`` at finufft v2.4.1):

* every option must be a field of ``cufinufft_opts``, so CPU-only finufft
  options such as ``nthreads`` or ``showwarn`` raise ``TypeError``;
* point and strength arrays must have exactly the plan's real/complex dtype;
* ``Plan`` defaults to ``dtype="complex64"``;
* a type-1/2 ``n_modes`` given as an int means a 1D transform;
* ``n_trans`` is inferred from the leading axis of the strengths.

Every call is appended to :data:`calls` so tests can inspect the arguments the
wrappers passed.

Because it replaces ``sys.modules`` entries, the shim must only be installed in
a dedicated process: ``tests/test_gpu_shim.py`` runs ``tests/gpu_shim/`` in a
subprocess whose ``conftest.py`` calls :func:`install`. It refuses to install
when a real ``cupy`` or ``cufinufft`` is importable, so it can never shadow a
real GPU stack.
"""

import collections.abc
import importlib.util
import numbers
import sys
import types
from pathlib import Path

import finufft
import numpy as np
import scipy.ndimage

#: Attribute set on every fake module.
SHIM_MARKER = "__fftvis_cpu_shim__"

#: Field names of ``cufinufft_opts`` (cufinufft v2.4.1, ``_get_NufftOpts``).
CUFINUFFT_OPTS = (
    "upsampfac",
    "gpu_method",
    "gpu_sort",
    "gpu_binsizex",
    "gpu_binsizey",
    "gpu_binsizez",
    "gpu_obinsizex",
    "gpu_obinsizey",
    "gpu_obinsizez",
    "gpu_maxsubprobsize",
    "gpu_kerevalmeth",
    "gpu_spreadinterponly",
    "gpu_maxbatchsize",
    "gpu_device_id",
    "gpu_stream",
    "modeord",
)

#: Options with a finufft (CPU) equivalent; the GPU-only ones are dropped.
_FORWARDED_OPTS = ("upsampfac", "modeord")

#: cufinufft (v2.5.1 and earlier) has no conditioning check on ``eps``, but
#: finufft 2.6 raises when a tolerance is below the achievable error for the
#: geometry (``check_sigma``). Let the backing finufft proceed, as cufinufft
#: would.
_BACKING_OPTS = (
    {"allow_tol_too_small": 1}
    if np.lib.NumpyVersion(finufft.__version__) >= "2.6.0"
    else {}
)

#: Record of every fake cufinufft call: dicts with ``func`` and ``kwargs``.
calls = []

_SHIMMED = ("cupy", "cupyx", "cupyx.scipy", "cupyx.scipy.ndimage", "cufinufft")


def is_installed() -> bool:
    """Whether the shim's fake modules are in ``sys.modules``."""
    return getattr(sys.modules.get("cupy"), SHIM_MARKER, False)


def real_gpu_stack_importable() -> bool:
    """Whether a real ``cupy`` or ``cufinufft`` could be imported."""
    for name in ("cupy", "cufinufft"):
        module = sys.modules.get(name)
        if module is not None:
            if not getattr(module, SHIM_MARKER, False):
                return True
        elif importlib.util.find_spec(name) is not None:
            return True
    return False


# ------------------------------------------------------------------ fake cupy
def _make_cupy() -> types.ModuleType:
    fake_cp = types.ModuleType("cupy")
    for name in dir(np):
        if not name.startswith("_"):
            setattr(fake_cp, name, getattr(np, name))
    fake_cp.ndarray = np.ndarray
    fake_cp.asnumpy = lambda a, *args, **kwargs: np.asarray(a)
    fake_cp.get_array_module = lambda *args: np

    class _Device:
        id = 0
        mem_info = (1 << 40, 1 << 40)

        def __init__(self, device_id=0):
            self.id = device_id

        def synchronize(self):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

    fake_cp.cuda = types.SimpleNamespace(
        Device=_Device,
        runtime=types.SimpleNamespace(getDeviceCount=lambda: 1),
    )
    # cupy's default memory pool; nothing is cached on the host.
    _pool = types.SimpleNamespace(free_bytes=lambda: 0, free_all_blocks=lambda: None)
    fake_cp.get_default_memory_pool = lambda: _pool
    setattr(fake_cp, SHIM_MARKER, True)
    return fake_cp


def _make_cupyx():
    cupyx = types.ModuleType("cupyx")
    cupyx_scipy = types.ModuleType("cupyx.scipy")
    ndimage = types.ModuleType("cupyx.scipy.ndimage")
    for name in dir(scipy.ndimage):
        if not name.startswith("_"):
            setattr(ndimage, name, getattr(scipy.ndimage, name))
    cupyx.scipy = cupyx_scipy
    cupyx_scipy.ndimage = ndimage
    for module in (cupyx, cupyx_scipy, ndimage):
        setattr(module, SHIM_MARKER, True)
    return cupyx, cupyx_scipy, ndimage


# ------------------------------------------------------------- fake cufinufft
def _check_array(x, name, dtype):
    """Mirror cufinufft's ``_ensure_array_type`` (minus the device check)."""
    if x is None:
        return None
    if x.dtype != dtype:
        raise TypeError(
            f"Argument `{name}` does not have the correct dtype: "
            f"{x.dtype} was given, but {dtype} was expected."
        )
    return np.ascontiguousarray(x)


class Plan:
    """``cufinufft.Plan`` backed by ``finufft.Plan``."""

    def __init__(
        self, nufft_type, n_modes, n_trans=1, eps=1e-6, isign=None,
        dtype="complex64", **kwargs,
    ):
        dtype = np.dtype(dtype)
        if dtype == np.complex128:
            self._real_dtype = np.dtype(np.float64)
        elif dtype == np.complex64:
            self._real_dtype = np.dtype(np.float32)
        else:
            raise TypeError("Expected complex64 or complex128.")

        if nufft_type == 3:
            if not isinstance(n_modes, numbers.Integral):
                raise ValueError(
                    "For a type 3 plan, n_modes_or_dim must be a single number, "
                    "the dimension"
                )
            dim = int(n_modes)
            n_modes_or_dim = dim
        else:
            if isinstance(n_modes, numbers.Integral):
                n_modes = (int(n_modes),)
            elif isinstance(n_modes, collections.abc.Iterable):
                n_modes = tuple(int(n) for n in n_modes)
            else:
                raise ValueError(f"Invalid n_modes '{n_modes}'")
            dim = len(n_modes)
            n_modes_or_dim = n_modes
        if dim not in (1, 2, 3):
            raise ValueError("Only dimensions 1, 2, and 3 supported")

        for key in kwargs:
            if key not in CUFINUFFT_OPTS:
                raise TypeError(f"Invalid option '{key}'")

        calls.append(
            {
                "func": "Plan",
                "nufft_type": nufft_type,
                "n_modes": n_modes_or_dim,
                "n_trans": n_trans,
                "eps": eps,
                "isign": isign,
                "dtype": dtype,
                "kwargs": dict(kwargs),
            }
        )

        self.type = nufft_type
        self.dim = dim
        self.n_trans = n_trans
        self.dtype = dtype
        forwarded = {k: v for k, v in kwargs.items() if k in _FORWARDED_OPTS}
        self._plan = finufft.Plan(
            nufft_type, n_modes_or_dim, n_trans=n_trans, eps=eps, isign=isign,
            dtype=dtype.name, **forwarded, **_BACKING_OPTS,
        )

    def setpts(self, x, y=None, z=None, s=None, t=None, u=None):
        arrays = {"x": x, "y": y, "z": z, "s": s, "t": t, "u": u}
        checked = {
            name: _check_array(arr, name, self._real_dtype)
            for name, arr in arrays.items()
        }
        calls.append(
            {"func": "Plan.setpts", "n_points": len(checked["x"])}
        )
        self._plan.setpts(**checked)

    def execute(self, data, out=None):
        data = _check_array(data, "data", self.dtype)
        out = _check_array(out, "out", self.dtype)
        calls.append({"func": "Plan.execute", "shape": data.shape})
        return self._plan.execute(data, out)


def _n_trans(data):
    """cufinufft's ``_get_ntrans`` for types 1 and 3."""
    return 1 if data.ndim == 1 else data.shape[0]


def _invoke(name, nufft_type, dim, points, data, targets, n_modes, out, eps, isign, kwargs):
    """cufinufft's ``_invoke_plan`` for types 1 and 3."""
    calls.append({"func": name, "eps": eps, "isign": isign, "kwargs": dict(kwargs)})
    dtype = data.dtype
    if nufft_type == 1 and out is not None:
        n_modes = out.shape[-dim:]
    plan = Plan(
        nufft_type, dim if nufft_type == 3 else n_modes, _n_trans(data), eps,
        isign, dtype, **kwargs,
    )
    plan.setpts(*points, *targets)
    return plan.execute(data, out)


def nufft2d1(x, y, data, n_modes=None, out=None, eps=1e-6, isign=1, **kwargs):
    return _invoke("nufft2d1", 1, 2, (x, y, None), data, (), n_modes, out, eps, isign, kwargs)


def nufft2d3(x, y, data, s, t, out=None, eps=1e-6, isign=1, **kwargs):
    return _invoke("nufft2d3", 3, 2, (x, y, None), data, (s, t, None), None, out, eps, isign, kwargs)


def nufft3d3(x, y, z, data, s, t, u, out=None, eps=1e-6, isign=1, **kwargs):
    return _invoke("nufft3d3", 3, 3, (x, y, z), data, (s, t, u), None, out, eps, isign, kwargs)


def _make_cufinufft() -> types.ModuleType:
    fake_cufi = types.ModuleType("cufinufft")
    fake_cufi.Plan = Plan
    fake_cufi.nufft2d1 = nufft2d1
    fake_cufi.nufft2d3 = nufft2d3
    fake_cufi.nufft3d3 = nufft3d3
    fake_cufi.__version__ = "2.4.1+cpushim"
    setattr(fake_cufi, SHIM_MARKER, True)
    return fake_cufi


#: matvis modules that probe for cupy at import time.
_MATVIS_CUPY_PROBES = (
    "matvis",
    "matvis._utils",
    "matvis.core.coords",
    "matvis.core.getz",
    "matvis.core.tau",
)


def _pin_matvis_to_cpu() -> None:
    """Import matvis while cupy is genuinely absent, so it stays in CPU mode.

    With cupy importable, ``import matvis`` imports ``matvis.gpu``, which builds
    CUDA kernels (``cp.RawKernel``) and cuBLAS bindings at import time; the shim
    has no honest equivalent. The shim covers fftvis's GPU code, not matvis's,
    so matvis is imported first and keeps ``HAVE_GPU = False``. Anything that
    needs matvis's GPU modules under the shim has to stub them explicitly.
    """
    for name in _MATVIS_CUPY_PROBES:
        importlib.import_module(name)


def _expose_matvis_gpu_beams() -> None:
    """Import ``matvis.gpu.beams`` against the fake cupy, skipping ``matvis.gpu``.

    ``matvis/gpu/__init__.py`` builds CUDA kernels, but ``matvis.gpu.beams``
    itself only needs cupy and ``cupyx.scipy.ndimage``. Registering a bare
    ``matvis.gpu`` package lets fftvis import matvis's real
    ``gpu_beam_interpolation``, which then runs on numpy / scipy.ndimage.
    """
    import matvis

    package = types.ModuleType("matvis.gpu")
    package.__path__ = [str(Path(matvis.__file__).parent / "gpu")]
    package.__package__ = "matvis.gpu"
    setattr(package, SHIM_MARKER, True)
    sys.modules["matvis.gpu"] = package
    matvis.gpu = package
    importlib.import_module("matvis.gpu.beams")


def install() -> None:
    """Put the fake GPU modules into ``sys.modules``.

    Raises
    ------
    RuntimeError
        If a real ``cupy`` or ``cufinufft`` is importable, or a module that may
        already have bound the real (or missing) GPU stack has been imported.
    """
    if is_installed():
        return
    if real_gpu_stack_importable():
        raise RuntimeError(
            "A real cupy/cufinufft is importable; refusing to shadow it with the "
            "CPU shim."
        )
    already_imported = [m for m in sys.modules if m.startswith("fftvis.gpu")]
    if already_imported:
        raise RuntimeError(
            "Install the GPU shim before importing fftvis.gpu; already imported: "
            f"{sorted(already_imported)}"
        )
    _pin_matvis_to_cpu()
    cupyx, cupyx_scipy, ndimage = _make_cupyx()
    sys.modules["cupy"] = _make_cupy()
    sys.modules["cupyx"] = cupyx
    sys.modules["cupyx.scipy"] = cupyx_scipy
    sys.modules["cupyx.scipy.ndimage"] = ndimage
    sys.modules["cufinufft"] = _make_cufinufft()
    _expose_matvis_gpu_beams()
