"""Install the CPU GPU-shim before any test in this directory imports fftvis.gpu.

Only collected when ``FFTVIS_GPU_SHIM=1`` (see ``tests/conftest.py``), i.e. in
the subprocess started by ``tests/test_gpu_shim.py``.
"""

import sys
from pathlib import Path

TESTS_DIR = Path(__file__).resolve().parent.parent
if str(TESTS_DIR) not in sys.path:
    sys.path.insert(0, str(TESTS_DIR))

import _gpu_shim  # noqa: E402

_gpu_shim.install()
