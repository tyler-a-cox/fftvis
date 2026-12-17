"""GPUBeamEvaluator: the parity cases on a real GPU, and import-time behaviour."""

import numpy as np
import pytest

from _gpu_beam_cases import GPUBeamCases
from fftvis import wrapper
from fftvis.gpu import utils
from fftvis.gpu.beams import GPUBeamEvaluator


@pytest.mark.requires_gpu
class TestGPUBeamParity(GPUBeamCases):
    pass


def test_gpu_beam_evaluator_init():
    """Test that the GPUBeamEvaluator initializes correctly."""
    # Create a GPU evaluator
    evaluator = GPUBeamEvaluator()
    
    # Check initialization values
    assert evaluator.beam_list == []
    assert evaluator.beam_idx is None
    assert evaluator.polarized is False
    assert evaluator.nant == 0
    assert evaluator.freq == 0.0
    assert evaluator.nsrc == 0
    assert evaluator.precision == 2


@pytest.mark.parametrize("precision,dtype", [(1, np.complex64), (2, np.complex128)])
def test_precision_sets_beam_dtype(precision, dtype):
    assert GPUBeamEvaluator(precision=precision)._beam_dtype() == dtype


def test_invalid_precision():
    with pytest.raises(ValueError, match="precision"):
        GPUBeamEvaluator(precision=3)


def test_create_beam_evaluator_gpu():
    evaluator = wrapper.create_beam_evaluator("gpu", precision=1)
    assert isinstance(evaluator, GPUBeamEvaluator)
    assert evaluator.precision == 1
    assert evaluator.beam_list == []
    assert evaluator.beam_idx is None


def test_evaluate_beam_without_gpu_stack(monkeypatch):
    monkeypatch.setattr(utils, "cp", None)
    with pytest.raises(ImportError, match="cupy and cufinufft"):
        GPUBeamEvaluator().evaluate_beam(
            beam=None, az=np.array([0.0]), za=np.array([0.0]), polarized=False, freq=150e6,
        )


def test_to_host_numpy_and_lists():
    """Host input is returned as a numpy array (no cupy needed)."""
    from fftvis.gpu.beams import _to_host

    a = np.arange(3.0)
    assert _to_host(a) is a
    out = _to_host([1, 2])
    assert isinstance(out, np.ndarray)
    np.testing.assert_array_equal(out, [1, 2])
