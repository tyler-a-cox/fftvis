import pytest
import numpy as np
from fftvis.gpu.gpu_simulate import GPUSimulationEngine


def test_gpu_simulation_engine_init():
    """Test that GPUSimulationEngine initializes correctly."""
    # Create a GPU simulation engine
    engine = GPUSimulationEngine()

    # It should inherit from the abstract base class
    from fftvis.core.simulate import SimulationEngine
    assert isinstance(engine, SimulationEngine)


def test_gpu_simulation_engine_not_implemented():
    """Test that GPUSimulationEngine methods raise NotImplementedError."""
    # Create a GPU simulation engine
    engine = GPUSimulationEngine()

    # Test that simulate raises NotImplementedError
    with pytest.raises(NotImplementedError):
        engine.simulate(
            ants={},
            freqs=np.array([]),
            fluxes=np.array([]),
            beam=None,
            ra=np.array([]),
            dec=np.array([]),
            times=np.array([]),
            telescope_loc=None
        )
