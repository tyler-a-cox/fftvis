"""Four-way comparison under the CPU shim: fftvis GPU against matvis CPU."""

from _four_way_cases import FourWayCases


class TestFourWayShim(FourWayCases):
    def skip_reason(self, impl):
        if impl == "fftvis_cpu":
            return "runs in the main process (tests/test_four_way_comparison.py)"
        if impl == "matvis_gpu":
            return "matvis is imported before the shim and stays CPU-only"
        return None
