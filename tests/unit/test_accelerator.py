"""Unit tests for Systolic Array PE timing, dataflows, DMA, and NumPy equivalence."""

import numpy as np
import pytest

from engine.accelerator import SystolicArray
from shared.schemas import AcceleratorConfig, Dataflow


@pytest.mark.parametrize("array_size", [2, 4, 8])
@pytest.mark.parametrize("dataflow", [Dataflow.OUTPUT_STATIONARY, Dataflow.WEIGHT_STATIONARY])
def test_systolic_array_exact_matmul_across_sizes_and_dataflows(array_size: int, dataflow: Dataflow) -> None:
    rng = np.random.default_rng(7)
    a = rng.integers(-12, 13, size=(10, 7), dtype=np.int64)
    b = rng.integers(-12, 13, size=(7, 9), dtype=np.int64)

    arr = SystolicArray(
        AcceleratorConfig(enabled=True, array_size=array_size, dataflow=dataflow, dma_bytes_per_cycle=8)
    )
    res = arr.execute_matmul(a, b, elem_bytes=1, capture_snapshots=True)
    assert np.array_equal(res.output, a @ b)
    assert res.metrics.total_macs == 10 * 7 * 9
    assert len(res.pe_activity_snapshots) > 0


def test_single_tile_os_analytical_wavefront_cycles() -> None:
    n, k = 4, 6
    a = np.ones((n, k), dtype=np.int64)
    b = np.ones((k, n), dtype=np.int64)
    arr = SystolicArray(AcceleratorConfig(enabled=True, array_size=n, dataflow=Dataflow.OUTPUT_STATIONARY))
    res = arr.execute_matmul(a, b, elem_bytes=1)
    assert res.metrics.compute_cycles == 2 * n + k - 2
    assert np.array_equal(res.output, a @ b)


def test_small_matrix_utilization_drop_4x4_vs_8x8() -> None:
    a = np.ones((4, 4), dtype=np.int64)
    b = np.ones((4, 4), dtype=np.int64)
    r4 = SystolicArray(AcceleratorConfig(enabled=True, array_size=4)).execute_matmul(a, b)
    r8 = SystolicArray(AcceleratorConfig(enabled=True, array_size=8)).execute_matmul(a, b)
    assert r4.metrics.pe_utilization > r8.metrics.pe_utilization
    assert r4.metrics.compute_cycles < r8.metrics.compute_cycles
