"""Cycle-accurate NxN Systolic Array simulator with DMA, scratchpad, and MMIO."""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
from numpy.typing import NDArray

from shared.schemas import AcceleratorConfig, AcceleratorMetrics, Dataflow


@dataclass(slots=True)
class AcceleratorRunResult:
    output: NDArray[np.int64]
    metrics: AcceleratorMetrics
    scratchpad_reads: int
    scratchpad_writes: int
    dram_bytes_moved: int
    pe_activity_snapshots: list[list[list[int]]] = field(default_factory=list)


class SystolicArray:
    """Parameterized NxN systolic array supporting OS and WS tiled GEMM."""

    MMIO_BASE = 0x8000_0000
    MMIO_END = 0x8000_0100

    def __init__(self, config: AcceleratorConfig) -> None:
        self.config = config
        self.n = config.array_size
        self.mmio_regs: dict[int, int] = {
            0x00: 0,  # CTRL
            0x04: 0,  # STATUS (bit 0 = busy, bit 1 = done)
            0x08: 0,  # ADDR_A
            0x0C: 0,  # ADDR_B
            0x10: 0,  # ADDR_C
            0x14: 0,  # DIM_M
            0x18: 0,  # DIM_N
            0x1C: 0,  # DIM_K
        }

    def execute_matmul(
        self,
        a: NDArray[np.int64],
        b: NDArray[np.int64],
        elem_bytes: int = 1,
        capture_snapshots: bool = False,
    ) -> AcceleratorRunResult:
        """Simulate C = A @ B cycle-by-cycle across tiled NxN wavefronts."""
        m, k = a.shape
        k2, n_out = b.shape
        if k != k2:
            raise ValueError(f"Incompatible shapes: {a.shape} and {b.shape}")

        arr_n = self.n
        c_out = np.zeros((m, n_out), dtype=np.int64)

        total_compute_cycles = 0
        total_active_pe_cycles = 0
        total_macs = 0
        dma_load_cycles = 0
        dma_store_cycles = 0
        scratch_reads = 0
        scratch_writes = 0
        dram_bytes = 0
        snapshots: list[list[list[int]]] = []

        tiles_m = math.ceil(m / arr_n)
        tiles_n = math.ceil(n_out / arr_n)
        bw = self.config.dma_bytes_per_cycle

        for tm in range(tiles_m):
            r0 = tm * arr_n
            r1 = min(m, r0 + arr_n)
            tile_rows = r1 - r0

            for tn in range(tiles_n):
                c0 = tn * arr_n
                c1 = min(n_out, c0 + arr_n)
                tile_cols = c1 - c0

                a_tile = a[r0:r1, :]  # (tile_rows, k)
                b_tile = b[:, c0:c1]  # (k, tile_cols)

                tile_in_bytes = (tile_rows * k + k * tile_cols) * elem_bytes
                tile_out_bytes = (tile_rows * tile_cols) * 4  # INT32 accumulators
                tile_dma_in = math.ceil(tile_in_bytes / bw)
                tile_dma_out = math.ceil(tile_out_bytes / bw)

                dram_bytes += tile_in_bytes + tile_out_bytes
                scratch_writes += tile_rows * k + k * tile_cols
                scratch_reads += tile_rows * k + k * tile_cols

                if self.config.dataflow == Dataflow.OUTPUT_STATIONARY:
                    tile_cycles, active_pes, macs, tile_acc, tile_snaps = self._sim_os_tile(
                        a_tile, b_tile, capture_snapshots
                    )
                else:
                    tile_cycles, active_pes, macs, tile_acc, tile_snaps = self._sim_ws_tile(
                        a_tile, b_tile, capture_snapshots
                    )

                c_out[r0:r1, c0:c1] = tile_acc[:tile_rows, :tile_cols]
                total_active_pe_cycles += active_pes
                total_macs += macs
                if capture_snapshots:
                    snapshots.extend(tile_snaps)

                if self.config.double_buffer and (tm > 0 or tn > 0):
                    # Overlap current tile DMA load with previous compute
                    dma_load_cycles += max(0, tile_dma_in - tile_cycles)
                else:
                    dma_load_cycles += tile_dma_in
                total_compute_cycles += tile_cycles
                dma_store_cycles += tile_dma_out

        total_cycles = dma_load_cycles + total_compute_cycles + dma_store_cycles
        pe_util = total_active_pe_cycles / (arr_n * arr_n * total_cycles) if total_cycles else 0.0
        ops_per_cycle = (2.0 * total_macs) / total_cycles if total_cycles else 0.0
        op_intensity = (2.0 * total_macs) / dram_bytes if dram_bytes else 0.0

        return AcceleratorRunResult(
            output=c_out,
            metrics=AcceleratorMetrics(
                total_cycles=total_cycles,
                dma_load_cycles=dma_load_cycles,
                compute_cycles=total_compute_cycles,
                dma_store_cycles=dma_store_cycles,
                total_macs=total_macs,
                pe_utilization=round(pe_util, 6),
                throughput_ops_per_cycle=round(ops_per_cycle, 6),
                operational_intensity=round(op_intensity, 6),
            ),
            scratchpad_reads=scratch_reads,
            scratchpad_writes=scratch_writes,
            dram_bytes_moved=dram_bytes,
            pe_activity_snapshots=snapshots,
        )

    def _sim_os_tile(
        self,
        a_tile: NDArray[np.int64],
        b_tile: NDArray[np.int64],
        capture_snapshots: bool,
    ) -> tuple[int, int, int, NDArray[np.int64], list[list[list[int]]]]:
        """Exact Output-Stationary skewed wavefront simulation for one NxN tile."""
        n = self.n
        rows, k = a_tile.shape
        _, cols = b_tile.shape
        acc = np.zeros((n, n), dtype=np.int64)
        total_t = 2 * n + k - 2
        active_pes = 0
        macs = 0
        snaps: list[list[list[int]]] = []

        for t in range(total_t):
            grid = [[0] * n for _ in range(n)] if capture_snapshots else []
            for i in range(rows):
                for j in range(cols):
                    kk = t - i - j
                    if 0 <= kk < k:
                        acc[i, j] += int(a_tile[i, kk]) * int(b_tile[kk, j])
                        active_pes += 1
                        macs += 1
                        if capture_snapshots:
                            grid[i][j] = 1
            if capture_snapshots:
                snaps.append(grid)

        return total_t, active_pes, macs, acc, snaps

    def _sim_ws_tile(
        self,
        a_tile: NDArray[np.int64],
        b_tile: NDArray[np.int64],
        capture_snapshots: bool,
    ) -> tuple[int, int, int, NDArray[np.int64], list[list[list[int]]]]:
        """Weight-Stationary simulation: preload weights (+k_preload), stream activations."""
        n = self.n
        rows, k = a_tile.shape
        _, cols = b_tile.shape
        acc = np.zeros((rows, cols), dtype=np.int64)

        k_chunks = math.ceil(k / n)
        total_t = 0
        active_pes = 0
        macs = 0
        snaps: list[list[list[int]]] = []

        for kc in range(k_chunks):
            k0 = kc * n
            k1 = min(k, k0 + n)
            k_len = k1 - k0
            preload = k_len  # shift weights into PE array
            stream_t = rows + n + k_len - 2
            chunk_t = preload + stream_t
            total_t += chunk_t

            for t in range(stream_t):
                grid = [[0] * n for _ in range(n)] if capture_snapshots else []
                for r in range(rows):
                    for c in range(cols):
                        kk_local = t - r - c
                        if 0 <= kk_local < k_len:
                            acc[r, c] += int(a_tile[r, k0 + kk_local]) * int(b_tile[k0 + kk_local, c])
                            active_pes += 1
                            macs += 1
                            if capture_snapshots:
                                grid[kk_local][c] = 1
                if capture_snapshots:
                    snaps.append(grid)

        return total_t, active_pes, macs, acc, snaps
