"""Multi-level memory hierarchy orchestrating L1I, L1D, L2, RAM, and MMIO."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from shared.schemas import CacheStats, MemoryConfig

from .cache import CacheLevel
from .ram import MainMemory


@dataclass(frozen=True, slots=True)
class MemoryAccess:
    address: int
    size: Literal[1, 2, 4]
    is_write: bool
    write_data: int = 0
    source: Literal["IF", "MEM", "DMA"] = "MEM"


@dataclass(frozen=True, slots=True)
class MemoryResult:
    data: int
    stall_cycles: int
    hit_level: Literal["L1I", "L1D", "L2", "DRAM", "MMIO"]


class MemoryHierarchy:
    """Connects CPU instruction/data ports and DMA to configurable caches and RAM."""

    def __init__(self, config: MemoryConfig, seed: int = 42) -> None:
        self.config = config
        self.ram = MainMemory(config.ram_size_bytes, config.ram_latency_cycles)
        self.l1i = CacheLevel("L1I", config.l1i, seed=seed) if config.l1i.enabled else None
        self.l1d = CacheLevel("L1D", config.l1d, seed=seed + 1) if config.l1d.enabled else None
        self.l2 = CacheLevel("L2", config.l2, seed=seed + 2) if config.l2.enabled else None
        self.dram_bytes_moved = 0

    def access(self, req: MemoryAccess) -> MemoryResult:
        if self.ram.is_mmio(req.address):
            if req.is_write:
                self.ram.write(req.address, req.size, req.write_data, count_traffic=False)
                return MemoryResult(data=0, stall_cycles=0, hit_level="MMIO")
            val = self.ram.read(req.address, req.size, count_traffic=False)
            return MemoryResult(data=val, stall_cycles=0, hit_level="MMIO")

        if req.is_write:
            self.ram.write(req.address, req.size, req.write_data, count_traffic=False)
            data = 0
        else:
            data = self.ram.read(req.address, req.size, count_traffic=False)

        if req.source == "DMA":
            self.dram_bytes_moved += req.size
            return MemoryResult(data=data, stall_cycles=0, hit_level="DRAM")

        l1 = self.l1i if req.source == "IF" else self.l1d
        l1_name: Literal["L1I", "L1D"] = "L1I" if req.source == "IF" else "L1D"

        if l1 is None:
            if self.l2 is not None:
                hit_l2, dirty_l2 = self.l2.access(req.address, req.is_write)
                if hit_l2:
                    return MemoryResult(
                        data=data,
                        stall_cycles=max(0, self.config.l2.hit_latency_cycles - 1),
                        hit_level="L2",
                    )
                extra = self.config.ram_latency_cycles if dirty_l2 else 0
                self.dram_bytes_moved += self.l2.line_size * (2 if dirty_l2 else 1)
                return MemoryResult(
                    data=data,
                    stall_cycles=self.config.l2.hit_latency_cycles + self.config.ram_latency_cycles + extra,
                    hit_level="DRAM",
                )
            self.dram_bytes_moved += req.size
            return MemoryResult(
                data=data,
                stall_cycles=max(0, self.config.ram_latency_cycles - 1),
                hit_level="DRAM",
            )

        hit_l1, dirty_l1 = l1.access(req.address, req.is_write)
        if hit_l1:
            return MemoryResult(
                data=data,
                stall_cycles=max(0, l1.config.hit_latency_cycles - 1),
                hit_level=l1_name,
            )

        wb_penalty = 0
        if self.l2 is not None:
            hit_l2, dirty_l2 = self.l2.access(req.address, is_write=False)
            if dirty_l1:
                _, dirty_l2_wb = self.l2.access(req.address, is_write=True)
                if not hit_l2 or dirty_l2_wb:
                    wb_penalty += self.config.l2.hit_latency_cycles
            if hit_l2:
                return MemoryResult(
                    data=data,
                    stall_cycles=(l1.config.hit_latency_cycles - 1)
                    + self.config.l2.hit_latency_cycles
                    + wb_penalty,
                    hit_level="L2",
                )
            extra = self.config.ram_latency_cycles if dirty_l2 else 0
            self.dram_bytes_moved += self.l2.line_size * (2 if dirty_l2 else 1)
            return MemoryResult(
                data=data,
                stall_cycles=(l1.config.hit_latency_cycles - 1)
                + self.config.l2.hit_latency_cycles
                + self.config.ram_latency_cycles
                + extra
                + wb_penalty,
                hit_level="DRAM",
            )

        line_bytes = l1.line_size
        self.dram_bytes_moved += line_bytes * (2 if dirty_l1 else 1)
        wb_cycles = self.config.ram_latency_cycles if dirty_l1 else 0
        return MemoryResult(
            data=data,
            stall_cycles=(l1.config.hit_latency_cycles - 1) + self.config.ram_latency_cycles + wb_cycles,
            hit_level="DRAM",
        )

    def cache_stats(self) -> list[CacheStats]:
        out: list[CacheStats] = []
        for level in (self.l1i, self.l1d, self.l2):
            if level is not None:
                out.append(level.stats())
        return out

    def amat_cycles(self) -> float:
        """Compute AMAT for data accesses (or instruction accesses if L1D absent)."""
        l1 = self.l1d or self.l1i
        if l1 is None:
            return float(self.config.ram_latency_cycles)
        r_l1 = l1.misses / l1.accesses if l1.accesses else 0.0
        t_l1 = float(l1.config.hit_latency_cycles)
        if self.l2 is None:
            return t_l1 + r_l1 * float(self.config.ram_latency_cycles)
        r_l2 = self.l2.misses / self.l2.accesses if self.l2.accesses else 0.0
        t_l2 = float(self.config.l2.hit_latency_cycles)
        return t_l1 + r_l1 * (t_l2 + r_l2 * float(self.config.ram_latency_cycles))
