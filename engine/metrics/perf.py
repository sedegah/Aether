"""Simulated architectural performance metric aggregation."""

from __future__ import annotations

from engine.cpu.models import BaseCPU
from engine.memory.hierarchy import MemoryHierarchy
from shared.schemas import SimulatedMetrics


def build_simulated_metrics(
    cpu: BaseCPU,
    memory: MemoryHierarchy,
    clock_mhz: float,
    sim_cycles_override: int | None = None,
) -> SimulatedMetrics:
    c = cpu.counters
    cycles = sim_cycles_override if sim_cycles_override is not None else c.sim_cycles
    retired = max(1, c.retired_instructions)
    cpi = cycles / retired
    ipc = retired / cycles if cycles > 0 else 0.0
    sim_time_ns = cycles * (1000.0 / clock_mhz)

    return SimulatedMetrics(
        sim_cycles=cycles,
        sim_time_ns=round(sim_time_ns, 3),
        retired_instructions=c.retired_instructions,
        cpi=round(cpi, 6),
        ipc=round(ipc, 6),
        data_hazard_stalls=c.data_hazard_stalls,
        load_use_stalls=c.load_use_stalls,
        control_flushes=c.control_flushes,
        memory_stalls=c.memory_stalls,
        branch_count=c.branch_count,
        branch_mispredictions=c.branch_mispredictions,
        amat_cycles=round(memory.amat_cycles(), 6),
        dram_bytes_moved=memory.dram_bytes_moved,
        caches=memory.cache_stats(),
    )
