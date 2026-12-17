"""Analytical energy model calibrated to Horowitz (ISSCC 2014, 45nm CMOS)."""

from __future__ import annotations

from dataclasses import dataclass

from engine.cpu.models import CpuCounters
from engine.memory.hierarchy import MemoryHierarchy
from shared.schemas import EnergyEstimate


@dataclass(frozen=True, slots=True)
class EnergyProfile:
    name: str
    alu_32b_pj: float
    mul_32b_pj: float
    mac_int8_pj: float
    reg_access_pj: float
    l1_access_pj: float
    l2_access_pj: float
    scratchpad_access_pj: float
    dram_byte_pj: float
    noc_byte_pj: float
    static_power_mw: float


ENERGY_PROFILES: dict[str, EnergyProfile] = {
    "horowitz_45nm": EnergyProfile(
        name="horowitz_45nm",
        alu_32b_pj=0.10,
        mul_32b_pj=3.10,
        mac_int8_pj=0.20,
        reg_access_pj=0.50,
        l1_access_pj=5.00,
        l2_access_pj=18.00,
        scratchpad_access_pj=3.50,
        dram_byte_pj=160.0,  # 640 pJ per 32-bit word
        noc_byte_pj=1.20,
        static_power_mw=4.0,
    ),
    "scaled_7nm": EnergyProfile(
        name="scaled_7nm",
        alu_32b_pj=0.03,
        mul_32b_pj=0.80,
        mac_int8_pj=0.05,
        reg_access_pj=0.15,
        l1_access_pj=1.40,
        l2_access_pj=5.00,
        scratchpad_access_pj=1.00,
        dram_byte_pj=120.0,
        noc_byte_pj=0.40,
        static_power_mw=1.5,
    ),
}


def estimate_energy(
    profile_name: str,
    cpu_counters: CpuCounters,
    reg_accesses: int,
    memory: MemoryHierarchy,
    sim_time_ns: float,
    acc_macs: int = 0,
    scratchpad_accesses: int = 0,
    acc_dram_bytes: int = 0,
) -> EnergyEstimate:
    """Compute analytical energy breakdown in picojoules (pJ)."""
    prof = ENERGY_PROFILES.get(profile_name, ENERGY_PROFILES["horowitz_45nm"])

    compute_pj = (
        cpu_counters.alu_ops * prof.alu_32b_pj
        + cpu_counters.mul_ops * prof.mul_32b_pj
        + acc_macs * prof.mac_int8_pj
        + reg_accesses * prof.reg_access_pj
    )

    l1_acc = (memory.l1i.accesses if memory.l1i else 0) + (memory.l1d.accesses if memory.l1d else 0)
    l2_acc = memory.l2.accesses if memory.l2 else 0
    total_dram_bytes = memory.dram_bytes_moved + acc_dram_bytes

    memory_pj = (
        l1_acc * prof.l1_access_pj
        + l2_acc * prof.l2_access_pj
        + scratchpad_accesses * prof.scratchpad_access_pj
        + total_dram_bytes * prof.dram_byte_pj
    )

    on_chip_bytes = (
        (memory.l1i.bytes_transferred if memory.l1i else 0)
        + (memory.l1d.bytes_transferred if memory.l1d else 0)
        + scratchpad_accesses * 4
    )
    communication_pj = on_chip_bytes * prof.noc_byte_pj
    static_pj = prof.static_power_mw * sim_time_ns  # mW * ns == pJ
    total_pj = compute_pj + memory_pj + communication_pj + static_pj
    edp_pj_ns = total_pj * sim_time_ns

    return EnergyEstimate(
        measurement_class="analytical_estimate",
        profile_name=prof.name,
        compute_pj=round(compute_pj, 3),
        memory_pj=round(memory_pj, 3),
        communication_pj=round(communication_pj, 3),
        static_pj=round(static_pj, 3),
        total_pj=round(total_pj, 3),
        edp_pj_ns=round(edp_pj_ns, 3),
    )
