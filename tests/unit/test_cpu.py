"""Unit tests for RV32I/M CPU models, hazard proofs, and architectural equivalence."""

import pytest

from engine.cpu import MultiCycleCPU, PipelinedCPU, SingleCycleCPU, create_cpu
from engine.isa import assemble
from engine.memory import MemoryHierarchy
from shared.schemas import CacheConfig, CpuConfig, CpuModel, MemoryConfig


def _ideal_mem() -> MemoryConfig:
    return MemoryConfig(
        ram_latency_cycles=1,
        l1i=CacheConfig(enabled=False),
        l1d=CacheConfig(enabled=False),
    )


def _run_all_models(asm: str) -> tuple[SingleCycleCPU, MultiCycleCPU, PipelinedCPU, PipelinedCPU]:
    img = assemble(asm)
    sc = SingleCycleCPU(CpuConfig(model=CpuModel.SINGLE_CYCLE), MemoryHierarchy(_ideal_mem()))
    mc = MultiCycleCPU(CpuConfig(model=CpuModel.MULTI_CYCLE), MemoryHierarchy(_ideal_mem()))
    p_nofwd = PipelinedCPU(
        CpuConfig(model=CpuModel.PIPELINE, forwarding=False), MemoryHierarchy(_ideal_mem())
    )
    p_fwd = PipelinedCPU(
        CpuConfig(model=CpuModel.PIPELINE, forwarding=True, branch_predictor="two_bit_bht"),
        MemoryHierarchy(_ideal_mem()),
    )
    for cpu in (sc, mc, p_nofwd, p_fwd):
        cpu.load_program(img)
        cpu.run(max_cycles=10_000)
        assert cpu.halted
    return sc, mc, p_nofwd, p_fwd


def test_x0_immutability_and_32bit_wraparound() -> None:
    asm = """
    addi x0, x0, 99
    addi x1, x0, -1
    addi x2, x1, 1
    slti x3, x1, 0
    sltiu x4, x1, 1
    srai x5, x1, 4
    srli x6, x1, 4
    ecall
    """
    sc, mc, p_nofwd, p_fwd = _run_all_models(asm)
    for cpu in (sc, mc, p_nofwd, p_fwd):
        assert cpu.regs[0] == 0
        assert cpu.regs[1] == 0xFFFF_FFFF
        assert cpu.regs[2] == 0
        assert cpu.regs[3] == 1  # -1 < 0 signed
        assert cpu.regs[4] == 0  # 0xFFFFFFFF < 1 unsigned is false
        assert cpu.regs[5] == 0xFFFF_FFFF  # arithmetic right shift preserves sign
        assert cpu.regs[6] == 0x0FFF_FFFF  # logical right shift zero-fills


def test_pipeline_equivalence_on_loop_and_memory() -> None:
    asm = """
    .data
    vals: .word 3, -5, 12, 8, -2
    out:  .word 0
    .text
    _start:
        la s0, vals
        li t0, 5
        li t1, 0
        li t2, 0
    loop:
        bge t1, t0, done
        lw t3, 0(s0)
        add t2, t2, t3
        addi s0, s0, 4
        addi t1, t1, 1
        j loop
    done:
        la s1, out
        sw t2, 0(s1)
        mv a0, t2
        ecall
    """
    sc, mc, p_nofwd, p_fwd = _run_all_models(asm)
    expected_sum = 3 - 5 + 12 + 8 - 2
    for cpu in (sc, mc, p_nofwd, p_fwd):
        assert cpu.regs[10] == expected_sum  # a0
        assert cpu.regs.snapshot() == sc.regs.snapshot()
        assert cpu.memory.ram.read_word(0x0001_0014) == expected_sum
    # Pipelined with forwarding + BHT must finish in fewer cycles than no-forwarding
    assert p_fwd.counters.sim_cycles < p_nofwd.counters.sim_cycles
    assert p_fwd.counters.sim_cycles < mc.counters.sim_cycles


def test_exact_load_use_and_forwarding_hazard_counts() -> None:
    asm = """
    .data
    val: .word 42
    .text
    _start:
        la x1, val
        lw x2, 0(x1)
        addi x3, x2, 8
        add x4, x3, x2
        ecall
    """
    mem_cfg = MemoryConfig(
        ram_latency_cycles=1, l1i=CacheConfig(enabled=False), l1d=CacheConfig(enabled=False)
    )
    p_fwd = create_cpu(CpuConfig(model=CpuModel.PIPELINE, forwarding=True), MemoryHierarchy(mem_cfg))
    p_nofwd = create_cpu(CpuConfig(model=CpuModel.PIPELINE, forwarding=False), MemoryHierarchy(mem_cfg))
    img = assemble(asm)
    p_fwd.load_program(img)
    p_nofwd.load_program(img)
    p_fwd.run()
    p_nofwd.run()
    assert p_fwd.regs[4] == 92
    assert p_nofwd.regs[4] == 92
    assert p_fwd.counters.load_use_stalls == 1
    assert p_fwd.counters.data_hazard_stalls == 0
    assert p_nofwd.counters.data_hazard_stalls > 0


@pytest.mark.parametrize("enable_rv32m", [True])
def test_rv32m_edge_cases(enable_rv32m: bool) -> None:
    asm = """
    li a0, -2147483648
    li a1, -1
    div a2, a0, a1
    rem a3, a0, a1
    div a4, a0, zero
    rem a5, a0, zero
    li t0, 7
    li t1, -3
    mul t2, t0, t1
    ecall
    """
    sc, mc, p_nofwd, p_fwd = _run_all_models(asm)
    for cpu in (sc, mc, p_nofwd, p_fwd):
        assert cpu.regs[12] == 0x8000_0000  # a2: INT_MIN / -1 == INT_MIN
        assert cpu.regs[13] == 0  # a3: INT_MIN % -1 == 0
        assert cpu.regs[14] == 0xFFFF_FFFF  # a4: div by 0 == -1
        assert cpu.regs[15] == 0x8000_0000  # a5: rem by 0 == dividend
        assert cpu.regs[7] == (7 * -3) & 0xFFFF_FFFF  # t2
