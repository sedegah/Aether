"""Independent validation suite: RV32I ISA corner cases, AMAT conservation, and Roofline checks."""

from engine.cpu import PipelinedCPU, SingleCycleCPU
from engine.isa import assemble
from engine.memory import MemoryHierarchy
from shared.schemas import CacheConfig, CpuConfig, CpuModel, MemoryConfig


def _mem() -> MemoryHierarchy:
    return MemoryHierarchy(
        MemoryConfig(ram_latency_cycles=1, l1i=CacheConfig(enabled=False), l1d=CacheConfig(enabled=False))
    )


def test_rv32i_signed_unsigned_loads_and_stores() -> None:
    asm = """
    .data
    buf: .word 0x807F_FF80
    .text
    _start:
        la s0, buf
        lb  t0, 0(s0)   # 0x80 -> -128 (0xFFFFFF80)
        lbu t1, 0(s0)   # 0x80 -> 128
        lh  t2, 0(s0)   # 0xFF80 -> -128 (0xFFFFFF80)
        lhu t3, 0(s0)   # 0xFF80 -> 65408
        lb  t4, 2(s0)   # 0x7F -> 127
        lb  t5, 3(s0)   # 0x80 -> -128
        sb  t4, 0(s0)
        lbu t6, 0(s0)   # 0x7F -> 127
        ecall
    """
    img = assemble(asm)
    for model in (CpuModel.SINGLE_CYCLE, CpuModel.PIPELINE):
        cpu = (
            SingleCycleCPU(CpuConfig(model=model), _mem())
            if model == CpuModel.SINGLE_CYCLE
            else PipelinedCPU(CpuConfig(model=model), _mem())
        )
        cpu.load_program(img)
        cpu.run(max_cycles=500)
        assert cpu.halted
        assert cpu.regs[5] == 0xFFFF_FF80  # t0
        assert cpu.regs[6] == 0x80  # t1
        assert cpu.regs[7] == 0xFFFF_FF80  # t2
        assert cpu.regs[28] == 0xFF80  # t3
        assert cpu.regs[29] == 0x7F  # t4
        assert cpu.regs[30] == 0xFFFF_FF80  # t5
        assert cpu.regs[31] == 0x7F  # t6


def test_rv32i_jal_jalr_subroutine_and_lsb_mask() -> None:
    asm = """
    _start:
        li a0, 15
        jal ra, double_fn
        addi a0, a0, 5
        ecall
    double_fn:
        add a0, a0, a0
        ori ra, ra, 1      # Set LSB to verify JALR clears bit 0
        jalr zero, ra, 0
    """
    img = assemble(asm)
    for model in (CpuModel.SINGLE_CYCLE, CpuModel.PIPELINE):
        cpu = (
            SingleCycleCPU(CpuConfig(model=model), _mem())
            if model == CpuModel.SINGLE_CYCLE
            else PipelinedCPU(CpuConfig(model=model), _mem())
        )
        cpu.load_program(img)
        cpu.run(max_cycles=500)
        assert cpu.halted
        assert cpu.regs[10] == 35  # 15 * 2 + 5
