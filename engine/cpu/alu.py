"""32-bit RV32I + RV32M Arithmetic Logic Unit and branch comparator."""

from __future__ import annotations

from engine.isa.spec import DecodedInstruction, Mnemonic, s32, u32


def _div_trunc(a: int, b: int) -> int:
    q = abs(a) // abs(b)
    return -q if (a < 0) ^ (b < 0) else q


def eval_alu(instr: DecodedInstruction, pc: int, rs1_val: int, rs2_val: int) -> int:
    """Compute the 32-bit unsigned ALU result for any RV32I/M instruction."""
    a = u32(rs1_val)
    b = u32(rs2_val)
    sa = s32(a)
    sb = s32(b)
    imm = instr.imm
    m = instr.mnemonic

    if m == Mnemonic.ADD:
        return u32(a + b)
    if m == Mnemonic.SUB:
        return u32(a - b)
    if m == Mnemonic.SLL:
        return u32(a << (b & 0x1F))
    if m == Mnemonic.SLT:
        return 1 if sa < sb else 0
    if m == Mnemonic.SLTU:
        return 1 if a < b else 0
    if m == Mnemonic.XOR:
        return u32(a ^ b)
    if m == Mnemonic.SRL:
        return u32(a >> (b & 0x1F))
    if m == Mnemonic.SRA:
        return u32(sa >> (b & 0x1F))
    if m == Mnemonic.OR:
        return u32(a | b)
    if m == Mnemonic.AND:
        return u32(a & b)

    # I-type ALU
    if m == Mnemonic.ADDI:
        return u32(a + imm)
    if m == Mnemonic.SLTI:
        return 1 if sa < imm else 0
    if m == Mnemonic.SLTIU:
        return 1 if a < u32(imm) else 0
    if m == Mnemonic.XORI:
        return u32(a ^ u32(imm))
    if m == Mnemonic.ORI:
        return u32(a | u32(imm))
    if m == Mnemonic.ANDI:
        return u32(a & u32(imm))
    if m == Mnemonic.SLLI:
        return u32(a << (imm & 0x1F))
    if m == Mnemonic.SRLI:
        return u32(a >> (imm & 0x1F))
    if m == Mnemonic.SRAI:
        return u32(sa >> (imm & 0x1F))

    # Effective address for loads/stores/jalr
    if instr.is_load or instr.is_store or m == Mnemonic.JALR:
        return u32(a + imm)

    # Upper immediates & JAL link
    if m == Mnemonic.LUI:
        return u32(imm)
    if m == Mnemonic.AUIPC:
        return u32(pc + imm)
    if m == Mnemonic.JAL:
        return u32(pc + 4)

    # RV32M
    if m == Mnemonic.MUL:
        return u32(sa * sb)
    if m == Mnemonic.MULH:
        return u32((sa * sb) >> 32)
    if m == Mnemonic.MULHSU:
        return u32((sa * b) >> 32)
    if m == Mnemonic.MULHU:
        return u32((a * b) >> 32)
    if m == Mnemonic.DIV:
        if sb == 0:
            return 0xFFFF_FFFF
        if sa == -0x8000_0000 and sb == -1:
            return u32(-0x8000_0000)
        return u32(_div_trunc(sa, sb))
    if m == Mnemonic.DIVU:
        return 0xFFFF_FFFF if b == 0 else u32(a // b)
    if m == Mnemonic.REM:
        if sb == 0:
            return a
        if sa == -0x8000_0000 and sb == -1:
            return 0
        return u32(sa - _div_trunc(sa, sb) * sb)
    if m == Mnemonic.REMU:
        return a if b == 0 else u32(a % b)

    return 0


def eval_branch(instr: DecodedInstruction, rs1_val: int, rs2_val: int) -> bool:
    """Evaluate a conditional branch instruction."""
    a = u32(rs1_val)
    b = u32(rs2_val)
    sa = s32(a)
    sb = s32(b)
    m = instr.mnemonic

    if m == Mnemonic.BEQ:
        return a == b
    if m == Mnemonic.BNE:
        return a != b
    if m == Mnemonic.BLT:
        return sa < sb
    if m == Mnemonic.BGE:
        return sa >= sb
    if m == Mnemonic.BLTU:
        return a < b
    if m == Mnemonic.BGEU:
        return a >= b
    return False
