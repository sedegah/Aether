"""RV32I + RV32M instruction encoder for all 6 RISC-V formats."""

from __future__ import annotations

from .spec import Mnemonic, Opcode, u32

_R_FIELDS: dict[Mnemonic, tuple[int, int]] = {
    Mnemonic.ADD: (0b000, 0b0000000),
    Mnemonic.SUB: (0b000, 0b0100000),
    Mnemonic.SLL: (0b001, 0b0000000),
    Mnemonic.SLT: (0b010, 0b0000000),
    Mnemonic.SLTU: (0b011, 0b0000000),
    Mnemonic.XOR: (0b100, 0b0000000),
    Mnemonic.SRL: (0b101, 0b0000000),
    Mnemonic.SRA: (0b101, 0b0100000),
    Mnemonic.OR: (0b110, 0b0000000),
    Mnemonic.AND: (0b111, 0b0000000),
    Mnemonic.MUL: (0b000, 0b0000001),
    Mnemonic.MULH: (0b001, 0b0000001),
    Mnemonic.MULHSU: (0b010, 0b0000001),
    Mnemonic.MULHU: (0b011, 0b0000001),
    Mnemonic.DIV: (0b100, 0b0000001),
    Mnemonic.DIVU: (0b101, 0b0000001),
    Mnemonic.REM: (0b110, 0b0000001),
    Mnemonic.REMU: (0b111, 0b0000001),
}

_I_ALU_FUNCT3: dict[Mnemonic, int] = {
    Mnemonic.ADDI: 0b000,
    Mnemonic.SLTI: 0b010,
    Mnemonic.SLTIU: 0b011,
    Mnemonic.XORI: 0b100,
    Mnemonic.ORI: 0b110,
    Mnemonic.ANDI: 0b111,
}

_LOAD_FUNCT3: dict[Mnemonic, int] = {
    Mnemonic.LB: 0b000,
    Mnemonic.LH: 0b001,
    Mnemonic.LW: 0b010,
    Mnemonic.LBU: 0b100,
    Mnemonic.LHU: 0b101,
}

_STORE_FUNCT3: dict[Mnemonic, int] = {
    Mnemonic.SB: 0b000,
    Mnemonic.SH: 0b001,
    Mnemonic.SW: 0b010,
}

_BRANCH_FUNCT3: dict[Mnemonic, int] = {
    Mnemonic.BEQ: 0b000,
    Mnemonic.BNE: 0b001,
    Mnemonic.BLT: 0b100,
    Mnemonic.BGE: 0b101,
    Mnemonic.BLTU: 0b110,
    Mnemonic.BGEU: 0b111,
}


def _pack_r(opcode: int, rd: int, funct3: int, rs1: int, rs2: int, funct7: int) -> int:
    return u32(
        ((funct7 & 0x7F) << 25)
        | ((rs2 & 0x1F) << 20)
        | ((rs1 & 0x1F) << 15)
        | ((funct3 & 0x7) << 12)
        | ((rd & 0x1F) << 7)
        | (opcode & 0x7F)
    )


def _pack_i(opcode: int, rd: int, funct3: int, rs1: int, imm: int) -> int:
    return u32(
        ((imm & 0xFFF) << 20)
        | ((rs1 & 0x1F) << 15)
        | ((funct3 & 0x7) << 12)
        | ((rd & 0x1F) << 7)
        | (opcode & 0x7F)
    )


def _pack_s(opcode: int, funct3: int, rs1: int, rs2: int, imm: int) -> int:
    im = imm & 0xFFF
    return u32(
        (((im >> 5) & 0x7F) << 25)
        | ((rs2 & 0x1F) << 20)
        | ((rs1 & 0x1F) << 15)
        | ((funct3 & 0x7) << 12)
        | ((im & 0x1F) << 7)
        | (opcode & 0x7F)
    )


def _pack_b(opcode: int, funct3: int, rs1: int, rs2: int, imm: int) -> int:
    im = imm & 0x1FFF
    return u32(
        (((im >> 12) & 0x1) << 31)
        | (((im >> 5) & 0x3F) << 25)
        | ((rs2 & 0x1F) << 20)
        | ((rs1 & 0x1F) << 15)
        | ((funct3 & 0x7) << 12)
        | (((im >> 1) & 0xF) << 8)
        | (((im >> 11) & 0x1) << 7)
        | (opcode & 0x7F)
    )


def _pack_u(opcode: int, rd: int, imm20: int) -> int:
    return u32(((imm20 & 0xFFFFF) << 12) | ((rd & 0x1F) << 7) | (opcode & 0x7F))


def _pack_j(opcode: int, rd: int, imm: int) -> int:
    im = imm & 0x1FFFFF
    return u32(
        (((im >> 20) & 0x1) << 31)
        | (((im >> 1) & 0x3FF) << 21)
        | (((im >> 11) & 0x1) << 20)
        | (((im >> 12) & 0xFF) << 12)
        | ((rd & 0x1F) << 7)
        | (opcode & 0x7F)
    )


def encode(mnemonic: Mnemonic, rd: int = 0, rs1: int = 0, rs2: int = 0, imm: int = 0) -> int:
    """Encode a mnemonic and operands into a 32-bit RISC-V instruction word."""
    if mnemonic in _R_FIELDS:
        f3, f7 = _R_FIELDS[mnemonic]
        return _pack_r(Opcode.OP, rd, f3, rs1, rs2, f7)
    if mnemonic in _I_ALU_FUNCT3:
        return _pack_i(Opcode.OP_IMM, rd, _I_ALU_FUNCT3[mnemonic], rs1, imm)
    if mnemonic == Mnemonic.SLLI:
        return _pack_r(Opcode.OP_IMM, rd, 0b001, rs1, imm & 0x1F, 0b0000000)
    if mnemonic == Mnemonic.SRLI:
        return _pack_r(Opcode.OP_IMM, rd, 0b101, rs1, imm & 0x1F, 0b0000000)
    if mnemonic == Mnemonic.SRAI:
        return _pack_r(Opcode.OP_IMM, rd, 0b101, rs1, imm & 0x1F, 0b0100000)
    if mnemonic in _LOAD_FUNCT3:
        return _pack_i(Opcode.LOAD, rd, _LOAD_FUNCT3[mnemonic], rs1, imm)
    if mnemonic == Mnemonic.JALR:
        return _pack_i(Opcode.JALR, rd, 0b000, rs1, imm)
    if mnemonic in _STORE_FUNCT3:
        return _pack_s(Opcode.STORE, _STORE_FUNCT3[mnemonic], rs1, rs2, imm)
    if mnemonic in _BRANCH_FUNCT3:
        return _pack_b(Opcode.BRANCH, _BRANCH_FUNCT3[mnemonic], rs1, rs2, imm)
    if mnemonic == Mnemonic.LUI:
        return _pack_u(Opcode.LUI, rd, imm)
    if mnemonic == Mnemonic.AUIPC:
        return _pack_u(Opcode.AUIPC, rd, imm)
    if mnemonic == Mnemonic.JAL:
        return _pack_j(Opcode.JAL, rd, imm)
    if mnemonic == Mnemonic.FENCE:
        return _pack_i(Opcode.MISC_MEM, 0, 0, 0, 0)
    if mnemonic == Mnemonic.ECALL:
        return _pack_i(Opcode.SYSTEM, 0, 0, 0, 0)
    if mnemonic == Mnemonic.EBREAK:
        return _pack_i(Opcode.SYSTEM, 0, 0, 0, 1)
    raise ValueError(f"Unsupported mnemonic: {mnemonic}")
