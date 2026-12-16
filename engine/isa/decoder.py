"""Bit-exact RV32I + RV32M instruction decoder and disassembler."""

from __future__ import annotations

from .spec import DecodedInstruction, InstrFormat, Mnemonic, Opcode, sign_extend, u32

_R_ALU: dict[tuple[int, int], Mnemonic] = {
    (0b000, 0b0000000): Mnemonic.ADD,
    (0b000, 0b0100000): Mnemonic.SUB,
    (0b001, 0b0000000): Mnemonic.SLL,
    (0b010, 0b0000000): Mnemonic.SLT,
    (0b011, 0b0000000): Mnemonic.SLTU,
    (0b100, 0b0000000): Mnemonic.XOR,
    (0b101, 0b0000000): Mnemonic.SRL,
    (0b101, 0b0100000): Mnemonic.SRA,
    (0b110, 0b0000000): Mnemonic.OR,
    (0b111, 0b0000000): Mnemonic.AND,
    # RV32M
    (0b000, 0b0000001): Mnemonic.MUL,
    (0b001, 0b0000001): Mnemonic.MULH,
    (0b010, 0b0000001): Mnemonic.MULHSU,
    (0b011, 0b0000001): Mnemonic.MULHU,
    (0b100, 0b0000001): Mnemonic.DIV,
    (0b101, 0b0000001): Mnemonic.DIVU,
    (0b110, 0b0000001): Mnemonic.REM,
    (0b111, 0b0000001): Mnemonic.REMU,
}

_I_ALU: dict[int, Mnemonic] = {
    0b000: Mnemonic.ADDI,
    0b010: Mnemonic.SLTI,
    0b011: Mnemonic.SLTIU,
    0b100: Mnemonic.XORI,
    0b110: Mnemonic.ORI,
    0b111: Mnemonic.ANDI,
}

_LOADS: dict[int, Mnemonic] = {
    0b000: Mnemonic.LB,
    0b001: Mnemonic.LH,
    0b010: Mnemonic.LW,
    0b100: Mnemonic.LBU,
    0b101: Mnemonic.LHU,
}

_STORES: dict[int, Mnemonic] = {
    0b000: Mnemonic.SB,
    0b001: Mnemonic.SH,
    0b010: Mnemonic.SW,
}

_BRANCHES: dict[int, Mnemonic] = {
    0b000: Mnemonic.BEQ,
    0b001: Mnemonic.BNE,
    0b100: Mnemonic.BLT,
    0b101: Mnemonic.BGE,
    0b110: Mnemonic.BLTU,
    0b111: Mnemonic.BGEU,
}


class IllegalInstructionError(ValueError):
    """Raised when a 32-bit word is not a valid RV32I/M instruction."""


def decode(word: int) -> DecodedInstruction:
    """Decode a 32-bit little-endian RISC-V instruction word."""
    w = u32(word)
    opcode = w & 0x7F
    rd = (w >> 7) & 0x1F
    funct3 = (w >> 12) & 0x7
    rs1 = (w >> 15) & 0x1F
    rs2 = (w >> 20) & 0x1F
    funct7 = (w >> 25) & 0x7F

    if opcode == Opcode.OP:
        mnem = _R_ALU.get((funct3, funct7))
        if mnem is None:
            raise IllegalInstructionError(f"Invalid R-type word 0x{w:08x}")
        return DecodedInstruction(w, opcode, InstrFormat.R, mnem, rd, rs1, rs2, funct3, funct7, 0)

    if opcode == Opcode.OP_IMM:
        if funct3 == 0b001:
            if funct7 != 0:
                raise IllegalInstructionError(f"Invalid SLLI word 0x{w:08x}")
            return DecodedInstruction(
                w, opcode, InstrFormat.I, Mnemonic.SLLI, rd, rs1, 0, funct3, funct7, rs2
            )
        if funct3 == 0b101:
            if funct7 == 0b0000000:
                mnem = Mnemonic.SRLI
            elif funct7 == 0b0100000:
                mnem = Mnemonic.SRAI
            else:
                raise IllegalInstructionError(f"Invalid shift-right immediate word 0x{w:08x}")
            return DecodedInstruction(w, opcode, InstrFormat.I, mnem, rd, rs1, 0, funct3, funct7, rs2)
        imm = sign_extend((w >> 20) & 0xFFF, 12)
        return DecodedInstruction(w, opcode, InstrFormat.I, _I_ALU[funct3], rd, rs1, 0, funct3, 0, imm)

    if opcode == Opcode.LOAD:
        mnem = _LOADS.get(funct3)
        if mnem is None:
            raise IllegalInstructionError(f"Invalid LOAD funct3={funct3} word 0x{w:08x}")
        imm = sign_extend((w >> 20) & 0xFFF, 12)
        return DecodedInstruction(w, opcode, InstrFormat.I, mnem, rd, rs1, 0, funct3, 0, imm)

    if opcode == Opcode.JALR:
        if funct3 != 0:
            raise IllegalInstructionError(f"Invalid JALR funct3={funct3} word 0x{w:08x}")
        imm = sign_extend((w >> 20) & 0xFFF, 12)
        return DecodedInstruction(w, opcode, InstrFormat.I, Mnemonic.JALR, rd, rs1, 0, funct3, 0, imm)

    if opcode == Opcode.STORE:
        mnem = _STORES.get(funct3)
        if mnem is None:
            raise IllegalInstructionError(f"Invalid STORE funct3={funct3} word 0x{w:08x}")
        imm_raw = (((w >> 25) & 0x7F) << 5) | ((w >> 7) & 0x1F)
        imm = sign_extend(imm_raw, 12)
        return DecodedInstruction(w, opcode, InstrFormat.S, mnem, 0, rs1, rs2, funct3, 0, imm)

    if opcode == Opcode.BRANCH:
        mnem = _BRANCHES.get(funct3)
        if mnem is None:
            raise IllegalInstructionError(f"Invalid BRANCH funct3={funct3} word 0x{w:08x}")
        imm_raw = (
            (((w >> 31) & 0x1) << 12)
            | (((w >> 7) & 0x1) << 11)
            | (((w >> 25) & 0x3F) << 5)
            | (((w >> 8) & 0xF) << 1)
        )
        imm = sign_extend(imm_raw, 13)
        return DecodedInstruction(w, opcode, InstrFormat.B, mnem, 0, rs1, rs2, funct3, 0, imm)

    if opcode in (Opcode.LUI, Opcode.AUIPC):
        mnem = Mnemonic.LUI if opcode == Opcode.LUI else Mnemonic.AUIPC
        imm = sign_extend((w >> 12) & 0xFFFFF, 20) << 12
        return DecodedInstruction(w, opcode, InstrFormat.U, mnem, rd, 0, 0, 0, 0, imm)

    if opcode == Opcode.JAL:
        imm_raw = (
            (((w >> 31) & 0x1) << 20)
            | (((w >> 12) & 0xFF) << 12)
            | (((w >> 20) & 0x1) << 11)
            | (((w >> 21) & 0x3FF) << 1)
        )
        imm = sign_extend(imm_raw, 21)
        return DecodedInstruction(w, opcode, InstrFormat.J, Mnemonic.JAL, rd, 0, 0, 0, 0, imm)

    if opcode == Opcode.MISC_MEM and funct3 == 0:
        return DecodedInstruction(w, opcode, InstrFormat.I, Mnemonic.FENCE, 0, 0, 0, 0, 0, 0)

    if opcode == Opcode.SYSTEM and funct3 == 0:
        imm12 = (w >> 20) & 0xFFF
        if imm12 == 0:
            return DecodedInstruction(w, opcode, InstrFormat.I, Mnemonic.ECALL)
        if imm12 == 1:
            return DecodedInstruction(w, opcode, InstrFormat.I, Mnemonic.EBREAK)

    raise IllegalInstructionError(f"Unsupported opcode 0b{opcode:07b} in word 0x{w:08x}")


def disassemble(instr: DecodedInstruction | int) -> str:
    """Format a decoded or raw instruction as readable RISC-V assembly."""
    d = decode(instr) if isinstance(instr, int) else instr
    m = d.mnemonic.value
    if d.mnemonic in (Mnemonic.ECALL, Mnemonic.EBREAK, Mnemonic.FENCE):
        return m
    if d.fmt == InstrFormat.R:
        return f"{m} x{d.rd}, x{d.rs1}, x{d.rs2}"
    if d.fmt == InstrFormat.I:
        if d.is_load or d.mnemonic == Mnemonic.JALR:
            return f"{m} x{d.rd}, {d.imm}(x{d.rs1})"
        return f"{m} x{d.rd}, x{d.rs1}, {d.imm}"
    if d.fmt == InstrFormat.S:
        return f"{m} x{d.rs2}, {d.imm}(x{d.rs1})"
    if d.fmt == InstrFormat.B:
        return f"{m} x{d.rs1}, x{d.rs2}, {d.imm}"
    if d.fmt == InstrFormat.U:
        return f"{m} x{d.rd}, 0x{(d.imm >> 12) & 0xFFFFF:x}"
    return f"{m} x{d.rd}, {d.imm}"
