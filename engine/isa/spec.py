"""RV32I + RV32M instruction formats, opcodes, mnemonics, and 32-bit helpers."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum, IntEnum

MASK32 = 0xFFFF_FFFF


def u32(val: int) -> int:
    """Wrap an integer into unsigned 32-bit space [0, 2^32 - 1]."""
    return val & MASK32


def s32(val: int) -> int:
    """Interpret the lower 32 bits of an integer as signed two's complement."""
    v = val & MASK32
    return v - 0x1_0000_0000 if (v & 0x8000_0000) else v


def sign_extend(val: int, bits: int) -> int:
    """Sign-extend a `bits`-wide unsigned value to Python int."""
    sign_bit = 1 << (bits - 1)
    mask = (1 << bits) - 1
    v = val & mask
    return (v ^ sign_bit) - sign_bit


class Opcode(IntEnum):
    OP_IMM = 0b0010011
    LUI = 0b0110111
    AUIPC = 0b0010111
    OP = 0b0110011
    JAL = 0b1101111
    JALR = 0b1100111
    BRANCH = 0b1100011
    LOAD = 0b0000011
    STORE = 0b0100011
    MISC_MEM = 0b0001111
    SYSTEM = 0b1110011


class InstrFormat(str, Enum):
    R = "R"
    I = "I"
    S = "S"
    B = "B"
    U = "U"
    J = "J"


class Mnemonic(str, Enum):
    # RV32I R-type
    ADD = "add"
    SUB = "sub"
    SLL = "sll"
    SLT = "slt"
    SLTU = "sltu"
    XOR = "xor"
    SRL = "srl"
    SRA = "sra"
    OR = "or"
    AND = "and"
    # RV32M R-type
    MUL = "mul"
    MULH = "mulh"
    MULHSU = "mulhsu"
    MULHU = "mulhu"
    DIV = "div"
    DIVU = "divu"
    REM = "rem"
    REMU = "remu"
    # RV32I I-type ALU
    ADDI = "addi"
    SLTI = "slti"
    SLTIU = "sltiu"
    XORI = "xori"
    ORI = "ori"
    ANDI = "andi"
    SLLI = "slli"
    SRLI = "srli"
    SRAI = "srai"
    # Loads
    LB = "lb"
    LH = "lh"
    LW = "lw"
    LBU = "lbu"
    LHU = "lhu"
    # Stores
    SB = "sb"
    SH = "sh"
    SW = "sw"
    # Branches
    BEQ = "beq"
    BNE = "bne"
    BLT = "blt"
    BGE = "bge"
    BLTU = "bltu"
    BGEU = "bgeu"
    # Jumps & Upper
    LUI = "lui"
    AUIPC = "auipc"
    JAL = "jal"
    JALR = "jalr"
    # System / Fence
    FENCE = "fence"
    ECALL = "ecall"
    EBREAK = "ebreak"


@dataclass(frozen=True, slots=True)
class DecodedInstruction:
    raw: int
    opcode: int
    fmt: InstrFormat
    mnemonic: Mnemonic
    rd: int = 0
    rs1: int = 0
    rs2: int = 0
    funct3: int = 0
    funct7: int = 0
    imm: int = 0

    @property
    def writes_rd(self) -> bool:
        return self.fmt not in (InstrFormat.S, InstrFormat.B) and self.mnemonic not in (
            Mnemonic.FENCE,
            Mnemonic.ECALL,
            Mnemonic.EBREAK,
        )

    @property
    def reads_rs1(self) -> bool:
        return self.fmt not in (InstrFormat.U, InstrFormat.J) and self.mnemonic not in (
            Mnemonic.FENCE,
            Mnemonic.ECALL,
            Mnemonic.EBREAK,
        )

    @property
    def reads_rs2(self) -> bool:
        return self.fmt in (InstrFormat.R, InstrFormat.S, InstrFormat.B)

    @property
    def is_load(self) -> bool:
        return self.opcode == Opcode.LOAD

    @property
    def is_store(self) -> bool:
        return self.opcode == Opcode.STORE

    @property
    def is_branch(self) -> bool:
        return self.opcode == Opcode.BRANCH

    @property
    def is_jump(self) -> bool:
        return self.opcode in (Opcode.JAL, Opcode.JALR)

    @property
    def is_muldiv(self) -> bool:
        return self.opcode == Opcode.OP and self.funct7 == 0b0000001
