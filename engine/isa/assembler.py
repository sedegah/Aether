"""Lightweight two-pass RV32I + RV32M assembler with labels, directives, and pseudo-ops."""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from .encoder import encode
from .spec import Mnemonic, u32

ABI_REGS: dict[str, int] = {
    "zero": 0,
    "ra": 1,
    "sp": 2,
    "gp": 3,
    "tp": 4,
    "t0": 5,
    "t1": 6,
    "t2": 7,
    "s0": 8,
    "fp": 8,
    "s1": 9,
    "a0": 10,
    "a1": 11,
    "a2": 12,
    "a3": 13,
    "a4": 14,
    "a5": 15,
    "a6": 16,
    "a7": 17,
    "s2": 18,
    "s3": 19,
    "s4": 20,
    "s5": 21,
    "s6": 22,
    "s7": 23,
    "s8": 24,
    "s9": 25,
    "s10": 26,
    "s11": 27,
    "t3": 28,
    "t4": 29,
    "t5": 30,
    "t6": 31,
}
for _i in range(32):
    ABI_REGS[f"x{_i}"] = _i


@dataclass(frozen=True, slots=True)
class ProgramImage:
    text_base: int
    text_words: tuple[int, ...]
    data_base: int
    data_bytes: bytes
    entry_pc: int
    symbols: dict[str, int] = field(default_factory=dict)


class AssemblyError(ValueError):
    """Raised on syntax or resolution errors during assembly."""


def _parse_reg(tok: str) -> int:
    key = tok.strip().lower()
    if key not in ABI_REGS:
        raise AssemblyError(f"Unknown register '{tok}'")
    return ABI_REGS[key]


def _parse_int(tok: str, labels: dict[str, int] | None = None, pc: int = 0) -> int:
    t = tok.strip()
    if t.startswith("%hi(") and t.endswith(")"):
        sym = t[4:-1].strip()
        val = _parse_int(sym, labels, pc)
        return ((val + 0x800) >> 12) & 0xFFFFF
    if t.startswith("%lo(") and t.endswith(")"):
        sym = t[4:-1].strip()
        val = _parse_int(sym, labels, pc)
        lo = val & 0xFFF
        return lo - 0x1000 if (lo & 0x800) else lo
    if labels is not None and t in labels:
        return labels[t]
    try:
        return int(t, 0)
    except ValueError as exc:
        raise AssemblyError(f"Cannot parse integer or symbol '{tok}'") from exc


def _parse_mem_operand(tok: str) -> tuple[str, int]:
    m = re.fullmatch(r"(.+)\(([^)]+)\)", tok.strip())
    if not m:
        raise AssemblyError(f"Invalid memory operand '{tok}', expected imm(reg)")
    return m.group(1).strip(), _parse_reg(m.group(2))


def _strip_comment(line: str) -> str:
    for marker in ("#", "//", ";"):
        idx = line.find(marker)
        if idx != -1:
            line = line[:idx]
    return line.strip()


def _expand_pseudo(op: str, args: list[str]) -> list[tuple[str, list[str]]]:
    if op == "nop":
        return [("addi", ["x0", "x0", "0"])]
    if op == "mv":
        return [("addi", [args[0], args[1], "0"])]
    if op == "not":
        return [("xori", [args[0], args[1], "-1"])]
    if op == "neg":
        return [("sub", [args[0], "x0", args[1]])]
    if op == "seqz":
        return [("sltiu", [args[0], args[1], "1"])]
    if op == "snez":
        return [("sltu", [args[0], "x0", args[1]])]
    if op == "j":
        return [("jal", ["x0", args[0]])]
    if op == "jr":
        return [("jalr", ["x0", args[0], "0"])]
    if op == "ret":
        return [("jalr", ["x0", "x1", "0"])]
    if op == "beqz":
        return [("beq", [args[0], "x0", args[1]])]
    if op == "bnez":
        return [("bne", [args[0], "x0", args[1]])]
    if op == "blez":
        return [("bge", ["x0", args[0], args[1]])]
    if op == "bgez":
        return [("bge", [args[0], "x0", args[1]])]
    if op == "bltz":
        return [("blt", [args[0], "x0", args[1]])]
    if op == "bgtz":
        return [("blt", ["x0", args[0], args[1]])]
    if op == "bgt":
        return [("blt", [args[1], args[0], args[2]])]
    if op == "ble":
        return [("bge", [args[1], args[0], args[2]])]
    if op == "bgtu":
        return [("bltu", [args[1], args[0], args[2]])]
    if op == "bleu":
        return [("bgeu", [args[1], args[0], args[2]])]
    if op == "li":
        rd = args[0]
        try:
            val = int(args[1], 0)
        except ValueError:
            return [
                ("lui", [rd, f"%hi({args[1]})"]),
                ("addi", [rd, rd, f"%lo({args[1]})"]),
            ]
        val32 = u32(val)
        signed = val32 - 0x1_0000_0000 if (val32 & 0x8000_0000) else val32
        if -2048 <= signed <= 2047:
            return [("addi", [rd, "x0", str(signed)])]
        hi = ((val32 + 0x800) >> 12) & 0xFFFFF
        lo = val32 & 0xFFF
        lo_signed = lo - 0x1000 if (lo & 0x800) else lo
        if lo_signed == 0:
            return [("lui", [rd, hex(hi)])]
        return [("lui", [rd, hex(hi)]), ("addi", [rd, rd, str(lo_signed)])]
    if op == "la":
        return [
            ("lui", [args[0], f"%hi({args[1]})"]),
            ("addi", [args[0], args[0], f"%lo({args[1]})"]),
        ]
    return [(op, args)]


def assemble(source: str, text_base: int = 0x0000_0000, data_base: int = 0x0001_0000) -> ProgramImage:
    """Assemble RV32I/M source code into machine words and static data bytes."""
    section = "text"
    text_pc = text_base
    data_pc = data_base
    labels: dict[str, int] = {}
    text_items: list[tuple[int, str, list[str]]] = []
    data_buf = bytearray()

    for raw_line in source.splitlines():
        line = _strip_comment(raw_line)
        if not line:
            continue

        while ":" in line:
            head, rest = line.split(":", 1)
            lbl = head.strip()
            if not re.fullmatch(r"[A-Za-z_.$][\w.$]*", lbl):
                break
            labels[lbl] = text_pc if section == "text" else data_pc
            line = rest.strip()
            if not line:
                break
        if not line:
            continue

        if line.startswith("."):
            parts = line.split(None, 1)
            directive = parts[0].lower()
            rest_d = parts[1].strip() if len(parts) > 1 else ""
            if directive == ".text":
                section = "text"
            elif directive == ".data":
                section = "data"
            elif directive == ".word" and section == "data":
                for item in rest_d.split(","):
                    val = int(item.strip(), 0)
                    data_buf.extend(u32(val).to_bytes(4, "little"))
                    data_pc += 4
            elif directive == ".byte" and section == "data":
                for item in rest_d.split(","):
                    val = int(item.strip(), 0) & 0xFF
                    data_buf.append(val)
                    data_pc += 1
            elif directive in (".globl", ".global", ".align"):
                if directive == ".align" and section == "data":
                    align = 1 << int(rest_d, 0)
                    while len(data_buf) % align != 0:
                        data_buf.append(0)
                        data_pc += 1
            else:
                raise AssemblyError(f"Unsupported directive '{directive}' in section .{section}")
            continue

        parts = line.split(None, 1)
        op = parts[0].lower()
        args = [a.strip() for a in parts[1].split(",")] if len(parts) > 1 else []
        for expanded_op, expanded_args in _expand_pseudo(op, args):
            text_items.append((text_pc, expanded_op, expanded_args))
            text_pc += 4

    words: list[int] = []
    for pc, op, args in text_items:
        words.append(_encode_stmt(pc, op, args, labels))

    return ProgramImage(
        text_base=text_base,
        text_words=tuple(words),
        data_base=data_base,
        data_bytes=bytes(data_buf),
        entry_pc=labels.get("_start", text_base),
        symbols=labels,
    )


def _encode_stmt(pc: int, op: str, args: list[str], labels: dict[str, int]) -> int:
    try:
        mnem = Mnemonic(op)
    except ValueError as exc:
        raise AssemblyError(f"Unknown instruction '{op}'") from exc

    if mnem in (Mnemonic.ECALL, Mnemonic.EBREAK, Mnemonic.FENCE):
        return encode(mnem)
    if mnem in (
        Mnemonic.ADD,
        Mnemonic.SUB,
        Mnemonic.SLL,
        Mnemonic.SLT,
        Mnemonic.SLTU,
        Mnemonic.XOR,
        Mnemonic.SRL,
        Mnemonic.SRA,
        Mnemonic.OR,
        Mnemonic.AND,
        Mnemonic.MUL,
        Mnemonic.MULH,
        Mnemonic.MULHSU,
        Mnemonic.MULHU,
        Mnemonic.DIV,
        Mnemonic.DIVU,
        Mnemonic.REM,
        Mnemonic.REMU,
    ):
        return encode(mnem, rd=_parse_reg(args[0]), rs1=_parse_reg(args[1]), rs2=_parse_reg(args[2]))
    if mnem in (
        Mnemonic.ADDI,
        Mnemonic.SLTI,
        Mnemonic.SLTIU,
        Mnemonic.XORI,
        Mnemonic.ORI,
        Mnemonic.ANDI,
        Mnemonic.SLLI,
        Mnemonic.SRLI,
        Mnemonic.SRAI,
    ):
        return encode(
            mnem, rd=_parse_reg(args[0]), rs1=_parse_reg(args[1]), imm=_parse_int(args[2], labels, pc)
        )
    if mnem in (Mnemonic.LB, Mnemonic.LH, Mnemonic.LW, Mnemonic.LBU, Mnemonic.LHU):
        off_s, rs1 = _parse_mem_operand(args[1])
        return encode(mnem, rd=_parse_reg(args[0]), rs1=rs1, imm=_parse_int(off_s, labels, pc))
    if mnem == Mnemonic.JALR:
        if len(args) == 2:
            off_s, rs1 = _parse_mem_operand(args[1])
            return encode(mnem, rd=_parse_reg(args[0]), rs1=rs1, imm=_parse_int(off_s, labels, pc))
        return encode(
            mnem, rd=_parse_reg(args[0]), rs1=_parse_reg(args[1]), imm=_parse_int(args[2], labels, pc)
        )
    if mnem in (Mnemonic.SB, Mnemonic.SH, Mnemonic.SW):
        off_s, rs1 = _parse_mem_operand(args[1])
        return encode(mnem, rs1=rs1, rs2=_parse_reg(args[0]), imm=_parse_int(off_s, labels, pc))
    if mnem in (
        Mnemonic.BEQ,
        Mnemonic.BNE,
        Mnemonic.BLT,
        Mnemonic.BGE,
        Mnemonic.BLTU,
        Mnemonic.BGEU,
    ):
        target = args[2]
        offset = labels[target] - pc if target in labels else _parse_int(target, labels, pc)
        return encode(mnem, rs1=_parse_reg(args[0]), rs2=_parse_reg(args[1]), imm=offset)
    if mnem in (Mnemonic.LUI, Mnemonic.AUIPC):
        return encode(mnem, rd=_parse_reg(args[0]), imm=_parse_int(args[1], labels, pc))
    if mnem == Mnemonic.JAL:
        if len(args) == 1:
            rd, target = 1, args[0]
        else:
            rd, target = _parse_reg(args[0]), args[1]
        offset = labels[target] - pc if target in labels else _parse_int(target, labels, pc)
        return encode(mnem, rd=rd, imm=offset)
    raise AssemblyError(f"Unhandled mnemonic '{op}'")
