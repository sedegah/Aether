"""Unit tests for RV32I/M ISA encoding, decoding, assembler, and ELF32 loader."""

import struct

import pytest

from engine.isa import Mnemonic, assemble, decode, disassemble, encode, parse_elf32, sign_extend


def test_sign_extension() -> None:
    assert sign_extend(0xFFF, 12) == -1
    assert sign_extend(0x800, 12) == -2048
    assert sign_extend(0x7FF, 12) == 2047


@pytest.mark.parametrize(
    ("mnem", "kwargs"),
    [
        (Mnemonic.ADD, {"rd": 3, "rs1": 1, "rs2": 2}),
        (Mnemonic.SUB, {"rd": 5, "rs1": 6, "rs2": 7}),
        (Mnemonic.MUL, {"rd": 10, "rs1": 11, "rs2": 12}),
        (Mnemonic.ADDI, {"rd": 1, "rs1": 0, "imm": -42}),
        (Mnemonic.SRAI, {"rd": 4, "rs1": 5, "imm": 17}),
        (Mnemonic.LW, {"rd": 8, "rs1": 2, "imm": -16}),
        (Mnemonic.SW, {"rs1": 2, "rs2": 8, "imm": 12}),
        (Mnemonic.BEQ, {"rs1": 1, "rs2": 2, "imm": -8}),
        (Mnemonic.LUI, {"rd": 10, "imm": 0x12345}),
        (Mnemonic.JAL, {"rd": 1, "imm": -12}),
    ],
)
def test_encode_decode_roundtrip(mnem: Mnemonic, kwargs: dict[str, int]) -> None:
    word = encode(mnem, **kwargs)
    dec = decode(word)
    assert dec.mnemonic == mnem
    assert disassemble(dec).startswith(mnem.value)


def test_assembler_labels_and_data() -> None:
    src = """
    .data
    arr: .word 10, 20, 30
    .text
    _start:
        la s0, arr
        lw t0, 0(s0)
        lw t1, 4(s0)
        add a0, t0, t1
        ecall
    """
    img = assemble(src)
    assert "arr" in img.symbols
    assert len(img.data_bytes) == 12
    assert len(img.text_words) >= 6


def test_elf32_riscv_parser() -> None:
    # Build minimal valid ELF32 little-endian EM_RISCV (0xF3) with 1 PT_LOAD segment
    code = b"\x13\x05\xa0\x00"  # addi a0, x0, 10
    phoff = 52
    ehdr = struct.pack(
        "<16sHHIIIIIHHHHHH",
        b"\x7fELF\x01\x01\x01" + b"\x00" * 9,
        2,  # ET_EXEC
        0xF3,  # EM_RISCV
        1,
        0x1000,  # e_entry
        phoff,
        0,
        0,
        52,
        32,
        1,
        0,
        0,
        0,
    )
    phdr = struct.pack("<IIIIIIII", 1, 84, 0x1000, 0x1000, len(code), 16, 5, 4)
    elf = parse_elf32(ehdr + phdr + code)
    assert elf.entry_pc == 0x1000
    assert len(elf.segments) == 1
    assert elf.segments[0].data[:4] == code
    assert elf.segments[0].memsz == 16
