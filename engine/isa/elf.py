"""Zero-dependency pure-Python ELF32 little-endian RISC-V loader."""

from __future__ import annotations

import struct
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class ElfSegment:
    vaddr: int
    data: bytes
    memsz: int


@dataclass(frozen=True, slots=True)
class ElfImage:
    entry_pc: int
    segments: tuple[ElfSegment, ...]


class ElfFormatError(ValueError):
    """Raised when a binary is not a valid 32-bit little-endian RISC-V ELF."""


def parse_elf32(raw: bytes) -> ElfImage:
    """Parse ELF32 header and PT_LOAD program headers into loadable memory segments."""
    if len(raw) < 52 or raw[:4] != b"\x7fELF":
        raise ElfFormatError("Not an ELF binary")
    ei_class, ei_data = raw[4], raw[5]
    if ei_class != 1 or ei_data != 1:
        raise ElfFormatError("Expected ELF32 little-endian binary")

    e_machine, _e_version, e_entry, e_phoff, _e_shoff, _e_flags, _ehsize, e_phentsize, e_phnum = (
        struct.unpack_from("<HIIIIIHHH", raw, 18)
    )
    if e_machine != 0xF3:  # EM_RISCV
        raise ElfFormatError(f"Expected EM_RISCV (0xF3), got 0x{e_machine:x}")

    segments: list[ElfSegment] = []
    for i in range(e_phnum):
        off = e_phoff + i * e_phentsize
        p_type, p_offset, p_vaddr, _p_paddr, p_filesz, p_memsz = struct.unpack_from("<IIIIII", raw, off)
        if p_type == 1:  # PT_LOAD
            seg_bytes = raw[p_offset : p_offset + p_filesz]
            if p_memsz > len(seg_bytes):
                seg_bytes = seg_bytes + b"\x00" * (p_memsz - len(seg_bytes))
            segments.append(ElfSegment(vaddr=p_vaddr, data=seg_bytes, memsz=p_memsz))

    return ElfImage(entry_pc=e_entry, segments=tuple(segments))
