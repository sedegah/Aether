"""32x32-bit RISC-V register file with hardwired x0=0 and access telemetry."""

from __future__ import annotations

from engine.isa.spec import u32


class RegisterFile:
    """32 general-purpose 32-bit integer registers."""

    def __init__(self) -> None:
        self._regs: list[int] = [0] * 32
        self.reads = 0
        self.writes = 0

    def read(self, idx: int) -> int:
        if not 0 <= idx < 32:
            raise ValueError(f"Register index out of range: {idx}")
        self.reads += 1
        return 0 if idx == 0 else self._regs[idx]

    def write(self, idx: int, value: int) -> None:
        if not 0 <= idx < 32:
            raise ValueError(f"Register index out of range: {idx}")
        if idx == 0:
            return
        self.writes += 1
        self._regs[idx] = u32(value)

    def snapshot(self) -> list[int]:
        return list(self._regs)

    def __getitem__(self, idx: int) -> int:
        return 0 if idx == 0 else self._regs[idx]

    def __setitem__(self, idx: int, value: int) -> None:
        self.write(idx, value)
