"""Single Processing Element (PE) for systolic array MAC simulation."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(slots=True)
class ProcessingElement:
    row: int
    col: int
    weight: int = 0
    a_reg: int = 0
    b_reg: int = 0
    accum: int = 0
    active_cycles: int = 0
    mac_ops: int = 0

    def reset_accum(self) -> None:
        self.accum = 0
        self.a_reg = 0
        self.b_reg = 0

    def step_os(self, a_in: int | None, b_in: int | None) -> None:
        """Output-Stationary step: accumulate a_in * b_in if both operands are valid."""
        if a_in is not None and b_in is not None:
            self.a_reg = a_in
            self.b_reg = b_in
            self.accum += a_in * b_in
            self.active_cycles += 1
            self.mac_ops += 1
        else:
            self.a_reg = 0 if a_in is None else a_in
            self.b_reg = 0 if b_in is None else b_in
