"""Pipeline latches, forwarding unit, hazard detection, and branch predictors."""

from __future__ import annotations

from dataclasses import dataclass

from engine.isa.spec import DecodedInstruction


@dataclass(slots=True)
class IFIDLatch:
    valid: bool = False
    pc: int = 0
    raw_word: int = 0
    pred_taken: bool = False
    pred_target: int = 0


@dataclass(slots=True)
class IDEXLatch:
    valid: bool = False
    pc: int = 0
    decoded: DecodedInstruction | None = None
    rs1_val: int = 0
    rs2_val: int = 0
    pred_taken: bool = False
    pred_target: int = 0


@dataclass(slots=True)
class EXMEMLatch:
    valid: bool = False
    pc: int = 0
    decoded: DecodedInstruction | None = None
    alu_result: int = 0
    rs2_val: int = 0


@dataclass(slots=True)
class MEMWBLatch:
    valid: bool = False
    pc: int = 0
    decoded: DecodedInstruction | None = None
    write_val: int = 0


class BranchPredictor:
    """Base branch predictor interface."""

    def predict(self, pc: int) -> tuple[bool, int]:
        return False, pc + 4

    def update(self, pc: int, taken: bool, target: int) -> None:
        pass


class StaticNotTakenPredictor(BranchPredictor):
    """Always predicts not-taken (next PC = PC + 4)."""


class TwoBitBHTPredictor(BranchPredictor):
    """2-bit saturating counter Branch History Table + Branch Target Buffer."""

    def __init__(self, entries: int = 64) -> None:
        self._mask = entries - 1
        self._counters: list[int] = [1] * entries  # Weakly not-taken (0..3)
        self._targets: dict[int, int] = {}

    def predict(self, pc: int) -> tuple[bool, int]:
        idx = (pc >> 2) & self._mask
        taken = self._counters[idx] >= 2 and pc in self._targets
        return (True, self._targets[pc]) if taken else (False, pc + 4)

    def update(self, pc: int, taken: bool, target: int) -> None:
        idx = (pc >> 2) & self._mask
        if taken:
            self._targets[pc] = target
            self._counters[idx] = min(3, self._counters[idx] + 1)
        else:
            self._counters[idx] = max(0, self._counters[idx] - 1)


def resolve_forwarding(
    rs_idx: int,
    rs_val: int,
    ex_mem: EXMEMLatch,
    mem_wb: MEMWBLatch,
    enabled: bool,
) -> tuple[int, str | None]:
    """Resolve EX/MEM and MEM/WB bypass paths for a source operand."""
    if not enabled or rs_idx == 0:
        return rs_val, None
    if (
        ex_mem.valid
        and ex_mem.decoded is not None
        and ex_mem.decoded.writes_rd
        and ex_mem.decoded.rd == rs_idx
        and not ex_mem.decoded.is_load
    ):
        return ex_mem.alu_result, f"EX/MEM->EX(x{rs_idx})"
    if (
        mem_wb.valid
        and mem_wb.decoded is not None
        and mem_wb.decoded.writes_rd
        and mem_wb.decoded.rd == rs_idx
    ):
        return mem_wb.write_val, f"MEM/WB->EX(x{rs_idx})"
    return rs_val, None


def detect_id_hazard(
    id_instr: DecodedInstruction,
    id_ex: IDEXLatch,
    ex_mem: EXMEMLatch,
    forwarding: bool,
) -> str | None:
    """Return hazard kind ('load_use' or 'data') if ID must stall, else None."""

    def _conflicts(rd: int) -> bool:
        if rd == 0:
            return False
        return (id_instr.reads_rs1 and id_instr.rs1 == rd) or (
            id_instr.reads_rs2 and id_instr.rs2 == rd
        )

    if id_ex.valid and id_ex.decoded is not None and id_ex.decoded.writes_rd:
        if id_ex.decoded.is_load and _conflicts(id_ex.decoded.rd):
            return "load_use"
        if not forwarding and _conflicts(id_ex.decoded.rd):
            return "data"

    if (
        not forwarding
        and ex_mem.valid
        and ex_mem.decoded is not None
        and ex_mem.decoded.writes_rd
        and _conflicts(ex_mem.decoded.rd)
    ):
        return "data"

    return None
