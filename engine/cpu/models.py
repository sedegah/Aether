"""Processor execution models: Single-Cycle, Multi-Cycle, and 5-Stage Pipelined."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field

from engine.isa.assembler import ProgramImage
from engine.isa.decoder import decode, disassemble
from engine.isa.spec import DecodedInstruction, Mnemonic, s32, u32
from engine.memory.hierarchy import MemoryAccess, MemoryHierarchy
from shared.schemas import CpuConfig, CpuModel, CycleTraceEvent

from .alu import eval_alu, eval_branch
from .hazards import (
    EXMEMLatch,
    IDEXLatch,
    IFIDLatch,
    MEMWBLatch,
    StaticNotTakenPredictor,
    TwoBitBHTPredictor,
    detect_id_hazard,
    resolve_forwarding,
)
from .registers import RegisterFile


@dataclass(slots=True)
class CpuCounters:
    sim_cycles: int = 0
    retired_instructions: int = 0
    data_hazard_stalls: int = 0
    load_use_stalls: int = 0
    control_flushes: int = 0
    memory_stalls: int = 0
    branch_count: int = 0
    branch_mispredictions: int = 0
    alu_ops: int = 0
    mul_ops: int = 0
    mem_ops: int = 0
    instr_mix: dict[str, int] = field(default_factory=dict)

    def record_retired(self, instr: DecodedInstruction) -> None:
        self.retired_instructions += 1
        key = instr.mnemonic.value
        self.instr_mix[key] = self.instr_mix.get(key, 0) + 1
        if instr.is_muldiv:
            self.mul_ops += 1
        elif instr.is_load or instr.is_store:
            self.mem_ops += 1
        else:
            self.alu_ops += 1


def _load_extract(raw: int, mnem: Mnemonic) -> int:
    if mnem == Mnemonic.LB:
        v = raw & 0xFF
        return u32(v - 0x100 if (v & 0x80) else v)
    if mnem == Mnemonic.LBU:
        return raw & 0xFF
    if mnem == Mnemonic.LH:
        v = raw & 0xFFFF
        return u32(v - 0x10000 if (v & 0x8000) else v)
    if mnem == Mnemonic.LHU:
        return raw & 0xFFFF
    return u32(raw)


def _mem_width(mnem: Mnemonic) -> int:
    if mnem in (Mnemonic.LB, Mnemonic.LBU, Mnemonic.SB):
        return 1
    if mnem in (Mnemonic.LH, Mnemonic.LHU, Mnemonic.SH):
        return 2
    return 4


class BaseCPU(ABC):
    """Common interface for all AETHER processor models."""

    def __init__(self, config: CpuConfig, memory: MemoryHierarchy, capture_trace: bool = False) -> None:
        self.config = config
        self.memory = memory
        self.capture_trace = capture_trace
        self.regs = RegisterFile()
        self.pc = 0
        self.halted = False
        self.counters = CpuCounters()
        self.trace: list[CycleTraceEvent] = []

    def load_program(self, image: ProgramImage) -> None:
        raw_text = b"".join(u32(w).to_bytes(4, "little") for w in image.text_words)
        if raw_text:
            self.memory.ram.load_bytes(image.text_base, raw_text)
        if image.data_bytes:
            self.memory.ram.load_bytes(image.data_base, image.data_bytes)
        self.pc = image.entry_pc
        self.halted = False

    def _check_rv32m(self, instr: DecodedInstruction) -> None:
        if instr.is_muldiv and not self.config.enable_rv32m:
            raise RuntimeError(f"RV32M disabled but encountered {instr.mnemonic.value} at PC=0x{self.pc:08x}")

    @abstractmethod
    def step(self) -> CycleTraceEvent | None: ...

    def run(self, max_cycles: int = 500_000) -> CpuCounters:
        while not self.halted and self.counters.sim_cycles < max_cycles:
            self.step()
        return self.counters


class SingleCycleCPU(BaseCPU):
    """Executes one complete instruction per step (plus cache/DRAM stall cycles)."""

    def step(self) -> CycleTraceEvent | None:
        if self.halted:
            return None

        pc = self.pc
        if_res = self.memory.access(MemoryAccess(pc, 4, False, source="IF"))
        instr = decode(if_res.data)
        self._check_rv32m(instr)

        if instr.mnemonic in (Mnemonic.ECALL, Mnemonic.EBREAK):
            self.counters.sim_cycles += 1 + if_res.stall_cycles
            self.counters.memory_stalls += if_res.stall_cycles
            self.counters.record_retired(instr)
            self.halted = True
            ev = CycleTraceEvent(
                cycle=self.counters.sim_cycles,
                stages={"IF": pc, "ID": pc, "EX": pc, "MEM": pc, "WB": pc},
                disasm={"WB": disassemble(instr)},
            )
            if self.capture_trace:
                self.trace.append(ev)
            return ev

        rs1_val = self.regs.read(instr.rs1) if instr.reads_rs1 else 0
        rs2_val = self.regs.read(instr.rs2) if instr.reads_rs2 else 0
        alu_res = eval_alu(instr, pc, rs1_val, rs2_val)

        mem_stalls = if_res.stall_cycles
        wb_val = alu_res
        next_pc = u32(pc + 4)

        if instr.is_load:
            size = _mem_width(instr.mnemonic)
            mres = self.memory.access(MemoryAccess(alu_res, size, False, source="MEM"))  # type: ignore[arg-type]
            mem_stalls += mres.stall_cycles
            wb_val = _load_extract(mres.data, instr.mnemonic)
        elif instr.is_store:
            size = _mem_width(instr.mnemonic)
            mres = self.memory.access(
                MemoryAccess(alu_res, size, True, write_data=rs2_val, source="MEM")  # type: ignore[arg-type]
            )
            mem_stalls += mres.stall_cycles

        if instr.is_branch:
            self.counters.branch_count += 1
            if eval_branch(instr, rs1_val, rs2_val):
                next_pc = u32(pc + instr.imm)
        elif instr.mnemonic == Mnemonic.JAL:
            wb_val = u32(pc + 4)
            next_pc = u32(pc + instr.imm)
        elif instr.mnemonic == Mnemonic.JALR:
            wb_val = u32(pc + 4)
            next_pc = u32((s32(rs1_val) + instr.imm) & ~1)

        reg_write: tuple[int, int] | None = None
        if instr.writes_rd and instr.rd != 0:
            self.regs.write(instr.rd, wb_val)
            reg_write = (instr.rd, wb_val)

        self.pc = next_pc
        self.counters.sim_cycles += 1 + mem_stalls
        self.counters.memory_stalls += mem_stalls
        self.counters.record_retired(instr)

        ev = CycleTraceEvent(
            cycle=self.counters.sim_cycles,
            stages={"IF": pc, "ID": pc, "EX": pc, "MEM": pc, "WB": pc},
            disasm={"WB": disassemble(instr)},
            stalled=mem_stalls > 0,
            reg_write=reg_write,
        )
        if self.capture_trace:
            self.trace.append(ev)
        return ev


class MultiCycleCPU(BaseCPU):
    """Non-overlapped FSM processor: 3 cycles (branch/halt), 4 (ALU/store/jump), 5 (load)."""

    _STAGES = ("IF", "ID", "EX", "MEM", "WB")

    def __init__(self, config: CpuConfig, memory: MemoryHierarchy, capture_trace: bool = False) -> None:
        super().__init__(config, memory, capture_trace)
        self._phase = 0
        self._cur_pc = 0
        self._instr: DecodedInstruction | None = None
        self._rs1_val = 0
        self._rs2_val = 0
        self._alu_res = 0
        self._wb_val = 0
        self._next_pc = 0
        self._stall_rem = 0

    def step(self) -> CycleTraceEvent | None:
        if self.halted:
            return None

        self.counters.sim_cycles += 1
        if self._stall_rem > 0:
            self._stall_rem -= 1
            self.counters.memory_stalls += 1
            ev = CycleTraceEvent(
                cycle=self.counters.sim_cycles,
                stages={self._STAGES[self._phase]: self._cur_pc},
                stalled=True,
            )
            if self.capture_trace:
                self.trace.append(ev)
            return ev

        stage_name = self._STAGES[self._phase]
        reg_write: tuple[int, int] | None = None

        if self._phase == 0:  # IF
            self._cur_pc = self.pc
            res = self.memory.access(MemoryAccess(self._cur_pc, 4, False, source="IF"))
            self._instr = decode(res.data)
            self._check_rv32m(self._instr)
            self._stall_rem = res.stall_cycles
            self._phase = 1
        elif self._phase == 1:  # ID
            assert self._instr is not None
            self._rs1_val = self.regs.read(self._instr.rs1) if self._instr.reads_rs1 else 0
            self._rs2_val = self.regs.read(self._instr.rs2) if self._instr.reads_rs2 else 0
            self._phase = 2
        elif self._phase == 2:  # EX
            assert self._instr is not None
            instr = self._instr
            if instr.mnemonic in (Mnemonic.ECALL, Mnemonic.EBREAK):
                self.counters.record_retired(instr)
                self.halted = True
                self._phase = 0
            else:
                self._alu_res = eval_alu(instr, self._cur_pc, self._rs1_val, self._rs2_val)
                self._wb_val = self._alu_res
                self._next_pc = u32(self._cur_pc + 4)
                if instr.is_branch:
                    self.counters.branch_count += 1
                    if eval_branch(instr, self._rs1_val, self._rs2_val):
                        self._next_pc = u32(self._cur_pc + instr.imm)
                    self.pc = self._next_pc
                    self.counters.record_retired(instr)
                    self._phase = 0
                elif instr.mnemonic == Mnemonic.JAL:
                    self._wb_val = u32(self._cur_pc + 4)
                    self._next_pc = u32(self._cur_pc + instr.imm)
                    self._phase = 4  # WB
                elif instr.mnemonic == Mnemonic.JALR:
                    self._wb_val = u32(self._cur_pc + 4)
                    self._next_pc = u32((s32(self._rs1_val) + instr.imm) & ~1)
                    self._phase = 4  # WB
                elif instr.is_load or instr.is_store:
                    self._phase = 3  # MEM
                else:
                    self._phase = 4  # WB
        elif self._phase == 3:  # MEM
            assert self._instr is not None
            instr = self._instr
            size = _mem_width(instr.mnemonic)
            if instr.is_load:
                res = self.memory.access(MemoryAccess(self._alu_res, size, False, source="MEM"))  # type: ignore[arg-type]
                self._wb_val = _load_extract(res.data, instr.mnemonic)
                self._stall_rem = res.stall_cycles
                self._phase = 4
            else:
                res = self.memory.access(
                    MemoryAccess(self._alu_res, size, True, write_data=self._rs2_val, source="MEM")  # type: ignore[arg-type]
                )
                self._stall_rem = res.stall_cycles
                self.pc = self._next_pc
                self.counters.record_retired(instr)
                self._phase = 0
        elif self._phase == 4:  # WB
            assert self._instr is not None
            instr = self._instr
            if instr.writes_rd and instr.rd != 0:
                self.regs.write(instr.rd, self._wb_val)
                reg_write = (instr.rd, self._wb_val)
            self.pc = self._next_pc
            self.counters.record_retired(instr)
            self._phase = 0

        ev = CycleTraceEvent(
            cycle=self.counters.sim_cycles,
            stages={stage_name: self._cur_pc},
            disasm={stage_name: disassemble(self._instr)} if self._instr else {},
            stalled=self._stall_rem > 0,
            reg_write=reg_write,
        )
        if self.capture_trace:
            self.trace.append(ev)
        return ev


def _safe_disasm(word: int) -> str:
    try:
        return disassemble(word)
    except Exception:
        return f"0x{u32(word):08x}"


class PipelinedCPU(BaseCPU):
    """5-stage in-order RISC-V pipeline (IF -> ID -> EX -> MEM -> WB)."""

    def __init__(self, config: CpuConfig, memory: MemoryHierarchy, capture_trace: bool = False) -> None:
        super().__init__(config, memory, capture_trace)
        self.if_id = IFIDLatch()
        self.id_ex = IDEXLatch()
        self.ex_mem = EXMEMLatch()
        self.mem_wb = MEMWBLatch()
        self.predictor = (
            TwoBitBHTPredictor() if config.branch_predictor == "two_bit_bht" else StaticNotTakenPredictor()
        )
        self._mem_stall_rem = 0
        self._pending_mem_wb: MEMWBLatch | None = None
        self._if_stall_rem = 0
        self._pending_if_id: IFIDLatch | None = None
        self._pending_if_next_pc: int | None = None
        self._halt_draining = False

    def step(self) -> CycleTraceEvent | None:
        if self.halted:
            return None

        self.counters.sim_cycles += 1
        forwarding_events: list[str] = []
        reg_write: tuple[int, int] | None = None
        stalled = False
        flushed = False

        # Snapshot stage PCs for cycle visualization before advancing flip-flops
        stage_pcs: dict[str, int | None] = {
            "IF": self.pc if not self._halt_draining else None,
            "ID": self.if_id.pc if self.if_id.valid else None,
            "EX": self.id_ex.pc if self.id_ex.valid else None,
            "MEM": self.ex_mem.pc if self.ex_mem.valid else None,
            "WB": self.mem_wb.pc if self.mem_wb.valid else None,
        }
        stage_disasm: dict[str, str | None] = {
            "ID": _safe_disasm(self.if_id.raw_word) if self.if_id.valid else None,
            "EX": disassemble(self.id_ex.decoded) if (self.id_ex.valid and self.id_ex.decoded) else None,
            "MEM": disassemble(self.ex_mem.decoded) if (self.ex_mem.valid and self.ex_mem.decoded) else None,
            "WB": disassemble(self.mem_wb.decoded) if (self.mem_wb.valid and self.mem_wb.decoded) else None,
        }

        # 1. WB Stage (writes RegisterFile before ID reads on this clock cycle)
        if self.mem_wb.valid and self.mem_wb.decoded is not None:
            wb_instr = self.mem_wb.decoded
            if wb_instr.mnemonic in (Mnemonic.ECALL, Mnemonic.EBREAK):
                self.counters.record_retired(wb_instr)
                self.halted = True
                ev = CycleTraceEvent(
                    cycle=self.counters.sim_cycles,
                    stages=stage_pcs,
                    disasm=stage_disasm,
                )
                if self.capture_trace:
                    self.trace.append(ev)
                return ev
            if wb_instr.writes_rd and wb_instr.rd != 0:
                self.regs.write(wb_instr.rd, self.mem_wb.write_val)
                reg_write = (wb_instr.rd, self.mem_wb.write_val)
                # Preserve WB value for a frozen ID/EX consumer if MEM stalls this cycle
                if self.id_ex.valid and self.id_ex.decoded is not None:
                    if self.id_ex.decoded.reads_rs1 and self.id_ex.decoded.rs1 == wb_instr.rd:
                        self.id_ex.rs1_val = self.mem_wb.write_val
                    if self.id_ex.decoded.reads_rs2 and self.id_ex.decoded.rs2 == wb_instr.rd:
                        self.id_ex.rs2_val = self.mem_wb.write_val
            self.counters.record_retired(wb_instr)

        # If a previous MEM access is still stalling, count down before completing it
        if self._mem_stall_rem > 0:
            self._mem_stall_rem -= 1
            self.counters.memory_stalls += 1
            if self._mem_stall_rem > 0:
                self.mem_wb = MEMWBLatch(valid=False)
                ev = CycleTraceEvent(
                    cycle=self.counters.sim_cycles,
                    stages=stage_pcs,
                    disasm=stage_disasm,
                    stalled=True,
                    reg_write=reg_write,
                )
                if self.capture_trace:
                    self.trace.append(ev)
                return ev

        # 2. MEM Stage
        next_mem_wb = MEMWBLatch(valid=False)
        if self._pending_mem_wb is not None:
            next_mem_wb = self._pending_mem_wb
            self._pending_mem_wb = None
        elif self.ex_mem.valid and self.ex_mem.decoded is not None:
            mem_instr = self.ex_mem.decoded
            if mem_instr.is_load or mem_instr.is_store:
                size = _mem_width(mem_instr.mnemonic)
                if mem_instr.is_load:
                    mres = self.memory.access(
                        MemoryAccess(self.ex_mem.alu_result, size, False, source="MEM")  # type: ignore[arg-type]
                    )
                    wb_val = _load_extract(mres.data, mem_instr.mnemonic)
                else:
                    mres = self.memory.access(
                        MemoryAccess(
                            self.ex_mem.alu_result,
                            size,  # type: ignore[arg-type]
                            True,
                            write_data=self.ex_mem.rs2_val,
                            source="MEM",
                        )
                    )
                    wb_val = 0
                completed = MEMWBLatch(valid=True, pc=self.ex_mem.pc, decoded=mem_instr, write_val=wb_val)
                if mres.stall_cycles > 0:
                    self._mem_stall_rem = mres.stall_cycles
                    self._pending_mem_wb = completed
                    self.counters.memory_stalls += 1
                    self.mem_wb = MEMWBLatch(valid=False)
                    ev = CycleTraceEvent(
                        cycle=self.counters.sim_cycles,
                        stages=stage_pcs,
                        disasm=stage_disasm,
                        stalled=True,
                        reg_write=reg_write,
                    )
                    if self.capture_trace:
                        self.trace.append(ev)
                    return ev
                next_mem_wb = completed
            else:
                next_mem_wb = MEMWBLatch(
                    valid=True, pc=self.ex_mem.pc, decoded=mem_instr, write_val=self.ex_mem.alu_result
                )

        # 3. EX Stage
        next_ex_mem = EXMEMLatch(valid=False)
        redirect_pc: int | None = None
        if self.id_ex.valid and self.id_ex.decoded is not None:
            ex_instr = self.id_ex.decoded
            v1, fwd1 = resolve_forwarding(
                ex_instr.rs1, self.id_ex.rs1_val, self.ex_mem, self.mem_wb, self.config.forwarding
            )
            v2, fwd2 = resolve_forwarding(
                ex_instr.rs2, self.id_ex.rs2_val, self.ex_mem, self.mem_wb, self.config.forwarding
            )
            if fwd1:
                forwarding_events.append(fwd1)
            if fwd2:
                forwarding_events.append(fwd2)

            alu_out = eval_alu(ex_instr, self.id_ex.pc, v1, v2)
            ex_result = u32(self.id_ex.pc + 4) if ex_instr.mnemonic == Mnemonic.JALR else alu_out
            next_ex_mem = EXMEMLatch(
                valid=True, pc=self.id_ex.pc, decoded=ex_instr, alu_result=ex_result, rs2_val=v2
            )

            if ex_instr.is_branch:
                self.counters.branch_count += 1
                taken = eval_branch(ex_instr, v1, v2)
                target = u32(self.id_ex.pc + ex_instr.imm) if taken else u32(self.id_ex.pc + 4)
                self.predictor.update(self.id_ex.pc, taken, target)
                if taken != self.id_ex.pred_taken or (taken and target != self.id_ex.pred_target):
                    redirect_pc = target
                    self.counters.branch_mispredictions += 1
            elif ex_instr.mnemonic == Mnemonic.JAL:
                target = u32(self.id_ex.pc + ex_instr.imm)
                if not self.id_ex.pred_taken or target != self.id_ex.pred_target:
                    redirect_pc = target
            elif ex_instr.mnemonic == Mnemonic.JALR:
                target = u32((s32(v1) + ex_instr.imm) & ~1)
                if not self.id_ex.pred_taken or target != self.id_ex.pred_target:
                    redirect_pc = target

        if redirect_pc is not None:
            flushed = True
            self._halt_draining = False
            self._if_stall_rem = 0
            self._pending_if_id = None
            self._pending_if_next_pc = None
            flush_slots = (1 if self.if_id.valid else 0) + 1
            self.counters.control_flushes += flush_slots
            self.mem_wb = next_mem_wb
            self.ex_mem = next_ex_mem
            self.id_ex = IDEXLatch(valid=False)
            self.if_id = IFIDLatch(valid=False)
            self.pc = redirect_pc
            ev = CycleTraceEvent(
                cycle=self.counters.sim_cycles,
                stages=stage_pcs,
                disasm=stage_disasm,
                flushed=True,
                forwarding=forwarding_events,
                reg_write=reg_write,
            )
            if self.capture_trace:
                self.trace.append(ev)
            return ev

        # 4. ID Stage (with hazard detection against ID/EX and EX/MEM before latches shift)
        next_id_ex = IDEXLatch(valid=False)
        id_stalled = False
        if self.if_id.valid:
            id_instr = decode(self.if_id.raw_word)
            self._check_rv32m(id_instr)
            hazard = detect_id_hazard(id_instr, self.id_ex, self.ex_mem, self.config.forwarding)
            if hazard is not None:
                id_stalled = True
                stalled = True
                if hazard == "load_use":
                    self.counters.load_use_stalls += 1
                else:
                    self.counters.data_hazard_stalls += 1
            else:
                rs1_val = self.regs.read(id_instr.rs1) if id_instr.reads_rs1 else 0
                rs2_val = self.regs.read(id_instr.rs2) if id_instr.reads_rs2 else 0
                next_id_ex = IDEXLatch(
                    valid=True,
                    pc=self.if_id.pc,
                    decoded=id_instr,
                    rs1_val=rs1_val,
                    rs2_val=rs2_val,
                    pred_taken=self.if_id.pred_taken,
                    pred_target=self.if_id.pred_target,
                )
                if id_instr.mnemonic in (Mnemonic.ECALL, Mnemonic.EBREAK):
                    self._halt_draining = True

        # 5. IF Stage
        next_if_id = self.if_id if id_stalled else IFIDLatch(valid=False)
        if not id_stalled and not self._halt_draining:
            if self._if_stall_rem > 0:
                self._if_stall_rem -= 1
                self.counters.memory_stalls += 1
                stalled = True
                if self._if_stall_rem == 0 and self._pending_if_id is not None:
                    next_if_id = self._pending_if_id
                    if self._pending_if_next_pc is not None:
                        self.pc = self._pending_if_next_pc
                    self._pending_if_id = None
                    self._pending_if_next_pc = None
                    stalled = False
            else:
                fetch_pc = self.pc
                fres = self.memory.access(MemoryAccess(fetch_pc, 4, False, source="IF"))
                pred_taken, pred_target = self.predictor.predict(fetch_pc)
                fetched = IFIDLatch(
                    valid=True,
                    pc=fetch_pc,
                    raw_word=fres.data,
                    pred_taken=pred_taken,
                    pred_target=pred_target,
                )
                if fres.stall_cycles > 0:
                    self._if_stall_rem = fres.stall_cycles
                    self._pending_if_id = fetched
                    self._pending_if_next_pc = pred_target
                    self.counters.memory_stalls += 1
                    stalled = True
                else:
                    next_if_id = fetched
                    self.pc = pred_target

        # Commit all pipeline latches on the clock edge
        self.mem_wb = next_mem_wb
        self.ex_mem = next_ex_mem
        self.id_ex = next_id_ex
        self.if_id = next_if_id

        ev = CycleTraceEvent(
            cycle=self.counters.sim_cycles,
            stages=stage_pcs,
            disasm=stage_disasm,
            stalled=stalled,
            flushed=flushed,
            forwarding=forwarding_events,
            reg_write=reg_write,
        )
        if self.capture_trace:
            self.trace.append(ev)
        return ev


def create_cpu(config: CpuConfig, memory: MemoryHierarchy, capture_trace: bool = False) -> BaseCPU:
    if config.model == CpuModel.SINGLE_CYCLE:
        return SingleCycleCPU(config, memory, capture_trace=capture_trace)
    if config.model == CpuModel.MULTI_CYCLE:
        return MultiCycleCPU(config, memory, capture_trace=capture_trace)
    return PipelinedCPU(config, memory, capture_trace=capture_trace)
