"""Interactive step-by-step CPU session manager for Live Processor Execution."""

from __future__ import annotations

import uuid
from dataclasses import dataclass

from pydantic import BaseModel, Field

from engine.cpu.models import BaseCPU, create_cpu
from engine.isa.assembler import assemble
from engine.memory.hierarchy import MemoryHierarchy
from shared.schemas import CacheStats, CpuConfig, CycleTraceEvent, MemoryConfig


class SessionCreateRequest(BaseModel):
    assembly: str
    cpu: CpuConfig = Field(default_factory=CpuConfig)
    memory: MemoryConfig = Field(default_factory=MemoryConfig)


class SessionStepRequest(BaseModel):
    cycles: int = Field(default=1, ge=1, le=500)


class SessionStateResponse(BaseModel):
    session_id: str
    pc: int
    halted: bool
    sim_cycles: int
    retired_instructions: int
    registers: list[int]
    last_event: CycleTraceEvent | None = None
    recent_events: list[CycleTraceEvent] = Field(default_factory=list)
    caches: list[CacheStats] = Field(default_factory=list)
    data_hazard_stalls: int = 0
    load_use_stalls: int = 0
    control_flushes: int = 0
    memory_stalls: int = 0


@dataclass(slots=True)
class LiveSession:
    session_id: str
    cpu: BaseCPU
    memory: MemoryHierarchy


class SessionManager:
    def __init__(self) -> None:
        self._sessions: dict[str, LiveSession] = {}

    def create(self, req: SessionCreateRequest) -> SessionStateResponse:
        sid = str(uuid.uuid4())[:8]
        memory = MemoryHierarchy(req.memory)
        cpu = create_cpu(req.cpu, memory, capture_trace=True)
        image = assemble(req.assembly)
        cpu.load_program(image)
        sess = LiveSession(session_id=sid, cpu=cpu, memory=memory)
        self._sessions[sid] = sess
        return self._snapshot(sess, None)

    def step(self, sid: str, cycles: int = 1) -> SessionStateResponse:
        sess = self._sessions.get(sid)
        if sess is None:
            raise KeyError(sid)
        last_ev: CycleTraceEvent | None = None
        for _ in range(cycles):
            if sess.cpu.halted:
                break
            ev = sess.cpu.step()
            if ev is not None:
                last_ev = ev
        return self._snapshot(sess, last_ev)

    def get(self, sid: str) -> SessionStateResponse:
        sess = self._sessions.get(sid)
        if sess is None:
            raise KeyError(sid)
        last_ev = sess.cpu.trace[-1] if sess.cpu.trace else None
        return self._snapshot(sess, last_ev)

    @staticmethod
    def _snapshot(sess: LiveSession, last_ev: CycleTraceEvent | None) -> SessionStateResponse:
        c = sess.cpu.counters
        return SessionStateResponse(
            session_id=sess.session_id,
            pc=sess.cpu.pc,
            halted=sess.cpu.halted,
            sim_cycles=c.sim_cycles,
            retired_instructions=c.retired_instructions,
            registers=sess.cpu.regs.snapshot(),
            last_event=last_ev,
            recent_events=sess.cpu.trace[-25:],
            caches=sess.memory.cache_stats(),
            data_hazard_stalls=c.data_hazard_stalls,
            load_use_stalls=c.load_use_stalls,
            control_flushes=c.control_flushes,
            memory_stalls=c.memory_stalls,
        )


session_manager = SessionManager()
