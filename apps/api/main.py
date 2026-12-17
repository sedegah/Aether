"""FastAPI entry point for AETHER Research Studio."""

from __future__ import annotations

import csv
import io
import json
from collections.abc import AsyncGenerator, Iterator
from contextlib import asynccontextmanager

import numpy as np
from fastapi import Depends, FastAPI, HTTPException, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field
from sqlalchemy import desc, select
from sqlalchemy.orm import Session

from engine.accelerator.systolic import SystolicArray
from engine.experiments.dse import compute_pareto_ids, run_dse, stream_dse
from engine.experiments.runner import run_experiment, run_sweep
from shared.schemas import (
    AcceleratorConfig,
    AcceleratorMetrics,
    CpuModel,
    DseRequest,
    DseResponse,
    ExperimentConfig,
    ExperimentResult,
    WorkloadConfig,
)

from .db import ExperimentRow, get_db, init_db
from .sessions import (
    SessionCreateRequest,
    SessionStateResponse,
    SessionStepRequest,
    session_manager,
)


@asynccontextmanager
async def lifespan(_app: FastAPI) -> AsyncGenerator[None, None]:
    init_db()
    yield


app = FastAPI(
    title="AETHER Research Studio API",
    version="0.1.0",
    description="Computer architecture simulation, profiling, and systolic accelerator API.",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class SweepRequest(BaseModel):
    configs: list[ExperimentConfig] = Field(min_length=1, max_length=24)


class AcceleratorTraceRequest(BaseModel):
    accelerator: AcceleratorConfig = Field(default_factory=lambda: AcceleratorConfig(enabled=True))
    m: int = Field(default=4, ge=2, le=16)
    k: int = Field(default=4, ge=2, le=16)
    n: int = Field(default=4, ge=2, le=16)
    seed: int = 42


class AcceleratorTraceResponse(BaseModel):
    metrics: AcceleratorMetrics
    snapshots: list[list[list[int]]]


def _persist_result(db: Session, result: ExperimentResult) -> None:
    row = ExperimentRow(
        id=result.id,
        name=result.config.name,
        manifest_hash=result.manifest_hash,
        created_at=result.created_at,
        config_json=result.config.model_dump_json(),
        result_json=result.model_dump_json(),
    )
    db.add(row)
    db.commit()


@app.get("/api/v1/health")
def health() -> dict[str, str]:
    return {"status": "ok", "service": "aether-api", "version": "0.1.0"}


@app.post("/api/v1/experiments", response_model=ExperimentResult)
def create_experiment(config: ExperimentConfig, db: Session = Depends(get_db)) -> ExperimentResult:
    result = run_experiment(config)
    _persist_result(db, result)
    return result


@app.post("/api/v1/experiments/sweep", response_model=list[ExperimentResult])
def create_sweep(req: SweepRequest, db: Session = Depends(get_db)) -> list[ExperimentResult]:
    results = run_sweep(req.configs)
    for res in results:
        _persist_result(db, res)
    return results


@app.get("/api/v1/experiments", response_model=list[ExperimentResult])
def list_experiments(limit: int = 50, db: Session = Depends(get_db)) -> list[ExperimentResult]:
    stmt = select(ExperimentRow).order_by(desc(ExperimentRow.created_at)).limit(limit)
    rows = db.scalars(stmt).all()
    return [ExperimentResult.model_validate_json(r.result_json) for r in rows]


@app.get("/api/v1/experiments/{exp_id}", response_model=ExperimentResult)
def get_experiment(exp_id: str, db: Session = Depends(get_db)) -> ExperimentResult:
    row = db.get(ExperimentRow, exp_id)
    if row is None:
        raise HTTPException(status_code=404, detail=f"Experiment '{exp_id}' not found")
    return ExperimentResult.model_validate_json(row.result_json)


@app.delete("/api/v1/experiments/{exp_id}")
def delete_experiment(exp_id: str, db: Session = Depends(get_db)) -> dict[str, str]:
    row = db.get(ExperimentRow, exp_id)
    if row is None:
        raise HTTPException(status_code=404, detail=f"Experiment '{exp_id}' not found")
    db.delete(row)
    db.commit()
    return {"deleted": exp_id}


@app.get("/api/v1/experiments/{exp_id}/export")
def export_experiment(exp_id: str, fmt: str = "json", db: Session = Depends(get_db)) -> Response:
    row = db.get(ExperimentRow, exp_id)
    if row is None:
        raise HTTPException(status_code=404, detail=f"Experiment '{exp_id}' not found")
    res = ExperimentResult.model_validate_json(row.result_json)
    if fmt == "csv":
        buf = io.StringIO()
        writer = csv.writer(buf)
        writer.writerow(
            [
                "id",
                "name",
                "manifest_hash",
                "cpu_model",
                "workload",
                "precision",
                "sim_cycles",
                "sim_time_ns",
                "retired_instructions",
                "cpi",
                "ipc",
                "amat_cycles",
                "dram_bytes_moved",
                "estimated_energy_pj",
                "energy_class",
                "host_wall_time_ms",
            ]
        )
        writer.writerow(
            [
                res.id,
                res.config.name,
                res.manifest_hash,
                res.config.cpu.model.value,
                res.config.workload.kind.value,
                res.config.workload.precision.value,
                res.simulated.sim_cycles,
                res.simulated.sim_time_ns,
                res.simulated.retired_instructions,
                res.simulated.cpi,
                res.simulated.ipc,
                res.simulated.amat_cycles,
                res.simulated.dram_bytes_moved,
                res.energy.total_pj,
                res.energy.measurement_class,
                res.host.host_wall_time_ms,
            ]
        )
        return Response(
            content=buf.getvalue(),
            media_type="text/csv",
            headers={"Content-Disposition": f"attachment; filename=aether-{res.id}.csv"},
        )
    if fmt == "markdown":
        md = (
            f"# AETHER Experiment Report — {res.config.name} (`{res.id}`)\n\n"
            f"- **Manifest Hash:** `{res.manifest_hash}`\n"
            f"- **Fidelity Level:** `{res.reproducibility.fidelity_level.value}`\n"
            f"- **Engine Version / Commit:** `{res.reproducibility.engine_version}` / `{res.reproducibility.git_commit}`\n\n"
            f"## Simulated Architectural Metrics\n"
            f"- Simulated Cycles: **{res.simulated.sim_cycles:,}** (`{res.simulated.sim_time_ns}` ns @ {res.config.cpu.clock_mhz} MHz)\n"
            f"- Retired Instructions: **{res.simulated.retired_instructions:,}**\n"
            f"- CPI / IPC: **{res.simulated.cpi:.3f}** / **{res.simulated.ipc:.3f}**\n"
            f"- Stalls (Load-Use / Data / Memory / Flushes): "
            f"{res.simulated.load_use_stalls} / {res.simulated.data_hazard_stalls} / "
            f"{res.simulated.memory_stalls} / {res.simulated.control_flushes}\n"
            f"- AMAT: **{res.simulated.amat_cycles:.3f} cycles** | DRAM Traffic: **{res.simulated.dram_bytes_moved:,} B**\n\n"
            f"## Analytical Energy Estimate (`{res.energy.measurement_class}`)\n"
            f"- Profile: `{res.energy.profile_name}`\n"
            f"- Total: **{res.energy.total_pj:,.2f} pJ** (Compute: {res.energy.compute_pj:.2f}, "
            f"Memory: {res.energy.memory_pj:.2f}, Comm: {res.energy.communication_pj:.2f}, Static: {res.energy.static_pj:.2f})\n\n"
            f"## Assumptions & Validation References\n"
            + "\n".join(f"- {a}" for a in res.reproducibility.assumptions)
            + "\n"
        )
        return Response(
            content=md,
            media_type="text/markdown",
            headers={"Content-Disposition": f"attachment; filename=aether-{res.id}-report.md"},
        )
    return Response(
        content=res.model_dump_json(indent=2),
        media_type="application/json",
        headers={"Content-Disposition": f"attachment; filename=aether-{res.id}.json"},
    )


class CompareProcessorsRequest(BaseModel):
    workload: WorkloadConfig = Field(default_factory=WorkloadConfig)


@app.post("/api/v1/compare/processors", response_model=list[ExperimentResult])
def compare_processors(
    req: CompareProcessorsRequest, db: Session = Depends(get_db)
) -> list[ExperimentResult]:
    """Compare Single-Cycle, 5-Stage (no forwarding), and 5-Stage (forwarding + 2-bit BHT)."""
    cfg_a = ExperimentConfig(name="Proc A · Single-Cycle", workload=req.workload)
    cfg_a.cpu.model = CpuModel.SINGLE_CYCLE

    cfg_b = ExperimentConfig(name="Proc B · 5-Stage (No Fwd)", workload=req.workload)
    cfg_b.cpu.model = CpuModel.PIPELINE
    cfg_b.cpu.forwarding = False
    cfg_b.cpu.branch_predictor = "static_not_taken"

    cfg_c = ExperimentConfig(name="Proc C · 5-Stage (Fwd + 2-bit BHT)", workload=req.workload)
    cfg_c.cpu.model = CpuModel.PIPELINE
    cfg_c.cpu.forwarding = True
    cfg_c.cpu.branch_predictor = "two_bit_bht"

    results = run_sweep([cfg_a, cfg_b, cfg_c])
    for res in results:
        _persist_result(db, res)
    return results


@app.post("/api/v1/dse", response_model=DseResponse)
def execute_dse(req: DseRequest, db: Session = Depends(get_db)) -> DseResponse:
    dse_res = run_dse(req)
    for res in dse_res.results:
        _persist_result(db, res)
    return dse_res


@app.post("/api/v1/dse/stream")
def stream_dse_endpoint(req: DseRequest, db: Session = Depends(get_db)) -> StreamingResponse:
    def event_stream() -> Iterator[str]:
        collected: list[ExperimentResult] = []
        for idx, total, res in stream_dse(req):
            _persist_result(db, res)
            collected.append(res)
            payload = {"completed": idx, "total": total, "result": res.model_dump(mode="json")}
            yield f"data: {json.dumps(payload)}\n\n"
        done_payload = {"done": True, "pareto_ids": compute_pareto_ids(collected)}
        yield f"data: {json.dumps(done_payload)}\n\n"

    return StreamingResponse(event_stream(), media_type="text/event-stream")


@app.post("/api/v1/sessions", response_model=SessionStateResponse)
def create_session(req: SessionCreateRequest) -> SessionStateResponse:
    try:
        return session_manager.create(req)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/v1/sessions/{sid}/step", response_model=SessionStateResponse)
def step_session(sid: str, req: SessionStepRequest) -> SessionStateResponse:
    try:
        return session_manager.step(sid, req.cycles)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=f"Session '{sid}' not found") from exc


@app.get("/api/v1/sessions/{sid}", response_model=SessionStateResponse)
def get_session(sid: str) -> SessionStateResponse:
    try:
        return session_manager.get(sid)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=f"Session '{sid}' not found") from exc


@app.post("/api/v1/accelerator/trace", response_model=AcceleratorTraceResponse)
def trace_accelerator(req: AcceleratorTraceRequest) -> AcceleratorTraceResponse:
    rng = np.random.default_rng(req.seed)
    a = rng.integers(-8, 9, size=(req.m, req.k), dtype=np.int64)
    b = rng.integers(-8, 9, size=(req.k, req.n), dtype=np.int64)
    arr = SystolicArray(req.accelerator)
    res = arr.execute_matmul(a, b, elem_bytes=1, capture_snapshots=True)
    return AcceleratorTraceResponse(metrics=res.metrics, snapshots=res.pe_activity_snapshots)
