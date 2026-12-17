"""Canonical Pydantic v2 contracts shared between the simulation engine and FastAPI."""

from __future__ import annotations

from datetime import UTC, datetime
from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, Field


class CpuModel(StrEnum):
    SINGLE_CYCLE = "single_cycle"
    MULTI_CYCLE = "multi_cycle"
    PIPELINE = "pipeline"


class ReplacementPolicy(StrEnum):
    LRU = "lru"
    FIFO = "fifo"
    RANDOM = "random"


class WritePolicy(StrEnum):
    WRITE_BACK = "write_back"
    WRITE_THROUGH = "write_through"


class Precision(StrEnum):
    FP32 = "fp32"
    FP16 = "fp16"
    INT8 = "int8"


class WorkloadKind(StrEnum):
    MATMUL = "matmul"
    MLP = "mlp"
    ASSEMBLY = "assembly"


class FidelityLevel(StrEnum):
    L1_FUNCTIONAL = "L1_functional"
    L2_TIMING_AWARE = "L2_timing_aware"
    L3_MICROARCHITECTURAL = "L3_microarchitectural"
    L4_HARDWARE_VALIDATED = "L4_hardware_validated"


class Dataflow(StrEnum):
    OUTPUT_STATIONARY = "output_stationary"
    WEIGHT_STATIONARY = "weight_stationary"


class CacheConfig(BaseModel):
    enabled: bool = True
    capacity_bytes: int = Field(default=4096, ge=16)
    line_size_bytes: int = Field(default=32, ge=4)
    associativity: int = Field(default=2, ge=1)
    hit_latency_cycles: int = Field(default=1, ge=1)
    replacement: ReplacementPolicy = ReplacementPolicy.LRU
    write_policy: WritePolicy = WritePolicy.WRITE_BACK
    write_allocate: bool = True


class MemoryConfig(BaseModel):
    ram_size_bytes: int = Field(default=1024 * 1024, ge=4096)
    ram_latency_cycles: int = Field(default=20, ge=1)
    l1i: CacheConfig = Field(default_factory=lambda: CacheConfig(capacity_bytes=4096, associativity=2))
    l1d: CacheConfig = Field(default_factory=lambda: CacheConfig(capacity_bytes=4096, associativity=2))
    l2: CacheConfig = Field(
        default_factory=lambda: CacheConfig(
            enabled=False, capacity_bytes=32768, line_size_bytes=64, associativity=4, hit_latency_cycles=6
        )
    )


class CpuConfig(BaseModel):
    model: CpuModel = CpuModel.PIPELINE
    enable_rv32m: bool = True
    forwarding: bool = True
    branch_predictor: Literal["static_not_taken", "two_bit_bht"] = "static_not_taken"
    clock_mhz: float = Field(default=500.0, gt=0)


class AcceleratorConfig(BaseModel):
    enabled: bool = False
    array_size: int = Field(default=4, ge=2, le=32)
    dataflow: Dataflow = Dataflow.OUTPUT_STATIONARY
    dma_bytes_per_cycle: int = Field(default=8, ge=1)
    scratchpad_bytes: int = Field(default=16384, ge=256)
    double_buffer: bool = False


class WorkloadConfig(BaseModel):
    kind: WorkloadKind = WorkloadKind.MATMUL
    matrix_size: int = Field(default=16, ge=2, le=256)
    tiling: bool = False
    tile_size: int = Field(default=4, ge=2, le=64)
    precision: Precision = Precision.INT8
    assembly: str | None = None
    seed: int = 42


class ExperimentConfig(BaseModel):
    name: str = "baseline-experiment"
    tags: list[str] = Field(default_factory=list)
    cpu: CpuConfig = Field(default_factory=CpuConfig)
    memory: MemoryConfig = Field(default_factory=MemoryConfig)
    accelerator: AcceleratorConfig = Field(default_factory=AcceleratorConfig)
    workload: WorkloadConfig = Field(default_factory=WorkloadConfig)
    energy_profile: str = "horowitz_45nm"
    capture_trace: bool = False
    max_cycles: int = Field(default=500_000, ge=1)


class CacheStats(BaseModel):
    name: str
    accesses: int
    hits: int
    misses: int
    hit_rate: float
    miss_rate: float
    writebacks: int
    bytes_transferred: int
    compulsory_misses: int = 0
    capacity_misses: int = 0
    conflict_misses: int = 0


class SimulatedMetrics(BaseModel):
    """Strictly simulated architectural metrics — never mixed with host wall time."""

    sim_cycles: int
    sim_time_ns: float
    retired_instructions: int
    cpi: float
    ipc: float
    data_hazard_stalls: int = 0
    load_use_stalls: int = 0
    control_flushes: int = 0
    memory_stalls: int = 0
    branch_count: int = 0
    branch_mispredictions: int = 0
    amat_cycles: float = 1.0
    dram_bytes_moved: int = 0
    caches: list[CacheStats] = Field(default_factory=list)


class AcceleratorMetrics(BaseModel):
    total_cycles: int
    dma_load_cycles: int
    compute_cycles: int
    dma_store_cycles: int
    total_macs: int
    pe_utilization: float
    throughput_ops_per_cycle: float
    operational_intensity: float


class EnergyEstimate(BaseModel):
    """Explicitly labeled analytical energy model — never claimed as physical power."""

    measurement_class: Literal["analytical_estimate"] = "analytical_estimate"
    profile_name: str
    compute_pj: float
    memory_pj: float
    communication_pj: float
    static_pj: float
    total_pj: float
    edp_pj_ns: float


class AccuracyMetrics(BaseModel):
    precision: Precision
    mse: float
    sqnr_db: float
    reference_accuracy: float | None = None
    simulated_accuracy: float | None = None
    exact_match: bool = True


class HostMetrics(BaseModel):
    """Host workstation execution speed — strictly separate from simulated time."""

    host_wall_time_ms: float
    sim_kips: float


class ReproducibilityMeta(BaseModel):
    engine_version: str = "0.1.0"
    git_commit: str = "unknown"
    seed: int = 42
    fidelity_level: FidelityLevel
    assumptions: list[str] = Field(default_factory=list)
    validation_references: list[str] = Field(
        default_factory=lambda: ["RISC-V Spike (ISA)", "NumPy (GEMM)", "Horowitz 45nm (Energy)"]
    )


class CycleTraceEvent(BaseModel):
    cycle: int
    stages: dict[str, int | None]
    disasm: dict[str, str | None] = Field(default_factory=dict)
    stalled: bool = False
    flushed: bool = False
    forwarding: list[str] = Field(default_factory=list)
    reg_write: tuple[int, int] | None = None


class ExperimentResult(BaseModel):
    id: str
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    manifest_hash: str
    config: ExperimentConfig
    reproducibility: ReproducibilityMeta
    simulated: SimulatedMetrics
    accelerator: AcceleratorMetrics | None = None
    energy: EnergyEstimate
    accuracy: AccuracyMetrics | None = None
    host: HostMetrics
    trace: list[CycleTraceEvent] = Field(default_factory=list)


class DseRequest(BaseModel):
    name: str = "cache-dse-sweep"
    base_config: ExperimentConfig = Field(default_factory=ExperimentConfig)
    l1d_sizes: list[int] = Field(default_factory=lambda: [1024, 4096, 16384])
    associativities: list[int] = Field(default_factory=lambda: [1, 2, 4])
    replacements: list[ReplacementPolicy] = Field(
        default_factory=lambda: [ReplacementPolicy.LRU, ReplacementPolicy.FIFO]
    )
    precisions: list[Precision] = Field(default_factory=lambda: [Precision.INT8])


class DseResponse(BaseModel):
    total_runs: int
    results: list[ExperimentResult]
    pareto_ids: list[str]
