"""Experiment runner tying WorkloadIR, CPU, Memory, Accelerator, and Energy together."""

from __future__ import annotations

import hashlib
import subprocess
import time
import uuid

import numpy as np
from numpy.typing import NDArray

from engine.accelerator.systolic import SystolicArray
from engine.cpu.models import CpuCounters, create_cpu
from engine.isa.assembler import assemble
from engine.isa.spec import s32
from engine.memory.hierarchy import MemoryHierarchy
from engine.metrics.energy import estimate_energy
from engine.metrics.perf import build_simulated_metrics
from engine.workloads.benchmarks import build_workload_ir
from engine.workloads.ir import MatMulOp, ReluOp, WorkloadIR, lower_ir_to_rv32i
from engine.workloads.quant import compute_mse, compute_sqnr
from shared.schemas import (
    AcceleratorMetrics,
    AccuracyMetrics,
    CpuModel,
    ExperimentConfig,
    ExperimentResult,
    FidelityLevel,
    HostMetrics,
    Precision,
    ReproducibilityMeta,
    WorkloadKind,
)


def _git_sha() -> str:
    try:
        return (
            subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], stderr=subprocess.DEVNULL)
            .decode()
            .strip()
        )
    except Exception:
        return "workspace"


def _resolve_fidelity(config: ExperimentConfig) -> FidelityLevel:
    if (
        config.cpu.model == CpuModel.SINGLE_CYCLE
        and not config.memory.l1i.enabled
        and not config.memory.l1d.enabled
    ):
        return FidelityLevel.L1_FUNCTIONAL
    if config.cpu.model == CpuModel.PIPELINE and (
        config.cpu.forwarding or config.cpu.branch_predictor == "two_bit_bht"
    ):
        return FidelityLevel.L3_MICROARCHITECTURAL
    return FidelityLevel.L2_TIMING_AWARE


def _manifest_hash(config: ExperimentConfig) -> str:
    payload = config.model_dump_json()
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def _read_int_matrix(memory: MemoryHierarchy, addr: int, rows: int, cols: int) -> NDArray[np.int64]:
    raw = memory.ram.dump_bytes(addr, rows * cols * 4)
    vals = [s32(int.from_bytes(raw[i * 4 : (i + 1) * 4], "little", signed=False)) for i in range(rows * cols)]
    return np.array(vals, dtype=np.int64).reshape((rows, cols))


def _eval_ir_reference(ir: WorkloadIR) -> tuple[NDArray[np.int64], NDArray[np.float64]]:
    env_int = {k: v.copy() for k, v in ir.tensors_int.items()}
    env_fp = {k: v.copy() for k, v in ir.tensors_fp32.items()}
    for op in ir.ops:
        if isinstance(op, MatMulOp):
            env_int[op.out_name] = env_int[op.a_name] @ env_int[op.b_name]
            env_fp[op.out_name] = env_fp[op.a_name] @ env_fp[op.b_name]
        elif isinstance(op, ReluOp):
            env_int[op.tensor_name] = np.maximum(0, env_int[op.tensor_name])
            env_fp[op.tensor_name] = np.maximum(0.0, env_fp[op.tensor_name])
    return env_int[ir.output_tensor], env_fp[ir.output_tensor]


def _scale_to_float(ir: WorkloadIR, out_int: NDArray[np.int64]) -> NDArray[np.float64]:
    """Scale integer output back to floating-point domain according to quantization format."""
    if ir.precision == Precision.FP32:
        s = 1.0 / 65536.0
        n_mm = sum(1 for op in ir.ops if isinstance(op, MatMulOp))
        return out_int.astype(np.float64) * (s ** (n_mm * 2))
    if ir.precision == Precision.FP16:
        s = 1.0 / 256.0
        n_mm = sum(1 for op in ir.ops if isinstance(op, MatMulOp))
        return out_int.astype(np.float64) * (s ** (n_mm * 2))

    # INT8 per-tensor symmetric scale reconstruction
    prod_scale = 1.0
    for t in ir.tensors_fp32.values():
        m = float(np.max(np.abs(t))) if t.size else 1.0
        prod_scale *= max(m / 127.0, 1e-8)
    return out_int.astype(np.float64) * prod_scale


def run_experiment(config: ExperimentConfig) -> ExperimentResult:
    """Execute an end-to-end deterministic simulation from an ExperimentConfig."""
    t0 = time.perf_counter()
    memory = MemoryHierarchy(config.memory, seed=config.workload.seed)
    cpu = create_cpu(config.cpu, memory, capture_trace=config.capture_trace)

    acc_metrics: AcceleratorMetrics | None = None
    accuracy: AccuracyMetrics | None = None
    acc_macs = 0
    scratch_accesses = 0
    acc_dram_bytes = 0
    sim_cycles_override: int | None = None

    if config.workload.kind == WorkloadKind.ASSEMBLY:
        asm_src = config.workload.assembly or "addi x1, x0, 10\naddi x2, x0, 20\nadd x3, x1, x2\necall"
        image = assemble(asm_src)
        cpu.load_program(image)
        cpu.run(max_cycles=config.max_cycles)
    else:
        ir = build_workload_ir(config.workload)
        ref_int, ref_fp = _eval_ir_reference(ir)

        if config.accelerator.enabled:
            # Execute WorkloadIR on Systolic Array + include CPU MMIO dispatch overhead (12 cycles)
            array = SystolicArray(config.accelerator)
            env_int = {k: v.copy() for k, v in ir.tensors_int.items()}
            total_cycles = 12  # MMIO setup & status polling
            dma_load = 0
            compute = 0
            dma_store = 0
            total_macs = 0
            weighted_util = 0.0
            elem_bytes = 1 if ir.precision == Precision.INT8 else (2 if ir.precision == Precision.FP16 else 4)

            for op in ir.ops:
                if isinstance(op, MatMulOp):
                    res = array.execute_matmul(env_int[op.a_name], env_int[op.b_name], elem_bytes=elem_bytes)
                    env_int[op.out_name] = res.output
                    m = res.metrics
                    total_cycles += m.total_cycles
                    dma_load += m.dma_load_cycles
                    compute += m.compute_cycles
                    dma_store += m.dma_store_cycles
                    total_macs += m.total_macs
                    weighted_util += m.pe_utilization * m.total_cycles
                    scratch_accesses += res.scratchpad_reads + res.scratchpad_writes
                    acc_dram_bytes += res.dram_bytes_moved
                elif isinstance(op, ReluOp):
                    env_int[op.tensor_name] = np.maximum(0, env_int[op.tensor_name])
                    total_cycles += max(1, op.size // 4)

            out_int = env_int[ir.output_tensor]
            avg_util = weighted_util / max(1, total_cycles - 12)
            ops_per_cycle = (2.0 * total_macs) / max(1, total_cycles)
            op_int = (2.0 * total_macs) / max(1, acc_dram_bytes)
            acc_metrics = AcceleratorMetrics(
                total_cycles=total_cycles,
                dma_load_cycles=dma_load,
                compute_cycles=compute,
                dma_store_cycles=dma_store,
                total_macs=total_macs,
                pe_utilization=round(avg_util, 6),
                throughput_ops_per_cycle=round(ops_per_cycle, 6),
                operational_intensity=round(op_int, 6),
            )
            acc_macs = total_macs
            sim_cycles_override = total_cycles
            cpu.counters = CpuCounters(sim_cycles=total_cycles, retired_instructions=12, alu_ops=12)
        else:
            lowered = lower_ir_to_rv32i(
                ir,
                enable_rv32m=config.cpu.enable_rv32m,
                tiling=config.workload.tiling,
                tile_size=config.workload.tile_size,
            )
            cpu.load_program(lowered.image)
            cpu.run(max_cycles=config.max_cycles)
            out_int = _read_int_matrix(
                memory, lowered.output_addr, lowered.output_shape[0], lowered.output_shape[1]
            )

        exact = bool(np.array_equal(out_int, ref_int))
        approx_fp = _scale_to_float(ir, out_int)
        mse = compute_mse(ref_fp, approx_fp)
        sqnr = compute_sqnr(ref_fp, approx_fp)
        sim_acc: float | None = None
        if ir.reference_labels is not None:
            preds = np.argmax(out_int, axis=1)
            sim_acc = float(np.mean(preds == ir.reference_labels))
        accuracy = AccuracyMetrics(
            precision=ir.precision,
            mse=round(mse, 8),
            sqnr_db=round(sqnr, 3),
            reference_accuracy=ir.reference_accuracy,
            simulated_accuracy=sim_acc,
            exact_match=exact,
        )

    sim_metrics = build_simulated_metrics(
        cpu, memory, clock_mhz=config.cpu.clock_mhz, sim_cycles_override=sim_cycles_override
    )
    energy = estimate_energy(
        profile_name=config.energy_profile,
        cpu_counters=cpu.counters,
        reg_accesses=cpu.regs.reads + cpu.regs.writes,
        memory=memory,
        sim_time_ns=sim_metrics.sim_time_ns,
        acc_macs=acc_macs,
        scratchpad_accesses=scratch_accesses,
        acc_dram_bytes=acc_dram_bytes,
    )

    elapsed_ms = max(0.001, (time.perf_counter() - t0) * 1000.0)
    kips = (sim_metrics.retired_instructions / elapsed_ms) if elapsed_ms > 0 else 0.0
    assumptions = [
        f"Nominal architectural clock: {config.cpu.clock_mhz} MHz",
        f"Energy model: analytical_estimate ({energy.profile_name}), not physical power",
        "In-order RV32I/M core without OS/MMU virtual memory",
    ]
    if config.accelerator.enabled:
        assumptions.append(
            f"Systolic {config.accelerator.array_size}x{config.accelerator.array_size} "
            f"({config.accelerator.dataflow.value}), DMA={config.accelerator.dma_bytes_per_cycle} B/cycle"
        )

    return ExperimentResult(
        id=str(uuid.uuid4())[:8],
        manifest_hash=_manifest_hash(config),
        config=config,
        reproducibility=ReproducibilityMeta(
            engine_version="0.1.0",
            git_commit=_git_sha(),
            seed=config.workload.seed,
            fidelity_level=_resolve_fidelity(config),
            assumptions=assumptions,
        ),
        simulated=sim_metrics,
        accelerator=acc_metrics,
        energy=energy,
        accuracy=accuracy,
        host=HostMetrics(host_wall_time_ms=round(elapsed_ms, 3), sim_kips=round(kips, 3)),
        trace=cpu.trace if config.capture_trace else [],
    )


def run_sweep(configs: list[ExperimentConfig]) -> list[ExperimentResult]:
    """Run a batch of experiment configurations sequentially and deterministically."""
    return [run_experiment(cfg) for cfg in configs]
