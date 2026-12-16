# ADR-001: AETHER Workload Intermediate Representation (IR)

**Status:** Accepted  
**Date:** 2026-12-16

## Context
A common failure mode in architecture simulators is evaluating an AI workload in NumPy and analytically *estimating* how a CPU or accelerator would behave, rather than executing the workload on the simulated hardware models.

## Decision
Introduce a unified **AETHER Workload IR** (`engine/workloads/ir.py`) representing tensor kernels (`MatMulOp`, `LinearOp`, `ReluOp`, `QuantizeOp`) with explicit shapes, memory layout, and precision (`FP32`, `FP16`, `INT8`).

Lowerings target each execution backend directly:
1. **CPU Lowering (`compile_to_rv32i`):** Compiles the Workload IR into real RV32I/RV32M assembly + data segments loaded into simulated RAM and executed instruction-by-instruction on `SingleCycleCPU`, `MultiCycleCPU`, or `PipelinedCPU` through the simulated cache hierarchy.
2. **Accelerator Lowering (`lower_to_systolic`):** Tiles the IR operations onto the $N \times N$ systolic array schedule with explicit DMA burst transfers and local scratchpad accounting.

## Consequences
- Both CPU and accelerator execute the exact same mathematical workload from a single source of truth.
- Functional correctness is verified by comparing simulated memory outputs against NumPy/PyTorch reference results.
