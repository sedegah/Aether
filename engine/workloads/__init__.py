"""Engine 03 — Unified AETHER Workload IR, quantization, and RV32I/Systolic lowerings."""

from .benchmarks import build_workload_ir
from .ir import (
    LoweredCPUProgram,
    MatMulOp,
    ReluOp,
    WorkloadIR,
    WorkloadOp,
    lower_ir_to_rv32i,
)
from .quant import QuantizedTensor, compute_mse, compute_sqnr, quantize_array

__all__ = [
    "LoweredCPUProgram",
    "MatMulOp",
    "QuantizedTensor",
    "ReluOp",
    "WorkloadIR",
    "WorkloadOp",
    "build_workload_ir",
    "compute_mse",
    "compute_sqnr",
    "lower_ir_to_rv32i",
    "quantize_array",
]
