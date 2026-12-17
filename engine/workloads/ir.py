"""AETHER Workload Intermediate Representation (IR) and RV32I/M compiler lowering."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from numpy.typing import NDArray

from engine.isa.assembler import ProgramImage, assemble
from engine.isa.spec import u32
from shared.schemas import Precision


@dataclass(frozen=True, slots=True)
class MatMulOp:
    name: str
    a_name: str
    b_name: str
    out_name: str
    m: int
    k: int
    n: int
    precision: Precision


@dataclass(frozen=True, slots=True)
class ReluOp:
    name: str
    tensor_name: str
    size: int


WorkloadOp = MatMulOp | ReluOp


@dataclass(slots=True)
class WorkloadIR:
    name: str
    precision: Precision
    tensors_int: dict[str, NDArray[np.int64]]
    tensors_fp32: dict[str, NDArray[np.float64]]
    ops: list[WorkloadOp]
    output_tensor: str
    reference_labels: NDArray[np.int64] | None = None
    reference_accuracy: float | None = None


@dataclass(frozen=True, slots=True)
class LoweredCPUProgram:
    image: ProgramImage
    output_addr: int
    output_shape: tuple[int, int]
    tensor_addrs: dict[str, int] = field(default_factory=dict)


_SOFT_MUL_SUB = """
__mul_soft:
    li a2, 0
    li t6, 0
    bgez a0, __mul_chk_b
    neg a0, a0
    xori t6, t6, 1
__mul_chk_b:
    bgez a1, __mul_loop
    neg a1, a1
    xori t6, t6, 1
__mul_loop:
    beqz a1, __mul_sign
    andi a3, a1, 1
    beqz a3, __mul_skip
    add a2, a2, a0
__mul_skip:
    slli a0, a0, 1
    srli a1, a1, 1
    j __mul_loop
__mul_sign:
    beqz t6, __mul_done
    neg a2, a2
__mul_done:
    mv a0, a2
    ret
"""


def lower_ir_to_rv32i(
    ir: WorkloadIR,
    enable_rv32m: bool = True,
    tiling: bool = False,
    tile_size: int = 4,
    data_base: int = 0x0001_0000,
) -> LoweredCPUProgram:
    """Compile WorkloadIR ops into a single executable RV32I/M assembly ProgramImage."""
    tensor_addrs: dict[str, int] = {}
    data_lines = [".data"]
    offset = 0

    def _alloc_tensor(name: str, arr: NDArray[np.int64]) -> int:
        nonlocal offset
        if name in tensor_addrs:
            return tensor_addrs[name]
        addr = data_base + offset
        tensor_addrs[name] = addr
        flat = arr.reshape(-1)
        data_lines.append(f"{name}:")
        # Emit in chunks of 16 words per .word directive for fast parsing
        for start in range(0, len(flat), 16):
            chunk = ", ".join(str(u32(int(v))) for v in flat[start : start + 16])
            data_lines.append(f"    .word {chunk}")
        offset += int(flat.size) * 4
        return addr

    for tname, tarr in ir.tensors_int.items():
        _alloc_tensor(tname, tarr)

    for op in ir.ops:
        if isinstance(op, MatMulOp) and op.out_name not in tensor_addrs:
            _alloc_tensor(op.out_name, np.zeros((op.m, op.n), dtype=np.int64))

    asm: list[str] = list(data_lines)
    asm.append(".text")
    asm.append("_start:")

    for idx, op in enumerate(ir.ops):
        lbl = f"op_{idx}"
        if isinstance(op, MatMulOp):
            if tiling:
                asm.extend(_emit_tiled_matmul(lbl, op, tile_size, enable_rv32m))
            else:
                asm.extend(_emit_naive_matmul(lbl, op, enable_rv32m))
        elif isinstance(op, ReluOp):
            asm.extend(_emit_relu(lbl, op))

    asm.append("    ecall")
    if not enable_rv32m:
        asm.append(_SOFT_MUL_SUB)

    image = assemble("\n".join(asm), text_base=0x0000_0000, data_base=data_base)
    out_arr = ir.tensors_int.get(ir.output_tensor)
    if out_arr is None:
        last_mm = next(op for op in reversed(ir.ops) if isinstance(op, MatMulOp))
        out_shape = (last_mm.m, last_mm.n)
    else:
        out_shape = (int(out_arr.shape[0]), int(out_arr.shape[1]))

    return LoweredCPUProgram(
        image=image,
        output_addr=tensor_addrs[ir.output_tensor],
        output_shape=out_shape,
        tensor_addrs=tensor_addrs,
    )


def _emit_mul(dst: str, r1: str, r2: str, enable_rv32m: bool) -> list[str]:
    if enable_rv32m:
        return [f"    mul {dst}, {r1}, {r2}"]
    return [
        f"    mv a0, {r1}",
        f"    mv a1, {r2}",
        "    jal ra, __mul_soft",
        f"    mv {dst}, a0",
    ]


def _emit_naive_matmul(lbl: str, op: MatMulOp, enable_rv32m: bool) -> list[str]:
    lines = [
        f"    la s0, {op.a_name}",
        f"    la s1, {op.b_name}",
        f"    la s2, {op.out_name}",
        f"    li s3, {op.m}",
        f"    li s4, {op.n}",
        f"    li s5, {op.k}",
        f"    li s9, {op.n * 4}",
        f"    li s11, {op.k * 4}",
        "    mv s6, s0",  # A_row_ptr
        "    mv s10, s2",  # C_ptr
        "    li t0, 0",  # i = 0
        f"{lbl}_loop_i:",
        f"    bge t0, s3, {lbl}_done",
        "    li t1, 0",  # j = 0
        "    mv a4, s1",  # B_col_base = B + j*4
        f"{lbl}_loop_j:",
        f"    bge t1, s4, {lbl}_next_i",
        "    li t3, 0",  # acc = 0
        "    mv s7, s6",  # a_ptr = A_row_ptr
        "    mv s8, a4",  # b_ptr = B_col_base
        "    li t2, 0",  # k = 0
        f"{lbl}_loop_k:",
        f"    bge t2, s5, {lbl}_store_c",
        "    lw t4, 0(s7)",
        "    lw t5, 0(s8)",
        *_emit_mul("t6", "t4", "t5", enable_rv32m),
        "    add t3, t3, t6",
        "    addi s7, s7, 4",
        "    add s8, s8, s9",
        "    addi t2, t2, 1",
        f"    j {lbl}_loop_k",
        f"{lbl}_store_c:",
        "    sw t3, 0(s10)",
        "    addi s10, s10, 4",
        "    addi a4, a4, 4",
        "    addi t1, t1, 1",
        f"    j {lbl}_loop_j",
        f"{lbl}_next_i:",
        "    add s6, s6, s11",
        "    addi t0, t0, 1",
        f"    j {lbl}_loop_i",
        f"{lbl}_done:",
    ]
    return lines


def _emit_tiled_matmul(lbl: str, op: MatMulOp, tile_size: int, enable_rv32m: bool) -> list[str]:
    """Emit cache-tiled (ii, jj, kk, i, j, k) GEMM loop over RAM arrays."""
    t_sz = max(2, tile_size)
    lines = [
        f"    la s0, {op.a_name}",
        f"    la s1, {op.b_name}",
        f"    la s2, {op.out_name}",
        f"    li s3, {op.m}",
        f"    li s4, {op.n}",
        f"    li s5, {op.k}",
        "    li s6, 0",  # ii = 0
        f"{lbl}_ii:",
        f"    bge s6, s3, {lbl}_done",
        f"    addi a5, s6, {t_sz}",
        f"    blt a5, s3, {lbl}_ii_ok",
        "    mv a5, s3",  # i_end = min(ii+T, M)
        f"{lbl}_ii_ok:",
        "    li s7, 0",  # jj = 0
        f"{lbl}_jj:",
        f"    bge s7, s4, {lbl}_next_ii",
        f"    addi a6, s7, {t_sz}",
        f"    blt a6, s4, {lbl}_jj_ok",
        "    mv a6, s4",  # j_end = min(jj+T, N)
        f"{lbl}_jj_ok:",
        "    li s8, 0",  # kk = 0
        f"{lbl}_kk:",
        f"    bge s8, s5, {lbl}_next_jj",
        f"    addi a7, s8, {t_sz}",
        f"    blt a7, s5, {lbl}_kk_ok",
        "    mv a7, s5",  # k_end = min(kk+T, K)
        f"{lbl}_kk_ok:",
        "    mv t0, s6",  # i = ii
        f"{lbl}_i:",
        f"    bge t0, a5, {lbl}_next_kk",
        "    mv t1, s7",  # j = jj
        f"{lbl}_j:",
        f"    bge t1, a6, {lbl}_next_i",
        # Compute C_ptr = s2 + (i*N + j)*4 using mul/soft_mul
        f"    li t4, {op.n}",
        *_emit_mul("t5", "t0", "t4", enable_rv32m),
        "    add t5, t5, t1",
        "    slli t5, t5, 2",
        "    add s10, s2, t5",
        "    lw t3, 0(s10)",  # acc = C[i, j]
        # Compute A_row_base = s0 + (i*K + kk)*4
        f"    li t4, {op.k}",
        *_emit_mul("t5", "t0", "t4", enable_rv32m),
        "    add t5, t5, s8",
        "    slli t5, t5, 2",
        "    add s9, s0, t5",  # a_ptr
        # Compute B_ptr = s1 + (kk*N + j)*4
        f"    li t4, {op.n}",
        *_emit_mul("t5", "s8", "t4", enable_rv32m),
        "    add t5, t5, t1",
        "    slli t5, t5, 2",
        "    add s11, s1, t5",  # b_ptr
        "    mv t2, s8",  # k = kk
        f"{lbl}_k:",
        f"    bge t2, a7, {lbl}_store_c",
        "    lw t4, 0(s9)",
        "    lw t5, 0(s11)",
        *_emit_mul("t6", "t4", "t5", enable_rv32m),
        "    add t3, t3, t6",
        "    addi s9, s9, 4",
        f"    li t6, {op.n * 4}",
        "    add s11, s11, t6",
        "    addi t2, t2, 1",
        f"    j {lbl}_k",
        f"{lbl}_store_c:",
        "    sw t3, 0(s10)",
        "    addi t1, t1, 1",
        f"    j {lbl}_j",
        f"{lbl}_next_i:",
        "    addi t0, t0, 1",
        f"    j {lbl}_i",
        f"{lbl}_next_kk:",
        f"    addi s8, s8, {t_sz}",
        f"    j {lbl}_kk",
        f"{lbl}_next_jj:",
        f"    addi s7, s7, {t_sz}",
        f"    j {lbl}_jj",
        f"{lbl}_next_ii:",
        f"    addi s6, s6, {t_sz}",
        f"    j {lbl}_ii",
        f"{lbl}_done:",
    ]
    return lines


def _emit_relu(lbl: str, op: ReluOp) -> list[str]:
    return [
        f"    la s0, {op.tensor_name}",
        f"    li t0, {op.size}",
        "    li t1, 0",
        f"{lbl}_loop:",
        f"    bge t1, t0, {lbl}_done",
        "    lw t2, 0(s0)",
        f"    bgez t2, {lbl}_skip",
        "    sw x0, 0(s0)",
        f"{lbl}_skip:",
        "    addi s0, s0, 4",
        "    addi t1, t1, 1",
        f"    j {lbl}_loop",
        f"{lbl}_done:",
    ]
