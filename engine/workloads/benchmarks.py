"""Reproducible AI workload generators (GEMM & Quantized MLP) returning WorkloadIR."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from shared.schemas import Precision, WorkloadConfig, WorkloadKind

from .ir import MatMulOp, ReluOp, WorkloadIR
from .quant import quantize_array


def build_workload_ir(config: WorkloadConfig) -> WorkloadIR:
    """Build a deterministic WorkloadIR for GEMM or 2-layer MLP inference."""
    rng = np.random.default_rng(config.seed)

    if config.kind == WorkloadKind.MLP:
        return _build_mlp_ir(config, rng)

    n = config.matrix_size
    if config.precision == Precision.INT8:
        a_fp = rng.integers(-16, 17, size=(n, n)).astype(np.float64)
        b_fp = rng.integers(-16, 17, size=(n, n)).astype(np.float64)
    else:
        a_fp = rng.normal(0.0, 1.0, size=(n, n)).astype(np.float64)
        b_fp = rng.normal(0.0, 1.0, size=(n, n)).astype(np.float64)

    qa = quantize_array(a_fp, config.precision)
    qb = quantize_array(b_fp, config.precision)

    return WorkloadIR(
        name=f"gemm_{n}x{n}_{config.precision.value}",
        precision=config.precision,
        tensors_int={"A": qa.int_data, "B": qb.int_data},
        tensors_fp32={"A": a_fp, "B": b_fp},
        ops=[
            MatMulOp(
                name="gemm_0",
                a_name="A",
                b_name="B",
                out_name="C",
                m=n,
                k=n,
                n=n,
                precision=config.precision,
            )
        ],
        output_tensor="C",
    )


def _build_mlp_ir(config: WorkloadConfig, rng: np.random.Generator) -> WorkloadIR:
    """Build a compact deterministic 4-class MLP inference workload (batch x 16 -> 8 -> 4)."""
    batch = max(4, min(config.matrix_size, 16))
    d_in, d_hid, d_out = 16, 8, 4

    # Generate linearly separable synthetic patterns for 4 classes
    prototypes = rng.normal(0.0, 1.5, size=(d_out, d_in))
    labels = rng.integers(0, d_out, size=(batch,), dtype=np.int64)
    x_fp = prototypes[labels] + rng.normal(0.0, 0.35, size=(batch, d_in))

    # Construct matched teacher weights so FP32 reference achieves high accuracy
    w1_fp = prototypes.T @ rng.normal(0.0, 0.4, size=(d_out, d_hid)) + rng.normal(
        0.0, 0.2, size=(d_in, d_hid)
    )
    h_ref = np.maximum(0.0, x_fp @ w1_fp)
    # Ridge regression fit for W2 on reference features
    targets = np.eye(d_out)[labels]
    w2_fp: NDArray[np.float64] = np.linalg.lstsq(h_ref, targets, rcond=None)[0]

    qx = quantize_array(x_fp, config.precision)
    qw1 = quantize_array(w1_fp, config.precision)
    qw2 = quantize_array(w2_fp, config.precision)

    logits_fp32 = h_ref @ w2_fp
    ref_acc = float(np.mean(np.argmax(logits_fp32, axis=1) == labels))

    return WorkloadIR(
        name=f"mlp_{batch}x{d_in}_{config.precision.value}",
        precision=config.precision,
        tensors_int={"X": qx.int_data, "W1": qw1.int_data, "W2": qw2.int_data},
        tensors_fp32={"X": x_fp, "W1": w1_fp, "W2": w2_fp},
        ops=[
            MatMulOp("fc1", "X", "W1", "H1", m=batch, k=d_in, n=d_hid, precision=config.precision),
            ReluOp("relu1", "H1", size=batch * d_hid),
            MatMulOp("fc2", "H1", "W2", "LOGITS", m=batch, k=d_hid, n=d_out, precision=config.precision),
        ],
        output_tensor="LOGITS",
        reference_labels=labels,
        reference_accuracy=ref_acc,
    )
