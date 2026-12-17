"""Quantization utilities (FP32 reference, FP16, INT8) and error metrics."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from shared.schemas import Precision


@dataclass(frozen=True, slots=True)
class QuantizedTensor:
    int_data: NDArray[np.int64]
    dequantized: NDArray[np.float64]
    scale: float
    zero_point: int
    precision: Precision


def compute_mse(ref: NDArray[np.float64], approx: NDArray[np.float64]) -> float:
    return float(np.mean((ref - approx) ** 2))


def compute_sqnr(ref: NDArray[np.float64], approx: NDArray[np.float64]) -> float:
    signal = float(np.sum(ref**2))
    noise = float(np.sum((ref - approx) ** 2))
    if noise <= 1e-18:
        return 120.0
    if signal <= 1e-18:
        return 0.0
    return float(10.0 * np.log10(signal / noise))


def quantize_array(arr: NDArray[np.float64], precision: Precision) -> QuantizedTensor:
    """Quantize a float64 tensor to INT8, FP16-emulated, or FP32-scaled integer representation."""
    if precision == Precision.INT8:
        max_abs = float(np.max(np.abs(arr))) if arr.size else 1.0
        scale = max(max_abs / 127.0, 1e-8)
        q = np.clip(np.round(arr / scale), -127, 127).astype(np.int64)
        return QuantizedTensor(q, q.astype(np.float64) * scale, scale, 0, precision)

    if precision == Precision.FP16:
        fp16 = arr.astype(np.float16).astype(np.float64)
        # Fixed-point Q8.8 integer representation for integer hardware execution
        scale = 1.0 / 256.0
        q = np.clip(np.round(fp16 / scale), -32768, 32767).astype(np.int64)
        return QuantizedTensor(q, fp16, scale, 0, precision)

    # FP32 reference scaled to Q16.16 fixed point when lowered to integer RV32I/systolic
    scale = 1.0 / 65536.0
    q = np.round(arr / scale).astype(np.int64)
    return QuantizedTensor(q, arr.astype(np.float64), scale, 0, precision)
