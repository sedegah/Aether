"""Engine 04 — Parameterized NxN systolic array, scratchpads, DMA, and MMIO controller."""

from .pe import ProcessingElement
from .systolic import AcceleratorRunResult, SystolicArray

__all__ = ["AcceleratorRunResult", "ProcessingElement", "SystolicArray"]
