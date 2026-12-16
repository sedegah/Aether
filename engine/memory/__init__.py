"""Engine 02 — Configurable memory hierarchy (RAM, L1I/L1D, L2, 3C miss analyzer)."""

from .cache import CacheLevel
from .hierarchy import MemoryAccess, MemoryHierarchy, MemoryResult
from .ram import MainMemory
from .replacement import FIFOPolicy, LRUPolicy, RandomPolicy, ReplacementTracker

__all__ = [
    "CacheLevel",
    "FIFOPolicy",
    "LRUPolicy",
    "MainMemory",
    "MemoryAccess",
    "MemoryHierarchy",
    "MemoryResult",
    "RandomPolicy",
    "ReplacementTracker",
]
