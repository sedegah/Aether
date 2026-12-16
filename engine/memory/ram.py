"""Byte-addressable little-endian main memory with MMIO support."""

from __future__ import annotations

from collections.abc import Callable

MMIOHandler = Callable[[int, int, bool, int], int]


class MemoryBoundsError(IndexError):
    """Raised when accessing an out-of-range physical address."""


class MainMemory:
    """Little-endian byte-addressable RAM with optional MMIO region."""

    def __init__(self, size_bytes: int = 1024 * 1024, base_latency_cycles: int = 20) -> None:
        self.size_bytes = size_bytes
        self.base_latency_cycles = base_latency_cycles
        self._data = bytearray(size_bytes)
        self._mmio_regions: list[tuple[int, int, MMIOHandler]] = []
        self.reads = 0
        self.writes = 0
        self.bytes_transferred = 0

    def register_mmio(self, start: int, end: int, handler: MMIOHandler) -> None:
        self._mmio_regions.append((start, end, handler))

    def is_mmio(self, address: int) -> bool:
        return any(start <= address < end for start, end, _ in self._mmio_regions)

    def _find_mmio(self, address: int) -> MMIOHandler | None:
        for start, end, handler in self._mmio_regions:
            if start <= address < end:
                return handler
        return None

    def load_bytes(self, address: int, data: bytes) -> None:
        end = address + len(data)
        if address < 0 or end > self.size_bytes:
            raise MemoryBoundsError(f"Load out of bounds: 0x{address:08x}..0x{end:08x}")
        self._data[address:end] = data

    def dump_bytes(self, address: int, length: int) -> bytes:
        end = address + length
        if address < 0 or end > self.size_bytes:
            raise MemoryBoundsError(f"Dump out of bounds: 0x{address:08x}..0x{end:08x}")
        return bytes(self._data[address:end])

    def read(self, address: int, size: int, count_traffic: bool = True) -> int:
        mmio = self._find_mmio(address)
        if mmio is not None:
            return mmio(address, size, False, 0)
        if address < 0 or address + size > self.size_bytes:
            raise MemoryBoundsError(f"Read out of bounds at 0x{address:08x} (size={size})")
        if count_traffic:
            self.reads += 1
            self.bytes_transferred += size
        return int.from_bytes(self._data[address : address + size], "little", signed=False)

    def write(self, address: int, size: int, value: int, count_traffic: bool = True) -> None:
        mmio = self._find_mmio(address)
        if mmio is not None:
            mmio(address, size, True, value)
            return
        if address < 0 or address + size > self.size_bytes:
            raise MemoryBoundsError(f"Write out of bounds at 0x{address:08x} (size={size})")
        if count_traffic:
            self.writes += 1
            self.bytes_transferred += size
        mask = (1 << (8 * size)) - 1
        self._data[address : address + size] = (value & mask).to_bytes(size, "little", signed=False)

    def read_word(self, address: int, count_traffic: bool = False) -> int:
        return self.read(address, 4, count_traffic=count_traffic)

    def write_word(self, address: int, value: int, count_traffic: bool = False) -> None:
        self.write(address, 4, value, count_traffic=count_traffic)
