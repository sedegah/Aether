"""Configurable set-associative cache with 3C shadow miss classification."""

from __future__ import annotations

import math
import random
from collections import OrderedDict
from dataclasses import dataclass

from shared.schemas import CacheConfig, CacheStats, WritePolicy

from .replacement import ReplacementTracker, make_tracker


@dataclass(slots=True)
class CacheLine:
    valid: bool = False
    dirty: bool = False
    tag: int = 0


class Shadow3CClassifier:
    """Classifies cache misses into Compulsory, Capacity, and Conflict."""

    def __init__(self, capacity_bytes: int, line_size_bytes: int) -> None:
        self.line_size = line_size_bytes
        self.fa_lines = max(1, capacity_bytes // line_size_bytes)
        self._seen_blocks: set[int] = set()
        self._fa_lru: OrderedDict[int, None] = OrderedDict()
        self.compulsory = 0
        self.capacity = 0
        self.conflict = 0

    def observe(self, address: int, actual_hit: bool) -> None:
        block = address // self.line_size
        first_seen = block not in self._seen_blocks
        if first_seen:
            self._seen_blocks.add(block)

        fa_hit = block in self._fa_lru
        if fa_hit:
            self._fa_lru.move_to_end(block)
        else:
            if len(self._fa_lru) >= self.fa_lines:
                self._fa_lru.popitem(last=False)
            self._fa_lru[block] = None

        if not actual_hit:
            if first_seen:
                self.compulsory += 1
            elif not fa_hit:
                self.capacity += 1
            else:
                self.conflict += 1


class CacheLevel:
    """Set-associative cache level tracking hits, misses, writebacks, and 3C breakdown."""

    def __init__(self, name: str, config: CacheConfig, seed: int = 42, track_3c: bool = True) -> None:
        self.name = name
        self.config = config
        self.line_size = config.line_size_bytes
        self.num_lines = max(1, config.capacity_bytes // config.line_size_bytes)
        self.associativity = min(config.associativity, self.num_lines)
        self.num_sets = max(1, self.num_lines // self.associativity)

        self.offset_bits = int(math.log2(self.line_size))
        self.index_bits = int(math.log2(self.num_sets)) if self.num_sets > 1 else 0
        self.index_mask = self.num_sets - 1

        rng = random.Random(seed)
        self._sets: list[list[CacheLine]] = [
            [CacheLine() for _ in range(self.associativity)] for _ in range(self.num_sets)
        ]
        self._trackers: list[ReplacementTracker] = [
            make_tracker(config.replacement, self.associativity, rng) for _ in range(self.num_sets)
        ]
        self._shadow = Shadow3CClassifier(config.capacity_bytes, self.line_size) if track_3c else None

        self.accesses = 0
        self.hits = 0
        self.misses = 0
        self.writebacks = 0
        self.bytes_transferred = 0

    def decompose(self, address: int) -> tuple[int, int, int]:
        offset = address & (self.line_size - 1)
        set_idx = (address >> self.offset_bits) & self.index_mask
        tag = address >> (self.offset_bits + self.index_bits)
        return tag, set_idx, offset

    def access(self, address: int, is_write: bool) -> tuple[bool, bool]:
        """Execute a cache lookup/update. Returns (hit, evicted_dirty_line)."""
        self.accesses += 1
        tag, set_idx, _ = self.decompose(address)
        lines = self._sets[set_idx]
        tracker = self._trackers[set_idx]

        for way, line in enumerate(lines):
            if line.valid and line.tag == tag:
                self.hits += 1
                tracker.on_access(way)
                if is_write and self.config.write_policy == WritePolicy.WRITE_BACK:
                    line.dirty = True
                elif is_write and self.config.write_policy == WritePolicy.WRITE_THROUGH:
                    self.bytes_transferred += 4
                if self._shadow is not None:
                    self._shadow.observe(address, actual_hit=True)
                return True, False

        self.misses += 1
        if self._shadow is not None:
            self._shadow.observe(address, actual_hit=False)

        if is_write and not self.config.write_allocate:
            self.bytes_transferred += 4
            return False, False

        victim_way = next((i for i, ln in enumerate(lines) if not ln.valid), None)
        if victim_way is None:
            victim_way = tracker.select_victim()

        victim = lines[victim_way]
        dirty_evict = victim.valid and victim.dirty
        if dirty_evict:
            self.writebacks += 1
            self.bytes_transferred += self.line_size

        victim.valid = True
        victim.tag = tag
        victim.dirty = is_write and self.config.write_policy == WritePolicy.WRITE_BACK
        self.bytes_transferred += self.line_size
        tracker.on_insert(victim_way)
        return False, dirty_evict

    def stats(self) -> CacheStats:
        hit_rate = self.hits / self.accesses if self.accesses else 0.0
        miss_rate = self.misses / self.accesses if self.accesses else 0.0
        return CacheStats(
            name=self.name,
            accesses=self.accesses,
            hits=self.hits,
            misses=self.misses,
            hit_rate=round(hit_rate, 6),
            miss_rate=round(miss_rate, 6),
            writebacks=self.writebacks,
            bytes_transferred=self.bytes_transferred,
            compulsory_misses=self._shadow.compulsory if self._shadow else 0,
            capacity_misses=self._shadow.capacity if self._shadow else 0,
            conflict_misses=self._shadow.conflict if self._shadow else 0,
        )
