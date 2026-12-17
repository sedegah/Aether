"""Unit tests for cache geometry, replacement policies, AMAT, and 3C miss classification."""

import pytest

from engine.memory import CacheLevel, MemoryAccess, MemoryHierarchy
from shared.schemas import CacheConfig, MemoryConfig, ReplacementPolicy, WritePolicy


def test_direct_mapped_conflict_vs_two_way_lru() -> None:
    # 2 sets x 16B lines = 32B direct-mapped cache; addresses 0x00 and 0x20 map to set 0
    dm_cfg = CacheConfig(
        capacity_bytes=32, line_size_bytes=16, associativity=1, replacement=ReplacementPolicy.LRU
    )
    two_way_cfg = CacheConfig(
        capacity_bytes=32, line_size_bytes=16, associativity=2, replacement=ReplacementPolicy.LRU
    )
    dm = CacheLevel("L1D", dm_cfg)
    tw = CacheLevel("L1D", two_way_cfg)

    trace = [0x00, 0x20, 0x00, 0x20, 0x00, 0x20]
    for addr in trace:
        dm.access(addr, is_write=False)
        tw.access(addr, is_write=False)

    dm_stats = dm.stats()
    tw_stats = tw.stats()
    assert dm_stats.misses == 6
    assert dm_stats.compulsory_misses == 2
    assert dm_stats.conflict_misses == 4
    assert dm_stats.compulsory_misses + dm_stats.capacity_misses + dm_stats.conflict_misses == dm_stats.misses

    assert tw_stats.misses == 2
    assert tw_stats.hits == 4
    assert tw_stats.conflict_misses == 0


def test_fifo_vs_lru_eviction_difference() -> None:
    # 1 set, 2 ways, 16B lines; trace 0x00, 0x10, 0x00 (refresh!), 0x20, 0x00
    lru = CacheLevel(
        "L1D",
        CacheConfig(
            capacity_bytes=32, line_size_bytes=16, associativity=2, replacement=ReplacementPolicy.LRU
        ),
    )
    fifo = CacheLevel(
        "L1D",
        CacheConfig(
            capacity_bytes=32, line_size_bytes=16, associativity=2, replacement=ReplacementPolicy.FIFO
        ),
    )
    for addr in (0x00, 0x10, 0x00, 0x20, 0x00):
        lru.access(addr, False)
        fifo.access(addr, False)
    # LRU keeps 0x00 on 0x20 insert (hits on final 0x00 -> 2 hits)
    assert lru.hits == 2
    # FIFO evicts 0x00 on 0x20 insert (misses on final 0x00 -> 1 hit)
    assert fifo.hits == 1


def test_multilevel_amat_analytical_formula() -> None:
    cfg = MemoryConfig(
        ram_latency_cycles=40,
        l1i=CacheConfig(enabled=False),
        l1d=CacheConfig(capacity_bytes=64, line_size_bytes=16, associativity=1, hit_latency_cycles=1),
        l2=CacheConfig(
            enabled=True,
            capacity_bytes=256,
            line_size_bytes=16,
            associativity=2,
            hit_latency_cycles=6,
            write_policy=WritePolicy.WRITE_BACK,
        ),
    )
    mem = MemoryHierarchy(cfg)
    # Access 4 distinct cache lines twice: first 4 miss L1 & L2, next 4 hit L1
    for addr in (0x00, 0x10, 0x20, 0x30, 0x00, 0x10, 0x20, 0x30):
        mem.access(MemoryAccess(addr, 4, is_write=False, source="MEM"))

    # R_miss_L1 = 0.5, R_local_L2 = 1.0 => AMAT = 1 + 0.5 * (6 + 1.0 * 40) = 24.0
    assert mem.amat_cycles() == pytest.approx(24.0)
