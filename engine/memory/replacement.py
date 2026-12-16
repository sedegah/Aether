"""Cache replacement policies: LRU, FIFO, and seeded Random."""

from __future__ import annotations

import random
from abc import ABC, abstractmethod
from collections import deque

from shared.schemas import ReplacementPolicy


class ReplacementTracker(ABC):
    """Per-set victim selection and access tracking."""

    @abstractmethod
    def on_access(self, way: int) -> None: ...

    @abstractmethod
    def on_insert(self, way: int) -> None: ...

    @abstractmethod
    def select_victim(self) -> int: ...


class LRUPolicy(ReplacementTracker):
    def __init__(self, ways: int) -> None:
        self._order: list[int] = list(range(ways))

    def on_access(self, way: int) -> None:
        if way in self._order:
            self._order.remove(way)
        self._order.append(way)

    def on_insert(self, way: int) -> None:
        self.on_access(way)

    def select_victim(self) -> int:
        return self._order[0]


class FIFOPolicy(ReplacementTracker):
    def __init__(self, ways: int) -> None:
        self._queue: deque[int] = deque(range(ways))

    def on_access(self, way: int) -> None:
        pass

    def on_insert(self, way: int) -> None:
        if way in self._queue:
            self._queue.remove(way)
        self._queue.append(way)

    def select_victim(self) -> int:
        return self._queue[0]


class RandomPolicy(ReplacementTracker):
    def __init__(self, ways: int, rng: random.Random) -> None:
        self._ways = ways
        self._rng = rng

    def on_access(self, way: int) -> None:
        pass

    def on_insert(self, way: int) -> None:
        pass

    def select_victim(self) -> int:
        return self._rng.randrange(self._ways)


def make_tracker(policy: ReplacementPolicy, ways: int, rng: random.Random) -> ReplacementTracker:
    if policy == ReplacementPolicy.LRU:
        return LRUPolicy(ways)
    if policy == ReplacementPolicy.FIFO:
        return FIFOPolicy(ways)
    return RandomPolicy(ways, rng)
