"""Per-key asyncio locks shared by the repository, event log, and snapshots."""

from __future__ import annotations

import asyncio


class KeyLocks:
    """Lazily created ``asyncio.Lock`` per key.

    The repository, event log, and snapshot writer are expected to share one
    instance so that appends and reads for the same thread serialise.
    """

    def __init__(self) -> None:
        self._locks: dict[str, asyncio.Lock] = {}

    def get(self, key: str) -> asyncio.Lock:
        lock = self._locks.get(key)
        if lock is None:
            lock = asyncio.Lock()
            self._locks[key] = lock
        return lock
