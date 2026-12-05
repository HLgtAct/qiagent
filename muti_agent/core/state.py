"""Shared state (blackboard) that survives across turns and child agents."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class StateEntry:
    value: Any
    source: str
    updated_at: float


class SharedState:
    """Structured facts live here, not in prose the orchestrator has to retell."""

    def __init__(self) -> None:
        self._entries: dict[str, StateEntry] = {}
        self.revision = 0

    def get(self, key: str, default: Any = None) -> Any:
        entry = self._entries.get(key)
        return default if entry is None else entry.value

    def set(self, key: str, value: Any, *, source: str = "orchestrator") -> StateEntry:
        entry = StateEntry(value=value, source=source, updated_at=time.time())
        self._entries[key] = entry
        self.revision += 1
        return entry

    def delete(self, key: str) -> bool:
        if key not in self._entries:
            return False
        del self._entries[key]
        self.revision += 1
        return True

    def entries(self) -> dict[str, StateEntry]:
        return dict(self._entries)

    def snapshot(self) -> dict[str, Any]:
        return {key: entry.value for key, entry in self._entries.items()}

    def restore(self, snapshot: dict[str, Any], *, source: str = "restore") -> None:
        self._entries = {
            key: StateEntry(value=value, source=source, updated_at=time.time())
            for key, value in snapshot.items()
        }
        self.revision += 1
