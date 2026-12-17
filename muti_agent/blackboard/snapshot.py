"""HITL pause/resume: archive the whole blackboard and warm it back up.

Sliding TTLs are wrong for workflows that park on human approval. Before the run
suspends, ``pause`` copies every live version (payload, metadata, critic score)
out of Redis; ``resume`` replays them into a fresh blackboard under their
original version numbers. Handles already quoted in the conversation, such as
``bb://drafts/answer@v3``, therefore keep resolving to the same bytes; a
re-numbering resume would silently point them at a different version.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, Protocol

from muti_agent.blackboard.models import Slot, VersionMeta
from muti_agent.blackboard.ports import Blackboard


@dataclass(frozen=True)
class SlotSnapshot:
    slot: Slot
    version: int
    meta: VersionMeta
    value: Any
    score: float | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "slot": self.slot.member,
            "version": self.version,
            "meta": self.meta.to_dict(),
            "value": self.value,
            "score": self.score,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> SlotSnapshot:
        return cls(
            slot=Slot.parse_member(str(data["slot"])),
            version=int(data["version"]),
            meta=VersionMeta.from_dict(dict(data["meta"])),
            value=data.get("value"),
            score=None if data.get("score") is None else float(data["score"]),
        )


@dataclass(frozen=True)
class TraceSnapshot:
    trace_id: str
    created_at: float
    slots: tuple[SlotSnapshot, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "trace_id": self.trace_id,
            "created_at": self.created_at,
            "slots": [item.to_dict() for item in self.slots],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> TraceSnapshot:
        return cls(
            trace_id=str(data["trace_id"]),
            created_at=float(data.get("created_at", 0.0)),
            slots=tuple(
                SlotSnapshot.from_dict(item)
                for item in data.get("slots", [])
                if isinstance(item, dict)
            ),
        )


class SnapshotStore(Protocol):
    async def save(self, snapshot: TraceSnapshot) -> None: ...

    async def load(self, trace_id: str) -> TraceSnapshot | None: ...


class InMemorySnapshotStore:
    """Stand-in for PostgreSQL/MySQL in production."""

    def __init__(self) -> None:
        self._items: dict[str, TraceSnapshot] = {}

    async def save(self, snapshot: TraceSnapshot) -> None:
        self._items[snapshot.trace_id] = snapshot

    async def load(self, trace_id: str) -> TraceSnapshot | None:
        return self._items.get(trace_id)


class SnapshotService:
    def __init__(self, store: SnapshotStore) -> None:
        self._store = store

    async def pause(self, blackboard: Blackboard) -> TraceSnapshot:
        # Every version and score is archived, not just the latest: Best-of-N
        # downgrade must still find the historical best after a resume.
        history = await blackboard.version_history(include_payload=True)
        entries: list[SlotSnapshot] = []
        for slot_history in history:
            for record in sorted(slot_history.versions, key=lambda item: item.version):
                entries.append(
                    SlotSnapshot(
                        slot=slot_history.slot,
                        version=record.version,
                        meta=record.meta,
                        value=record.value,
                        score=record.score,
                    )
                )
        snapshot = TraceSnapshot(
            trace_id=blackboard.trace_id,
            created_at=time.time(),
            slots=tuple(entries),
        )
        await self._store.save(snapshot)
        return snapshot

    async def resume(self, blackboard: Blackboard, snapshot: TraceSnapshot) -> int:
        """Replay every archived version; returns how many were written.

        Idempotent: versions that already exist are skipped, so a resume that
        failed halfway can simply be retried.
        """

        restored = 0
        for item in snapshot.slots:
            if await blackboard.restore(
                item.slot,
                item.version,
                item.value,
                meta=item.meta,
                score=item.score,
            ):
                restored += 1
        return restored
