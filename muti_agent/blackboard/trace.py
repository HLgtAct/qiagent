"""Offline trace export for bad-case review and fine-tuning data.

Export happens before TTL expiry. The record contains every version's metadata
and score, and optionally the full payload.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, Protocol

from muti_agent.blackboard.models import SlotHistory


class HistoryReader(Protocol):
    trace_id: str

    async def version_history(
        self, *, include_payload: bool = False
    ) -> list[SlotHistory]: ...


@dataclass(frozen=True)
class TraceRecord:
    trace_id: str
    exported_at: float
    slots: tuple[SlotHistory, ...]
    payload_included: bool = False

    @property
    def version_count(self) -> int:
        return sum(len(history.versions) for history in self.slots)

    def to_dict(self) -> dict[str, Any]:
        return {
            "trace_id": self.trace_id,
            "exported_at": self.exported_at,
            "payload_included": self.payload_included,
            "slots": [
                {
                    "slot": history.slot.member,
                    "latest_version": history.latest_version,
                    "versions": [
                        {
                            "version": record.version,
                            "meta": record.meta.to_dict(),
                            "score": record.score,
                            "value": record.value,
                        }
                        for record in history.versions
                    ],
                }
                for history in self.slots
            ],
        }


class TraceSink(Protocol):
    async def write(self, record: TraceRecord) -> None: ...


class MemoryTraceSink:
    def __init__(self) -> None:
        self.records: list[TraceRecord] = []

    async def write(self, record: TraceRecord) -> None:
        self.records.append(record)


class TraceExporter:
    def __init__(
        self,
        reader: HistoryReader,
        sink: TraceSink,
        *,
        include_payload: bool = True,
    ) -> None:
        self._reader = reader
        self._sink = sink
        self._include_payload = include_payload

    async def export(self) -> TraceRecord:
        history = await self._reader.version_history(
            include_payload=self._include_payload
        )
        record = TraceRecord(
            trace_id=self._reader.trace_id,
            exported_at=time.time(),
            slots=tuple(history),
            payload_included=self._include_payload,
        )
        await self._sink.write(record)
        return record
