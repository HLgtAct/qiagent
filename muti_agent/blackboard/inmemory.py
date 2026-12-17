"""In-process blackboard with the same contract as RedisBlackboard.

It is the degrade target when Redis is unreachable, and the resume target in
the snapshot demo. TTLs are intentionally ignored: the fallback only has to keep
one in-flight request alive.
"""

from __future__ import annotations

import time
from collections.abc import Sequence
from typing import Any

from muti_agent.blackboard.codec import (
    encode_bytes,
    json_bytes,
    json_loads,
    normalize_summary,
)
from muti_agent.blackboard.errors import MissingRefError
from muti_agent.blackboard.models import (
    RankedRef,
    Ref,
    ResolvedEntry,
    Slot,
    SlotHistory,
    SlotSummary,
    VersionMeta,
    VersionRecord,
)


class InMemoryBlackboard:
    def __init__(self, trace_id: str = "memory", *, version_base: int = 0) -> None:
        if version_base < 0:
            raise ValueError("version_base must be >= 0")
        self.trace_id = trace_id
        self.version_base = version_base
        self._entries: dict[Slot, dict[int, tuple[VersionMeta, Any]]] = {}
        self._scores: dict[Slot, dict[int, float]] = {}
        self._seq: dict[Slot, int] = {}

    async def write(
        self,
        slot: Slot,
        value: Any,
        *,
        summary: str,
        source: str,
        kind: str = "json",
        score: float | None = None,
        ttl_s: int | None = None,
    ) -> Ref:
        version = self._seq.get(slot, self.version_base) + 1
        self._seq[slot] = version
        self._store(slot, version, value, summary=summary, source=source, kind=kind,
                    created_at=time.time(), score=score)
        return Ref(slot=slot, version=version)

    async def restore(
        self,
        slot: Slot,
        version: int,
        value: Any,
        *,
        meta: VersionMeta,
        score: float | None = None,
        ttl_s: int | None = None,
    ) -> bool:
        if version < 1:
            raise ValueError("version must be >= 1")
        if version in self._entries.get(slot, {}):
            return False
        self._store(slot, version, value, summary=meta.summary, source=meta.source,
                    kind=meta.kind, created_at=meta.created_at, score=score)
        self._seq[slot] = max(self._seq.get(slot, 0), version)
        return True

    def _store(
        self,
        slot: Slot,
        version: int,
        value: Any,
        *,
        summary: str,
        source: str,
        kind: str,
        created_at: float,
        score: float | None,
    ) -> None:
        # Round-trip through JSON so callers cannot mutate stored state and the
        # in-memory backend enforces the same serialization contract as Redis.
        normalized = json_loads(json_bytes(value))
        raw_bytes = json_bytes(normalized)
        meta = VersionMeta(
            version=version,
            summary=normalize_summary(summary, normalized),
            source=source,
            kind=kind,
            created_at=created_at,
            size_bytes=len(raw_bytes),
            compressed_bytes=len(encode_bytes(raw_bytes)),
            storage="memory",
        )
        self._entries.setdefault(slot, {})[version] = (meta, normalized)
        if score is not None:
            self._scores.setdefault(slot, {})[version] = float(score)

    def _resolve_version(self, ref: Ref) -> int:
        if ref.version is not None:
            return ref.version
        version = self._seq.get(ref.slot)
        if version is None:
            raise MissingRefError(ref.handle)
        return version

    async def read(self, ref: Ref) -> Any:
        version = self._resolve_version(ref)
        entry = self._entries.get(ref.slot, {}).get(version)
        if entry is None:
            raise MissingRefError(f"bb://{ref.slot.member}@v{version}")
        return entry[1]

    async def read_many(self, refs: Sequence[Ref]) -> list[ResolvedEntry]:
        entries: list[ResolvedEntry] = []
        for ref in refs:
            version = self._resolve_version(ref)
            entries.append(
                ResolvedEntry(requested=ref, version=version, value=await self.read(ref))
            )
        return entries

    async def exists(self, ref: Ref) -> bool:
        versions = self._entries.get(ref.slot, {})
        if ref.version is not None:
            return ref.version in versions
        return bool(versions)

    async def meta(self, ref: Ref) -> VersionMeta:
        version = self._resolve_version(ref)
        entry = self._entries.get(ref.slot, {}).get(version)
        if entry is None:
            raise MissingRefError(f"bb://{ref.slot.member}@v{version}")
        return entry[0]

    async def latest_version(self, slot: Slot) -> int | None:
        return self._seq.get(slot)

    async def set_score(self, ref: Ref, score: float) -> None:
        version = self._resolve_version(ref)
        if version not in self._entries.get(ref.slot, {}):
            raise MissingRefError(f"bb://{ref.slot.member}@v{version}")
        self._scores.setdefault(ref.slot, {})[version] = float(score)

    async def get_score(self, ref: Ref) -> float | None:
        version = self._resolve_version(ref)
        return self._scores.get(ref.slot, {}).get(version)

    async def best_version(self, slot: Slot) -> RankedRef | None:
        scores = self._scores.get(slot, {})
        if not scores:
            return None
        # Same tie-break as the Redis rank ZSet: equal scores go to the newer
        # version.
        version, score = max(scores.items(), key=lambda item: (item[1], item[0]))
        return RankedRef(ref=Ref(slot=slot, version=version), score=score)

    async def list_slots(self) -> list[Slot]:
        return sorted(slot for slot, versions in self._entries.items() if versions)

    async def latest_summaries(self, *, limit: int | None = None) -> list[SlotSummary]:
        summaries: list[SlotSummary] = []
        for slot in await self.list_slots():
            version = self._seq.get(slot)
            if version is None:
                continue
            entry = self._entries[slot].get(version)
            if entry is None:
                continue
            meta = entry[0]
            summaries.append(
                SlotSummary(
                    ref=Ref(slot=slot, version=version),
                    summary=meta.summary,
                    source=meta.source,
                    kind=meta.kind,
                    updated_at=meta.created_at,
                    storage=meta.storage,
                )
            )
        summaries.sort(key=lambda item: item.updated_at, reverse=True)
        if limit is not None:
            summaries = summaries[: max(limit, 0)]
        return summaries

    async def version_history(
        self, *, include_payload: bool = False
    ) -> list[SlotHistory]:
        histories: list[SlotHistory] = []
        for slot in await self.list_slots():
            records: list[VersionRecord] = []
            for version in sorted(self._entries[slot], reverse=True):
                meta, value = self._entries[slot][version]
                records.append(
                    VersionRecord(
                        version=version,
                        meta=meta,
                        score=self._scores.get(slot, {}).get(version),
                        value=value if include_payload else None,
                    )
                )
            histories.append(
                SlotHistory(
                    slot=slot,
                    latest_version=self._seq.get(slot),
                    versions=tuple(records),
                )
            )
        return histories

    async def purge(self) -> None:
        self._entries.clear()
        self._scores.clear()
        self._seq.clear()

    async def ping(self) -> bool:
        return True
