"""Health-aware facade: fall back to per-process memory when Redis stumbles.

A Redis blip during a master/slave switch must not turn one user request into a
500. The facade catches transport errors, sends new writes to an
``InMemoryBlackboard`` while degraded, and probes Redis again after a cooldown.

Reads are routed by where a handle was issued, not by current health. The
fallback issues versions above ``LOCAL_VERSION_BASE``, so a pinned handle names
its own store: ``bb://x@v3`` always goes to Redis, ``bb://x@v1000000001``
always goes to the fallback. Without that, recovery would flip reads back to
Redis and every handle written while degraded would turn into
``MissingRefError`` in the middle of the request.

Honest limitation: Redis handles written before the outage are unreadable while
degraded and come back on recovery. Degraded-phase writes stay in this process
and are not replayed into Redis, so other nodes never see them.
"""

from __future__ import annotations

import asyncio
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

from muti_agent.blackboard.inmemory import InMemoryBlackboard
from muti_agent.blackboard.models import (
    LOCAL_VERSION_BASE,
    RankedRef,
    Ref,
    ResolvedEntry,
    Slot,
    SlotHistory,
    SlotSummary,
    VersionMeta,
)
from muti_agent.blackboard.ports import Blackboard

# redis.exceptions.ConnectionError / TimeoutError do not inherit from the
# builtins. In production pass ``retryable=(RedisConnectionError,
# RedisTimeoutError, OSError)`` from the redis package.
DEFAULT_RETRYABLE: tuple[type[BaseException], ...] = (
    ConnectionError,
    TimeoutError,
    OSError,
)

_UNAVAILABLE = object()


@dataclass(frozen=True)
class HealthPolicy:
    probe_timeout_s: float = 0.25
    cooldown_s: float = 5.0


@dataclass
class FacadeStats:
    primary_ok: int = 0
    fallback_used: int = 0
    degraded: bool = False
    last_error: str | None = None
    degraded_since: float | None = None
    cooldown_until: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "primary_ok": self.primary_ok,
            "fallback_used": self.fallback_used,
            "degraded": self.degraded,
            "last_error": self.last_error,
            "degraded_since": self.degraded_since,
            "cooldown_until": self.cooldown_until,
        }


class BlackboardFacade:
    def __init__(
        self,
        primary: Blackboard,
        fallback: Blackboard | None = None,
        *,
        retryable: tuple[type[BaseException], ...] = DEFAULT_RETRYABLE,
        policy: HealthPolicy | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if fallback is None:
            fallback = InMemoryBlackboard(
                f"{primary.trace_id}_fallback", version_base=LOCAL_VERSION_BASE
            )
        elif getattr(fallback, "version_base", LOCAL_VERSION_BASE) < LOCAL_VERSION_BASE:
            raise ValueError(
                "fallback must issue versions above LOCAL_VERSION_BASE so its "
                "handles cannot collide with Redis handles"
            )
        self.primary = primary
        self.fallback = fallback
        self._retryable = retryable
        self._policy = policy or HealthPolicy()
        self._clock = clock
        self._degraded_until = 0.0
        self._stats = FacadeStats()
        self._local_slots: set[Slot] = set()
        # Slots whose newest write landed in the fallback; unpinned reads of
        # these resolve locally even after Redis recovers.
        self._local_latest: set[Slot] = set()

    @property
    def trace_id(self) -> str:
        return self.primary.trace_id

    @property
    def stats(self) -> FacadeStats:
        return self._stats

    @property
    def degraded(self) -> bool:
        return self._stats.degraded

    # -- writes --------------------------------------------------------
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
        ref: Ref = await self._call(
            "write",
            slot,
            value,
            summary=summary,
            source=source,
            kind=kind,
            score=score,
            ttl_s=ttl_s,
        )
        if ref.is_local():
            self._local_slots.add(slot)
            self._local_latest.add(slot)
        else:
            self._local_latest.discard(slot)
        return ref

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
        # No fallback: restoring Redis-range versions into process memory would
        # create handles that route to Redis and then miss. Resume must retry.
        return await self.primary.restore(
            slot, version, value, meta=meta, score=score, ttl_s=ttl_s
        )

    # -- single-ref reads ----------------------------------------------
    async def read(self, ref: Ref) -> Any:
        return await self._route(ref, "read", ref)

    async def exists(self, ref: Ref) -> bool:
        return await self._route(ref, "exists", ref)

    async def meta(self, ref: Ref) -> VersionMeta:
        return await self._route(ref, "meta", ref)

    async def set_score(self, ref: Ref, score: float) -> None:
        await self._route(ref, "set_score", ref, score)

    async def get_score(self, ref: Ref) -> float | None:
        return await self._route(ref, "get_score", ref)

    async def latest_version(self, slot: Slot) -> int | None:
        if slot in self._local_latest:
            return await self._fallback_call("latest_version", slot)
        return await self._call("latest_version", slot)

    async def read_many(self, refs: Sequence[Ref]) -> list[ResolvedEntry]:
        unique: list[Ref] = []
        seen: set[str] = set()
        for ref in refs:
            if ref.handle not in seen:
                seen.add(ref.handle)
                unique.append(ref)
        local = [ref for ref in unique if self._is_local(ref)]
        remote = [ref for ref in unique if not self._is_local(ref)]
        entries: list[ResolvedEntry] = []
        if remote:
            entries.extend(await self._call("read_many", remote))
        if local:
            entries.extend(await self._fallback_call("read_many", local))
        by_handle = {entry.requested.handle: entry for entry in entries}
        return [by_handle[ref.handle] for ref in unique]

    # -- merged views --------------------------------------------------
    async def best_version(self, slot: Slot) -> RankedRef | None:
        remote = await self._remote("best_version", slot)
        candidates = [] if remote is _UNAVAILABLE else [remote]
        if slot in self._local_slots:
            candidates.append(await self._fallback_call("best_version", slot))
        ranked = [item for item in candidates if item is not None]
        if not ranked:
            return None
        return max(ranked, key=lambda item: (item.score, item.ref.version or 0))

    async def list_slots(self) -> list[Slot]:
        remote = await self._remote("list_slots")
        slots = set(self._local_slots)
        if remote is not _UNAVAILABLE:
            slots.update(remote)
        return sorted(slots)

    async def latest_summaries(self, *, limit: int | None = None) -> list[SlotSummary]:
        if not self._local_slots:
            return await self._call("latest_summaries", limit=limit)
        remote = await self._remote("latest_summaries", limit=limit)
        local = await self._fallback_call("latest_summaries", limit=None)
        by_slot: dict[Slot, SlotSummary] = {}
        if remote is not _UNAVAILABLE:
            for item in remote:
                by_slot[item.ref.slot] = item
        for item in local:
            if item.ref.slot in self._local_latest or item.ref.slot not in by_slot:
                by_slot[item.ref.slot] = item
        merged = sorted(by_slot.values(), key=lambda item: item.updated_at, reverse=True)
        return merged if limit is None else merged[: max(limit, 0)]

    async def version_history(
        self, *, include_payload: bool = False
    ) -> list[SlotHistory]:
        if not self._local_slots:
            return await self._call("version_history", include_payload=include_payload)
        remote = await self._remote("version_history", include_payload=include_payload)
        local = await self._fallback_call(
            "version_history", include_payload=include_payload
        )
        merged: dict[Slot, SlotHistory] = {}
        if remote is not _UNAVAILABLE:
            for history in remote:
                merged[history.slot] = history
        for history in local:
            other = merged.get(history.slot)
            if other is None:
                merged[history.slot] = history
                continue
            latest = (
                history.latest_version
                if history.slot in self._local_latest
                else other.latest_version
            )
            versions = sorted(
                (*other.versions, *history.versions),
                key=lambda record: record.version,
                reverse=True,
            )
            merged[history.slot] = SlotHistory(
                slot=history.slot, latest_version=latest, versions=tuple(versions)
            )
        return [merged[slot] for slot in sorted(merged)]

    async def ping(self) -> bool:
        return await self._probe()

    async def healthcheck(self) -> bool:
        if not self._stats.degraded:
            return True
        if await self._probe():
            self._restore()
            return True
        return False

    # -- routing -------------------------------------------------------
    def _is_local(self, ref: Ref) -> bool:
        if ref.version is not None:
            return ref.version > LOCAL_VERSION_BASE
        return ref.slot in self._local_latest

    async def _route(self, ref: Ref, op: str, *args: Any) -> Any:
        if self._is_local(ref):
            return await self._fallback_call(op, *args)
        return await self._call(op, *args)

    # -- degrade machinery ---------------------------------------------
    async def _call(self, op: str, *args: Any, **kwargs: Any) -> Any:
        result = await self._remote(op, *args, **kwargs)
        if result is _UNAVAILABLE:
            return await self._fallback_call(op, *args, **kwargs)
        return result

    async def _remote(self, op: str, *args: Any, **kwargs: Any) -> Any:
        if self._stats.degraded:
            if self._clock() >= self._degraded_until and await self._probe():
                self._restore()
            else:
                self._extend_cooldown()
                return _UNAVAILABLE
        try:
            result = await getattr(self.primary, op)(*args, **kwargs)
        except BaseException as exc:
            if not self._is_retryable(exc):
                raise
            self._mark_degraded(exc)
            return _UNAVAILABLE
        self._stats.primary_ok += 1
        return result

    async def _fallback_call(self, op: str, *args: Any, **kwargs: Any) -> Any:
        self._stats.fallback_used += 1
        return await getattr(self.fallback, op)(*args, **kwargs)

    async def _probe(self) -> bool:
        try:
            await asyncio.wait_for(
                self.primary.ping(), timeout=self._policy.probe_timeout_s
            )
        except BaseException as exc:
            if isinstance(exc, asyncio.CancelledError):
                raise
            return False
        return True

    def _is_retryable(self, exc: BaseException) -> bool:
        if isinstance(exc, asyncio.CancelledError):
            return False
        return isinstance(exc, self._retryable) or isinstance(
            exc, asyncio.TimeoutError
        )

    def _mark_degraded(self, exc: BaseException) -> None:
        now = self._clock()
        self._stats.degraded = True
        self._stats.degraded_since = now
        self._stats.cooldown_until = now + self._policy.cooldown_s
        self._stats.last_error = f"{type(exc).__name__}: {exc}"
        self._degraded_until = now + self._policy.cooldown_s

    def _extend_cooldown(self) -> None:
        now = self._clock()
        self._degraded_until = now + self._policy.cooldown_s
        self._stats.cooldown_until = self._degraded_until

    def _restore(self) -> None:
        self._stats.degraded = False
        self._stats.degraded_since = None
        self._stats.cooldown_until = None
        self._degraded_until = 0.0
