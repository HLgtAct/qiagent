"""Health-aware facade: fall back to per-process memory when Redis stumbles.

A Redis blip during a master/slave switch must not turn one user request into a
500. The facade catches transport errors, switches to ``InMemoryBlackboard`` for
the rest of the request, and probes Redis again after a cooldown.

Honest limitation: handles written by the primary before the switch are not in
the fallback. Reads of those handles fail with ``MissingRefError``. The request
can finish, but cross-node sharing is gone until Redis returns. Writes made while
degraded stay in the fallback and are not replayed into Redis on recovery, so
treat degraded-phase handles as request-local.
"""

from __future__ import annotations

import asyncio
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

from muti_agent.blackboard.models import (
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
        fallback: Blackboard,
        *,
        retryable: tuple[type[BaseException], ...] = DEFAULT_RETRYABLE,
        policy: HealthPolicy | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.primary = primary
        self.fallback = fallback
        self._retryable = retryable
        self._policy = policy or HealthPolicy()
        self._clock = clock
        self._degraded_until = 0.0
        self._stats = FacadeStats()

    @property
    def trace_id(self) -> str:
        return self.primary.trace_id

    @property
    def stats(self) -> FacadeStats:
        return self._stats

    @property
    def degraded(self) -> bool:
        return self._stats.degraded

    # -- public surface (same contract as Blackboard) ------------------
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
        return await self._call(
            "write",
            slot,
            value,
            summary=summary,
            source=source,
            kind=kind,
            score=score,
            ttl_s=ttl_s,
        )

    async def read(self, ref: Ref) -> Any:
        return await self._call("read", ref)

    async def read_many(self, refs: Sequence[Ref]) -> list[ResolvedEntry]:
        return await self._call("read_many", refs)

    async def exists(self, ref: Ref) -> bool:
        return await self._call("exists", ref)

    async def meta(self, ref: Ref) -> VersionMeta:
        return await self._call("meta", ref)

    async def latest_version(self, slot: Slot) -> int | None:
        return await self._call("latest_version", slot)

    async def set_score(self, ref: Ref, score: float) -> None:
        await self._call("set_score", ref, score)

    async def get_score(self, ref: Ref) -> float | None:
        return await self._call("get_score", ref)

    async def best_version(self, slot: Slot) -> RankedRef | None:
        return await self._call("best_version", slot)

    async def list_slots(self) -> list[Slot]:
        return await self._call("list_slots")

    async def latest_summaries(self, *, limit: int | None = None) -> list[SlotSummary]:
        return await self._call("latest_summaries", limit=limit)

    async def version_history(
        self, *, include_payload: bool = False
    ) -> list[SlotHistory]:
        return await self._call(
            "version_history", include_payload=include_payload
        )

    async def ping(self) -> bool:
        return await self._probe()

    async def healthcheck(self) -> bool:
        if not self._stats.degraded:
            return True
        if await self._probe():
            self._restore()
            return True
        return False

    # -- degrade machinery ---------------------------------------------
    async def _call(self, op: str, *args: Any, **kwargs: Any) -> Any:
        if self._stats.degraded:
            if self._clock() >= self._degraded_until and await self._probe():
                self._restore()
            else:
                self._extend_cooldown()
                return await self._fallback_call(op, *args, **kwargs)

        try:
            result = await getattr(self.primary, op)(*args, **kwargs)
        except BaseException as exc:
            if not self._is_retryable(exc):
                raise
            self._mark_degraded(exc)
            return await self._fallback_call(op, *args, **kwargs)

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
