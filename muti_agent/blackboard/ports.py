"""Interfaces the blackboard depends on.

``RedisLike`` mirrors the async redis-py surface closely enough that production
code can inject ``redis.asyncio.Redis`` unchanged, while ``FakeRedis`` (in
``fake.py``) satisfies it in-process for reading and demos. Nothing here imports
redis-py, so the package keeps its standard-library-only promise.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any, Protocol

from muti_agent.blackboard.models import (
    RankedRef,
    Ref,
    ResolvedEntry,
    Slot,
    SlotHistory,
    SlotSummary,
    VersionMeta,
)


class RedisPipeline(Protocol):
    def get(self, name: str) -> RedisPipeline: ...

    def set(
        self,
        name: str,
        value: Any,
        *,
        ex: int | None = None,
        px: int | None = None,
        nx: bool = False,
    ) -> RedisPipeline: ...

    def incr(self, name: str) -> RedisPipeline: ...

    def expire(self, name: str, seconds: int) -> RedisPipeline: ...

    def exists(self, *names: str) -> RedisPipeline: ...

    def delete(self, *names: str) -> RedisPipeline: ...

    def hset(self, name: str, *, mapping: Mapping[str, Any]) -> RedisPipeline: ...

    def hget(self, name: str, key: str) -> RedisPipeline: ...

    def hmget(self, name: str, keys: Sequence[str]) -> RedisPipeline: ...

    def hkeys(self, name: str) -> RedisPipeline: ...

    def zadd(self, name: str, mapping: Mapping[str, float]) -> RedisPipeline: ...

    def zrevrange(
        self, name: str, start: int, end: int, *, withscores: bool = False
    ) -> RedisPipeline: ...

    def sadd(self, name: str, *values: str) -> RedisPipeline: ...

    def smembers(self, name: str) -> RedisPipeline: ...

    async def execute(self) -> list[Any]: ...

    async def reset(self) -> None: ...

    async def __aenter__(self) -> RedisPipeline: ...

    async def __aexit__(self, *exc_info: object) -> None: ...


class RedisLike(Protocol):
    async def get(self, name: str) -> bytes | None: ...

    async def set(
        self,
        name: str,
        value: Any,
        *,
        ex: int | None = None,
        px: int | None = None,
        nx: bool = False,
        xx: bool = False,
    ) -> Any: ...

    async def incr(self, name: str) -> int: ...

    async def expire(self, name: str, seconds: int) -> bool: ...

    async def exists(self, *names: str) -> int: ...

    async def delete(self, *names: str) -> int: ...

    async def hset(self, name: str, *, mapping: Mapping[str, Any]) -> int: ...

    async def hget(self, name: str, key: str) -> bytes | None: ...

    async def hmget(self, name: str, keys: Sequence[str]) -> list[bytes | None]: ...

    async def hkeys(self, name: str) -> list[bytes]: ...

    async def hgetall(self, name: str) -> dict[bytes, bytes]: ...

    async def hexists(self, name: str, key: str) -> bool: ...

    async def zadd(self, name: str, mapping: Mapping[str, float]) -> int: ...

    async def zrevrange(
        self, name: str, start: int, end: int, *, withscores: bool = False
    ) -> list[Any]: ...

    async def zscore(self, name: str, member: str) -> float | None: ...

    async def sadd(self, name: str, *values: str) -> int: ...

    async def smembers(self, name: str) -> set[bytes]: ...

    async def eval(self, script: str, numkeys: int, *keys_and_args: Any) -> Any: ...

    def pipeline(self, transaction: bool = True) -> RedisPipeline: ...

    async def ping(self) -> bool: ...

    async def aclose(self) -> None: ...


class ObjectStore(Protocol):
    """Object storage used when one payload exceeds the inline Redis budget."""

    async def put(self, key: str, data: bytes) -> str: ...

    async def get(self, url: str) -> bytes: ...

    async def delete(self, url: str) -> int: ...


class Blackboard(Protocol):
    """The surface shared by RedisBlackboard, InMemoryBlackboard and the facade."""

    trace_id: str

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
    ) -> Ref: ...

    async def restore(
        self,
        slot: Slot,
        version: int,
        value: Any,
        *,
        meta: VersionMeta,
        score: float | None = None,
        ttl_s: int | None = None,
    ) -> bool: ...

    async def read(self, ref: Ref) -> Any: ...

    async def read_many(self, refs: Sequence[Ref]) -> list[ResolvedEntry]: ...

    async def exists(self, ref: Ref) -> bool: ...

    async def meta(self, ref: Ref) -> VersionMeta: ...

    async def latest_version(self, slot: Slot) -> int | None: ...

    async def set_score(self, ref: Ref, score: float) -> None: ...

    async def get_score(self, ref: Ref) -> float | None: ...

    async def best_version(self, slot: Slot) -> RankedRef | None: ...

    async def list_slots(self) -> list[Slot]: ...

    async def latest_summaries(self, *, limit: int | None = None) -> list[SlotSummary]: ...

    async def version_history(
        self, *, include_payload: bool = False
    ) -> list[SlotHistory]: ...

    async def ping(self) -> bool: ...
