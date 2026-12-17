"""An in-process Redis subset used for reading, demos and tests.

It returns ``bytes`` from reads (like redis-py with ``decode_responses=False``),
keeps TTLs lazily, and implements the blackboard's Lua scripts as equivalent
Python. A script body runs without awaiting, so it is atomic with respect to
other coroutines, matching Redis. Anything else raises ``NotImplementedError``
instead of pretending to be Redis.
"""

from __future__ import annotations

import time
from collections.abc import Mapping, Sequence
from typing import Any

from muti_agent.blackboard.lua import (
    BB_RESTORE,
    BB_SET_SCORE,
    BB_WRITE,
    LOCK_RELEASE,
    LOCK_RENEW,
    META_VERSION_PLACEHOLDER,
    PLAN_STATE_COMPLETE,
)


def _to_bytes(value: Any) -> bytes:
    if isinstance(value, bytes):
        return value
    if isinstance(value, (bytearray, memoryview)):
        return bytes(value)
    if isinstance(value, str):
        return value.encode("utf-8")
    if isinstance(value, (int, float)):
        return str(value).encode("utf-8")
    raise TypeError(f"unsupported Redis value type: {type(value).__name__}")


def _to_text(value: Any) -> str:
    return value.decode("utf-8") if isinstance(value, (bytes, bytearray)) else str(value)


class FakeRedis:
    def __init__(self) -> None:
        self._strings: dict[str, bytes] = {}
        self._hashes: dict[str, dict[str, bytes]] = {}
        self._zsets: dict[str, dict[str, float]] = {}
        self._sets: dict[str, set[str]] = {}
        self._expires: dict[str, float] = {}
        self.command_log: list[str] = []
        self._failure: Exception | None = None

    # -- test controls -------------------------------------------------
    def inject_failure(self, message: str = "injected connection failure") -> None:
        self._failure = ConnectionError(message)

    def reset_failures(self) -> None:
        self._failure = None

    def take_commands(self, *, clear: bool = True) -> list[str]:
        commands = list(self.command_log)
        if clear:
            self.command_log.clear()
        return commands

    # -- internals -----------------------------------------------------
    def _guard(self) -> None:
        if self._failure is not None:
            raise self._failure

    def _record(self, command: str) -> None:
        self.command_log.append(command)

    def _now(self) -> float:
        return time.monotonic()

    def _purge(self, name: str) -> None:
        deadline = self._expires.get(name)
        if deadline is None or deadline > self._now():
            return
        self._expires.pop(name, None)
        self._strings.pop(name, None)
        self._hashes.pop(name, None)
        self._zsets.pop(name, None)
        self._sets.pop(name, None)

    def _exists(self, name: str) -> bool:
        self._purge(name)
        return (
            name in self._strings
            or name in self._hashes
            or name in self._zsets
            or name in self._sets
        )

    def _set_deadline(self, name: str, seconds: float) -> None:
        self._expires[name] = self._now() + seconds

    # -- strings -------------------------------------------------------
    async def get(self, name: str) -> bytes | None:
        self._guard()
        self._record("GET")
        self._purge(name)
        return self._strings.get(name)

    async def set(
        self,
        name: str,
        value: Any,
        *,
        ex: int | None = None,
        px: int | None = None,
        nx: bool = False,
        xx: bool = False,
    ) -> Any:
        self._guard()
        self._record("SET")
        self._purge(name)
        if nx and self._exists(name):
            return None
        if xx and not self._exists(name):
            return None
        self._strings[name] = _to_bytes(value)
        self._hashes.pop(name, None)
        self._zsets.pop(name, None)
        self._sets.pop(name, None)
        self._expires.pop(name, None)
        if ex is not None:
            self._set_deadline(name, float(ex))
        elif px is not None:
            self._set_deadline(name, float(px) / 1000.0)
        return True

    async def incr(self, name: str) -> int:
        self._guard()
        self._record("INCR")
        self._purge(name)
        current = int(self._strings.get(name, b"0"))
        value = current + 1
        self._strings[name] = str(value).encode("utf-8")
        return value

    async def expire(self, name: str, seconds: int) -> bool:
        self._guard()
        self._record("EXPIRE")
        if not self._exists(name):
            return False
        self._set_deadline(name, float(seconds))
        return True

    async def exists(self, *names: str) -> int:
        self._guard()
        self._record("EXISTS")
        return sum(1 for name in names if self._exists(name))

    async def delete(self, *names: str) -> int:
        self._guard()
        self._record("DEL")
        removed = 0
        for name in names:
            if self._exists(name):
                removed += 1
            self._strings.pop(name, None)
            self._hashes.pop(name, None)
            self._zsets.pop(name, None)
            self._sets.pop(name, None)
            self._expires.pop(name, None)
        return removed

    # -- hashes --------------------------------------------------------
    async def hset(self, name: str, *, mapping: Mapping[str, Any]) -> int:
        self._guard()
        self._record("HSET")
        self._purge(name)
        if name in self._strings or name in self._zsets or name in self._sets:
            raise ValueError(f"WRONGTYPE: {name!r} is not a hash")
        hash_ = self._hashes.setdefault(name, {})
        created = 0
        for field, value in mapping.items():
            field_name = str(field)
            if field_name not in hash_:
                created += 1
            hash_[field_name] = _to_bytes(value)
        return created

    async def hget(self, name: str, key: str) -> bytes | None:
        self._guard()
        self._record("HGET")
        self._purge(name)
        return self._hashes.get(name, {}).get(key)

    async def hmget(self, name: str, keys: Sequence[str]) -> list[bytes | None]:
        self._guard()
        self._record("HMGET")
        self._purge(name)
        hash_ = self._hashes.get(name, {})
        return [hash_.get(key) for key in keys]

    async def hkeys(self, name: str) -> list[bytes]:
        self._guard()
        self._record("HKEYS")
        self._purge(name)
        return [field.encode("utf-8") for field in self._hashes.get(name, {})]

    async def hgetall(self, name: str) -> dict[bytes, bytes]:
        self._guard()
        self._record("HGETALL")
        self._purge(name)
        return {
            field.encode("utf-8"): value
            for field, value in self._hashes.get(name, {}).items()
        }

    async def hexists(self, name: str, key: str) -> bool:
        self._guard()
        self._record("HEXISTS")
        self._purge(name)
        return key in self._hashes.get(name, {})

    # -- sorted sets ---------------------------------------------------
    async def zadd(self, name: str, mapping: Mapping[str, float]) -> int:
        self._guard()
        self._record("ZADD")
        self._purge(name)
        if name in self._strings or name in self._hashes or name in self._sets:
            raise ValueError(f"WRONGTYPE: {name!r} is not a sorted set")
        zset = self._zsets.setdefault(name, {})
        added = 0
        for member, score in mapping.items():
            member_name = str(member)
            if member_name not in zset:
                added += 1
            zset[member_name] = float(score)
        return added

    async def zrevrange(
        self, name: str, start: int, end: int, *, withscores: bool = False
    ) -> list[Any]:
        self._guard()
        self._record("ZREVRANGE")
        self._purge(name)
        zset = self._zsets.get(name, {})
        # Redis orders by score, then by member; reverse range flips both.
        items = sorted(zset.items(), key=lambda item: (item[1], item[0]), reverse=True)
        length = len(items)
        start_index = start if start >= 0 else max(length + start, 0)
        end_index = end if end >= 0 else length + end
        selected = items[start_index : end_index + 1] if end_index >= 0 else []
        if withscores:
            return [(member.encode("utf-8"), score) for member, score in selected]
        return [member.encode("utf-8") for member, _ in selected]

    async def zscore(self, name: str, member: str) -> float | None:
        self._guard()
        self._record("ZSCORE")
        self._purge(name)
        return self._zsets.get(name, {}).get(member)

    # -- sets ----------------------------------------------------------
    async def sadd(self, name: str, *values: str) -> int:
        self._guard()
        self._record("SADD")
        self._purge(name)
        if name in self._strings or name in self._hashes or name in self._zsets:
            raise ValueError(f"WRONGTYPE: {name!r} is not a set")
        target = self._sets.setdefault(name, set())
        added = 0
        for value in values:
            if value not in target:
                added += 1
            target.add(value)
        return added

    async def smembers(self, name: str) -> set[bytes]:
        self._guard()
        self._record("SMEMBERS")
        self._purge(name)
        return {member.encode("utf-8") for member in self._sets.get(name, set())}

    # -- scripting -----------------------------------------------------
    async def eval(self, script: str, numkeys: int, *keys_and_args: Any) -> Any:
        self._guard()
        self._record("EVAL")
        keys = [_to_text(value) for value in keys_and_args[:numkeys]]
        raw_args = list(keys_and_args[numkeys:])
        # Write/restore carry binary zlib blobs; decode text only for the rest.
        if script == BB_WRITE:
            return self._bb_write(keys, raw_args)
        if script == BB_RESTORE:
            return self._bb_restore(keys, raw_args)
        argv = [_to_text(value) for value in raw_args]
        if script == BB_SET_SCORE:
            return self._bb_set_score(keys, argv)
        if script == PLAN_STATE_COMPLETE:
            return self._plan_state_complete(keys[0], argv[0], int(argv[1]), argv[2:])
        if script == LOCK_RELEASE:
            return self._lock_release(keys[0], argv[0])
        if script == LOCK_RENEW:
            return self._lock_renew(keys[0], argv[0], int(argv[1]))
        raise NotImplementedError(
            "FakeRedis implements only the blackboard Lua scripts; "
            "point the store at a real Redis for anything else"
        )

    def _ttl_remaining(self, name: str) -> float | None:
        self._purge(name)
        deadline = self._expires.get(name)
        return None if deadline is None else deadline - self._now()

    def _expire_all(self, names: Sequence[str], ttl: float) -> None:
        for name in names:
            if self._exists(name):
                self._set_deadline(name, ttl)

    def _extend_index(self, index: str, ttl: float) -> None:
        remaining = self._ttl_remaining(index)
        if remaining is None or remaining < ttl:
            self._set_deadline(index, ttl)

    def _bb_write(self, keys: list[str], args: list[Any]) -> int:
        seq, data, rank, index = keys
        for name in keys:
            self._purge(name)
        blob, meta = _to_bytes(args[0]), _to_bytes(args[1])
        ttl, member = float(_to_text(args[2])), _to_text(args[3])
        updated_at, score = float(_to_text(args[4])), _to_text(args[5])
        version = int(self._strings.get(seq, b"0")) + 1
        self._strings[seq] = str(version).encode("utf-8")
        stored_meta = (
            b'{"version":' + str(version).encode("utf-8")
            + meta[len(META_VERSION_PLACEHOLDER) - 1:]
        )
        hash_ = self._hashes.setdefault(data, {})
        hash_[f"v{version}"] = blob
        hash_[f"m{version}"] = stored_meta
        if score:
            self._zsets.setdefault(rank, {})[f"v{version:010d}"] = float(score)
        self._zsets.setdefault(index, {})[member] = updated_at
        self._expire_all((seq, data, rank), ttl)
        self._extend_index(index, ttl)
        return version

    def _bb_set_score(self, keys: list[str], argv: list[str]) -> int:
        data, rank = keys
        field, member, score = argv
        self._purge(data)
        self._purge(rank)
        if field not in self._hashes.get(data, {}):
            return 0
        self._zsets.setdefault(rank, {})[member] = float(score)
        remaining = self._ttl_remaining(data)
        if remaining is not None and remaining > 0:
            self._set_deadline(rank, remaining)
        return 1

    def _bb_restore(self, keys: list[str], args: list[Any]) -> int:
        seq, data, rank, index = keys
        for name in keys:
            self._purge(name)
        version = int(_to_text(args[0]))
        field = f"v{version}"
        if field in self._hashes.get(data, {}):
            return 0
        blob, meta = _to_bytes(args[1]), _to_bytes(args[2])
        ttl, member = float(_to_text(args[3])), _to_text(args[4])
        updated_at, score = float(_to_text(args[5])), _to_text(args[6])
        hash_ = self._hashes.setdefault(data, {})
        hash_[field] = blob
        hash_[f"m{version}"] = meta
        if version > int(self._strings.get(seq, b"0")):
            self._strings[seq] = str(version).encode("utf-8")
        if score:
            self._zsets.setdefault(rank, {})[f"v{version:010d}"] = float(score)
        index_set = self._zsets.setdefault(index, {})
        if index_set.get(member, float("-inf")) < updated_at:
            index_set[member] = updated_at
        self._expire_all((seq, data, rank), ttl)
        self._extend_index(index, ttl)
        return 1

    def _plan_state_complete(
        self, key: str, task_id: str, ttl: int, required: Sequence[str]
    ) -> int:
        self._purge(key)
        state = self._hashes.setdefault(key, {})
        state[task_id] = b"COMPLETED"
        self._set_deadline(key, float(ttl))
        if any(state.get(item) != b"COMPLETED" for item in required):
            return 0
        if "__finalized__" not in state:
            state["__finalized__"] = b"1"
            return 1
        return 0

    def _lock_release(self, key: str, owner: str) -> int:
        self._purge(key)
        if self._strings.get(key) == owner.encode("utf-8"):
            del self._strings[key]
            self._expires.pop(key, None)
            return 1
        return 0

    def _lock_renew(self, key: str, owner: str, ttl_ms: int) -> int:
        self._purge(key)
        if self._strings.get(key) != owner.encode("utf-8"):
            return 0
        self._set_deadline(key, ttl_ms / 1000.0)
        return 1

    # -- connection ----------------------------------------------------
    def pipeline(self, transaction: bool = True) -> FakePipeline:
        return FakePipeline(self, transaction=transaction)

    async def ping(self) -> bool:
        self._guard()
        self._record("PING")
        return True

    async def aclose(self) -> None:
        return None


class FakePipeline:
    def __init__(self, redis: FakeRedis, *, transaction: bool = True) -> None:
        self._redis = redis
        self.transaction = transaction
        self._ops: list[tuple[str, tuple[Any, ...], dict[str, Any]]] = []

    def _queue(self, name: str, *args: Any, **kwargs: Any) -> FakePipeline:
        self._ops.append((name, args, kwargs))
        return self

    def get(self, name: str) -> FakePipeline:
        return self._queue("get", name)

    def set(
        self,
        name: str,
        value: Any,
        *,
        ex: int | None = None,
        px: int | None = None,
        nx: bool = False,
    ) -> FakePipeline:
        return self._queue("set", name, value, ex=ex, px=px, nx=nx)

    def incr(self, name: str) -> FakePipeline:
        return self._queue("incr", name)

    def expire(self, name: str, seconds: int) -> FakePipeline:
        return self._queue("expire", name, seconds)

    def exists(self, *names: str) -> FakePipeline:
        return self._queue("exists", *names)

    def delete(self, *names: str) -> FakePipeline:
        return self._queue("delete", *names)

    def hset(self, name: str, *, mapping: Mapping[str, Any]) -> FakePipeline:
        return self._queue("hset", name, mapping=mapping)

    def hget(self, name: str, key: str) -> FakePipeline:
        return self._queue("hget", name, key)

    def hmget(self, name: str, keys: Sequence[str]) -> FakePipeline:
        return self._queue("hmget", name, keys)

    def hkeys(self, name: str) -> FakePipeline:
        return self._queue("hkeys", name)

    def zadd(self, name: str, mapping: Mapping[str, float]) -> FakePipeline:
        return self._queue("zadd", name, mapping)

    def zrevrange(
        self, name: str, start: int, end: int, *, withscores: bool = False
    ) -> FakePipeline:
        return self._queue("zrevrange", name, start, end, withscores=withscores)

    def sadd(self, name: str, *values: str) -> FakePipeline:
        return self._queue("sadd", name, *values)

    def smembers(self, name: str) -> FakePipeline:
        return self._queue("smembers", name)

    async def execute(self) -> list[Any]:
        results: list[Any] = []
        for name, args, kwargs in self._ops:
            results.append(await getattr(self._redis, name)(*args, **kwargs))
        self._ops.clear()
        return results

    async def reset(self) -> None:
        self._ops.clear()

    async def __aenter__(self) -> FakePipeline:
        return self

    async def __aexit__(self, *exc_info: object) -> None:
        return None
