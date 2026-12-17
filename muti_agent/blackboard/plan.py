"""Plan convergence and the distributed lock, both backed by Lua scripts."""

from __future__ import annotations

import asyncio
import random
import time
import uuid
from collections.abc import Collection

from muti_agent.blackboard.codec import as_text
from muti_agent.blackboard.errors import LockNotHeldError
from muti_agent.blackboard.keys import BlackboardKeys
from muti_agent.blackboard.lua import (
    LOCK_RELEASE,
    LOCK_RENEW,
    PLAN_STATE_COMPLETE,
)
from muti_agent.blackboard.models import Slot
from muti_agent.blackboard.ports import RedisLike

FINALIZED_FIELD = "__finalized__"


class PlanStateMachine:
    """DAG convergence: exactly one caller may advance the plan.

    ``complete`` runs the ``PLAN_STATE_COMPLETE`` script. It returns True only to
    the coroutine that flips ``__finalized__``, so a fan-in of N children cannot
    schedule the synthesis step N times. Convergence is judged against the
    explicit set of required task ids, so a retried or unplanned task cannot
    stand in for a required one.
    """

    def __init__(
        self, redis: RedisLike, trace_id: str, *, ttl_s: int = 3600
    ) -> None:
        self._redis = redis
        self._keys = BlackboardKeys(trace_id)
        self._ttl_s = ttl_s

    @property
    def key(self) -> str:
        return self._keys.plan_state

    async def set_status(self, task_id: str, status: str) -> None:
        _validate_task_id(task_id)
        await self._redis.hset(self.key, mapping={task_id: status})
        await self._redis.expire(self.key, self._ttl_s)

    async def complete(self, task_id: str, *, required: Collection[str]) -> bool:
        _validate_task_id(task_id)
        required_ids = sorted(set(required))
        if not required_ids:
            raise ValueError("required must name at least one task")
        for required_id in required_ids:
            _validate_task_id(required_id)
        result = await self._redis.eval(
            PLAN_STATE_COMPLETE,
            1,
            self.key,
            task_id,
            str(self._ttl_s),
            *required_ids,
        )
        return bool(result)

    async def is_finalized(self) -> bool:
        return bool(await self._redis.hexists(self.key, FINALIZED_FIELD))

    async def snapshot(self) -> dict[str, str]:
        raw = await self._redis.hgetall(self.key)
        return {
            as_text(field): as_text(value)
            for field, value in raw.items()
            if as_text(field) != FINALIZED_FIELD
        }


class DistributedLock:
    """``SET NX PX`` + Lua release for rare in-place read-modify-write paths.

    Prefer versioned appends or slot partitioning. Reach for this only when a
    shared document must be modified exactly once and forked versions are not
    acceptable.
    """

    def __init__(
        self,
        redis: RedisLike,
        trace_id: str,
        slot: Slot,
        *,
        ttl_ms: int = 10_000,
        wait_ms: int = 1_000,
    ) -> None:
        if ttl_ms < 1:
            raise ValueError("ttl_ms must be >= 1")
        self._redis = redis
        self._key = BlackboardKeys(trace_id).lock(slot)
        self._token = uuid.uuid4().hex
        self._ttl_ms = ttl_ms
        self._wait_ms = wait_ms
        self._held = False

    @property
    def key(self) -> str:
        return self._key

    @property
    def token(self) -> str:
        return self._token

    async def acquire(self) -> bool:
        deadline = time.monotonic() + self._wait_ms / 1000.0
        while True:
            acquired = await self._redis.set(
                self._key, self._token, nx=True, px=self._ttl_ms
            )
            if acquired:
                self._held = True
                return True
            if time.monotonic() >= deadline:
                return False
            # Jitter prevents a thundering herd of writers retrying in lockstep.
            await asyncio.sleep(random.uniform(0.02, 0.05))

    async def renew(self) -> bool:
        if not self._held:
            return False
        renewed = await self._redis.eval(
            LOCK_RENEW, 1, self._key, self._token, str(self._ttl_ms)
        )
        if not renewed:
            self._held = False
        return bool(renewed)

    async def release(self) -> bool:
        if not self._held:
            return False
        released = await self._redis.eval(
            LOCK_RELEASE, 1, self._key, self._token
        )
        self._held = False
        return bool(released)

    async def __aenter__(self) -> DistributedLock:
        if not await self.acquire():
            raise LockNotHeldError(
                f"could not acquire {self._key} within {self._wait_ms}ms"
            )
        return self

    async def __aexit__(self, *exc_info: object) -> None:
        await self.release()


def _validate_task_id(task_id: str) -> None:
    if not task_id or task_id == FINALIZED_FIELD:
        raise ValueError(f"invalid task_id: {task_id!r}")
