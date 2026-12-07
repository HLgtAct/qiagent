"""Distributed lease with a monotonic fencing token (epoch).

Ownership rules:

* a terminal turn cannot be claimed;
* a live lease owned by someone else raises ``LeaseHeldError``;
* an expired or unowned turn can be claimed, and every claim increments
  ``epoch``;
* fenced writes (checkpoint, tool intent, event items) carry the epoch the
  worker was granted. A resurrected stale worker is rejected by
  ``StaleEpochError`` instead of overwriting the new owner's progress.
"""

from __future__ import annotations

import asyncio
import os
import socket
import time
from collections.abc import Callable
from dataclasses import dataclass

from .errors import LeaseHeldError, LeaseError, StaleEpochError
from .models import TERMINAL_TURN_STATUSES, TurnRecord
from .store import SessionRepository


def default_owner() -> str:
    return f"{socket.gethostname()}:{os.getpid()}"


@dataclass(frozen=True)
class LeaseGrant:
    turn_id: str
    owner: str
    epoch: int
    expires_at: float


class LeaseManager:
    def __init__(
        self,
        repository: SessionRepository,
        *,
        clock: Callable[[], float] = time.time,
    ) -> None:
        self.repository = repository
        self.clock = clock

    async def acquire(
        self,
        turn_id: str,
        owner: str | None = None,
        *,
        ttl_sec: float = 30.0,
    ) -> LeaseGrant:
        owner = owner or default_owner()
        now = self.clock()

        def claim(turn: TurnRecord) -> TurnRecord:
            if turn.status in TERMINAL_TURN_STATUSES:
                raise LeaseError(
                    f"turn {turn_id} is terminal ({turn.status})"
                )
            live = (
                turn.lease_owner is not None
                and turn.lease_expire_at is not None
                and turn.lease_expire_at > now
            )
            if live and turn.lease_owner != owner:
                raise LeaseHeldError(
                    f"turn {turn_id} is leased by {turn.lease_owner} "
                    f"until {turn.lease_expire_at}"
                )
            turn.epoch += 1
            turn.lease_owner = owner
            turn.lease_expire_at = now + ttl_sec
            return turn

        turn = await self.repository.update_turn(turn_id, claim)
        return LeaseGrant(
            turn_id=turn_id,
            owner=owner,
            epoch=turn.epoch,
            expires_at=turn.lease_expire_at or 0.0,
        )

    async def renew(
        self, grant: LeaseGrant, *, ttl_sec: float = 30.0
    ) -> LeaseGrant:
        expires = self.clock() + ttl_sec

        def extend(turn: TurnRecord) -> TurnRecord:
            if turn.epoch != grant.epoch or turn.lease_owner != grant.owner:
                raise StaleEpochError(
                    f"lease for {grant.turn_id} moved to epoch "
                    f"{turn.epoch}/{turn.lease_owner}"
                )
            turn.lease_expire_at = expires
            return turn

        await self.repository.update_turn(
            grant.turn_id, extend, expected_epoch=grant.epoch
        )
        return LeaseGrant(
            turn_id=grant.turn_id,
            owner=grant.owner,
            epoch=grant.epoch,
            expires_at=expires,
        )

    async def release(self, grant: LeaseGrant) -> None:
        def clear(turn: TurnRecord) -> TurnRecord:
            if (
                turn.epoch == grant.epoch
                and turn.lease_owner == grant.owner
            ):
                turn.lease_owner = None
                turn.lease_expire_at = None
            return turn

        try:
            await self.repository.update_turn(grant.turn_id, clear)
        except KeyError:
            return

    def heartbeat(
        self,
        grant: LeaseGrant,
        *,
        interval_sec: float,
        ttl_sec: float,
        on_lost: Callable[[BaseException], None] | None = None,
    ) -> asyncio.Task:
        async def beat() -> None:
            current = grant
            while True:
                await asyncio.sleep(interval_sec)
                try:
                    current = await self.renew(current, ttl_sec=ttl_sec)
                except asyncio.CancelledError:
                    raise
                except BaseException as exc:
                    if on_lost is not None:
                        on_lost(exc)
                    return

        return asyncio.create_task(beat(), name=f"lease:{grant.turn_id}")


__all__ = ["LeaseGrant", "LeaseManager", "default_owner"]
