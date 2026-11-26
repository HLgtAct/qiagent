"""Best-of-N: keep every rewrite as a version, deliver the best one on timeout."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from muti_agent.blackboard.errors import MissingRefError
from muti_agent.blackboard.models import RankedRef, Ref, Slot
from muti_agent.blackboard.ports import Blackboard

DEFAULT_PASS_SCORE = 80.0
DEFAULT_MAX_ATTEMPTS = 3


@dataclass(frozen=True)
class CriticVerdict:
    score: float
    threshold: float = DEFAULT_PASS_SCORE

    @property
    def passed(self) -> bool:
        return self.score >= self.threshold


class BestOfNPolicy:
    """Rewrites never overwrite; the ranking ZSet decides what ships.

    Rewriting stops when the critic passes the draft or when the attempt budget
    is exhausted. On exhaustion the highest-scoring historical version is
    returned instead of the last (possibly worse) attempt.
    """

    def __init__(
        self,
        *,
        pass_score: float = DEFAULT_PASS_SCORE,
        max_attempts: int = DEFAULT_MAX_ATTEMPTS,
    ) -> None:
        if max_attempts < 1:
            raise ValueError("max_attempts must be >= 1")
        self._pass_score = pass_score
        self._max_attempts = max_attempts

    @property
    def pass_score(self) -> float:
        return self._pass_score

    @property
    def max_attempts(self) -> int:
        return self._max_attempts

    def should_rewrite(self, *, attempts: int, score: float) -> bool:
        if attempts >= self._max_attempts:
            return False
        return score < self._pass_score

    async def record(
        self, blackboard: Blackboard, ref: Ref, verdict: CriticVerdict
    ) -> None:
        await blackboard.set_score(ref, verdict.score)

    async def finalize(self, blackboard: Blackboard, slot: Slot) -> RankedRef:
        ranked = await blackboard.best_version(slot)
        if ranked is None:
            raise MissingRefError(f"bb://{slot.member} (no scored versions)")
        return ranked

    async def finalize_value(
        self, blackboard: Blackboard, slot: Slot
    ) -> tuple[RankedRef, Any]:
        ranked = await self.finalize(blackboard, slot)
        return ranked, await blackboard.read(ranked.ref)
