"""In-process event bus for streaming progress and control signals."""

from __future__ import annotations

import inspect
import json
import logging
import time
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

logger = logging.getLogger(__name__)


class EventType(str, Enum):
    ROUTING_STARTED = "routing_started"
    HARD_ROUTE_HIT = "hard_route_hit"
    CANDIDATES_ASSEMBLED = "candidates_assembled"
    DISPATCH_PLANNED = "dispatch_planned"
    CHILD_LAUNCHED = "child_launched"
    CHILD_PROGRESS = "child_progress"
    CHILD_ATTENTION = "child_attention"
    CHILD_COMPLETED = "child_completed"
    CLARIFICATION_REQUESTED = "clarification_requested"
    APPROVAL_REQUIRED = "approval_required"
    APPROVAL_GRANTED = "approval_granted"
    APPROVAL_DENIED = "approval_denied"
    WORKFLOW_PROGRESS = "workflow_progress"
    RUN_SUSPENDED = "run_suspended"
    RUN_COMPLETED = "run_completed"
    RUN_FAILED = "run_failed"


@dataclass(frozen=True)
class Event:
    type: EventType
    trace_id: str
    payload: Mapping[str, Any] = field(default_factory=dict)
    span_id: str | None = None
    at: float = field(default_factory=time.time)

    def to_dict(self) -> dict[str, Any]:
        return {
            "type": self.type.value,
            "trace_id": self.trace_id,
            "span_id": self.span_id,
            "at": self.at,
            "payload": dict(self.payload),
        }

    def to_sse(self) -> str:
        return f"event: {self.type.value}\ndata: {json.dumps(self.to_dict(), ensure_ascii=False)}\n\n"


Subscriber = Callable[[Event], Awaitable[None] | None]


class EventBus:
    def __init__(self, *, history_limit: int = 1000) -> None:
        self._subscribers: list[Subscriber] = []
        self._history: list[Event] = []
        self._history_limit = history_limit

    def subscribe(self, handler: Subscriber) -> Callable[[], None]:
        self._subscribers.append(handler)

        def unsubscribe() -> None:
            if handler in self._subscribers:
                self._subscribers.remove(handler)

        return unsubscribe

    async def publish(self, event: Event) -> None:
        self._history.append(event)
        if len(self._history) > self._history_limit:
            del self._history[: len(self._history) - self._history_limit]
        for handler in list(self._subscribers):
            try:
                result = handler(event)
                if inspect.isawaitable(result):
                    await result
            except Exception:
                # A broken UI subscriber must never break the orchestration turn.
                logger.exception("event subscriber failed for %s", event.type.value)

    def recent(self, trace_id: str | None = None) -> list[Event]:
        if trace_id is None:
            return list(self._history)
        return [event for event in self._history if event.trace_id == trace_id]
