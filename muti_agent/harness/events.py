"""Lifecycle events emitted by the generic agent harness.

The event surface mirrors pi-mono's low-level loop: agent/turn/message/tool
lifecycle only. UI, tracing, and logging adapters subscribe here instead of
being hard-coded into the loop.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass, field
from typing import Any, Literal

from ..core.models import ChatMessage, ToolCall

HarnessEventType = Literal[
    "agent_start",
    "turn_start",
    "message_start",
    "message_end",
    "tool_start",
    "tool_end",
    "turn_end",
    "agent_end",
]


@dataclass(frozen=True)
class HarnessEvent:
    type: HarnessEventType
    run_id: str
    trace_id: str
    turn: int = 0
    message: ChatMessage | None = None
    tool_call: ToolCall | None = None
    tool_result: Any = None
    error: str | None = None
    payload: Mapping[str, Any] = field(default_factory=dict)


EventSink = Callable[[HarnessEvent], Awaitable[None] | None]
