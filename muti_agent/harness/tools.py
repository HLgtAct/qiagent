"""Tool boundary for the generic harness.

The harness does not know about workspace paths, permissions, or subagents.
It only sees ``ToolSpec`` declarations and one async executor. Business tool
registries can be adapted to ``ToolExecutor`` later without changing the loop.
"""

from __future__ import annotations

import asyncio
import inspect
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol

from ..core.models import ToolCall, ToolSpec


@dataclass(frozen=True)
class HarnessToolContext:
    run_id: str
    trace_id: str
    turn: int
    tool_call_id: str
    session_id: str | None = None
    metadata: Mapping[str, Any] = field(default_factory=dict)
    span_id: str | None = None
    call_index: int = 0
    call_count: int = 1
    turn_calls: tuple[ToolCall, ...] = ()
    cancel_event: asyncio.Event | None = None


@dataclass(frozen=True)
class HarnessToolResult:
    content: str
    is_error: bool = False
    terminate: bool = False
    details: Any = None
    exit_code: int | None = None
    attributes: Mapping[str, Any] = field(default_factory=dict)


ToolHandler = Callable[
    [Mapping[str, Any], HarnessToolContext],
    HarnessToolResult | str | Awaitable[HarnessToolResult | str],
]


class ToolExecutor(Protocol):
    def specs(self) -> Sequence[ToolSpec]: ...

    async def execute(
        self, call: ToolCall, context: HarnessToolContext
    ) -> HarnessToolResult: ...


class FunctionToolExecutor:
    """Small in-memory executor used by examples and tests.

    Production adapters can replace this with a wrapper around the project's
    ``ToolRegistry`` while keeping the harness loop unchanged.
    """

    def __init__(self) -> None:
        self._tools: dict[str, tuple[ToolSpec, ToolHandler]] = {}

    def register(
        self,
        *,
        name: str,
        description: str,
        parameters: Mapping[str, Any],
        handler: ToolHandler,
    ) -> None:
        if not name:
            raise ValueError("tool name must be non-empty")
        if name in self._tools:
            raise ValueError(f"tool already registered: {name}")
        self._tools[name] = (
            ToolSpec(name=name, description=description, parameters=parameters),
            handler,
        )

    def specs(self) -> Sequence[ToolSpec]:
        return tuple(spec for spec, _ in self._tools.values())

    async def execute(
        self, call: ToolCall, context: HarnessToolContext
    ) -> HarnessToolResult:
        entry = self._tools.get(call.name)
        if entry is None:
            raise KeyError(f"unknown tool: {call.name}")
        _, handler = entry
        outcome = handler(call.arguments, context)
        if inspect.isawaitable(outcome):
            outcome = await outcome
        if isinstance(outcome, HarnessToolResult):
            return outcome
        return HarnessToolResult(content=str(outcome))
