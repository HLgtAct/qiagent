"""Tool contracts, registry, and the per-child tool budget tracker."""

from __future__ import annotations

from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass
from enum import Enum
from typing import Any, Protocol

from .config import ToolBudget
from .events import EventBus
from .models import ChatMessage, Principal, ToolSpec
from .ports import Tracer
from .state import SharedState
from .storage import ArtifactStore


@dataclass(frozen=True)
class ToolResult:
    content: str
    is_error: bool = False
    exit_code: int | None = None


@dataclass
class ToolContext:
    principal: Principal
    session_id: str
    trace_id: str
    span_id: str | None
    depth: int
    state: SharedState
    store: ArtifactStore
    events: EventBus
    tracer: Tracer
    parent_messages: tuple[ChatMessage, ...] = ()


class Tool(Protocol):
    spec: ToolSpec
    mutation: bool
    authority_action: str | None

    async def run(
        self, arguments: Mapping[str, Any], context: ToolContext
    ) -> ToolResult: ...


class ToolRegistry:
    def __init__(self) -> None:
        self._tools: dict[str, Tool] = {}

    def register(self, tool: Tool, *, replace: bool = False) -> None:
        name = tool.spec.name
        if not name:
            raise ValueError("tool spec name must be non-empty")
        if name in self._tools and not replace:
            raise ValueError(f"tool already registered: {name}")
        self._tools[name] = tool

    def get(self, name: str) -> Tool:
        try:
            return self._tools[name]
        except KeyError as exc:
            raise KeyError(f"unknown tool: {name}") from exc

    def contains(self, name: str) -> bool:
        return name in self._tools

    def names(self) -> tuple[str, ...]:
        return tuple(sorted(self._tools))

    def specs(self, names: Sequence[str] | None = None) -> list[ToolSpec]:
        if names is None:
            return [self._tools[name].spec for name in self.names()]
        return [self.get(name).spec for name in names]


class BudgetSignal(str, Enum):
    OK = "ok"
    SOFT_EXCEEDED = "soft_exceeded"
    HARD_EXCEEDED = "hard_exceeded"


class ToolBudgetTracker:
    def __init__(self, budget: ToolBudget) -> None:
        self.budget = budget
        self.used = 0
        self._soft_reported = False

    def restore(self, used: int) -> None:
        self.used = max(0, used)
        soft = self.budget.soft
        self._soft_reported = soft is not None and self.used >= soft

    def check(self, tool_name: str) -> BudgetSignal:
        if self.used >= self.budget.hard:
            return BudgetSignal.HARD_EXCEEDED
        return BudgetSignal.OK

    def record(self, tool_name: str) -> BudgetSignal:
        self.used += 1
        soft = self.budget.soft
        if soft is not None and self.used >= soft and not self._soft_reported:
            self._soft_reported = True
            return BudgetSignal.SOFT_EXCEEDED
        return BudgetSignal.OK


ToolHandler = Callable[
    [Mapping[str, Any], ToolContext], Awaitable[ToolResult | str]
]


class FunctionTool:
    """Adapter for plain async functions; keeps tool definitions out of agent prompts."""

    def __init__(
        self,
        *,
        name: str,
        description: str,
        parameters: Mapping[str, Any],
        handler: ToolHandler,
        mutation: bool = False,
        authority_action: str | None = None,
    ) -> None:
        self.spec = ToolSpec(name=name, description=description, parameters=parameters)
        self.mutation = mutation
        self.authority_action = authority_action
        self._handler = handler

    async def run(
        self, arguments: Mapping[str, Any], context: ToolContext
    ) -> ToolResult:
        outcome = await self._handler(arguments, context)
        if isinstance(outcome, ToolResult):
            return outcome
        return ToolResult(content=str(outcome))
