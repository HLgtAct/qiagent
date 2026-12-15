"""Adapters between the generic harness and existing project subsystems."""

from __future__ import annotations

import inspect
from collections.abc import Awaitable, Callable, Iterable, Sequence

from ..core.models import ToolCall, ToolSpec
from ..core.tools import ToolContext, ToolRegistry
from .tools import HarnessToolContext, HarnessToolResult, ToolExecutor

ToolContextFactory = Callable[
    [HarnessToolContext], ToolContext | Awaitable[ToolContext]
]


class ToolRegistryExecutor:
    """Expose the project's ``ToolRegistry`` through ``ToolExecutor``.

    The harness deliberately does not know how a business ``ToolContext`` is
    built, so callers supply a factory. The factory may be sync or async.
    """

    def __init__(
        self,
        registry: ToolRegistry,
        *,
        context_factory: ToolContextFactory,
        allowed: Iterable[str] | None = None,
    ) -> None:
        self.registry = registry
        self.context_factory = context_factory
        self.allowed = (
            None if allowed is None else frozenset(str(name) for name in allowed)
        )
        if self.allowed is not None:
            unknown = sorted(
                name for name in self.allowed if not registry.contains(name)
            )
            if unknown:
                raise ValueError(
                    "allowed contains unknown tools: " + ", ".join(unknown)
                )

    def specs(self) -> Sequence[ToolSpec]:
        if self.allowed is None:
            return self.registry.specs()
        return self.registry.specs(sorted(self.allowed))

    async def execute(
        self, call: ToolCall, context: HarnessToolContext
    ) -> HarnessToolResult:
        if self.allowed is not None and call.name not in self.allowed:
            raise KeyError(call.name)
        tool = self.registry.get(call.name)
        tool_context = self.context_factory(context)
        if inspect.isawaitable(tool_context):
            tool_context = await tool_context
        if (
            context.cancel_event is not None
            and getattr(tool_context, "cancel_event", None) is None
        ):
            tool_context.cancel_event = context.cancel_event
        outcome = await tool.run(call.arguments, tool_context)
        return HarnessToolResult(
            content=outcome.content,
            is_error=outcome.is_error,
            # Third-party tools may implement only the minimal protocol.
            exit_code=getattr(outcome, "exit_code", None),
            attributes=getattr(outcome, "attributes", {}),
        )
