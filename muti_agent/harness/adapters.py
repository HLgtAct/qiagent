"""Adapters between the generic harness and existing project subsystems."""

from __future__ import annotations

import inspect
from collections.abc import Awaitable, Callable, Sequence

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
    ) -> None:
        self.registry = registry
        self.context_factory = context_factory

    def specs(self) -> Sequence[ToolSpec]:
        return self.registry.specs()

    async def execute(
        self, call: ToolCall, context: HarnessToolContext
    ) -> HarnessToolResult:
        tool = self.registry.get(call.name)
        tool_context = self.context_factory(context)
        if inspect.isawaitable(tool_context):
            tool_context = await tool_context
        outcome = await tool.run(call.arguments, tool_context)
        return HarnessToolResult(
            content=outcome.content,
            is_error=outcome.is_error,
            # Third-party tools may implement only the minimal protocol.
            exit_code=getattr(outcome, "exit_code", None),
        )
