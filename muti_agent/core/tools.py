"""Tool contracts, registry, and the per-child tool budget tracker."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass, field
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
    attributes: Mapping[str, Any] = field(default_factory=dict)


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
    cancel_event: asyncio.Event | None = None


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


_SCHEMA_TYPES: dict[str, tuple[type, ...]] = {
    "string": (str,),
    "integer": (int,),
    "number": (int, float),
    "boolean": (bool,),
    "object": (Mapping,),
    "array": (list, tuple),
}


def validate_arguments(spec: ToolSpec, arguments: Any) -> list[str]:
    """Validate arguments against the JSON Schema subset used by tools."""
    if not isinstance(arguments, Mapping):
        return [f"参数必须是对象，收到 {type(arguments).__name__}"]
    return _validate_value(spec.parameters or {}, arguments, "arguments")


def _matches_type(expected: str, value: Any) -> bool:
    if expected == "integer":
        return isinstance(value, int) and not isinstance(value, bool)
    if expected == "number":
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    allowed = _SCHEMA_TYPES.get(expected)
    return True if allowed is None else isinstance(value, allowed)


def _validate_value(schema: Any, value: Any, path: str) -> list[str]:
    if not isinstance(schema, Mapping):
        return []
    errors: list[str] = []
    expected = schema.get("type")
    if isinstance(expected, str) and not _matches_type(expected, value):
        return [f"{path} 应为 {expected}，收到 {type(value).__name__}"]
    enum = schema.get("enum")
    if isinstance(enum, (list, tuple)) and value not in enum:
        errors.append(f"{path} 必须是 {list(enum)} 之一")
    if isinstance(value, str):
        minimum = schema.get("minLength")
        if isinstance(minimum, int) and len(value) < minimum:
            errors.append(f"{path} 长度不得小于 {minimum}")
        maximum = schema.get("maxLength")
        if isinstance(maximum, int) and len(value) > maximum:
            errors.append(f"{path} 长度不得超过 {maximum}")
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        minimum = schema.get("minimum")
        if isinstance(minimum, (int, float)) and value < minimum:
            errors.append(f"{path} 不得小于 {minimum}")
        maximum = schema.get("maximum")
        if isinstance(maximum, (int, float)) and value > maximum:
            errors.append(f"{path} 不得大于 {maximum}")
    if isinstance(value, Mapping):
        errors.extend(_validate_object(schema, value, path))
    elif isinstance(value, (list, tuple)):
        items = schema.get("items")
        if isinstance(items, Mapping):
            for index, item in enumerate(value):
                errors.extend(_validate_value(items, item, f"{path}[{index}]"))
        minimum = schema.get("minItems")
        if isinstance(minimum, int) and len(value) < minimum:
            errors.append(f"{path} 至少需要 {minimum} 项")
        maximum = schema.get("maxItems")
        if isinstance(maximum, int) and len(value) > maximum:
            errors.append(f"{path} 最多允许 {maximum} 项")
    return errors


def _validate_object(
    schema: Mapping[str, Any], value: Mapping[str, Any], path: str
) -> list[str]:
    errors: list[str] = []
    properties = schema.get("properties")
    properties = properties if isinstance(properties, Mapping) else {}
    required = schema.get("required")
    if isinstance(required, (list, tuple)):
        for name in required:
            if name not in value:
                errors.append(f"{path}.{name} 缺失")
    for name, child in properties.items():
        if name in value:
            errors.extend(_validate_value(child, value[name], f"{path}.{name}"))
    if schema.get("additionalProperties") is False:
        for name in value:
            if name not in properties:
                errors.append(f"{path}.{name} 不是允许的参数")
    return errors


def cap_tool_result(result: ToolResult, max_chars: int) -> ToolResult:
    """Truncate oversized output and leave a structured marker for the trace."""
    if max_chars <= 0 or len(result.content) <= max_chars:
        return result
    total = len(result.content)
    attributes = dict(result.attributes)
    attributes["tool.truncated"] = True
    attributes["tool.output_chars"] = total
    return ToolResult(
        content=(
            result.content[:max_chars]
            + f"\n…（输出已截断：共 {total} 字符，已省略 {total - max_chars}）"
        ),
        is_error=result.is_error,
        exit_code=result.exit_code,
        attributes=attributes,
    )


class GuardedTool:
    """Execution boundary: validate arguments and cap output for any tool."""

    def __init__(
        self,
        inner: Tool,
        *,
        validate: bool = True,
        max_output_chars: int = 8000,
    ) -> None:
        if max_output_chars < 1:
            raise ValueError("max_output_chars must be >= 1")
        self._inner = inner
        self._validate = validate
        self._max_output_chars = max_output_chars
        self.spec = inner.spec
        self.mutation = inner.mutation
        self.authority_action = inner.authority_action

    async def run(
        self, arguments: Mapping[str, Any], context: ToolContext
    ) -> ToolResult:
        if self._validate:
            errors = validate_arguments(self.spec, arguments)
            if errors:
                return ToolResult(
                    content=(
                        f"工具 {self.spec.name} 参数不合法："
                        + "；".join(errors[:5])
                    ),
                    is_error=True,
                    attributes={"tool.validation_error": True},
                )
        return cap_tool_result(
            await self._inner.run(arguments, context), self._max_output_chars
        )
