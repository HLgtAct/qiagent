"""Tool contracts, registry, and the per-child tool budget tracker."""

from __future__ import annotations

import asyncio
import math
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


_OUTPUT_SCHEMA_CONSTRAINTS = frozenset({
    "type", "enum", "properties", "required", "additionalProperties", "items",
    "minimum", "maximum", "minLength", "maxLength", "minItems", "maxItems",
})
_OUTPUT_SCHEMA_ANNOTATIONS = frozenset({
    "title", "description", "default", "examples", "$comment",
    "deprecated", "readOnly", "writeOnly",
})


def validate_output(schema: Any, value: Any) -> list[str]:
    """Reject unsupported schema constraints rather than silently accepting output."""
    errors = _validate_output_schema(schema, "schema")
    if errors:
        return errors
    if not _is_json_value(value):
        return ["output 必须是 JSON 值（对象键须为字符串，数值须有限）"]
    return _validate_value(schema, value, "output", strict=True)


def _is_json_value(value: Any, ancestors: frozenset[int] = frozenset()) -> bool:
    if value is None or isinstance(value, (str, bool, int)):
        return True
    if isinstance(value, float):
        return math.isfinite(value)
    if not isinstance(value, (Mapping, list)) or id(value) in ancestors:
        return False
    ancestors = ancestors | {id(value)}
    if isinstance(value, Mapping):
        return all(
            isinstance(key, str) and _is_json_value(child, ancestors)
            for key, child in value.items()
        )
    return all(_is_json_value(child, ancestors) for child in value)


def _output_values_equal(left: Any, right: Any) -> bool:
    """JSON enum equality: booleans are distinct from numbers, also nested."""
    if isinstance(left, bool) or isinstance(right, bool):
        return isinstance(left, bool) and isinstance(right, bool) and left == right
    if isinstance(left, Mapping) and isinstance(right, Mapping):
        return left.keys() == right.keys() and all(
            _output_values_equal(left[key], right[key]) for key in left
        )
    if isinstance(left, list) and isinstance(right, list):
        return len(left) == len(right) and all(
            _output_values_equal(a, b) for a, b in zip(left, right)
        )
    return left == right


def _validate_output_schema(
    schema: Any, path: str, ancestors: frozenset[int] = frozenset()
) -> list[str]:
    if not isinstance(schema, Mapping):
        return [f"{path} schema 必须是对象"]
    if id(schema) in ancestors:
        return [f"{path} schema 不得循环引用"]
    ancestors = ancestors | {id(schema)}
    errors: list[str] = []
    for keyword in schema:
        if keyword not in _OUTPUT_SCHEMA_CONSTRAINTS | _OUTPUT_SCHEMA_ANNOTATIONS:
            errors.append(f"{path}.{keyword} 不支持的 schema 关键字")

    if "type" in schema:
        expected = schema["type"]
        if not isinstance(expected, str) or expected not in _SCHEMA_TYPES:
            errors.append(f"{path}.type 必须是受支持的单一类型名称")
    if "enum" in schema:
        choices = schema["enum"]
        if not isinstance(choices, list) or not choices:
            errors.append(f"{path}.enum 必须是非空数组")
        elif not all(_is_json_value(choice) for choice in choices):
            errors.append(f"{path}.enum 成员必须是 JSON 值")
        elif any(
            _output_values_equal(choice, previous)
            for index, choice in enumerate(choices)
            for previous in choices[:index]
        ):
            errors.append(f"{path}.enum 成员不得重复")
    if "properties" in schema:
        properties = schema["properties"]
        if not isinstance(properties, Mapping):
            errors.append(f"{path}.properties 必须是对象")
        else:
            for name, child in properties.items():
                if not isinstance(name, str):
                    errors.append(f"{path}.properties 字段名必须是字符串")
                else:
                    errors.extend(_validate_output_schema(
                        child, f"{path}.properties.{name}", ancestors
                    ))
    if "required" in schema:
        required = schema["required"]
        if not isinstance(required, list) or not all(
            isinstance(name, str) for name in required
        ):
            errors.append(f"{path}.required 必须是字符串数组")
        elif len(set(required)) != len(required):
            errors.append(f"{path}.required 字段名不得重复")
    if "items" in schema:
        errors.extend(_validate_output_schema(
            schema["items"], f"{path}.items", ancestors
        ))
    if "additionalProperties" in schema and not isinstance(
        schema["additionalProperties"], bool
    ):
        errors.append(f"{path}.additionalProperties 仅支持布尔值")

    for lower, upper, integral in (
        ("minimum", "maximum", False),
        ("minLength", "maxLength", True),
        ("minItems", "maxItems", True),
    ):
        valid: set[str] = set()
        for keyword in (lower, upper):
            if keyword not in schema:
                continue
            bound = schema[keyword]
            if integral:
                well_formed = (
                    isinstance(bound, int) and not isinstance(bound, bool)
                    and bound >= 0
                )
            else:
                well_formed = (
                    isinstance(bound, (int, float)) and not isinstance(bound, bool)
                    and (not isinstance(bound, float) or math.isfinite(bound))
                )
            if well_formed:
                valid.add(keyword)
            else:
                kind = "非负整数" if integral else "有限数值"
                errors.append(f"{path}.{keyword} 必须是{kind}")
        if lower in valid and upper in valid and schema[lower] > schema[upper]:
            errors.append(f"{path}.{lower} 不得大于 {upper}")
    return errors


def _matches_type(expected: str, value: Any) -> bool:
    if expected == "integer":
        return isinstance(value, int) and not isinstance(value, bool)
    if expected == "number":
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    allowed = _SCHEMA_TYPES.get(expected)
    return True if allowed is None else isinstance(value, allowed)


def _validate_value(
    schema: Any, value: Any, path: str, *, strict: bool = False
) -> list[str]:
    if not isinstance(schema, Mapping):
        return []
    errors: list[str] = []
    expected = schema.get("type")
    if isinstance(expected, str) and not _matches_type(expected, value):
        return [f"{path} 应为 {expected}，收到 {type(value).__name__}"]
    enum = schema.get("enum")
    if isinstance(enum, (list, tuple)):
        matches_enum = (
            any(_output_values_equal(value, choice) for choice in enum)
            if strict else value in enum
        )
        if not matches_enum:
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
        errors.extend(_validate_object(schema, value, path, strict=strict))
    elif isinstance(value, (list, tuple)):
        items = schema.get("items")
        if isinstance(items, Mapping):
            for index, item in enumerate(value):
                errors.extend(_validate_value(
                    items, item, f"{path}[{index}]", strict=strict
                ))
        minimum = schema.get("minItems")
        if isinstance(minimum, int) and len(value) < minimum:
            errors.append(f"{path} 至少需要 {minimum} 项")
        maximum = schema.get("maxItems")
        if isinstance(maximum, int) and len(value) > maximum:
            errors.append(f"{path} 最多允许 {maximum} 项")
    return errors


def _validate_object(
    schema: Mapping[str, Any], value: Mapping[str, Any], path: str,
    *, strict: bool = False,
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
            errors.extend(_validate_value(
                child, value[name], f"{path}.{name}", strict=strict
            ))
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
