"""Generic agent harness: one LLM/tool loop with explicit lifecycle hooks.

The design follows pi-mono's low-level loop: the harness owns turn sequencing,
tool batching, steering/follow-up queues, and stop checks. It does not know
about agent profiles, subagents, permissions, memory, or business tools.
"""

from __future__ import annotations

import asyncio
import inspect
import logging
import uuid
from collections.abc import Awaitable, Callable, Mapping, Sequence
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from typing import Any, Literal

from ..core.llm import LLMProvider, LLMResponse
from ..core.models import ChatMessage, ToolCall, ToolSpec, Usage, new_id
from ..core.ports import Tracer
from .events import EventSink, HarnessEvent, HarnessEventType
from .tools import (
    FunctionToolExecutor,
    HarnessToolContext,
    HarnessToolResult,
    ToolExecutor,
)

logger = logging.getLogger(__name__)

HarnessStatus = Literal[
    "completed",
    "failed",
    "max_turns",
    "tool_budget_exhausted",
    "stopped",
    "timeout",
]


@dataclass(frozen=True)
class HarnessLimits:
    max_turns: int = 8
    max_tool_calls: int = 20
    tool_timeout_sec: float = 60.0
    run_timeout_sec: float | None = None

    def validate(self) -> None:
        if self.max_turns < 1:
            raise ValueError("max_turns must be >= 1")
        if self.max_tool_calls < 0:
            raise ValueError("max_tool_calls must be >= 0")
        if self.tool_timeout_sec <= 0:
            raise ValueError("tool_timeout_sec must be > 0")
        if self.run_timeout_sec is not None and self.run_timeout_sec <= 0:
            raise ValueError("run_timeout_sec must be > 0 or None")


@dataclass(frozen=True)
class TurnSnapshot:
    turn: int
    assistant: ChatMessage
    tool_results: tuple[ChatMessage, ...]
    messages: tuple[ChatMessage, ...]
    context_messages: tuple[ChatMessage, ...]
    usage: Usage
    tool_specs: tuple[ToolSpec, ...] = ()


@dataclass(frozen=True)
class TurnPatch:
    """Replacement model context for the next turn.

    The transcript in ``HarnessResult.messages`` is never rewritten; only the
    context sent to the next LLM call changes. This is the hook compaction
    needs so it can replace old turns without losing the audit trail.
    """

    messages: Sequence[ChatMessage] | None = None


TransformMessages = Callable[
    [tuple[ChatMessage, ...]],
    Sequence[ChatMessage] | Awaitable[Sequence[ChatMessage]],
]
GetMessages = Callable[
    [], Sequence[ChatMessage] | Awaitable[Sequence[ChatMessage]]
]
ShouldStopAfterTurn = Callable[[TurnSnapshot], bool | Awaitable[bool]]
PrepareNextTurn = Callable[
    [TurnSnapshot],
    TurnPatch | None | Awaitable[TurnPatch | None],
]


@dataclass(frozen=True)
class HarnessHooks:
    """Optional extension points; each one is a no-op when omitted."""

    transform_messages: TransformMessages | None = None
    get_steering_messages: GetMessages | None = None
    get_follow_up_messages: GetMessages | None = None
    should_stop_after_turn: ShouldStopAfterTurn | None = None
    prepare_next_turn: PrepareNextTurn | None = None


@dataclass(frozen=True)
class HarnessResult:
    run_id: str
    trace_id: str
    status: HarnessStatus
    messages: tuple[ChatMessage, ...]
    final_message: ChatMessage | None
    turns: int
    tool_calls: int
    tool_errors: int
    usage: Usage
    error: str | None = None


@dataclass
class _RunState:
    run_id: str
    trace_id: str
    messages: list[ChatMessage]
    context_messages: list[ChatMessage]
    turns: int = 0
    tool_calls: int = 0
    tool_errors: int = 0
    usage: Usage = field(default_factory=Usage)
    last_assistant: ChatMessage | None = None


@dataclass(frozen=True)
class _ToolOutcome:
    message: ChatMessage
    result: HarnessToolResult


class AgentHarness:
    def __init__(
        self,
        *,
        llm: LLMProvider,
        tools: ToolExecutor | FunctionToolExecutor | None = None,
        system_prompt: str | None = None,
        session_id: str | None = None,
        limits: HarnessLimits | None = None,
        hooks: HarnessHooks | None = None,
        event_sink: EventSink | None = None,
        tracer: Tracer | None = None,
        tool_execution: Literal["sequential", "parallel"] = "sequential",
        metadata: Mapping[str, Any] | None = None,
    ) -> None:
        self.llm = llm
        self.tools = tools
        self.system_prompt = system_prompt
        self.session_id = session_id
        self.limits = limits or HarnessLimits()
        self.limits.validate()
        if tool_execution not in ("sequential", "parallel"):
            raise ValueError("tool_execution must be sequential or parallel")
        self.hooks = hooks or HarnessHooks()
        self.event_sink = event_sink
        self.tracer = tracer
        self.tool_execution = tool_execution
        self.metadata = dict(metadata or {})

    async def run(
        self,
        prompt: str | ChatMessage | Sequence[ChatMessage],
        *,
        trace_id: str | None = None,
    ) -> HarnessResult:
        if isinstance(prompt, str):
            initial: list[ChatMessage] = [
                ChatMessage(role="user", content=prompt)
            ]
        elif isinstance(prompt, ChatMessage):
            initial = [prompt]
        else:
            initial = list(prompt)
        if not initial:
            raise ValueError("prompt must contain at least one message")
        return await self._start(initial, trace_id)

    async def continue_(
        self,
        messages: Sequence[ChatMessage],
        *,
        trace_id: str | None = None,
    ) -> HarnessResult:
        """Continue a transcript whose last message is user or tool."""
        initial = list(messages)
        if not initial:
            raise ValueError("continue_ needs at least one message")
        if initial[-1].role not in ("user", "tool"):
            raise ValueError(
                "continue_ requires the last message role to be user or tool; "
                f"got {initial[-1].role!r}"
            )
        return await self._start(initial, trace_id)

    async def _start(
        self, initial: list[ChatMessage], trace_id: str | None
    ) -> HarnessResult:
        if self.system_prompt and initial[0].role != "system":
            initial.insert(
                0, ChatMessage(role="system", content=self.system_prompt)
            )
        state = _RunState(
            run_id=new_id("run"),
            trace_id=trace_id or uuid.uuid4().hex,
            messages=list(initial),
            context_messages=list(initial),
        )
        async with self._span(
            "harness.run",
            trace_id=state.trace_id,
            span_type="agent",
            session_id=self.session_id,
            run_id=state.run_id,
        ) as span:
            await self._emit("agent_start", state)
            for message in initial:
                await self._emit(
                    "message_start", state, message=message
                )
                await self._emit("message_end", state, message=message)

            result = await self._run_with_timeout(state)
            span.set_attribute("harness.status", result.status)
            span.set_attribute("harness.turns", result.turns)
            span.set_attribute("harness.tool_calls", result.tool_calls)
            span.set_attribute("harness.tool_errors", result.tool_errors)
            if result.status in (
                "failed",
                "timeout",
                "tool_budget_exhausted",
                "max_turns",
            ):
                span.set_status(
                    "ERROR", (result.error or result.status)[:300]
                )
            return result

    async def _run_with_timeout(
        self, state: _RunState
    ) -> HarnessResult:
        try:
            if self.limits.run_timeout_sec is None:
                return await self._loop(state)
            return await asyncio.wait_for(
                self._loop(state), timeout=self.limits.run_timeout_sec
            )
        except TimeoutError:
            return await self._finish(
                state,
                "timeout",
                f"运行超过 {self.limits.run_timeout_sec}s 时限。",
            )
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            return await self._finish(
                state,
                "failed",
                f"{type(exc).__name__}: {str(exc)[:300]}",
            )

    async def _loop(self, state: _RunState) -> HarnessResult:
        pending: list[ChatMessage] = []
        while True:
            has_more_tool_calls = True
            while has_more_tool_calls or pending:
                if state.turns >= self.limits.max_turns:
                    return await self._finish(
                        state,
                        "max_turns",
                        f"达到最大轮次 {self.limits.max_turns}。",
                    )
                state.turns += 1
                await self._emit("turn_start", state)

                if pending:
                    for message in pending:
                        await self._append_message(state, message)
                    pending = []

                visible = list(state.context_messages)
                if self.hooks.transform_messages is not None:
                    transformed = await _maybe_await(
                        self.hooks.transform_messages(
                            tuple(state.context_messages)
                        )
                    )
                    visible = list(transformed)

                async with self._span(
                    "harness.llm",
                    trace_id=state.trace_id,
                    span_type="llm",
                    turn=state.turns,
                ) as llm_span:
                    try:
                        response = await self.llm.complete(
                            visible, tools=self._tool_specs()
                        )
                    except asyncio.CancelledError:
                        raise
                    except Exception as exc:
                        llm_span.set_status(
                            "ERROR",
                            f"{type(exc).__name__}: {str(exc)[:200]}",
                        )
                        return await self._finish(
                            state,
                            "failed",
                            f"LLM 调用失败：{type(exc).__name__}: "
                            f"{str(exc)[:300]}",
                        )
                    llm_span.add_usage(response.usage)

                state.usage = state.usage + response.usage
                assistant = ChatMessage(
                    role="assistant",
                    content=response.content,
                    tool_calls=response.tool_calls,
                )
                state.last_assistant = assistant
                await self._append_message(state, assistant)

                tool_results: list[ChatMessage] = []
                has_more_tool_calls = False
                terminate = False
                if response.tool_calls:
                    if (
                        state.tool_calls + len(response.tool_calls)
                        > self.limits.max_tool_calls
                    ):
                        state.tool_calls += len(response.tool_calls)
                        state.tool_errors += len(response.tool_calls)
                        tool_results = self._budget_messages(
                            response.tool_calls
                        )
                        for message in tool_results:
                            await self._append_message(state, message)
                        await self._emit(
                            "turn_end",
                            state,
                            message=assistant,
                            payload={"tool_results": tuple(tool_results)},
                        )
                        return await self._finish(
                            state,
                            "tool_budget_exhausted",
                            f"工具调用预算 "
                            f"{self.limits.max_tool_calls} 次已耗尽。",
                        )

                    outcomes, terminate, errors = await self._execute_tools(
                        state, response.tool_calls
                    )
                    state.tool_calls += len(response.tool_calls)
                    state.tool_errors += errors
                    tool_results = [outcome.message for outcome in outcomes]
                    for message in tool_results:
                        await self._append_message(state, message)
                    has_more_tool_calls = not terminate

                await self._emit(
                    "turn_end",
                    state,
                    message=assistant,
                    payload={"tool_results": tuple(tool_results)},
                )

                snapshot = TurnSnapshot(
                    turn=state.turns,
                    assistant=assistant,
                    tool_results=tuple(tool_results),
                    messages=tuple(state.messages),
                    context_messages=tuple(state.context_messages),
                    usage=state.usage,
                    tool_specs=tuple(self._tool_specs()),
                )
                if self.hooks.prepare_next_turn is not None:
                    patch = await _maybe_await(
                        self.hooks.prepare_next_turn(snapshot)
                    )
                    if patch is not None and patch.messages is not None:
                        state.context_messages = list(patch.messages)

                if self.hooks.should_stop_after_turn is not None:
                    if await _maybe_await(
                        self.hooks.should_stop_after_turn(snapshot)
                    ):
                        return await self._finish(
                            state, "stopped", "本轮结束后收到停止请求。"
                        )

                if self.hooks.get_steering_messages is not None:
                    pending = list(
                        await _maybe_await(
                            self.hooks.get_steering_messages()
                        )
                    )

            if self.hooks.get_follow_up_messages is not None:
                follow_up = list(
                    await _maybe_await(
                        self.hooks.get_follow_up_messages()
                    )
                )
                if follow_up:
                    pending = follow_up
                    continue

            return await self._finish(state, "completed")

    async def _append_message(
        self, state: _RunState, message: ChatMessage
    ) -> None:
        state.messages.append(message)
        state.context_messages.append(message)
        await self._emit("message_start", state, message=message)
        await self._emit("message_end", state, message=message)

    def _budget_messages(
        self, calls: Sequence[ToolCall]
    ) -> list[ChatMessage]:
        return [
            ChatMessage(
                role="tool",
                content=(
                    f"工具调用预算 {self.limits.max_tool_calls} 次已耗尽，"
                    f"未执行工具 {call.name}。"
                ),
                tool_call_id=call.id,
                name=call.name,
                is_error=True,
            )
            for call in calls
        ]

    async def _execute_tools(
        self, state: _RunState, calls: Sequence[ToolCall]
    ) -> tuple[list[_ToolOutcome], bool, int]:
        if self.tool_execution == "parallel":
            outcomes = await asyncio.gather(
                *(self._execute_tool(state, call) for call in calls)
            )
        else:
            outcomes = [
                await self._execute_tool(state, call) for call in calls
            ]
        terminate = all(outcome.result.terminate for outcome in outcomes)
        errors = sum(1 for outcome in outcomes if outcome.result.is_error)
        return list(outcomes), terminate, errors

    async def _execute_tool(
        self, state: _RunState, call: ToolCall
    ) -> _ToolOutcome:
        await self._emit("tool_start", state, tool_call=call)
        context = HarnessToolContext(
            run_id=state.run_id,
            trace_id=state.trace_id,
            turn=state.turns,
            tool_call_id=call.id,
            session_id=self.session_id,
            metadata=self.metadata,
        )
        async with self._span(
            "harness.tool",
            trace_id=state.trace_id,
            span_type="tool",
            tool_name=call.name,
            tool_call_id=call.id,
        ) as tool_span:
            result: HarnessToolResult
            tool_status = "OK"
            if self.tools is None:
                result = HarnessToolResult(
                    content=f"未知工具：{call.name}。", is_error=True
                )
                tool_status = "ERROR"
            else:
                try:
                    outcome = await asyncio.wait_for(
                        self.tools.execute(call, context),
                        timeout=self.limits.tool_timeout_sec,
                    )
                    if isinstance(outcome, HarnessToolResult):
                        result = outcome
                    elif isinstance(outcome, str):
                        result = HarnessToolResult(content=outcome)
                    else:
                        result = HarnessToolResult(content=str(outcome))
                except asyncio.CancelledError:
                    raise
                except KeyError:
                    result = HarnessToolResult(
                        content=f"未知工具：{call.name}。", is_error=True
                    )
                    tool_status = "ERROR"
                except TimeoutError:
                    result = HarnessToolResult(
                        content=(
                            f"工具 {call.name} 超时 "
                            f"(>{self.limits.tool_timeout_sec}s)。"
                        ),
                        is_error=True,
                    )
                    tool_status = "TIMEOUT"
                except Exception as exc:
                    result = HarnessToolResult(
                        content=(
                            f"工具 {call.name} 执行失败："
                            f"{type(exc).__name__}: {str(exc)[:200]}"
                        ),
                        is_error=True,
                    )
                    tool_status = "ERROR"

            tool_span.set_attribute("tool.is_error", result.is_error)
            if result.is_error and tool_status == "OK":
                tool_status = "ERROR"
            if tool_status != "OK":
                tool_span.set_status(tool_status, result.content[:200])

            await self._emit(
                "tool_end",
                state,
                tool_call=call,
                tool_result=result,
                error=result.content[:200] if result.is_error else None,
            )
            return _ToolOutcome(
                message=ChatMessage(
                    role="tool",
                    content=result.content,
                    tool_call_id=call.id,
                    name=call.name,
                    is_error=result.is_error,
                    exit_code=result.exit_code,
                ),
                result=result,
            )

    def _tool_specs(self) -> list[ToolSpec]:
        if self.tools is None:
            return []
        return list(self.tools.specs())

    async def _finish(
        self, state: _RunState, status: HarnessStatus, error: str | None = None
    ) -> HarnessResult:
        await self._emit(
            "agent_end",
            state,
            message=state.last_assistant,
            error=error,
            payload={"status": status},
        )
        return HarnessResult(
            run_id=state.run_id,
            trace_id=state.trace_id,
            status=status,
            messages=tuple(state.messages),
            final_message=state.last_assistant,
            turns=state.turns,
            tool_calls=state.tool_calls,
            tool_errors=state.tool_errors,
            usage=state.usage,
            error=error,
        )

    @asynccontextmanager
    async def _span(self, name: str, *, trace_id: str, **attributes):
        if self.tracer is None:
            yield _NullSpan()
            return
        async with self.tracer.span(
            name, trace_id=trace_id, **attributes
        ) as span:
            yield span

    async def _emit(
        self,
        event_type: HarnessEventType,
        state: _RunState,
        *,
        message: ChatMessage | None = None,
        tool_call: ToolCall | None = None,
        tool_result: Any = None,
        error: str | None = None,
        payload: Mapping[str, Any] | None = None,
    ) -> None:
        if self.event_sink is None:
            return
        event = HarnessEvent(
            type=event_type,
            run_id=state.run_id,
            trace_id=state.trace_id,
            turn=state.turns,
            message=message,
            tool_call=tool_call,
            tool_result=tool_result,
            error=error,
            payload=dict(payload or {}),
        )
        try:
            outcome = self.event_sink(event)
            if inspect.isawaitable(outcome):
                await outcome
        except Exception:
            # Observers must not be able to break the loop.
            logger.exception("harness event sink failed for %s", event_type)


async def _maybe_await(value):
    if inspect.isawaitable(value):
        return await value
    return value


class _NullSpan:
    span_id = "null"

    def add_usage(self, usage: Usage) -> None:
        pass

    def set_attribute(self, key: str, value: Any) -> None:
        pass

    def set_status(
        self, status: str, error_message: str | None = None
    ) -> None:
        pass

    def add_event(self, name: str, **attributes: Any) -> None:
        pass
