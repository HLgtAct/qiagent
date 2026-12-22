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
from dataclasses import dataclass, field, replace
from typing import Any, Literal

from ..core.errors import classify_exception
from ..core.llm import LLMProvider, LLMResponse
from ..core.models import ChatMessage, ToolCall, ToolSpec, Usage, new_id
from ..core.ports import Tracer
from observability.failures import (
    FailureRecord,
    StackFrame,
    arguments_reference,
    exception_stack_frames,
    get_default_failure_recorder,
)
from .events import EventSink, HarnessEvent, HarnessEventType
from .tools import (
    FunctionToolExecutor,
    HarnessToolContext,
    HarnessToolResult,
    ToolExecutor,
)

logger = logging.getLogger(__name__)

_NULL_SPAN_IDS = {"", "null", "noop"}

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
    max_tool_calls: int | None = 20
    tool_timeout_sec: float = 60.0
    run_timeout_sec: float | None = None

    def validate(self) -> None:
        if self.max_turns < 1:
            raise ValueError("max_turns must be >= 1")
        if self.max_tool_calls is not None and self.max_tool_calls < 0:
            raise ValueError("max_tool_calls must be >= 0 or None")
        if self.tool_timeout_sec <= 0:
            raise ValueError("tool_timeout_sec must be > 0")
        if self.run_timeout_sec is not None and self.run_timeout_sec <= 0:
            raise ValueError("run_timeout_sec must be > 0 or None")


@dataclass(frozen=True)
class HarnessSpanNames:
    """Span names so callers can keep their existing trace vocabulary."""

    run: str = "harness.run"
    llm: str = "harness.llm"
    tool: str = "harness.tool"


@dataclass(frozen=True)
class BeforeLLM:
    run_id: str
    trace_id: str
    turn: int
    messages: tuple[ChatMessage, ...]
    usage: Usage
    span_id: str | None = None


@dataclass(frozen=True)
class HarnessStop:
    """A pre-LLM decision to stop instead of calling the model."""

    kind: str = "stopped"
    status: HarnessStatus = "stopped"
    error: str | None = None
    attributes: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class BeforeLLMResult:
    """Messages to inject and/or a stop decision for the next LLM call."""

    messages: tuple[ChatMessage, ...] = ()
    stop: HarnessStop | None = None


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


@dataclass(frozen=True)
class LLMFailure:
    error: Exception
    messages: tuple[ChatMessage, ...]
    context_messages: tuple[ChatMessage, ...]
    tool_specs: tuple[ToolSpec, ...] = ()


OnLLMError = Callable[
    [LLMFailure], TurnPatch | None | Awaitable[TurnPatch | None]
]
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
BeforeLLMCheck = Callable[
    [BeforeLLM],
    BeforeLLMResult | HarnessStop | None | Awaitable[BeforeLLMResult | HarnessStop | None],
]
AfterToolResult = Callable[
    [ToolCall, HarnessToolResult],
    HarnessToolResult | None | Awaitable[HarnessToolResult | None],
]


@dataclass(frozen=True)
class HarnessHooks:
    """Optional extension points; each one is a no-op when omitted."""

    transform_messages: TransformMessages | None = None
    get_steering_messages: GetMessages | None = None
    get_follow_up_messages: GetMessages | None = None
    should_stop_after_turn: ShouldStopAfterTurn | None = None
    prepare_next_turn: PrepareNextTurn | None = None
    before_llm: BeforeLLMCheck | None = None
    after_tool_result: AfterToolResult | None = None
    on_llm_error: OnLLMError | None = None


def compose_hooks(*hooks: HarnessHooks | None) -> HarnessHooks:
    """Chain hooks in order.

    * ``transform_messages`` pipes each output into the next hook.
    * steering/follow-up messages are concatenated.
    * any ``should_stop_after_turn`` true stops the run.
    * ``prepare_next_turn`` applies patches sequentially; each later hook sees
      the context produced by the earlier one.
    * ``before_llm`` returns the first stop/injection decision.
    * ``on_llm_error`` returns the first recovery patch.
    """
    ordered = tuple(hook for hook in hooks if hook is not None)
    if not ordered:
        return HarnessHooks()
    if len(ordered) == 1:
        return ordered[0]

    def _has(name: str) -> bool:
        return any(getattr(hook, name) is not None for hook in ordered)

    async def transform_messages(messages):
        current = tuple(messages)
        for hook in ordered:
            if hook.transform_messages is not None:
                current = tuple(
                    await _maybe_await(hook.transform_messages(current))
                )
        return current

    async def get_steering_messages():
        collected: list[ChatMessage] = []
        for hook in ordered:
            if hook.get_steering_messages is not None:
                collected.extend(
                    await _maybe_await(hook.get_steering_messages())
                )
        return collected

    async def get_follow_up_messages():
        collected: list[ChatMessage] = []
        for hook in ordered:
            if hook.get_follow_up_messages is not None:
                collected.extend(
                    await _maybe_await(hook.get_follow_up_messages())
                )
        return collected

    async def should_stop_after_turn(snapshot):
        for hook in ordered:
            if hook.should_stop_after_turn is not None:
                if await _maybe_await(hook.should_stop_after_turn(snapshot)):
                    return True
        return False

    async def prepare_next_turn(snapshot):
        current = snapshot
        changed = False
        for hook in ordered:
            if hook.prepare_next_turn is None:
                continue
            patch = await _maybe_await(hook.prepare_next_turn(current))
            if patch is not None and patch.messages is not None:
                current = replace(
                    current,
                    context_messages=tuple(patch.messages),
                )
                changed = True
        if not changed:
            return None
        return TurnPatch(messages=current.context_messages)

    async def on_llm_error(failure):
        # 恢复由首个处理者接管，后续策略不能用原始历史覆盖已修复的上下文。
        for hook in ordered:
            if hook.on_llm_error is None:
                continue
            patch = await _maybe_await(hook.on_llm_error(failure))
            if patch is not None and patch.messages is not None:
                return patch
        return None

    async def before_llm(context):
        for hook in ordered:
            if hook.before_llm is None:
                continue
            outcome = await _maybe_await(hook.before_llm(context))
            if outcome is None:
                continue
            decision = (
                outcome
                if isinstance(outcome, BeforeLLMResult)
                else BeforeLLMResult(stop=outcome)
            )
            if decision.messages or decision.stop is not None:
                return decision
        return None

    async def after_tool_result(call, result):
        current = result
        for hook in ordered:
            if hook.after_tool_result is None:
                continue
            updated = await _maybe_await(
                hook.after_tool_result(call, current)
            )
            if isinstance(updated, HarnessToolResult):
                current = updated
        return current

    return HarnessHooks(
        transform_messages=transform_messages if _has("transform_messages") else None,
        get_steering_messages=(
            get_steering_messages if _has("get_steering_messages") else None
        ),
        get_follow_up_messages=(
            get_follow_up_messages if _has("get_follow_up_messages") else None
        ),
        should_stop_after_turn=(
            should_stop_after_turn if _has("should_stop_after_turn") else None
        ),
        prepare_next_turn=(
            prepare_next_turn if _has("prepare_next_turn") else None
        ),
        before_llm=before_llm if _has("before_llm") else None,
        after_tool_result=(
            after_tool_result if _has("after_tool_result") else None
        ),
        on_llm_error=on_llm_error if _has("on_llm_error") else None,
    )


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
    stop_kind: str | None = None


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
    run_span: Any | None = None
    stop_kind: str | None = None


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
        model: str | None = None,
        temperature: float = 0.0,
        initial_usage: Usage | None = None,
        span_names: HarnessSpanNames | None = None,
        run_span_attributes: Mapping[str, Any] | None = None,
        tool_span_attributes: Mapping[str, Any] | None = None,
        status_attributes: Mapping[HarnessStatus, Mapping[str, Any]] | None = None,
        unknown_tool_message: Callable[[str], str] | None = None,
        cancel_event: asyncio.Event | None = None,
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
        self.model = model
        self.temperature = temperature
        self.initial_usage = initial_usage or Usage()
        self.span_names = span_names or HarnessSpanNames()
        self.run_span_attributes = dict(run_span_attributes or {})
        self.tool_span_attributes = dict(tool_span_attributes or {})
        self.status_attributes = {
            status: dict(values)
            for status, values in (status_attributes or {}).items()
        }
        self.unknown_tool_message = unknown_tool_message
        self.cancel_event = cancel_event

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
            usage=self.initial_usage,
        )
        span_attributes = {
            "session_id": self.session_id,
            "run_id": state.run_id,
            **self.run_span_attributes,
        }
        async with self._span(
            self.span_names.run,
            trace_id=state.trace_id,
            span_type="agent",
            **span_attributes,
        ) as span:
            state.run_span = span
            await self._emit("agent_start", state)
            for message in initial:
                await self._emit(
                    "message_start", state, message=message
                )
                await self._emit("message_end", state, message=message)

            result = await self._run_with_timeout(state)
            span.add_usage(result.usage)
            span.set_attribute("harness.status", result.status)
            span.set_attribute("harness.turns", result.turns)
            span.set_attribute("harness.tool_calls", result.tool_calls)
            span.set_attribute("harness.tool_errors", result.tool_errors)
            if result.stop_kind is not None:
                span.set_attribute("harness.stop_kind", result.stop_kind)
            for key, value in self.status_attributes.get(
                result.status, {}
            ).items():
                span.set_attribute(key, value)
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
            self._record_run_failure(
                state, error_code="RUN_TIMEOUT", exception_type="TimeoutError",
                message=f"运行超过 {self.limits.run_timeout_sec}s 时限。",
                retryable=False, frames=[],
            )
            return await self._finish(
                state,
                "timeout",
                f"运行超过 {self.limits.run_timeout_sec}s 时限。",
            )
        except asyncio.CancelledError:
            state.stop_kind = "cancel"
            if state.run_span is not None:
                state.run_span.set_attribute("harness.status", "cancelled")
                state.run_span.set_attribute("harness.stop_kind", "cancel")
            try:
                await self._emit(
                    "agent_end",
                    state,
                    message=state.last_assistant,
                    error="运行已取消。",
                    payload={"status": "cancelled"},
                )
            except asyncio.CancelledError:
                pass
            raise
        except Exception as exc:
            decision = classify_exception(exc)
            self._record_run_failure(
                state, error_code="RUN_EXCEPTION",
                exception_type=type(exc).__name__, message=str(exc),
                retryable=decision.retryable,
                frames=exception_stack_frames(exc),
                attributes={"error.kind": decision.kind.value, "error.reason": decision.reason},
            )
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

                if pending:
                    for message in pending:
                        await self._append_message(state, message)
                    pending = []

                if self._cancelled():
                    state.stop_kind = "cancel"
                    return await self._finish(
                        state, "stopped", "运行已取消。"
                    )

                stop = await self._before_llm(state)
                if stop is not None:
                    state.stop_kind = stop.kind
                    if state.run_span is not None:
                        for key, value in stop.attributes.items():
                            state.run_span.set_attribute(key, value)
                    return await self._finish(
                        state, stop.status, stop.error or stop.kind
                    )

                state.turns += 1
                await self._emit("turn_start", state)
                if state.run_span is not None:
                    state.run_span.set_attribute("qiagent.step", state.turns)

                visible = list(state.context_messages)
                if self.hooks.transform_messages is not None:
                    transformed = await _maybe_await(
                        self.hooks.transform_messages(
                            tuple(state.context_messages)
                        )
                    )
                    visible = list(transformed)

                async with self._span(
                    self.span_names.llm,
                    trace_id=state.trace_id,
                    span_type="llm",
                    turn=state.turns,
                ) as llm_span:
                    if self.model is not None:
                        llm_span.set_attribute(
                            "gen_ai.request.model", self.model
                        )
                    try:
                        for attempt in range(2):
                            tool_specs = tuple(self._tool_specs())
                            try:
                                response = await self.llm.complete(
                                    visible,
                                    tools=tool_specs,
                                    model=self.model,
                                    temperature=self.temperature,
                                )
                                break
                            except asyncio.CancelledError:
                                raise
                            except Exception as exc:
                                if attempt or self.hooks.on_llm_error is None:
                                    raise
                                patch = await _maybe_await(
                                    self.hooks.on_llm_error(
                                        LLMFailure(
                                            error=exc,
                                            messages=tuple(state.messages),
                                            context_messages=tuple(visible),
                                            tool_specs=tool_specs,
                                        )
                                    )
                                )
                                if patch is None or patch.messages is None:
                                    raise
                                state.context_messages = list(patch.messages)
                                if self._cancelled():
                                    state.stop_kind = "cancel"
                                    return await self._finish(state, "stopped", "运行已取消。")
                                stop = await self._before_llm(state)
                                if stop is not None:
                                    state.stop_kind = stop.kind
                                    if state.run_span is not None:
                                        for key, value in stop.attributes.items():
                                            state.run_span.set_attribute(key, value)
                                    return await self._finish(state, stop.status, stop.error or stop.kind)
                                visible = list(state.context_messages)
                                if self.hooks.transform_messages is not None:
                                    visible = list(await _maybe_await(
                                        self.hooks.transform_messages(tuple(visible))
                                    ))
                    except asyncio.CancelledError:
                        raise
                    except Exception as exc:
                        self._record_llm_failure(state, llm_span, exc)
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
                    llm_span.set_attribute(
                        "gen_ai.response.finish_reasons",
                        [response.finish_reason],
                    )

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
                    if self._cancelled():
                        state.stop_kind = "cancel"
                        return await self._finish(
                            state, "stopped", "运行已取消，未执行工具。"
                        )
                    if (
                        self.limits.max_tool_calls is not None
                        and state.tool_calls + len(response.tool_calls)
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

    async def _before_llm(self, state: _RunState) -> HarnessStop | None:
        if self.hooks.before_llm is None:
            return None
        context = BeforeLLM(
            run_id=state.run_id,
            trace_id=state.trace_id,
            turn=state.turns + 1,
            messages=tuple(state.context_messages),
            usage=state.usage,
            span_id=state.run_span.span_id if state.run_span else None,
        )
        outcome = await _maybe_await(self.hooks.before_llm(context))
        if outcome is None:
            return None
        if isinstance(outcome, HarnessStop):
            return outcome
        for message in outcome.messages:
            await self._append_message(state, message)
        return outcome.stop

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
        limit = self.limits.max_tool_calls
        return [
            ChatMessage(
                role="tool",
                content=(
                    f"工具调用预算 {limit} 次已耗尽，"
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
        turn_calls = tuple(calls)
        if self.tool_execution == "parallel":
            outcomes = await asyncio.gather(
                *(
                    self._execute_tool(
                        state, call, index, len(turn_calls), turn_calls
                    )
                    for index, call in enumerate(turn_calls)
                )
            )
        else:
            outcomes = [
                await self._execute_tool(
                    state, call, index, len(turn_calls), turn_calls
                )
                for index, call in enumerate(turn_calls)
            ]
        terminate = all(outcome.result.terminate for outcome in outcomes)
        errors = sum(1 for outcome in outcomes if outcome.result.is_error)
        return list(outcomes), terminate, errors

    def _unknown_tool(self, name: str) -> HarnessToolResult:
        message = (
            self.unknown_tool_message(name)
            if self.unknown_tool_message is not None
            else f"未知工具：{name}。"
        )
        return HarnessToolResult(content=message, is_error=True)

    async def _execute_tool(
        self,
        state: _RunState,
        call: ToolCall,
        index: int,
        total: int,
        turn_calls: tuple[ToolCall, ...],
    ) -> _ToolOutcome:
        await self._emit("tool_start", state, tool_call=call)
        span_name = self.span_names.tool.format(
            name=call.name, tool_call_id=call.id
        )
        async with self._span(
            span_name,
            trace_id=state.trace_id,
            span_type="tool",
            tool_name=call.name,
            tool_call_id=call.id,
            **self.tool_span_attributes,
        ) as tool_span:
            context = HarnessToolContext(
                run_id=state.run_id,
                trace_id=state.trace_id,
                turn=state.turns,
                tool_call_id=call.id,
                session_id=self.session_id,
                metadata=self.metadata,
                span_id=tool_span.span_id,
                call_index=index,
                call_count=total,
                turn_calls=turn_calls,
                cancel_event=self.cancel_event,
            )
            result: HarnessToolResult
            tool_status = "OK"
            failure_exc: BaseException | None = None
            unknown_tool = False
            if self.tools is None:
                result = self._unknown_tool(call.name)
                tool_span.set_attribute("tool.unknown", True)
                tool_status = "ERROR"
                unknown_tool = True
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
                    result = self._unknown_tool(call.name)
                    tool_span.set_attribute("tool.unknown", True)
                    tool_status = "ERROR"
                    unknown_tool = True
                except TimeoutError as exc:
                    failure_exc = exc
                    result = HarnessToolResult(
                        content=(
                            f"工具 {call.name} 超时 "
                            f"(>{self.limits.tool_timeout_sec}s)。"
                        ),
                        is_error=True,
                    )
                    tool_status = "TIMEOUT"
                except Exception as exc:
                    failure_exc = exc
                    result = HarnessToolResult(
                        content=(
                            f"工具 {call.name} 执行失败："
                            f"{type(exc).__name__}: {str(exc)[:200]}"
                        ),
                        is_error=True,
                    )
                    tool_status = "ERROR"

            if self.hooks.after_tool_result is not None:
                try:
                    updated = await _maybe_await(
                        self.hooks.after_tool_result(call, result)
                    )
                except Exception:
                    # Result rewriting is an optimization; it must not break
                    # the tool loop.
                    logger.exception("after_tool_result hook failed")
                else:
                    if isinstance(updated, HarnessToolResult):
                        result = updated
            for key, value in result.attributes.items():
                tool_span.set_attribute(key, value)

            tool_span.set_attribute("tool.is_error", result.is_error)
            if result.is_error and tool_status == "OK":
                tool_status = "ERROR"
            if tool_status != "OK":
                tool_span.set_status(tool_status, result.content[:200])
            if result.is_error or tool_status != "OK":
                self._record_tool_failure(
                    state, call, tool_span, tool_status, result,
                    failure_exc, unknown_tool,
                )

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

    def _record_tool_failure(
        self,
        state: _RunState,
        call: ToolCall,
        tool_span: Any,
        tool_status: str,
        result: HarnessToolResult,
        exc: BaseException | None,
        unknown_tool: bool,
    ) -> None:
        attributes = dict(result.attributes or {})
        raw_meta = getattr(exc, "failure_metadata", None) if exc is not None else None
        meta = raw_meta if isinstance(raw_meta, Mapping) else {}

        explicit_code = (
            attributes.get("failure.error_code") or meta.get("error_code")
        )
        if explicit_code:
            error_code = str(explicit_code)
        elif unknown_tool:
            error_code = "UNKNOWN_TOOL"
        elif tool_status == "TIMEOUT":
            error_code = "TOOL_TIMEOUT"
        elif exc is not None:
            error_code = "TOOL_EXCEPTION"
        else:
            error_code = "TOOL_ERROR"

        frames: list[StackFrame] = []
        raw_frames = attributes.get("failure.stack_frames")
        if isinstance(raw_frames, list):
            for item in raw_frames[:20]:
                if not isinstance(item, Mapping) or not isinstance(item.get("file"), str):
                    continue
                try:
                    line = int(item.get("line") or 0)
                except (TypeError, ValueError):
                    line = 0
                frames.append(StackFrame(
                    file=item["file"],
                    line=line,
                    function=str(item.get("function") or ""),
                ))
        if not frames and exc is not None:
            frames = exception_stack_frames(exc)

        decision = classify_exception(exc) if exc is not None else None
        raw_retryable = attributes.get(
            "failure.retryable", meta.get("retryable")
        )
        if isinstance(raw_retryable, bool):
            retryable = raw_retryable
        elif decision is not None:
            retryable = decision.retryable
        else:
            retryable = False

        side_effect_state = (
            attributes.get("failure.side_effect_state")
            or meta.get("side_effect_state")
        )
        if attributes.get("tool.side_effect_uncertain"):
            side_effect_state = "uncertain"
        if side_effect_state not in ("none", "committed", "uncertain"):
            side_effect_state = None

        exception_type = (
            attributes.get("failure.exception_type")
            or meta.get("exception_type")
            or (type(exc).__name__ if exc is not None else None)
        )
        message = (
            attributes.get("failure.message")
            or meta.get("message")
            or result.content
        )
        span_id = _span_id_of(tool_span)
        record_attributes: dict[str, Any] = {}
        if decision is not None:
            record_attributes["error.kind"] = decision.kind.value
            record_attributes["error.reason"] = decision.reason
        record = FailureRecord(
            trace_id=state.trace_id,
            run_id=state.run_id,
            span_id=span_id,
            stage=str(attributes.get("failure.stage") or meta.get("stage") or "tool"),
            tool_name=call.name,
            agent_name=meta.get("agent_name"),
            error_code=error_code,
            exception_type=str(exception_type) if exception_type else None,
            message=str(message),
            stack_frames=frames,
            retryable=retryable,
            side_effect_state=side_effect_state,
            input_ref=arguments_reference(call.arguments),
            evidence_refs=[span_id] if span_id else [],
            attributes=record_attributes,
        )
        self._submit_failure(record)

    def _record_llm_failure(self, state: _RunState, llm_span: Any, exc: BaseException) -> None:
        decision = classify_exception(exc)
        span_id = _span_id_of(llm_span)
        record = FailureRecord(
            trace_id=state.trace_id,
            run_id=state.run_id,
            span_id=span_id,
            stage="llm",
            error_code="LLM_CALL_FAILED",
            exception_type=type(exc).__name__,
            message=str(exc),
            stack_frames=exception_stack_frames(exc),
            retryable=decision.retryable,
            evidence_refs=[span_id] if span_id else [],
            attributes={
                "error.kind": decision.kind.value,
                "error.reason": decision.reason,
            },
        )
        self._submit_failure(record)

    def _record_run_failure(
        self,
        state: _RunState,
        *,
        error_code: str,
        exception_type: str | None,
        message: str,
        retryable: bool,
        frames: list[StackFrame],
        attributes: Mapping[str, Any] | None = None,
    ) -> None:
        span_id = _span_id_of(state.run_span) if state.run_span is not None else None
        record = FailureRecord(
            trace_id=state.trace_id,
            run_id=state.run_id,
            span_id=span_id,
            stage="run",
            error_code=error_code,
            exception_type=exception_type,
            message=message,
            stack_frames=frames,
            retryable=retryable,
            evidence_refs=[span_id] if span_id else [],
            attributes=dict(attributes or {}),
        )
        self._submit_failure(record)

    @staticmethod
    def _submit_failure(record: FailureRecord) -> None:
        try:
            get_default_failure_recorder().record(record)
        except Exception:
            logger.exception("failed to record failure %s", record.error_code)

    def _tool_specs(self) -> list[ToolSpec]:
        if self.tools is None:
            return []
        return list(self.tools.specs())

    def _cancelled(self) -> bool:
        return self.cancel_event is not None and self.cancel_event.is_set()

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
            stop_kind=state.stop_kind,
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


def _span_id_of(span: Any) -> str | None:
    value = getattr(span, "span_id", None)
    if isinstance(value, str) and value not in _NULL_SPAN_IDS:
        return value
    return None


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
