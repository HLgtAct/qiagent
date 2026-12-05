"""Child agent execution: isolated context, ReAct loop, budgets, and envelopes."""

from __future__ import annotations

import asyncio
import json
import time
from dataclasses import dataclass, replace

from ..agents.registry import AgentRegistry
from ..core.config import RuntimeConfig
from ..core.events import Event, EventBus, EventType
from ..core.llm import LLMProvider
from ..core.models import (
    AgentDefinition,
    ChatMessage,
    DispatchRequest,
    Principal,
    SUMMARY_RECOMMENDED_CHARS,
    SubAgentResult,
    ToolCall,
    Usage,
    new_id,
)
from ..core.prompts import build_child_messages
from ..core.state import SharedState
from ..core.storage import ArtifactStore
from ..core.tools import (
    BudgetSignal,
    Tool,
    ToolBudgetTracker,
    ToolContext,
    ToolRegistry,
    ToolResult,
)
from ..core.ports import Tracer
from .control import RunControl
from .delegation import ChildDispatcher
from .errors import classify_exception
from .llm import RetryingLLM


class AgentConfigurationError(Exception):
    pass


@dataclass
class _Counters:
    tool_calls: int = 0
    mutations: int = 0
    consecutive_failures: int = 0


class ChildAgentRunner(ChildDispatcher):
    def __init__(
        self,
        *,
        llm: LLMProvider,
        registry: AgentRegistry,
        tool_registry: ToolRegistry,
        config: RuntimeConfig,
        tracer: Tracer,
        events: EventBus,
        store: ArtifactStore,
        state: SharedState,
    ) -> None:
        self.llm = (
            llm
            if isinstance(llm, RetryingLLM)
            else RetryingLLM(
                llm,
                max_attempts=max(1, config.limits.max_retries + 1),
                base_delay=config.retry_backoff_sec,
            )
        )
        self.registry = registry
        self.tool_registry = tool_registry
        self.config = config
        self.tracer = tracer
        self.events = events
        self.store = store
        self.state = state

    async def run(
        self,
        request: DispatchRequest,
        *,
        principal: Principal,
        session_id: str,
        run_id: str | None = None,
        control: RunControl | None = None,
    ) -> SubAgentResult:
        trace_id = request.trace_id or self.tracer.new_trace_id()
        run_id = run_id or new_id("run")
        try:
            agent = self.registry.get(request.agent)
        except KeyError:
            return SubAgentResult.failure(
                f"未注册的 Agent：{request.agent}",
                "UNKNOWN_AGENT",
                child_status="invalid_request",
                trace_id=trace_id,
                run_id=run_id,
                agent=request.agent,
            )

        if request.depth > self.config.limits.max_depth:
            return SubAgentResult.failure(
                f"嵌套深度 {request.depth} 超过上限 "
                f"{self.config.limits.max_depth}。",
                "MAX_DEPTH_EXCEEDED",
                trace_id=trace_id,
                run_id=run_id,
                agent=agent.name,
            )

        timeout = (
            request.timeout_sec
            if request.timeout_sec is not None
            else self.config.limits.child_timeout_sec
        )
        try:
            return await asyncio.wait_for(
                self._execute(
                    agent=agent,
                    request=request,
                    principal=principal,
                    session_id=session_id,
                    trace_id=trace_id,
                    run_id=run_id,
                    control=control,
                ),
                timeout=max(0.001, timeout),
            )
        except asyncio.TimeoutError:
            return SubAgentResult.failure(
                f"子 Agent（{agent.name}）执行超时（>{timeout:.3f}s）。",
                "SUB_AGENT_TIMEOUT",
                child_status="timed_out",
                trace_id=trace_id,
                run_id=run_id,
                agent=agent.name,
            )
        except asyncio.CancelledError:
            raise

    async def _execute(
        self,
        *,
        agent: AgentDefinition,
        request: DispatchRequest,
        principal: Principal,
        session_id: str,
        trace_id: str,
        run_id: str,
        control: RunControl | None = None,
    ) -> SubAgentResult:
        started = time.monotonic()
        try:
            tools = self._child_tools(agent)
        except AgentConfigurationError as exc:
            return SubAgentResult.failure(
                f"Agent 配置错误：{exc}",
                "INVALID_AGENT_CONFIG",
                child_status="invalid_request",
                trace_id=trace_id,
                run_id=run_id,
                agent=agent.name,
            )

        async with self.tracer.span(
            "child.run",
            trace_id=trace_id,
            parent=request.parent_span_id,
            span_type="agent",
            session_id=session_id,
            agent=agent.name,
            depth=request.depth,
        ) as span:
            messages = build_child_messages(agent.system_prompt, request)
            specs = [tool.spec for tool in tools.values()]
            budget = ToolBudgetTracker(self.config.tool_budget)
            usage = Usage()
            counters = _Counters()
            turns = 0
            usage_warned = False

            context = ToolContext(
                principal=principal,
                session_id=session_id,
                trace_id=trace_id,
                span_id=span.span_id,
                depth=request.depth,
                state=self.state,
                store=self.store,
                events=self.events,
                tracer=self.tracer,
                parent_messages=request.parent_messages,
            )

            while turns < agent.max_turns:
                if control is not None and not await self._apply_control(
                    control, agent, trace_id, span.span_id, messages
                ):
                    span.set_attribute("qiagent.circuit_breaker", "stopped")
                    return SubAgentResult.failure(
                        "运行已被停止。",
                        "RUN_STOPPED",
                        child_status="cancelled",
                        usage=replace(
                            usage, turns=turns, tool_calls=counters.tool_calls
                        ),
                        trace_id=trace_id,
                        run_id=run_id,
                        agent=agent.name,
                    )
                if self._usage_exhausted(usage):
                    span.set_attribute("qiagent.circuit_breaker", "usage_budget")
                    return SubAgentResult.failure(
                        "子 Agent 达到 token/成本硬预算上限，停止执行。",
                        "USAGE_BUDGET_EXHAUSTED",
                        child_status="tool_budget_exhausted",
                        usage=replace(
                            usage, turns=turns, tool_calls=counters.tool_calls
                        ),
                        trace_id=trace_id,
                        run_id=run_id,
                        agent=agent.name,
                    )
                if not usage_warned and self._usage_soft_exceeded(usage):
                    usage_warned = True
                    await self._attention(agent, trace_id, span.span_id, "usage_soft_exceeded")

                turns += 1
                span.set_attribute("qiagent.step", turns)
                await self.events.publish(
                    Event(
                        EventType.CHILD_PROGRESS,
                        trace_id,
                        {
                            "agent": agent.name,
                            "turn": turns,
                            "messages": len(messages),
                            "tools": len(specs),
                        },
                        span_id=span.span_id,
                    )
                )

                try:
                    async with self.tracer.span(
                        "llm.complete",
                        trace_id=trace_id,
                        span_type="llm",
                        agent=agent.name,
                        **{"gen_ai.request.model": request.model or agent.model},
                    ) as llm_span:
                        response = await self.llm.complete(
                            messages,
                            tools=specs,
                            model=request.model or agent.model,
                        )
                        llm_span.add_usage(response.usage)
                        llm_span.set_attribute(
                            "gen_ai.response.finish_reasons", [response.finish_reason]
                        )
                except asyncio.CancelledError:
                    raise
                except Exception as exc:
                    decision = classify_exception(exc)
                    return SubAgentResult.failure(
                        f"LLM 调用失败（{decision.kind.value}）："
                        f"{type(exc).__name__}: {str(exc)[:200]}",
                        "LLM_ERROR",
                        usage=replace(
                            usage, turns=turns, tool_calls=counters.tool_calls
                        ),
                        trace_id=trace_id,
                        run_id=run_id,
                        agent=agent.name,
                    )

                usage = usage + response.usage
                span.add_usage(response.usage)

                if not response.tool_calls:
                    return await self._finalize(
                        agent=agent,
                        request=request,
                        content=response.content,
                        usage=usage,
                        turns=turns,
                        counters=counters,
                        mutations=counters.mutations,
                        run_id=run_id,
                        trace_id=trace_id,
                        started=started,
                        span=span,
                    )

                messages.append(
                    ChatMessage(
                        role="assistant",
                        content=response.content,
                        tool_calls=response.tool_calls,
                    )
                )

                for call in response.tool_calls:
                    counters.tool_calls += 1
                    tool = tools.get(call.name)
                    if tool is None:
                        messages.append(
                            self._tool_message(
                                call,
                                f"未知或未授权工具：{call.name}。"
                                f"可用工具：{', '.join(sorted(tools)) or '无'}",
                            )
                        )
                        continue

                    if budget.check(call.name) is BudgetSignal.HARD_EXCEEDED:
                        span.set_attribute("qiagent.circuit_breaker", "tool_budget")
                        return SubAgentResult.failure(
                            f"工具预算 {self.config.tool_budget.hard} 次已耗尽。",
                            "TOOL_BUDGET_EXHAUSTED",
                            child_status="tool_budget_exhausted",
                            usage=replace(
                                usage,
                                turns=turns,
                                tool_calls=counters.tool_calls,
                            ),
                            trace_id=trace_id,
                            run_id=run_id,
                            agent=agent.name,
                        )

                    guard = self._authority_guard(tool)
                    if guard is not None:
                        messages.append(self._tool_message(call, guard))
                        continue

                    outcome = await self._execute_tool(
                        call, tool, context, agent.name
                    )
                    messages.append(
                        self._tool_message(call, outcome.content)
                    )
                    if outcome.is_error:
                        counters.consecutive_failures += 1
                        if counters.consecutive_failures >= 3:
                            await self._attention(
                                agent,
                                trace_id,
                                span.span_id,
                                "consecutive_tool_failures",
                            )
                    else:
                        counters.consecutive_failures = 0
                        if tool.mutation:
                            counters.mutations += 1

                    if budget.record(call.name) is BudgetSignal.SOFT_EXCEEDED:
                        await self._attention(
                            agent,
                            trace_id,
                            span.span_id,
                            "tool_budget_soft_exceeded",
                        )

            span.set_attribute("qiagent.circuit_breaker", "max_turns")
            return SubAgentResult.failure(
                f"子 Agent 达到最大轮次 {agent.max_turns}，未得到最终结论。",
                "MAX_TURNS_EXCEEDED",
                usage=replace(
                    usage, turns=turns, tool_calls=counters.tool_calls
                ),
                trace_id=trace_id,
                run_id=run_id,
                agent=agent.name,
            )

    async def _execute_tool(
        self,
        call: ToolCall,
        tool: Tool,
        context: ToolContext,
        agent_name: str,
    ) -> ToolResult:
        async with self.tracer.span(
            f"tool.{call.name}",
            trace_id=context.trace_id,
            span_type="tool",
            tool_name=call.name,
            tool_call_id=call.id,
            agent=agent_name,
        ) as tool_span:
            try:
                outcome = await asyncio.wait_for(
                    tool.run(call.arguments, context),
                    timeout=self.config.tool_timeout_sec,
                )
            except asyncio.CancelledError:
                raise
            except TimeoutError:
                tool_span.set_status(
                    "TIMEOUT", f"tool {call.name} exceeded tool_timeout_sec"
                )
                return ToolResult(
                    content=(
                        f"工具 {call.name} 超时 "
                        f"(>{self.config.tool_timeout_sec}s)。"
                    ),
                    is_error=True,
                )
            except Exception as exc:
                tool_span.set_status(
                    "ERROR", f"{type(exc).__name__}: {str(exc)[:200]}"
                )
                return ToolResult(
                    content=(
                        f"工具 {call.name} 执行失败："
                        f"{type(exc).__name__}: {str(exc)[:200]}"
                    ),
                    is_error=True,
                )

            tool_span.set_attribute("tool.is_error", outcome.is_error)
            if outcome.is_error:
                # Tool failures are converted into results so the loop can
                # continue; the span must still record ERROR for the evals.
                tool_span.set_status("ERROR", outcome.content[:200])
            return outcome

    def _child_tools(self, agent: AgentDefinition) -> dict[str, Tool]:
        tools: dict[str, Tool] = {}
        for name in agent.tools:
            if name == "subagent":
                continue
            try:
                tools[name] = self.tool_registry.get(name)
            except KeyError as exc:
                raise AgentConfigurationError(
                    f"Agent {agent.name} 声明了未注册工具：{name}"
                ) from exc
        return tools

    def _authority_guard(self, tool: Tool) -> str | None:
        action = tool.authority_action
        if action is None:
            return None
        decision = self.config.authority.resolve(action)
        if decision == "forbid":
            return f"权限策略禁止操作：{action}。"
        if decision == "confirm":
            return (
                f"操作 {action} 需要人工审批，但当前运行未接入审批管理器，"
                "已拒绝执行。"
            )
        return None

    @staticmethod
    def _tool_message(call: ToolCall, content: str) -> ChatMessage:
        return ChatMessage(
            role="tool",
            content=content,
            tool_call_id=call.id,
            name=call.name,
        )

    async def _apply_control(
        self,
        control: RunControl,
        agent: AgentDefinition,
        trace_id: str,
        span_id: str,
        messages: list[ChatMessage],
    ) -> bool:
        for message in control.drain():
            if message.kind in ("stop", "interrupt"):
                return False
            if message.kind == "steer" and message.message.strip():
                messages.append(
                    ChatMessage(
                        role="user",
                        content=f"[supervisor] {message.message.strip()}",
                    )
                )
                await self.events.publish(
                    Event(
                        EventType.CHILD_ATTENTION,
                        trace_id,
                        {"agent": agent.name, "reason": "steer_received"},
                        span_id=span_id,
                    )
                )
        return True

    async def _attention(
        self,
        agent: AgentDefinition,
        trace_id: str,
        span_id: str,
        reason: str,
    ) -> None:
        await self.events.publish(
            Event(
                EventType.CHILD_ATTENTION,
                trace_id,
                {"agent": agent.name, "reason": reason},
                span_id=span_id,
            )
        )

    async def _finalize(
        self,
        *,
        agent: AgentDefinition,
        request: DispatchRequest,
        content: str,
        usage: Usage,
        turns: int,
        counters: _Counters,
        mutations: int,
        run_id: str,
        trace_id: str,
        started: float,
        span,
    ) -> SubAgentResult:
        duration_ms = int((time.monotonic() - started) * 1000)
        usage = replace(
            usage,
            turns=turns,
            tool_calls=counters.tool_calls,
            duration_ms=duration_ms,
        )
        text = content.strip()
        if not text:
            return SubAgentResult.failure(
                "子 Agent 返回空结果，按失败处理。",
                "EMPTY_RESPONSE",
                usage=usage,
                trace_id=trace_id,
                run_id=run_id,
                agent=agent.name,
            )

        if agent.requires_mutation_evidence and mutations == 0:
            return SubAgentResult.failure(
                "未观察到任何变更证据（成功写操作次数为 0），按失败处理。",
                "NO_MUTATION_EVIDENCE",
                child_status="acceptance_failed",
                usage=usage,
                trace_id=trace_id,
                run_id=run_id,
                agent=agent.name,
            )

        structured: dict | None = None
        summary = text
        if request.output_schema is not None:
            try:
                parsed = json.loads(text)
            except json.JSONDecodeError:
                return SubAgentResult.failure(
                    "子 Agent 输出不是合法 JSON，结构化输出失败。",
                    "STRUCTURED_OUTPUT_FAILED",
                    child_status="structured_output_failed",
                    usage=usage,
                    trace_id=trace_id,
                    run_id=run_id,
                    agent=agent.name,
                )
            if not isinstance(parsed, dict):
                return SubAgentResult.failure(
                    "结构化输出根节点必须是 JSON object。",
                    "STRUCTURED_OUTPUT_FAILED",
                    child_status="structured_output_failed",
                    usage=usage,
                    trace_id=trace_id,
                    run_id=run_id,
                    agent=agent.name,
                )
            structured = parsed
            summary = str(parsed.get("summary") or "结构化输出已完成")

        artifacts = []
        if len(text) > self.config.artifact_inline_threshold_chars:
            artifacts.append(
                await self.store.put(
                    text,
                    kind="text_report",
                    description=f"{agent.name} 完整输出",
                    trace_id=trace_id,
                )
            )
            summary = (
                text[:SUMMARY_RECOMMENDED_CHARS].rstrip()
                + "…（完整输出见 artifacts）"
            )

        span.set_attribute("qiagent.output.chars", len(text))
        return SubAgentResult.success(
            summary,
            artifacts=artifacts,
            structured_output=structured,
            usage=usage,
            run_id=run_id,
            trace_id=trace_id,
            agent=agent.name,
        )

    def _usage_exhausted(self, usage: Usage) -> bool:
        budget = self.config.usage_budget
        if budget is None:
            return False
        tokens = usage.input_tokens + usage.output_tokens
        if budget.tokens is not None and tokens >= budget.tokens.hard:
            return True
        if budget.cost_usd is not None and usage.cost_usd >= budget.cost_usd.hard:
            return True
        return False

    def _usage_soft_exceeded(self, usage: Usage) -> bool:
        budget = self.config.usage_budget
        if budget is None:
            return False
        tokens = usage.input_tokens + usage.output_tokens
        if budget.tokens is not None and budget.tokens.soft is not None:
            if tokens >= budget.tokens.soft:
                return True
        if budget.cost_usd is not None and budget.cost_usd.soft is not None:
            if usage.cost_usd >= budget.cost_usd.soft:
                return True
        return False
