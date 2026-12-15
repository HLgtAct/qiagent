"""Child agent execution: isolated context, ReAct loop, budgets, and envelopes."""

from __future__ import annotations

import asyncio
import json
import logging
import time
from dataclasses import replace

from ..agents.registry import AgentRegistry
from ..blackboard.ports import Blackboard
from ..core.config import RuntimeConfig
from ..core.events import Event, EventBus, EventType
from ..core.llm import LLMProvider
from ..core.models import (
    AgentDefinition,
    Artifact,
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
from ..core.tool_access import ToolAccessError, assemble_tools
from ..core.tools import (
    BudgetSignal,
    GuardedTool,
    Tool,
    ToolBudgetTracker,
    ToolContext,
    ToolRegistry,
    ToolResult,
)
from ..core.ports import Tracer
from ..harness import (
    AgentHarness,
    BeforeLLMResult,
    HarnessHooks,
    HarnessLimits,
    HarnessSpanNames,
    HarnessStop,
    HarnessToolResult,
    compose_hooks,
)
from ..harness.tools import HarnessToolContext
from .blackboard_hooks import BlackboardHooks
from .control import RunControl
from .deadline import Deadline
from .delegation import ChildDispatcher, SubAgentTool
from .llm import RetryingLLM

logger = logging.getLogger(__name__)


class AgentConfigurationError(Exception):
    pass


class _NestedSubAgentTool:
    """Expose an allowed grandchild as a tool and aggregate its usage."""

    mutation = False
    authority_action: str | None = None

    def __init__(self, agent: AgentDefinition, executor: "_ChildToolExecutor") -> None:
        self.agent = agent
        self.executor = executor
        self.spec = agent.dispatch_tool_spec()
        self._tool = SubAgentTool(
            agent,
            executor.runner,
            executor.runner.config,
            executor.runner.events,
            executor.runner.tracer,
        )

    async def run(self, arguments, context):
        task = arguments.get("task_objective")
        expected = arguments.get("expected_output")
        summary = arguments.get("context_summary")
        result = await self._tool.dispatch(
            task_objective=str(task).strip() if task is not None else "",
            expected_output=str(expected).strip() if expected is not None else "",
            context_summary=str(summary).strip() if summary is not None else "",
            context=context,
            deadline=self.executor.deadline,
        )
        self.executor.nested_usage = self.executor.nested_usage + (
            result.usage or Usage()
        )
        return ToolResult(
            content=result.to_json(), is_error=result.is_failure
        )


class _ChildToolExecutor:
    """Bind agent tools to the harness while keeping policy in the runner."""

    def __init__(
        self,
        runner: "ChildAgentRunner",
        *,
        agent: AgentDefinition,
        principal: Principal,
        session_id: str,
        trace_id: str,
        depth: int,
        parent_messages: tuple[ChatMessage, ...],
        deadline: Deadline | None = None,
    ) -> None:
        self.runner = runner
        self.agent = agent
        self.principal = principal
        self.session_id = session_id
        self.trace_id = trace_id
        self.depth = depth
        self.parent_messages = parent_messages
        self.deadline = deadline
        self.tools = runner._child_tools(agent, principal)
        self._inject_nested_dispatch()
        if runner.blackboard_hooks is not None:
            self.tools.setdefault(
                "search_blackboard", runner.blackboard_hooks.search_tool
            )
        self.budget = ToolBudgetTracker(runner.config.tool_budget)
        self.mutations = 0
        self.consecutive_failures = 0
        self.nested_usage = Usage()

    def _inject_nested_dispatch(self) -> None:
        if "subagent" not in self.agent.tools:
            return
        if (
            self.agent.max_subagent_depth <= 0
            or self.depth > self.agent.max_subagent_depth
        ):
            return
        declared = self.agent.allowed_agents or ()
        missing = [
            name
            for name in declared
            if not self.runner.registry.contains(name)
        ]
        if missing:
            raise AgentConfigurationError(
                "allowed_agents 未注册：" + ", ".join(missing)
            )
        for child in self.runner.registry.resolve_allowed(
            self.agent, self.principal
        ):
            name = child.dispatch_tool_name()
            if name in self.tools:
                raise AgentConfigurationError(
                    f"工具名冲突：{name} 同时是注册工具与子 Agent 派发工具"
                )
            self.tools[name] = _NestedSubAgentTool(child, self)

    def specs(self):
        return tuple(tool.spec for tool in self.tools.values())

    async def execute(
        self, call: ToolCall, context: HarnessToolContext
    ) -> HarnessToolResult:
        tool = self.tools.get(call.name)
        if tool is None:
            raise KeyError(call.name)

        guard = self.runner._authority_guard(tool)
        if guard is not None:
            return HarnessToolResult(content=guard, is_error=True)

        tool_context = ToolContext(
            principal=self.principal,
            session_id=self.session_id,
            trace_id=self.trace_id,
            span_id=context.span_id,
            depth=self.depth,
            state=self.runner.state,
            store=self.runner.store,
            events=self.runner.events,
            tracer=self.runner.tracer,
            parent_messages=self.parent_messages,
            cancel_event=context.cancel_event,
        )
        outcome = await tool.run(call.arguments, tool_context)
        signal = self.budget.record(call.name)
        if signal is BudgetSignal.SOFT_EXCEEDED:
            await self.runner._attention(
                self.agent,
                self.trace_id,
                context.span_id,
                "tool_budget_soft_exceeded",
            )
        if outcome.is_error:
            self.consecutive_failures += 1
            if self.consecutive_failures >= 3:
                await self.runner._attention(
                    self.agent,
                    self.trace_id,
                    context.span_id,
                    "consecutive_tool_failures",
                )
        else:
            self.consecutive_failures = 0
            if tool.mutation:
                self.mutations += 1
        return HarnessToolResult(
            content=outcome.content,
            is_error=outcome.is_error,
            exit_code=getattr(outcome, "exit_code", None),
            attributes=getattr(outcome, "attributes", {}),
        )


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
        context_hooks: HarnessHooks | None = None,
        blackboard: Blackboard | None = None,
        blackboard_hooks: BlackboardHooks | None = None,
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
        self.context_hooks = context_hooks
        self.blackboard_hooks = blackboard_hooks or (
            BlackboardHooks(blackboard) if blackboard is not None else None
        )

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
                    timeout_sec=timeout,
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
        timeout_sec: float | None = None,
    ) -> SubAgentResult:
        started = time.monotonic()
        try:
            executor = _ChildToolExecutor(
                self,
                agent=agent,
                principal=principal,
                session_id=session_id,
                trace_id=trace_id,
                depth=request.depth,
                parent_messages=request.parent_messages,
                deadline=(
                    Deadline.after(timeout_sec)
                    if timeout_sec is not None
                    else None
                ),
            )
        except AgentConfigurationError as exc:
            return SubAgentResult.failure(
                f"Agent 配置错误：{exc}",
                "INVALID_AGENT_CONFIG",
                child_status="invalid_request",
                trace_id=trace_id,
                run_id=run_id,
                agent=agent.name,
            )

        messages = build_child_messages(agent.system_prompt, request)
        warned = {"usage": False}
        pending_steer: list[ChatMessage] = []
        cancel_event = asyncio.Event()

        async def before_llm(context):
            if control is not None:
                for message in control.drain():
                    if message.kind in ("stop", "interrupt"):
                        cancel_event.set()
                        return HarnessStop(
                            kind="control",
                            status="stopped",
                            error="运行已被停止。",
                            attributes={
                                "qiagent.circuit_breaker": "stopped"
                            },
                        )
                    if message.kind == "steer" and message.message.strip():
                        pending_steer.append(
                            ChatMessage(
                                role="user",
                                content=f"[supervisor] {message.message.strip()}",
                            )
                        )
                        await self._attention(
                            agent,
                            trace_id,
                            context.span_id,
                            "steer_received",
                        )
            current_usage = context.usage + executor.nested_usage
            if self._usage_exhausted(current_usage):
                cancel_event.set()
                return HarnessStop(
                    kind="usage_budget",
                    status="failed",
                    error="子 Agent 达到 token/成本硬预算上限，停止执行。",
                    attributes={"qiagent.circuit_breaker": "usage_budget"},
                )
            if not warned["usage"] and self._usage_soft_exceeded(current_usage):
                warned["usage"] = True
                await self._attention(
                    agent, trace_id, context.span_id, "usage_soft_exceeded"
                )
            if pending_steer:
                injected = tuple(pending_steer)
                pending_steer.clear()
                return BeforeLLMResult(messages=injected)
            return None

        available = ", ".join(sorted(executor.tools)) or "无"
        harness = AgentHarness(
            llm=self.llm,
            tools=executor,
            limits=HarnessLimits(
                max_turns=agent.max_turns,
                max_tool_calls=self.config.tool_budget.hard,
                tool_timeout_sec=self.config.tool_timeout_sec,
            ),
            hooks=compose_hooks(
                HarnessHooks(before_llm=before_llm),
                self.blackboard_hooks.as_hooks()
                if self.blackboard_hooks is not None
                else None,
                self.context_hooks,
            ),
            tracer=self.tracer,
            model=request.model or agent.model,
            span_names=HarnessSpanNames(
                run="child.run",
                llm="llm.complete",
                tool="tool.{name}",
            ),
            run_span_attributes={
                "session_id": session_id,
                "agent": agent.name,
                "depth": request.depth,
            },
            tool_span_attributes={"agent": agent.name},
            status_attributes={
                "max_turns": {"qiagent.circuit_breaker": "max_turns"},
                "tool_budget_exhausted": {
                    "qiagent.circuit_breaker": "tool_budget"
                },
                "timeout": {"qiagent.circuit_breaker": "timeout"},
            },
            unknown_tool_message=lambda name: (
                f"未知或未授权工具：{name}。可用工具：{available}"
            ),
            cancel_event=cancel_event,
        )
        result = await harness.run(messages, trace_id=trace_id)

        usage = result.usage
        if result.status == "completed":
            content = (
                result.final_message.content if result.final_message else ""
            )
            return await self._finalize(
                agent=agent,
                request=request,
                content=content,
                usage=usage,
                turns=result.turns,
                tool_calls=result.tool_calls,
                mutations=executor.mutations,
                nested_usage=executor.nested_usage,
                run_id=run_id,
                trace_id=trace_id,
                started=started,
            )

        nested = executor.nested_usage
        usage = usage + nested
        usage = replace(
            usage,
            turns=result.turns + nested.turns,
            tool_calls=result.tool_calls + nested.tool_calls,
        )
        if result.stop_kind == "usage_budget":
            code = "USAGE_BUDGET_EXHAUSTED"
            child_status = "tool_budget_exhausted"
        elif result.status == "max_turns":
            code = "MAX_TURNS_EXCEEDED"
            child_status = "failed"
        elif result.status == "tool_budget_exhausted":
            code = "TOOL_BUDGET_EXHAUSTED"
            child_status = "tool_budget_exhausted"
        elif result.status == "stopped":
            if result.stop_kind == "usage_budget":
                code = "USAGE_BUDGET_EXHAUSTED"
                child_status = "tool_budget_exhausted"
            else:
                code = "RUN_STOPPED"
                child_status = "cancelled"
        elif result.status == "timeout":
            code = "SUB_AGENT_TIMEOUT"
            child_status = "timed_out"
        else:
            code = "LLM_ERROR"
            child_status = "failed"
        return SubAgentResult.failure(
            result.error or f"子 Agent 运行结束：{result.status}",
            code,
            child_status=child_status,
            usage=usage,
            trace_id=trace_id,
            run_id=run_id,
            agent=agent.name,
        )

    def _child_tools(
        self, agent: AgentDefinition, principal: Principal
    ) -> dict[str, Tool]:
        try:
            assembled = assemble_tools(
                agent,
                principal,
                self.tool_registry,
                self.config.tool_access,
            )
        except ToolAccessError as exc:
            raise AgentConfigurationError(str(exc)) from exc
        return {
            name: GuardedTool(
                tool,
                validate=self.config.validate_tool_arguments,
                max_output_chars=self.config.tool_output_max_chars,
            )
            for name, tool in assembled.items()
        }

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

    async def _attention(
        self,
        agent: AgentDefinition,
        trace_id: str,
        span_id: str | None,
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
        tool_calls: int,
        mutations: int,
        run_id: str,
        trace_id: str,
        started: float,
        nested_usage: Usage | None = None,
    ) -> SubAgentResult:
        duration_ms = int((time.monotonic() - started) * 1000)
        nested = nested_usage or Usage()
        usage = usage + nested
        usage = replace(
            usage,
            turns=turns + nested.turns,
            tool_calls=tool_calls + nested.tool_calls,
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
        folded = False
        if (
            self.blackboard_hooks is not None
            and len(text)
            >= self.blackboard_hooks.settings.child_output_threshold_chars
        ):
            try:
                envelope = await self.blackboard_hooks.fold_child_output(
                    agent=agent.name,
                    output=text,
                    summary=text[:SUMMARY_RECOMMENDED_CHARS],
                )
            except Exception:
                logger.exception("blackboard fold failed for %s", agent.name)
                envelope = None
            if envelope is not None:
                artifacts.append(
                    Artifact(
                        type="text_report",
                        ref=envelope.ref_id,
                        description=envelope.summary,
                    )
                )
                summary = envelope.summary[:SUMMARY_RECOMMENDED_CHARS]
                folded = True
        if not folded and len(text) > self.config.artifact_inline_threshold_chars:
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
