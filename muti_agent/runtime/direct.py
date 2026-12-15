"""Direct multi-agent loop: the parent owns the turn and dispatches children."""

from __future__ import annotations

import asyncio
import json
import logging
import time
from dataclasses import dataclass, field, replace
from typing import Any

from ..agents.preflight import resolve_launch_contract
from ..agents.registry import AgentRegistry
from ..blackboard.ports import Blackboard
from ..core.config import RuntimeConfig
from ..core.events import Event, EventBus, EventType
from ..core.llm import LLMProvider
from ..core.models import (
    AgentDefinition,
    ChatMessage,
    DispatchRequest,
    Principal,
    SubAgentResult,
    ToolCall,
    Usage,
    UserRequest,
)
from ..core.prompts import MAIN_AGENT_SYSTEM_PROMPT
from ..core.state import SharedState
from ..core.storage import ArtifactStore, InMemoryArtifactStore
from ..core.tools import (
    FunctionTool,
    GuardedTool,
    Tool,
    ToolContext,
    ToolRegistry,
)
from ..core.ports import Tracer
from ..harness import (
    AgentHarness,
    HarnessHooks,
    HarnessLimits,
    HarnessSpanNames,
    HarnessToolResult,
    compose_hooks,
)
from ..harness.tools import HarnessToolContext
from .blackboard_hooks import BlackboardHooks, value_as_text
from .deadline import Deadline
from .delegation import SubAgentTool
from .llm import RetryingLLM
from .runner import ChildAgentRunner
from .runs import RunHandle, RunRegistry, RunState
from .tracing import NoopTracer

logger = logging.getLogger(__name__)


@dataclass
class DirectResponse:
    text: str
    trace_id: str
    results: tuple[SubAgentResult, ...] = ()
    usage: Usage = field(default_factory=Usage)
    turns: int = 0
    background_runs: tuple[str, ...] = ()
    reference_audit: dict[str, Any] | None = None


class _MainToolExecutor:
    """One harness tool surface: dispatch tools plus the main agent's own tools."""

    def __init__(
        self,
        orchestrator: "DirectOrchestrator",
        *,
        principal: Principal,
        session_id: str,
        trace_id: str,
        parent_messages: tuple[ChatMessage, ...],
        deadline: Deadline,
        agents: tuple[AgentDefinition, ...],
        main_tools: dict[str, Tool],
    ) -> None:
        self.orchestrator = orchestrator
        self.principal = principal
        self.session_id = session_id
        self.trace_id = trace_id
        self.parent_messages = parent_messages
        self.deadline = deadline
        self.agents = agents
        self.dispatch_by_name = {
            agent.dispatch_tool_name(): agent for agent in agents
        }
        self.main_tools = main_tools
        self._lock = asyncio.Lock()
        self._slots: dict[int, SubAgentResult] = {}
        self._next_slot = 0
        self._turn = 0
        self._accepted: set[str] = set()
        self._total_dispatches = 0

    def specs(self):
        specs = [
            agent.dispatch_tool_spec() for agent in self.agents
        ]
        specs.extend(tool.spec for tool in self.main_tools.values())
        return specs

    def available_names(self) -> str:
        return (
            ", ".join(sorted({*self.dispatch_by_name, *self.main_tools}))
            or "无"
        )

    def add_result(self, result: SubAgentResult) -> None:
        slot = self._next_slot
        self._next_slot += 1
        self._slots[slot] = result

    def ordered_results(self) -> tuple[SubAgentResult, ...]:
        return tuple(self._slots[index] for index in sorted(self._slots))

    def known_run_ids(self) -> set[str]:
        return {
            result.run_id
            for result in self._slots.values()
            if result.run_id
        }

    async def execute(
        self, call: ToolCall, context: HarnessToolContext
    ) -> HarnessToolResult:
        agent = self.dispatch_by_name.get(call.name)
        if agent is not None:
            return await self._dispatch(agent, call, context)
        tool = self.main_tools.get(call.name)
        if tool is None:
            raise KeyError(call.name)
        return await self._run_main_tool(tool, call, context)

    async def _dispatch(
        self,
        agent: AgentDefinition,
        call: ToolCall,
        context: HarnessToolContext,
    ) -> HarnessToolResult:
        task = DirectOrchestrator._text_argument(
            call.arguments, "task_objective"
        )
        expected = DirectOrchestrator._text_argument(
            call.arguments, "expected_output"
        )
        missing = [
            name
            for name, value in (
                ("task_objective", task),
                ("expected_output", expected),
            )
            if value is None
        ]
        if missing:
            return HarnessToolResult(
                content="派发参数不完整：" + ", ".join(missing),
                is_error=True,
            )

        async with self._lock:
            accepted = self._accept_dispatch(call, context)
        if not accepted:
            return HarnessToolResult(
                content=(
                    "超过单轮并行派发上限或本轮总派发上限，"
                    "未执行该子 Agent。"
                ),
                is_error=True,
            )

        preflight = resolve_launch_contract(
            agent=agent.name,
            registry=self.orchestrator.registry,
            tool_registry=self.orchestrator.tool_registry,
            config=self.orchestrator.config,
            principal=self.principal,
            depth=0,
        )
        if not preflight.ok:
            return HarnessToolResult(
                content=f"[{preflight.code}] {preflight.message}",
                is_error=True,
            )

        context_summary = (
            DirectOrchestrator._text_argument(
                call.arguments, "context_summary"
            )
            or ""
        )
        hydration_attributes: dict[str, Any] = {}
        if self.orchestrator.blackboard_hooks is not None:
            try:
                hydrated, hydration_attributes = (
                    await self.orchestrator.blackboard_hooks.hydrate_dispatch(
                        {
                            "task_objective": task or "",
                            "expected_output": expected or "",
                            "context_summary": context_summary,
                        }
                    )
                )
            except Exception as exc:
                return HarnessToolResult(
                    content=(
                        f"黑板引用不可用：{type(exc).__name__}: "
                        f"{str(exc)[:200]}"
                    ),
                    is_error=True,
                )
            task = value_as_text(hydrated.get("task_objective", task or ""))
            expected = value_as_text(
                hydrated.get("expected_output", expected or "")
            )
            context_summary = value_as_text(
                hydrated.get("context_summary", context_summary)
            )

        await self.orchestrator.events.publish(
            Event(
                EventType.DISPATCH_PLANNED,
                self.trace_id,
                {
                    "mode": "direct",
                    "turn": context.turn,
                    "agents": [agent.name],
                },
                span_id=context.span_id,
            )
        )

        child_deadline = self.deadline.child(reserve_sec=1.0)
        timeout = min(
            self.orchestrator.config.limits.child_timeout_sec,
            child_deadline.remaining(),
        )
        if self.orchestrator.background and self.orchestrator.runs is not None:
            request = DispatchRequest(
                agent=agent.name,
                task_objective=task or "",
                expected_output=expected or "",
                context_summary=context_summary,
                trace_id=self.trace_id,
                parent_span_id=context.span_id,
                depth=1,
                model=agent.model,
                context=agent.context,
                timeout_sec=max(0.001, timeout),
                parent_messages=self.parent_messages
                if agent.context == "fork"
                else (),
            )
            try:
                handle = await self.orchestrator.runs.launch(
                    request,
                    principal=self.principal,
                    session_id=self.session_id,
                )
            except Exception as exc:
                return HarnessToolResult(
                    content=(
                        f"后台启动失败：{type(exc).__name__}: "
                        f"{str(exc)[:200]}"
                    ),
                    is_error=True,
                )
            self.orchestrator._pending_handles[handle.run_id] = handle
            return HarnessToolResult(
                content=json.dumps(
                    {
                        "status": "running",
                        "run_id": handle.run_id,
                        "agent": agent.name,
                    },
                    ensure_ascii=False,
                ),
                attributes=hydration_attributes,
            )

        tool_context = self._tool_context(context)
        async with self.orchestrator._semaphore:
            tool = SubAgentTool(
                agent,
                self.orchestrator.runner,
                self.orchestrator.config,
                self.orchestrator.events,
                self.orchestrator.tracer,
            )
            result = await tool.dispatch(
                task_objective=task or "",
                expected_output=expected or "",
                context_summary=context_summary,
                context=tool_context,
                deadline=child_deadline,
            )
        self.add_result(result)
        return HarnessToolResult(
            content=result.to_json(),
            is_error=result.is_failure,
            attributes=hydration_attributes,
        )

    def _accept_dispatch(
        self, call: ToolCall, context: HarnessToolContext
    ) -> bool:
        if context.turn != self._turn:
            self._turn = context.turn
            dispatch_calls = [
                candidate
                for candidate in context.turn_calls
                if candidate.name in self.dispatch_by_name
                and DirectOrchestrator._text_argument(
                    candidate.arguments, "task_objective"
                )
                and DirectOrchestrator._text_argument(
                    candidate.arguments, "expected_output"
                )
            ]
            remaining = max(
                0,
                self.orchestrator.config.limits.max_handoffs
                - self._total_dispatches,
            )
            limit = min(
                self.orchestrator.config.limits.max_parallel_dispatches_per_turn,
                remaining,
            )
            accepted = dispatch_calls[:limit]
            self._accepted = {candidate.id for candidate in accepted}
            self._total_dispatches += len(accepted)
        return call.id in self._accepted

    async def _run_main_tool(
        self,
        tool: Tool,
        call: ToolCall,
        context: HarnessToolContext,
    ) -> HarnessToolResult:
        guard = self.orchestrator._authority_guard(tool)
        if guard is not None:
            return HarnessToolResult(content=guard, is_error=True)
        outcome = await tool.run(call.arguments, self._tool_context(context))
        return HarnessToolResult(
            content=outcome.content,
            is_error=outcome.is_error,
            exit_code=getattr(outcome, "exit_code", None),
            attributes=getattr(outcome, "attributes", {}),
        )

    def _tool_context(self, context: HarnessToolContext) -> ToolContext:
        return ToolContext(
            principal=self.principal,
            session_id=self.session_id,
            trace_id=self.trace_id,
            span_id=context.span_id,
            depth=0,
            state=self.orchestrator.state,
            store=self.orchestrator.store,
            events=self.orchestrator.events,
            tracer=self.orchestrator.tracer,
            parent_messages=self.parent_messages,
            cancel_event=context.cancel_event,
        )


class DirectOrchestrator:
    def __init__(
        self,
        *,
        llm: LLMProvider,
        registry: AgentRegistry,
        tool_registry: ToolRegistry,
        config: RuntimeConfig | None = None,
        tracer: Tracer | None = None,
        events: EventBus | None = None,
        store: ArtifactStore | None = None,
        state: SharedState | None = None,
        runner: ChildAgentRunner | None = None,
        main_tools: tuple[str, ...] = (),
        runs: RunRegistry | None = None,
        background: bool = False,
        context_hooks: HarnessHooks | None = None,
        blackboard: Blackboard | None = None,
        blackboard_hooks: BlackboardHooks | None = None,
    ) -> None:
        self.config = config or RuntimeConfig()
        self.config.validate()
        self.registry = registry
        self.tool_registry = tool_registry
        self.tracer = tracer or NoopTracer()
        self.events = events or EventBus()
        self.store = store or InMemoryArtifactStore()
        self.state = state or SharedState()
        self.main_tools = tuple(main_tools)
        self.runs = runs
        self.background = bool(background and runs is not None)
        self.context_hooks = context_hooks
        self.blackboard_hooks = blackboard_hooks or (
            BlackboardHooks(blackboard) if blackboard is not None else None
        )
        self._pending_handles: dict[str, RunHandle] = {}
        self.llm = (
            llm
            if isinstance(llm, RetryingLLM)
            else RetryingLLM(
                llm,
                max_attempts=max(1, self.config.limits.max_retries + 1),
                base_delay=self.config.retry_backoff_sec,
            )
        )
        self.runner = runner or ChildAgentRunner(
            llm=llm,
            registry=registry,
            tool_registry=tool_registry,
            config=self.config,
            tracer=self.tracer,
            events=self.events,
            store=self.store,
            state=self.state,
            blackboard=blackboard,
            blackboard_hooks=self.blackboard_hooks,
        )
        # One semaphore for the whole orchestrator; creating it inside a
        # dispatch function would only cap a single turn.
        self._semaphore = asyncio.Semaphore(
            self.config.limits.global_concurrency_limit
        )
        if self.runs is not None:
            self.runs.subscribe(self._on_background_complete)

    async def handle(self, request: UserRequest) -> DirectResponse:
        trace_id = self.tracer.new_trace_id()
        started = time.monotonic()
        try:
            return await asyncio.wait_for(
                self._run(request, trace_id, started),
                timeout=self.config.limits.orchestrator_timeout_sec,
            )
        except asyncio.TimeoutError:
            await self.events.publish(
                Event(
                    EventType.RUN_FAILED,
                    trace_id,
                    {"mode": "direct", "reason": "orchestrator_timeout"},
                )
            )
            return DirectResponse(
                text="本轮主 Agent 循环超时，已停止等待子 Agent 结果。",
                trace_id=trace_id,
            )

    async def _run(
        self, request: UserRequest, trace_id: str, started: float
    ) -> DirectResponse:
        await self.events.publish(
            Event(
                EventType.ROUTING_STARTED,
                trace_id,
                {
                    "mode": "direct",
                    "session_id": request.session_id,
                    "input_chars": len(request.text),
                },
            )
        )
        authorized = tuple(self.registry.authorized(request.principal))
        if len(authorized) > self.config.direct_agent_limit:
            return await self._finish(
                f"当前授权 Agent 数量为 {len(authorized)}，超过 direct 模式上限 "
                f"{self.config.direct_agent_limit}。",
                trace_id,
                (),
                Usage(),
                0,
                started,
                failed=True,
            )

        try:
            base_tools = self._main_tool_map(request.principal)
        except ValueError as exc:
            return await self._finish(
                f"主 Agent 工具配置错误：{exc}",
                trace_id,
                (),
                Usage(),
                0,
                started,
                failed=True,
            )

        if self.blackboard_hooks is not None:
            base_tools.setdefault(
                "search_blackboard", self.blackboard_hooks.search_tool
            )

        dispatch_names = {
            agent.dispatch_tool_name() for agent in authorized
        }
        reserved = set(dispatch_names)
        if self.background and self.runs is not None:
            reserved.update({"bg_wait", "run_status"})
        collisions = set(base_tools).intersection(reserved)
        if collisions:
            return await self._finish(
                "工具名冲突：" + ", ".join(sorted(collisions)),
                trace_id,
                (),
                Usage(),
                0,
                started,
                failed=True,
            )

        history = [
            message
            for message in request.chat_history
            if message.role in ("user", "assistant")
            and message.content.strip()
            and not message.tool_calls
        ][-8:]
        messages = [
            ChatMessage(role="system", content=MAIN_AGENT_SYSTEM_PROMPT),
            *history,
            ChatMessage(role="user", content=request.text),
        ]

        deadline = Deadline.after(self.config.limits.orchestrator_timeout_sec)
        executor = _MainToolExecutor(
            self,
            principal=request.principal,
            session_id=request.session_id,
            trace_id=trace_id,
            parent_messages=request.chat_history,
            deadline=deadline,
            agents=authorized,
            main_tools=base_tools,
        )
        executor.main_tools.update(self._background_tools(executor))

        harness = AgentHarness(
            llm=self.llm,
            tools=executor,
            limits=HarnessLimits(
                max_turns=self.config.limits.main_agent_max_turns,
                max_tool_calls=None,
                tool_timeout_sec=self.config.tool_timeout_sec,
            ),
            hooks=compose_hooks(
                self.context_hooks,
                self.blackboard_hooks.as_hooks()
                if self.blackboard_hooks is not None
                else None,
            ),
            tracer=self.tracer,
            span_names=HarnessSpanNames(
                run="main_agent.loop",
                llm="llm.complete",
                tool="tool.{name}",
            ),
            run_span_attributes={
                "session_id": request.session_id,
                "agents": [agent.name for agent in authorized],
            },
            tool_span_attributes={"agent": "main"},
            status_attributes={
                "max_turns": {"qiagent.circuit_breaker": "max_turns"},
                "timeout": {"qiagent.circuit_breaker": "timeout"},
            },
            unknown_tool_message=lambda name: (
                f"未知或未授权工具：{name}。可用工具："
                f"{executor.available_names()}"
            ),
            tool_execution="parallel",
        )
        result = await harness.run(messages, trace_id=trace_id)
        results = executor.ordered_results()

        if result.status == "completed":
            text = (
                result.final_message.content if result.final_message else ""
            ).strip()
            if not text:
                return await self._finish(
                    "主 Agent 返回空回答，按失败处理。",
                    trace_id,
                    results,
                    result.usage,
                    result.turns,
                    started,
                    failed=True,
                )
            text = self._ensure_failures_visible(text, list(results))
            self._record_dispatch_state(list(results))
            text, audit, failed = await self._audit_answer(text)
            return await self._finish(
                text,
                trace_id,
                results,
                result.usage,
                result.turns,
                started,
                failed=failed,
                reference_audit=audit,
            )

        if result.status == "max_turns":
            text = (
                f"主 Agent 达到最大轮次 "
                f"{self.config.limits.main_agent_max_turns}，未得到最终回答。"
            )
        elif result.status == "timeout":
            text = "主 Agent 运行超时，未得到最终回答。"
        else:
            text = result.error or f"主 Agent 运行结束：{result.status}"
        return await self._finish(
            text,
            trace_id,
            results,
            result.usage,
            result.turns,
            started,
            failed=True,
        )

    def _background_tools(
        self, executor: _MainToolExecutor
    ) -> dict[str, Tool]:
        if not self.background or self.runs is None:
            return {}

        async def bg_wait(arguments, context):
            requested = arguments.get("run_ids")
            if requested is None:
                run_ids = list(self._pending_handles)
            elif isinstance(requested, str):
                run_ids = [requested]
            elif isinstance(requested, (list, tuple)):
                run_ids = [str(item) for item in requested]
            else:
                return "run_ids 必须是字符串数组。"
            run_ids = [
                run_id for run_id in run_ids if run_id in self._pending_handles
            ]
            if not run_ids:
                return "没有可等待的后台运行。"
            try:
                timeout = float(
                    arguments.get("timeout_sec")
                    or self.config.limits.child_timeout_sec
                )
            except (TypeError, ValueError):
                timeout = self.config.limits.child_timeout_sec
            states = await self.runs.wait_many(
                run_ids, timeout=max(0.001, timeout)
            )
            payload = []
            known = executor.known_run_ids()
            for state in states:
                if state.result is not None and state.run_id not in known:
                    executor.add_result(state.result)
                    known.add(state.run_id)
                payload.append(
                    {
                        "run_id": state.run_id,
                        "agent": state.agent,
                        "status": state.status,
                        "result": state.result.to_dict()
                        if state.result
                        else None,
                    }
                )
                if state.status in (
                    "completed",
                    "failed",
                    "stopped",
                    "timed_out",
                ):
                    self._pending_handles.pop(state.run_id, None)
            return json.dumps(payload, ensure_ascii=False)

        async def run_status(arguments, context):
            return json.dumps(
                [state.to_dict() for state in self.runs.list()],
                ensure_ascii=False,
            )

        return {
            "bg_wait": FunctionTool(
                name="bg_wait",
                description=(
                    "等待后台子 Agent 完成并取回结构化信封。"
                    "省略 run_ids 时等待当前所有后台运行。"
                ),
                parameters={
                    "type": "object",
                    "properties": {
                        "run_ids": {
                            "type": "array",
                            "items": {"type": "string"},
                        },
                        "timeout_sec": {"type": "number", "minimum": 0.001},
                    },
                    "additionalProperties": False,
                },
                handler=bg_wait,
            ),
            "run_status": FunctionTool(
                name="run_status",
                description="列出当前后台运行及其状态。",
                parameters={
                    "type": "object",
                    "properties": {},
                    "additionalProperties": False,
                },
                handler=run_status,
            ),
        }

    async def _on_background_complete(self, state: RunState) -> None:
        await self.events.publish(
            Event(
                EventType.CHILD_COMPLETED,
                state.trace_id,
                {
                    "agent": state.agent,
                    "run_id": state.run_id,
                    "status": state.status,
                    "error_code": state.result.error_code
                    if state.result
                    else None,
                },
            )
        )

    def _main_tool_map(self, principal: Principal) -> dict[str, Tool]:
        tools: dict[str, Tool] = {}
        policy = self.config.tool_access
        for name in self.main_tools:
            if not self.tool_registry.contains(name):
                raise ValueError(f"主 Agent 声明了未注册工具：{name}")
            if policy is not None and not policy.allows(principal, name):
                raise ValueError(f"主 Agent 无权使用工具：{name}")
            tools[name] = GuardedTool(
                self.tool_registry.get(name),
                validate=self.config.validate_tool_arguments,
                max_output_chars=self.config.tool_output_max_chars,
            )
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

    async def _audit_answer(
        self, text: str
    ) -> tuple[str, dict[str, Any] | None, bool]:
        hooks = self.blackboard_hooks
        if hooks is None or not hooks.settings.audit_answers:
            return text, None, False
        try:
            audit = await hooks.audit(text)
        except Exception:
            logger.exception("reference audit failed")
            return text, None, False
        report = audit.to_dict()
        if audit.ok:
            return text, report, False
        handles = ", ".join(ref.handle for ref in audit.dangling)
        note = f"【引用校验失败】以下黑板引用不存在：{handles}。"
        return (
            note + "\n\n" + text,
            report,
            hooks.settings.fail_on_dangling_refs,
        )

    async def _finish(
        self,
        text: str,
        trace_id: str,
        results: tuple[SubAgentResult, ...],
        usage: Usage,
        turns: int,
        started: float,
        *,
        failed: bool = False,
        reference_audit: dict[str, Any] | None = None,
    ) -> DirectResponse:
        total = usage
        for result in results:
            total = total + (result.usage or Usage())
        total = replace(
            total,
            turns=turns,
            duration_ms=int((time.monotonic() - started) * 1000),
        )
        any_failure = any(not result.is_success for result in results)
        await self.events.publish(
            Event(
                EventType.RUN_FAILED if failed or any_failure else EventType.RUN_COMPLETED,
                trace_id,
                {
                    "mode": "direct",
                    "agents": [result.agent for result in results],
                    "failed": sum(
                        1 for result in results if not result.is_success
                    ),
                    "turns": turns,
                    "duration_ms": total.duration_ms,
                    "reference_audit": reference_audit,
                },
            )
        )
        return DirectResponse(
            text=text,
            trace_id=trace_id,
            results=results,
            usage=total,
            turns=turns,
            background_runs=tuple(sorted(self._pending_handles)),
            reference_audit=reference_audit,
        )

    def _ensure_failures_visible(
        self, text: str, results: list[SubAgentResult]
    ) -> str:
        hidden = [
            result
            for result in results
            if not result.is_success
            and (result.agent or "") not in text
        ]
        if not hidden:
            return text
        lines = ["【未成功的子任务】"]
        for result in hidden:
            agent = result.agent or "unknown"
            code = result.error_code or "UNKNOWN"
            lines.append(f"- {agent} [{result.status}] ({code}): {result.summary}")
        return "\n".join(lines) + "\n\n" + text

    def _record_dispatch_state(self, results: list[SubAgentResult]) -> None:
        self.state.set(
            "orchestrator.last_dispatch",
            [
                {
                    "agent": result.agent,
                    "status": result.status,
                    "error_code": result.error_code,
                    "run_id": result.run_id,
                }
                for result in results
            ],
            source="direct",
        )

    @staticmethod
    def _text_argument(arguments, name: str) -> str | None:
        value = arguments.get(name) if hasattr(arguments, "get") else None
        if not isinstance(value, str) or not value.strip():
            return None
        return value.strip()
