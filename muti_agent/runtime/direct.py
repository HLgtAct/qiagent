"""Direct multi-agent loop: the parent owns the turn and dispatches children."""

from __future__ import annotations

import asyncio
import json
import time
from dataclasses import dataclass, field, replace

from ..agents.preflight import resolve_launch_contract
from ..agents.registry import AgentRegistry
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
    Tool,
    ToolContext,
    ToolRegistry,
    ToolResult,
)
from ..core.ports import Tracer
from .deadline import Deadline
from .delegation import SubAgentTool
from .errors import classify_exception
from .llm import RetryingLLM
from .runner import ChildAgentRunner
from .runs import RunHandle, RunRegistry, RunState
from .tracing import NoopTracer


@dataclass
class DirectResponse:
    text: str
    trace_id: str
    results: tuple[SubAgentResult, ...] = ()
    usage: Usage = field(default_factory=Usage)
    turns: int = 0
    background_runs: tuple[str, ...] = ()


@dataclass(frozen=True)
class _DispatchItem:
    call: ToolCall
    agent: AgentDefinition
    task_objective: str
    expected_output: str
    context_summary: str


@dataclass(frozen=True)
class _MainItem:
    call: ToolCall
    tool: Tool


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
        authorized = self.registry.authorized(request.principal)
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

        results: list[SubAgentResult] = []
        try:
            main_tools = self._main_tool_map()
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
        main_tools.update(self._background_tools(results))

        dispatch_by_name = {
            agent.dispatch_tool_name(): agent for agent in authorized
        }
        collisions = set(main_tools).intersection(dispatch_by_name)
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

        specs = [agent.dispatch_tool_spec() for agent in authorized]
        specs.extend(tool.spec for tool in main_tools.values())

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
        usage = Usage()
        total_dispatches = 0

        async with self.tracer.span(
            "main_agent.loop",
            trace_id=trace_id,
            span_type="agent",
            session_id=request.session_id,
            agents=[agent.name for agent in authorized],
        ) as span:
            root_context = ToolContext(
                principal=request.principal,
                session_id=request.session_id,
                trace_id=trace_id,
                span_id=span.span_id,
                depth=0,
                state=self.state,
                store=self.store,
                events=self.events,
                tracer=self.tracer,
                parent_messages=request.chat_history,
            )

            for turn in range(1, self.config.limits.main_agent_max_turns + 1):
                try:
                    async with self.tracer.span(
                        "llm.complete",
                        trace_id=trace_id,
                        span_type="llm",
                        agent="main",
                        **{"gen_ai.request.model": None},
                    ) as llm_span:
                        response = await self.llm.complete(messages, tools=specs)
                        llm_span.add_usage(response.usage)
                except asyncio.CancelledError:
                    raise
                except Exception as exc:
                    decision = classify_exception(exc)
                    return await self._finish(
                        f"主 Agent LLM 调用失败（{decision.kind.value}）："
                        f"{type(exc).__name__}: {str(exc)[:200]}",
                        trace_id,
                        tuple(results),
                        usage,
                        turn,
                        started,
                        failed=True,
                    )

                usage = usage + response.usage
                span.add_usage(response.usage)
                span.set_attribute("qiagent.step", turn)

                if not response.tool_calls:
                    text = response.content.strip()
                    if not text:
                        return await self._finish(
                            "主 Agent 返回空回答，按失败处理。",
                            trace_id,
                            tuple(results),
                            usage,
                            turn,
                            started,
                            failed=True,
                        )
                    text = self._ensure_failures_visible(text, results)
                    self._record_dispatch_state(results)
                    return await self._finish(
                        text, trace_id, tuple(results), usage, turn, started
                    )

                messages.append(
                    ChatMessage(
                        role="assistant",
                        content=response.content,
                        tool_calls=response.tool_calls,
                    )
                )
                call_outputs: dict[str, str] = {}
                pending_dispatches: list[_DispatchItem] = []
                pending_main: list[_MainItem] = []

                for call in response.tool_calls:
                    agent = dispatch_by_name.get(call.name)
                    if agent is not None:
                        task = self._text_argument(call.arguments, "task_objective")
                        expected = self._text_argument(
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
                            call_outputs[call.id] = (
                                "派发参数不完整：" + ", ".join(missing)
                            )
                            continue
                        pending_dispatches.append(
                            _DispatchItem(
                                call=call,
                                agent=agent,
                                task_objective=task or "",
                                expected_output=expected or "",
                                context_summary=self._text_argument(
                                    call.arguments, "context_summary"
                                )
                                or "",
                            )
                        )
                        continue
                    tool = main_tools.get(call.name)
                    if tool is not None:
                        pending_main.append(_MainItem(call, tool))
                        continue
                    call_outputs[call.id] = (
                        f"未知或未授权工具：{call.name}。可用工具："
                        + (
                            ", ".join(sorted({*dispatch_by_name, *main_tools}))
                            or "无"
                        )
                    )

                remaining = max(
                    0, self.config.limits.max_handoffs - total_dispatches
                )
                parallel_limit = min(
                    self.config.limits.max_parallel_dispatches_per_turn,
                    remaining,
                )
                accepted = pending_dispatches[:parallel_limit]
                for overflow in pending_dispatches[parallel_limit:]:
                    call_outputs[overflow.call.id] = (
                        "超过单轮并行派发上限或本轮总派发上限，未执行该子 Agent。"
                    )
                total_dispatches += len(accepted)

                launchable: list[_DispatchItem] = []
                for item in accepted:
                    preflight = resolve_launch_contract(
                        agent=item.agent.name,
                        registry=self.registry,
                        tool_registry=self.tool_registry,
                        config=self.config,
                        principal=request.principal,
                        depth=0,
                    )
                    if not preflight.ok:
                        call_outputs[item.call.id] = (
                            f"[{preflight.code}] {preflight.message}"
                        )
                        continue
                    launchable.append(item)

                if launchable:
                    await self.events.publish(
                        Event(
                            EventType.DISPATCH_PLANNED,
                            trace_id,
                            {
                                "mode": "direct",
                                "turn": turn,
                                "agents": [item.agent.name for item in launchable],
                            },
                            span_id=span.span_id,
                        )
                    )

                for item in pending_main:
                    outcome = await self._execute_main_tool(item, root_context)
                    call_outputs[item.call.id] = outcome.content

                if launchable and self.background and self.runs is not None:
                    child_deadline = deadline.child(reserve_sec=1.0)
                    for item in launchable:
                        timeout = min(
                            self.config.limits.child_timeout_sec,
                            child_deadline.remaining(),
                        )
                        child_request = DispatchRequest(
                            agent=item.agent.name,
                            task_objective=item.task_objective,
                            expected_output=item.expected_output,
                            context_summary=item.context_summary,
                            trace_id=trace_id,
                            parent_span_id=span.span_id,
                            depth=1,
                            model=item.agent.model,
                            context=item.agent.context,
                            timeout_sec=max(0.001, timeout),
                            parent_messages=root_context.parent_messages
                            if item.agent.context == "fork"
                            else (),
                        )
                        try:
                            handle = await self.runs.launch(
                                child_request,
                                principal=request.principal,
                                session_id=request.session_id,
                            )
                        except Exception as exc:
                            call_outputs[item.call.id] = (
                                f"后台启动失败：{type(exc).__name__}: "
                                f"{str(exc)[:200]}"
                            )
                            continue
                        self._pending_handles[handle.run_id] = handle
                        call_outputs[item.call.id] = json.dumps(
                            {
                                "status": "running",
                                "run_id": handle.run_id,
                                "agent": item.agent.name,
                            },
                            ensure_ascii=False,
                        )
                elif launchable:
                    child_deadline = deadline.child(reserve_sec=1.0)

                    async def _launch(item: _DispatchItem) -> SubAgentResult:
                        async with self._semaphore:
                            tool = SubAgentTool(
                                item.agent,
                                self.runner,
                                self.config,
                                self.events,
                                self.tracer,
                            )
                            return await tool.dispatch(
                                task_objective=item.task_objective,
                                expected_output=item.expected_output,
                                context_summary=item.context_summary,
                                context=root_context,
                                deadline=child_deadline,
                            )

                    raw = await asyncio.gather(
                        *(_launch(item) for item in launchable),
                        return_exceptions=True,
                    )
                    for item, item_result in zip(launchable, raw):
                        if isinstance(item_result, BaseException):
                            result = SubAgentResult.failure(
                                f"派发异常：{type(item_result).__name__}: "
                                f"{str(item_result)[:200]}",
                                "INTERNAL_ERROR",
                                trace_id=trace_id,
                                agent=item.agent.name,
                            )
                        else:
                            result = item_result
                        results.append(result)
                        call_outputs[item.call.id] = result.to_json()

                for call in response.tool_calls:
                    messages.append(
                        ChatMessage(
                            role="tool",
                            content=call_outputs.get(
                                call.id, "工具未执行（无结果）。"
                            ),
                            tool_call_id=call.id,
                            name=call.name,
                        )
                    )

            span.set_attribute("qiagent.circuit_breaker", "max_turns")
            return await self._finish(
                f"主 Agent 达到最大轮次 "
                f"{self.config.limits.main_agent_max_turns}，未得到最终回答。",
                trace_id,
                tuple(results),
                usage,
                self.config.limits.main_agent_max_turns,
                started,
                failed=True,
            )

    def _background_tools(
        self, results: list[SubAgentResult]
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
            known = {result.run_id for result in results if result.run_id}
            for state in states:
                if state.result is not None and state.run_id not in known:
                    results.append(state.result)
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
                if (
                    state.status
                    in ("completed", "failed", "stopped", "timed_out")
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

    def _main_tool_map(self) -> dict[str, Tool]:
        tools: dict[str, Tool] = {}
        for name in self.main_tools:
            try:
                tools[name] = self.tool_registry.get(name)
            except KeyError as exc:
                raise ValueError(f"主 Agent 声明了未注册工具：{name}") from exc
        return tools

    async def _execute_main_tool(
        self, item: _MainItem, context: ToolContext
    ) -> ToolResult:
        async with self.tracer.span(
            f"tool.{item.call.name}",
            trace_id=context.trace_id,
            span_type="tool",
            tool_name=item.call.name,
            tool_call_id=item.call.id,
            agent="main",
        ) as tool_span:
            guard = self._authority_guard(item.tool)
            if guard is not None:
                tool_span.set_status("ERROR", guard)
                return ToolResult(content=guard, is_error=True)
            try:
                outcome = await asyncio.wait_for(
                    item.tool.run(item.call.arguments, context),
                    timeout=self.config.tool_timeout_sec,
                )
            except asyncio.CancelledError:
                raise
            except TimeoutError:
                tool_span.set_status("TIMEOUT", "tool timeout")
                return ToolResult(
                    content=f"工具 {item.call.name} 超时。", is_error=True
                )
            except Exception as exc:
                tool_span.set_status(
                    "ERROR", f"{type(exc).__name__}: {str(exc)[:200]}"
                )
                return ToolResult(
                    content=(
                        f"工具 {item.call.name} 执行失败："
                        f"{type(exc).__name__}: {str(exc)[:200]}"
                    ),
                    is_error=True,
                )
            if outcome.is_error:
                tool_span.set_status("ERROR", outcome.content[:200])
            return outcome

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
