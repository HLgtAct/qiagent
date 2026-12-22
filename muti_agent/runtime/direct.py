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
    CLARIFICATION_SPEC,
    DispatchRequest,
    EnvelopeStatus,
    Principal,
    SubAgentResult,
    TaskAssessment,
    TaskAttempt,
    TaskLedger,
    ToolCall,
    Usage,
    UserRequest,
)
from ..core.prompts import MAIN_AGENT_SYSTEM_PROMPT
from ..core.state import SharedState
from ..core.storage import ArtifactStore, InMemoryArtifactStore
from ..core.tool_access import authority_guard, guard_tool, resolve_tools
from ..core.tools import (
    FunctionTool,
    Tool,
    ToolContext,
    ToolRegistry,
    validate_arguments,
    validate_output,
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
from ..skills import SkillRegistry
from .blackboard_hooks import BlackboardHooks, value_as_text
from .deadline import Deadline
from .delegation import SubAgentTool
from .llm import RetryingLLM
from .runner import ChildAgentRunner
from .runs import RunHandle, RunRegistry, RunState
from .tracing import NoopTracer

logger = logging.getLogger(__name__)


def _attach_failure_metadata(exc: BaseException, **metadata: Any) -> None:
    try:
        setattr(exc, "failure_metadata", metadata)
    except Exception:
        pass


@dataclass
class DirectResponse:
    text: str
    trace_id: str
    results: tuple[SubAgentResult, ...] = ()
    usage: Usage = field(default_factory=Usage)
    turns: int = 0
    background_runs: tuple[str, ...] = ()
    reference_audit: dict[str, Any] | None = None
    status: EnvelopeStatus | None = "failed"
    execution_status: str = "completed"
    error_code: str | None = None
    unmet_goals: tuple[str, ...] = ()
    warnings: tuple[str, ...] = ()
    attempts: tuple[TaskAttempt, ...] = ()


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
        ledger: TaskLedger,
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
        self.ledger = ledger
        self._turn = 0
        self._accepted: set[str] = set()
        self._total_dispatches = 0

    def specs(self):
        specs = [
            agent.dispatch_tool_spec() for agent in self.agents
        ]
        specs.extend(tool.spec for tool in self.main_tools.values())
        specs.append(CLARIFICATION_SPEC)
        return specs

    def available_names(self) -> str:
        return (
            ", ".join(sorted({*self.dispatch_by_name, *self.main_tools}))
            or "无"
        )

    def add_result(self, result: SubAgentResult) -> None:
        if result.error_code == "SIDE_EFFECT_UNCERTAIN":
            self.ledger.uncertain_side_effect = True
        for attempt in self.ledger.attempts:
            if attempt.run_id == result.run_id and attempt.result is None:
                attempt.result = result
                return

    def ordered_results(self) -> tuple[SubAgentResult, ...]:
        return tuple(item.result for item in self.ledger.attempts if item.result is not None)

    def known_run_ids(self) -> set[str]:
        return {item.run_id for item in self.ledger.attempts if item.result is not None and item.run_id}

    def pending_run_ids(self) -> list[str]:
        return [item.run_id for item in self.ledger.attempts if item.run_id and item.result is None]

    async def execute(
        self, call: ToolCall, context: HarnessToolContext
    ) -> HarnessToolResult:
        if any(item.name == CLARIFICATION_SPEC.name for item in context.turn_calls):
            if call.name != CLARIFICATION_SPEC.name:
                return HarnessToolResult(content="本轮需要补充信息，未执行其他工具。", terminate=True)
            errors = validate_arguments(CLARIFICATION_SPEC, call.arguments)
            if errors or not str(call.arguments.get("missing_info", "")).strip():
                return HarnessToolResult(content="澄清参数不合法。", is_error=True)
            self.ledger.missing_info = call.arguments["missing_info"].strip()
            return HarnessToolResult(content=self.ledger.missing_info, terminate=True)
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
        attempt = self.ledger.start(call.arguments, call.id, agent.name)
        try:
            return await self._dispatch_attempt(agent, call, context, attempt)
        except asyncio.CancelledError:
            if attempt.result is None:
                self._fail_interrupted(attempt, agent)
            raise
        except Exception as exc:
            uncertain = agent.acceptance_role == "writer"
            if attempt.result is None:
                if uncertain:
                    self.ledger.uncertain_side_effect = True
                attempt.result = SubAgentResult.failure(
                    f"子任务派发异常：{type(exc).__name__}: {str(exc)[:200]}",
                    "SIDE_EFFECT_UNCERTAIN" if uncertain else "DISPATCH_ERROR",
                    agent=agent.name, trace_id=self.trace_id,
                )
            _attach_failure_metadata(
                exc,
                stage="dispatch",
                error_code="SIDE_EFFECT_UNCERTAIN" if uncertain else "DISPATCH_ERROR",
                side_effect_state="uncertain" if uncertain else None,
                agent_name=agent.name,
            )
            raise

    def _fail_interrupted(self, attempt: TaskAttempt, agent: AgentDefinition) -> None:
        uncertain = agent.acceptance_role == "writer"
        if uncertain:
            self.ledger.uncertain_side_effect = True
        attempt.result = SubAgentResult.failure(
            "子任务执行被中断，未取得确定结果。",
            "SIDE_EFFECT_UNCERTAIN" if uncertain else "DISPATCH_INTERRUPTED",
            child_status="interrupted", agent=agent.name, trace_id=self.trace_id,
        )

    async def _dispatch_attempt(
        self,
        agent: AgentDefinition,
        call: ToolCall,
        context: HarnessToolContext,
        attempt: TaskAttempt,
    ) -> HarnessToolResult:
        def reject(code: str, message: str) -> HarnessToolResult:
            attempt.result = SubAgentResult.failure(
                message, code, agent=agent.name, trace_id=self.trace_id,
                child_status="invalid_request",
            )
            return HarnessToolResult(
                content=attempt.result.to_json(), is_error=True,
                attributes={
                    "failure.error_code": code,
                    "failure.side_effect_state": (
                        "uncertain" if code == "SIDE_EFFECT_UNCERTAIN" else "none"
                    ),
                },
            )

        if attempt.result is not None:
            return HarnessToolResult(content=attempt.result.to_json(), is_error=True)
        if agent.acceptance_role == "writer" and self.ledger.uncertain_side_effect:
            return reject("SIDE_EFFECT_UNCERTAIN", "存在未确认的副作用，禁止启动新的写任务。")
        errors = validate_arguments(agent.dispatch_tool_spec(), call.arguments)
        task = DirectOrchestrator._text_argument(call.arguments, "task_objective")
        expected = DirectOrchestrator._text_argument(call.arguments, "expected_output")
        if errors or task is None or expected is None:
            return reject("INVALID_REQUEST", "派发参数不完整或不合法：" + "；".join(errors))
        async with self._lock:
            accepted = self._accept_dispatch(call, context)
        if not accepted:
            return reject("DISPATCH_LIMIT_EXCEEDED", "超过单轮并行派发上限或本轮总派发上限，未执行该子 Agent。")
        skill_registry = getattr(self.orchestrator.runner, "skill_registry", None)
        preflight = resolve_launch_contract(
            agent=agent.name, registry=self.orchestrator.registry,
            tool_registry=self.orchestrator.tool_registry, config=self.orchestrator.config,
            principal=self.principal, depth=0,
            skill_names=skill_registry.names() if skill_registry is not None else None,
        )
        if not preflight.ok:
            return reject(preflight.code, preflight.message)
        context_summary = DirectOrchestrator._text_argument(call.arguments, "context_summary") or ""
        hydration_attributes: dict[str, Any] = {}
        if self.orchestrator.blackboard_hooks is not None:
            try:
                hydrated, hydration_attributes = await self.orchestrator.blackboard_hooks.hydrate_dispatch(
                    {"task_objective": task, "expected_output": expected, "context_summary": context_summary}
                )
            except Exception as exc:
                return reject("UNAVAILABLE_CONTEXT", f"黑板引用不可用：{type(exc).__name__}: {str(exc)[:200]}")
            task = value_as_text(hydrated.get("task_objective", task))
            expected = value_as_text(hydrated.get("expected_output", expected))
            context_summary = value_as_text(hydrated.get("context_summary", context_summary))
        await self.orchestrator.events.publish(Event(
            EventType.DISPATCH_PLANNED, self.trace_id,
            {"mode": "direct", "turn": context.turn, "agents": [agent.name], "goal_id": attempt.goal_id},
            span_id=context.span_id,
        ))
        child_deadline = self.deadline.child(reserve_sec=1.0)
        timeout = min(self.orchestrator.config.limits.child_timeout_sec, child_deadline.remaining())
        schema = self.ledger.goals[attempt.goal_id].output_schema
        if self.orchestrator.background and self.orchestrator.runs is not None:
            request = DispatchRequest(
                agent=agent.name, task_objective=task, expected_output=expected,
                context_summary=context_summary, trace_id=self.trace_id,
                parent_span_id=context.span_id, depth=1, model=agent.model,
                context=agent.context, timeout_sec=max(0.001, timeout),
                parent_messages=self.parent_messages if agent.context == "fork" else (),
                output_schema=schema, goal_id=attempt.goal_id, required=attempt.required,
            )
            try:
                handle = await self.orchestrator.runs.launch(
                    request, principal=self.principal, session_id=self.session_id,
                )
            except Exception as exc:
                return reject("BACKGROUND_LAUNCH_FAILED", f"后台启动失败：{type(exc).__name__}: {str(exc)[:200]}")
            attempt.run_id = handle.run_id
            self.orchestrator._pending_handles[handle.run_id] = handle
            return HarnessToolResult(
                content=json.dumps({"status": "running", "run_id": handle.run_id, "agent": agent.name}, ensure_ascii=False),
                attributes=hydration_attributes,
            )
        tool = SubAgentTool(agent, self.orchestrator.runner, self.orchestrator.config,
                            self.orchestrator.events, self.orchestrator.tracer)
        async with self.orchestrator._semaphore:
            result = await tool.dispatch(
                task_objective=task, expected_output=expected, context_summary=context_summary,
                context=self._tool_context(context), deadline=child_deadline, output_schema=schema,
            )
        attempt.result = result
        attempt.run_id = result.run_id
        if result.error_code == "SIDE_EFFECT_UNCERTAIN":
            self.ledger.uncertain_side_effect = True
        attributes = dict(hydration_attributes)
        if not result.is_complete:
            attributes.setdefault(
                "failure.error_code", result.error_code or "SUB_AGENT_FAILED"
            )
            if result.error_code == "SIDE_EFFECT_UNCERTAIN":
                attributes.setdefault("failure.side_effect_state", "uncertain")
        return HarnessToolResult(content=result.to_json(), is_error=not result.is_complete, attributes=attributes)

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
        if tool.mutation and self.ledger.uncertain_side_effect:
            return HarnessToolResult(
                content="存在未确认副作用，禁止继续写入。",
                is_error=True,
                attributes={
                    "failure.error_code": "SIDE_EFFECT_UNCERTAIN",
                    "failure.side_effect_state": "uncertain",
                    "failure.retryable": False,
                },
            )
        guard = self.orchestrator._authority_guard(tool)
        if guard is not None:
            return HarnessToolResult(
                content=guard,
                is_error=True,
                attributes={
                    "failure.error_code": "AUTHORITY_DENIED",
                    "failure.retryable": False,
                },
            )
        try:
            outcome = await tool.run(call.arguments, self._tool_context(context))
        except (Exception, asyncio.CancelledError) as exc:
            if tool.mutation:
                self.ledger.uncertain_side_effect = True
            _attach_failure_metadata(
                exc,
                stage="tool",
                error_code=(
                    "SIDE_EFFECT_UNCERTAIN" if tool.mutation else "TOOL_EXCEPTION"
                ),
                side_effect_state="uncertain" if tool.mutation else "none",
            )
            raise
        if getattr(outcome, "attributes", {}).get("tool.side_effect_uncertain"):
            self.ledger.uncertain_side_effect = True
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
        skill_registry: SkillRegistry | None = None,
    ) -> None:
        self.config = config or RuntimeConfig()
        self.config.validate()
        if runner is not None and skill_registry is not None:
            raise ValueError("传入 runner 时请在 runner 上配置 skill_registry")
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
            skill_registry=skill_registry,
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
        ledger = TaskLedger(request.goals)
        try:
            return await asyncio.wait_for(
                self._run(request, trace_id, started, ledger),
                timeout=self.config.limits.orchestrator_timeout_sec,
            )
        except asyncio.CancelledError:
            await self.events.publish(Event(
                EventType.RUN_FAILED, trace_id,
                {"mode": "direct", "status": "failed", "execution_status": "cancelled", "error_code": "RUN_CANCELLED"},
            ))
            raise
        except asyncio.TimeoutError:
            return await self._finish(
                "本轮主 Agent 循环超时，已停止等待子 Agent 结果。",
                trace_id, tuple(item.result for item in ledger.attempts if item.result is not None),
                Usage(), 0, started, failed=True, ledger=ledger,
                assessment=TaskAssessment("failed", "timed_out", "ORCHESTRATOR_TIMEOUT"),
            )

    async def _run(
        self, request: UserRequest, trace_id: str, started: float, ledger: TaskLedger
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
                assessment=TaskAssessment("failed", error_code="DIRECT_AGENT_LIMIT_EXCEEDED"),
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
                assessment=TaskAssessment("failed", error_code="INVALID_TOOL_CONFIGURATION"),
            )

        if self.blackboard_hooks is not None:
            base_tools.setdefault(
                "search_blackboard", self.blackboard_hooks.search_tool
            )

        dispatch_names = {
            agent.dispatch_tool_name() for agent in authorized
        }
        reserved = {*dispatch_names, CLARIFICATION_SPEC.name}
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
                assessment=TaskAssessment("failed", error_code="TOOL_NAME_COLLISION"),
            )

        history = [
            message
            for message in request.chat_history
            if message.role in ("user", "assistant")
            and message.content.strip()
            and not message.tool_calls
        ][-8:]
        system_prompt = MAIN_AGENT_SYSTEM_PROMPT
        if request.goals:
            system_prompt += "\n\n已声明的任务验收约定（派发时必须使用对应 goal_id）：\n" + json.dumps(
                [goal.to_dict() for goal in request.goals], ensure_ascii=False,
            )
        if request.output_schema is not None:
            system_prompt += "\n最终回答必须是满足以下 Schema 的 JSON 对象：\n" + json.dumps(request.output_schema, ensure_ascii=False)
        messages = [
            ChatMessage(role="system", content=system_prompt),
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
            ledger=ledger,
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
        if self.runs is not None:
            for attempt in ledger.attempts:
                if attempt.run_id and attempt.result is None:
                    state = self.runs.get(attempt.run_id)
                    if state is not None and state.result is not None:
                        attempt.result = state.result
                        if state.result.error_code == "SIDE_EFFECT_UNCERTAIN":
                            ledger.uncertain_side_effect = True
                        self._pending_handles.pop(attempt.run_id, None)
        results = executor.ordered_results()
        assessment = ledger.assess(allow_partial=request.allow_partial)

        if result.status == "completed":
            text = (result.final_message.content if result.final_message else "").strip()
            text = text or ledger.missing_info or ""
            if not text and assessment.execution_status == "completed":
                return await self._finish(
                    "主 Agent 返回空回答，按失败处理。", trace_id, results,
                    result.usage, result.turns, started, failed=True, ledger=ledger,
                    assessment=replace(assessment, status="failed", error_code="EMPTY_RESPONSE"),
                )
            if request.output_schema is not None and assessment.execution_status == "completed":
                try:
                    parsed = json.loads(text)
                    errors = validate_output(request.output_schema, parsed)
                    if not isinstance(parsed, dict):
                        errors.append("结构化输出根节点必须是 JSON object。")
                except (ValueError, TypeError):
                    errors = ["最终回答不是合法 JSON。"]
                if errors:
                    assessment = replace(assessment, status="failed", error_code="STRUCTURED_OUTPUT_FAILED",
                                         warnings=assessment.warnings + tuple(errors))
            self._record_dispatch_state(list(results))
            text, audit, failed = await self._audit_answer(text)
            if failed:
                assessment = replace(assessment, status="failed", error_code="REFERENCE_AUDIT_FAILED")
            return await self._finish(
                text, trace_id, results, result.usage, result.turns, started,
                reference_audit=audit, ledger=ledger, assessment=assessment,
                preserve_text=request.output_schema is not None,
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
            ledger=ledger,
            assessment=replace(
                assessment, status="failed",
                execution_status="cancelled" if result.status == "stopped" else
                "timed_out" if result.status == "timeout" else "completed",
                error_code=result.stop_kind or result.status.upper(),
            ),
        )

    def _background_tools(
        self, executor: _MainToolExecutor
    ) -> dict[str, Tool]:
        if not self.background or self.runs is None:
            return {}

        async def bg_wait(arguments, context):
            requested = arguments.get("run_ids")
            if requested is None:
                run_ids = executor.pending_run_ids()
            elif isinstance(requested, str):
                run_ids = [requested]
            elif isinstance(requested, (list, tuple)):
                run_ids = [str(item) for item in requested]
            else:
                return "run_ids 必须是字符串数组。"
            run_ids = [
                run_id for run_id in run_ids
                if (state := self.runs.get(run_id)) is not None
                and state.session_id == executor.session_id and state.principal == executor.principal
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
                if not any(item.run_id == state.run_id for item in executor.ledger.attempts):
                    request = state.request
                    arguments = {
                        "goal_id": request.goal_id or state.run_id,
                        "task_objective": request.task_objective,
                        "expected_output": request.expected_output,
                        "required": request.required,
                    }
                    if request.output_schema is not None:
                        arguments["output_schema"] = request.output_schema
                    attempt = executor.ledger.start(arguments, state.run_id, state.agent)
                    attempt.run_id = state.run_id
                if state.result is not None and state.run_id not in known:
                    executor.add_result(replace(state.result, run_id=state.run_id))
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
                [state.to_dict() for state in self.runs.list()
                 if state.session_id == executor.session_id and state.principal == executor.principal],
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
        resolved = resolve_tools(
            self.main_tools,
            principal,
            self.tool_registry,
            self.config.tool_access,
            owner="主 Agent",
        )
        return {name: guard_tool(tool, self.config) for name, tool in resolved.items()}

    def _authority_guard(self, tool: Tool) -> str | None:
        return authority_guard(tool, self.config)

    async def _audit_answer(
        self, text: str
    ) -> tuple[str, dict[str, Any] | None, bool]:
        hooks = self.blackboard_hooks
        if hooks is None or not hooks.settings.audit_answers:
            return text, None, False
        try:
            audit = await hooks.audit(text)
        except Exception as exc:
            logger.exception("reference audit failed")
            return (
                "【引用校验未完成】无法确认回答中的证据。\n\n" + text,
                {"ok": False, "error": type(exc).__name__},
                hooks.settings.fail_on_dangling_refs,
            )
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
        ledger: TaskLedger | None = None,
        assessment: TaskAssessment | None = None,
        preserve_text: bool = False,
    ) -> DirectResponse:
        assessment = assessment or TaskAssessment("failed" if failed else "success")
        if failed:
            assessment = replace(assessment, status="failed")
        if not preserve_text:
            if assessment.status in ("failed", "partial_success"):
                text = self._ensure_failures_visible(text, list(results))
                note = f"【任务验收：{assessment.status}】{assessment.error_code or '验收未通过'}"
                if assessment.unmet_goals:
                    note += "；未满足目标：" + ", ".join(assessment.unmet_goals)
                if not text.startswith("【未成功的子任务】"):
                    text = note + "\n\n" + text
            elif assessment.execution_status in ("running", "waiting"):
                text = f"【任务尚未完成】{assessment.error_code}。\n\n" + text
            elif assessment.warnings:
                text = "【执行警告】\n" + "\n".join(assessment.warnings) + "\n\n" + text
        total = usage
        for result in results:
            total = total + (result.usage or Usage())
        total = replace(
            total,
            turns=turns,
            duration_ms=int((time.monotonic() - started) * 1000),
        )
        event_type = EventType.RUN_COMPLETED
        if assessment.status in ("failed", "partial_success"):
            event_type = EventType.RUN_FAILED
        elif assessment.execution_status in ("running", "waiting"):
            event_type = EventType.RUN_SUSPENDED
        await self.events.publish(
            Event(
                event_type,
                trace_id,
                {
                    "mode": "direct",
                    "status": assessment.status,
                    "execution_status": assessment.execution_status,
                    "error_code": assessment.error_code,
                    "unmet_goals": list(assessment.unmet_goals),
                    "warnings": list(assessment.warnings),
                    "agents": [result.agent for result in results],
                    "failed": sum(1 for result in results if not result.is_complete),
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
            background_runs=tuple(item.run_id for item in ledger.attempts if item.run_id and item.result is None)
            if ledger is not None else (),
            reference_audit=reference_audit,
            status=assessment.status,
            execution_status=assessment.execution_status,
            error_code=assessment.error_code,
            unmet_goals=assessment.unmet_goals,
            warnings=assessment.warnings,
            attempts=tuple(replace(item) for item in ledger.attempts) if ledger is not None else (),
        )

    def _ensure_failures_visible(
        self, text: str, results: list[SubAgentResult]
    ) -> str:
        hidden = [
            result
            for result in results
            if not result.is_complete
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
