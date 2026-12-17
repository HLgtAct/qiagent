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
    CLARIFICATION_SPEC,
    DispatchRequest,
    Principal,
    SUMMARY_RECOMMENDED_CHARS,
    SubAgentResult,
    TaskAssessment,
    TaskAttempt,
    TaskLedger,
    ToolCall,
    Usage,
    new_id,
)
from ..core.prompts import build_child_messages
from ..core.state import SharedState
from ..core.storage import ArtifactStore
from ..core.tool_access import (
    SKILL_SCRIPT_TOOL,
    ToolAccessError,
    assemble_tools,
    authority_guard,
    guard_tool,
)
from ..core.tools import (
    BudgetSignal,
    GuardedTool,
    Tool,
    ToolBudgetTracker,
    ToolContext,
    ToolRegistry,
    ToolResult,
    validate_arguments,
    validate_output,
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
from ..procedural_memory import PlaybookMemory, RetrievalQuery
from ..skills import (
    LOAD_SKILL_TOOL,
    SKILL_CONTROL_TOOLS,
    KeywordSkillRouter,
    SkillConfigurationError,
    SkillRegistry,
    SkillScriptRunner,
    SkillSession,
    build_skill_tools,
)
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

    async def run(self, arguments, context, *, attempt: TaskAttempt):
        task = arguments.get("task_objective")
        expected = arguments.get("expected_output")
        summary = arguments.get("context_summary")
        result = await self._tool.dispatch(
            task_objective=str(task).strip() if task is not None else "",
            expected_output=str(expected).strip() if expected is not None else "",
            context_summary=str(summary).strip() if summary is not None else "",
            context=context,
            deadline=self.executor.deadline,
            output_schema=self.executor.ledger.goals[attempt.goal_id].output_schema,
        )
        attempt.result = result
        attempt.run_id = result.run_id
        self.executor.nested_usage = self.executor.nested_usage + (
            result.usage or Usage()
        )
        return ToolResult(
            content=result.to_json(), is_error=not result.is_complete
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
        ledger: TaskLedger | None = None,
    ) -> None:
        self.runner = runner
        self.agent = agent
        self.principal = principal
        self.session_id = session_id
        self.trace_id = trace_id
        self.depth = depth
        self.parent_messages = parent_messages
        self.deadline = deadline
        self.ledger = ledger if ledger is not None else TaskLedger()
        self.tools = runner._child_tools(agent, principal)
        if CLARIFICATION_SPEC.name in self.tools:
            raise AgentConfigurationError("工具名与澄清工具冲突")
        self._inject_nested_dispatch()
        if runner.blackboard_hooks is not None:
            self.tools.setdefault(
                "search_blackboard", runner.blackboard_hooks.search_tool
            )
        self.skill_session: SkillSession | None = None
        self._bind_skills()
        self.budget = ToolBudgetTracker(runner.config.tool_budget)
        self.mutations = 0
        self.consecutive_failures = 0
        self.nested_usage = Usage()

    @property
    def skill_state_key(self) -> str:
        return f"skills.active:{self.session_id}:{self.agent.name}"

    def _bind_skills(self) -> None:
        wants_script = SKILL_SCRIPT_TOOL in self.agent.tools
        registry = self.runner.skill_registry
        if registry is None or not self.agent.skills:
            if wants_script:
                raise AgentConfigurationError(
                    f"{SKILL_SCRIPT_TOOL} 需要 Agent 声明 skills 且运行时接入 skill_registry"
                )
            return
        for name in (*SKILL_CONTROL_TOOLS, SKILL_SCRIPT_TOOL):
            if name in self.tools:
                raise AgentConfigurationError(f"工具名冲突：{name} 是保留的 skill 工具")
        surface = set(self.tools) | ({SKILL_SCRIPT_TOOL} if wants_script else set())
        try:
            session = SkillSession(self.agent, registry, tuple(surface))
        except SkillConfigurationError as exc:
            raise AgentConfigurationError(str(exc)) from exc
        session.restore(self.runner.state.get(self.skill_state_key, ()))

        def persist(current: SkillSession) -> None:
            self.runner.state.set(
                self.skill_state_key, list(current.active_names), source="skills"
            )

        for tool in build_skill_tools(
            session,
            self.runner.skill_script_runner,
            include_scripts=wants_script,
            on_change=persist,
        ):
            self.tools[tool.spec.name] = self.runner._guard(tool)
        self.skill_session = session

    def _skill_allows(self, name: str) -> bool:
        if self.skill_session is None or name in SKILL_CONTROL_TOOLS:
            return True
        allowed = self.skill_session.effective_tools()
        return allowed is None or name in allowed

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
        visible = (
            tool.spec for name, tool in self.tools.items() if self._skill_allows(name)
        )
        return (*visible, CLARIFICATION_SPEC)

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
        tool = self.tools.get(call.name)
        if tool is None:
            if call.name.startswith("dispatch_"):
                attempt = self.ledger.start(call.arguments, call.id, call.name[9:])
                attempt.result = SubAgentResult.failure(
                    f"未知或未授权工具：{call.name}", "UNKNOWN_AGENT", agent=attempt.agent,
                )
            raise KeyError(call.name)
        attempt = None
        if not self._skill_allows(call.name):
            active = ", ".join(self.skill_session.active_names)
            allowed = ", ".join(sorted(self.skill_session.effective_tools())) or "无"
            message = (
                f"工具 {call.name} 不在当前 skill（{active}）的允许范围内：{allowed}。"
                f"如需切换流程请先调用 unload_skill。"
            )
            attributes = {"skill.active": list(self.skill_session.active_names), "skill.denied": True}
            if isinstance(tool, _NestedSubAgentTool):
                attempt = self.ledger.start(call.arguments, call.id, tool.agent.name)
                attempt.result = SubAgentResult.failure(
                    message, "SKILL_TOOL_DENIED", agent=tool.agent.name
                )
                message = attempt.result.to_json()
            return HarnessToolResult(content=message, is_error=True, attributes=attributes)
        if isinstance(tool, _NestedSubAgentTool):
            attempt = self.ledger.start(call.arguments, call.id, tool.agent.name)
            errors = validate_arguments(tool.spec, call.arguments)
            if errors:
                attempt.result = SubAgentResult.failure("；".join(errors), "INVALID_REQUEST", agent=tool.agent.name)
            if attempt.result is not None:
                return HarnessToolResult(content=attempt.result.to_json(), is_error=True)

        is_writer_tool = tool.mutation or (
            isinstance(tool, _NestedSubAgentTool) and tool.agent.acceptance_role == "writer"
        )
        if is_writer_tool and self.ledger.uncertain_side_effect:
            if attempt is not None:
                attempt.result = SubAgentResult.failure(
                    "存在未确认副作用，禁止启动新的写任务。", "SIDE_EFFECT_UNCERTAIN", agent=attempt.agent,
                )
                return HarnessToolResult(content=attempt.result.to_json(), is_error=True)
            return HarnessToolResult(content="存在未确认副作用，禁止继续写入。", is_error=True)
        guard = self.runner._authority_guard(tool)
        if guard is not None:
            if attempt is not None:
                attempt.result = SubAgentResult.failure(guard, "AUTHORITY_DENIED", agent=attempt.agent)
                return HarnessToolResult(content=attempt.result.to_json(), is_error=True)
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
        try:
            if attempt is not None:
                outcome = await tool.run(call.arguments, tool_context, attempt=attempt)
            else:
                outcome = await tool.run(call.arguments, tool_context)
        except (Exception, asyncio.CancelledError):
            if is_writer_tool:
                self.ledger.uncertain_side_effect = True
            if attempt is not None:
                attempt.result = SubAgentResult.failure(
                    "嵌套子任务执行中断。",
                    "SIDE_EFFECT_UNCERTAIN" if is_writer_tool else "NESTED_DISPATCH_INTERRUPTED",
                    agent=attempt.agent,
                )
            raise
        if getattr(outcome, "attributes", {}).get("tool.side_effect_uncertain") or (
            attempt is not None and attempt.result is not None
            and attempt.result.error_code == "SIDE_EFFECT_UNCERTAIN"
        ):
            self.ledger.uncertain_side_effect = True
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
            if tool.mutation and not outcome.attributes.get("skill.dry_run"):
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
        skill_registry: SkillRegistry | None = None,
        skill_script_runner: SkillScriptRunner | None = None,
        skill_router: KeywordSkillRouter | None = None,
        procedural_memory: PlaybookMemory | None = None,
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
        self.skill_registry = skill_registry
        self.skill_script_runner = skill_script_runner
        self.skill_router = skill_router or KeywordSkillRouter()
        self.procedural_memory = procedural_memory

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
                ledger=TaskLedger(request.goals),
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
        if executor.skill_session is not None:
            session = executor.skill_session
            text = (
                f"{messages[0].content}\n\n可用 skill（需要按流程执行时先调用 "
                f"{LOAD_SKILL_TOOL}，加载后工具范围收窄到已激活 skill 声明工具的并集）：\n"
                f"{session.index_text()}"
            )
            routed = self.skill_router.route(request.task_objective, session.visible)
            if routed is not None:
                text += f"\n\n建议 skill：{routed.name}（依据任务描述匹配，仅供参考）"
            if session.active_names:
                text += f"\n\n上一轮已激活的 skill 仍然生效：{', '.join(session.active_names)}"
            messages[0] = replace(messages[0], content=text)
        if self.procedural_memory is not None:
            hints = self.procedural_memory.recall(
                RetrievalQuery(
                    task=request.task_objective,
                    role=agent.name,
                    available_tools=frozenset(executor.tools),
                )
            )
            if hints:
                messages[0] = replace(
                    messages[0],
                    content=messages[0].content
                    + "\n\n历史成功流程（仅供参考，不必照搬）：\n"
                    + "\n".join(hint.render() for hint in hints),
                )
            # TODO(memory): 运行结束后以 ledger.assess 的验收结论（而非模型自报）
            # 构造 RunTrace 调用 remember，并对本次注入的 hints 调用 record_outcome。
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
            ) or executor.ledger.missing_info or ""
            return await self._finalize(
                agent=agent,
                request=request,
                content=content,
                usage=usage,
                turns=result.turns,
                tool_calls=result.tool_calls,
                mutations=executor.mutations,
                nested_usage=executor.nested_usage,
                assessment=executor.ledger.assess(allow_partial=request.allow_partial),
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
        if executor.ledger.uncertain_side_effect and result.status != "stopped":
            code = "SIDE_EFFECT_UNCERTAIN"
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
        return {name: self._guard(tool) for name, tool in assembled.items()}

    def _guard(self, tool: Tool) -> GuardedTool:
        return guard_tool(tool, self.config)

    def _authority_guard(self, tool: Tool) -> str | None:
        return authority_guard(tool, self.config)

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
        assessment: TaskAssessment | None = None,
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
        assessment = assessment or TaskAssessment("success")
        if assessment.status == "need_clarification":
            return replace(
                SubAgentResult.need_clarification(text or "子任务需要补充信息。", agent=agent.name, trace_id=trace_id),
                usage=usage, run_id=run_id, warnings=assessment.warnings,
            )
        if assessment.status not in ("success", "partial_success"):
            return SubAgentResult(
                status=assessment.status or "failed",
                summary="子任务验收未通过：" + (", ".join(assessment.unmet_goals) or assessment.error_code or "未知原因"),
                error_code=assessment.error_code, child_status="acceptance_failed",
                usage=usage, run_id=run_id, trace_id=trace_id, agent=agent.name, warnings=assessment.warnings,
            )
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
            errors = validate_output(request.output_schema, parsed)
            if errors:
                return SubAgentResult.failure(
                    "子 Agent 输出未通过 Schema 验收：" + "；".join(errors[:5]),
                    "STRUCTURED_OUTPUT_FAILED", child_status="structured_output_failed",
                    usage=usage, trace_id=trace_id, run_id=run_id, agent=agent.name,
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

        if assessment.status == "partial_success":
            return SubAgentResult(
                status="partial_success", summary=summary, artifacts=artifacts,
                structured_output=structured, usage=usage, run_id=run_id, trace_id=trace_id,
                agent=agent.name, error_code=assessment.error_code, child_status="acceptance_failed",
                warnings=assessment.warnings,
            )
        return SubAgentResult.success(
            summary,
            artifacts=artifacts,
            structured_output=structured,
            usage=usage,
            run_id=run_id,
            trace_id=trace_id,
            agent=agent.name,
            warnings=assessment.warnings,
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
