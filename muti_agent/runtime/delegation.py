"""Sub-agent as a bounded tool call: depth, deadline, and envelope."""

from __future__ import annotations

import asyncio
import time
from collections.abc import Callable, Mapping, Sequence
from typing import Any, Protocol

from ..core.config import RuntimeConfig
from ..core.events import Event, EventBus, EventType
from ..core.models import (
    AgentDefinition,
    DispatchRequest,
    Principal,
    SubAgentResult,
)
from ..core.ports import Tracer
from ..core.tools import ToolContext, ToolResult, validate_arguments
from .deadline import Deadline
from ..core.errors import classify_exception


class ChildDispatcher(Protocol):
    async def run(
        self,
        request: DispatchRequest,
        *,
        principal: Principal,
        session_id: str,
    ) -> SubAgentResult: ...


class SubAgentTool:
    """Exposes a child agent as one bounded tool call.

    This layer never retries a whole child run: retrying at this granularity
    would replay tool side effects under a new run id. Retries live in the LLM
    adapter instead.
    """

    mutation = False
    authority_action: str | None = None

    def __init__(
        self,
        agent: AgentDefinition,
        dispatcher: ChildDispatcher,
        config: RuntimeConfig,
        events: EventBus,
        tracer: Tracer,
        constraint_source: Callable[[], Sequence[str]] | None = None,
    ) -> None:
        self.agent = agent
        self.dispatcher = dispatcher
        self.config = config
        self.events = events
        self.tracer = tracer
        # 通常传 CompactionPolicy.active_constraints，让子 Agent 继承父会话的用户约束。
        # TODO(memory): 子 Agent 结束后把其 file:/cmd:/test: 工具事实合并回父账本。
        self.constraint_source = constraint_source

    @property
    def spec(self):
        return self.agent.dispatch_tool_spec()

    async def run(
        self, arguments: Mapping[str, object], context: ToolContext
    ) -> ToolResult:
        errors = validate_arguments(self.spec, arguments)
        if errors:
            result = SubAgentResult.failure("；".join(errors), "INVALID_REQUEST", agent=self.agent.name)
            return ToolResult(content=result.to_json(), is_error=True)
        result = await self.dispatch(
            task_objective=str(arguments.get("task_objective", "")),
            expected_output=str(arguments.get("expected_output", "")),
            context_summary=str(arguments.get("context_summary", "")),
            context=context,
            deadline=None,
            output_schema=arguments.get("output_schema"),
        )
        return ToolResult(content=result.to_json(), is_error=not result.is_complete)

    async def dispatch(
        self,
        *,
        task_objective: str,
        expected_output: str,
        context_summary: str,
        context: ToolContext,
        deadline: Deadline | None = None,
        output_schema: Mapping[str, Any] | None = None,
    ) -> SubAgentResult:
        missing = [
            name
            for name, value in (
                ("task_objective", task_objective),
                ("expected_output", expected_output),
            )
            if not value.strip()
        ]
        if missing:
            return SubAgentResult.failure(
                f"派发参数不完整：{', '.join(missing)}",
                "INVALID_REQUEST",
                child_status="invalid_request",
                trace_id=context.trace_id,
                agent=self.agent.name,
            )

        depth = context.depth + 1
        if depth > self.config.limits.max_depth:
            return SubAgentResult.failure(
                f"已达到最大 Agent 嵌套深度（{self.config.limits.max_depth}），终止派发。",
                "MAX_DEPTH_EXCEEDED",
                trace_id=context.trace_id,
                agent=self.agent.name,
            )

        if deadline is not None and deadline.expired():
            return SubAgentResult.failure(
                "父级 deadline 已到期，未启动子 Agent。",
                "DEADLINE_EXCEEDED",
                child_status="timed_out",
                trace_id=context.trace_id,
                agent=self.agent.name,
            )

        timeout = self.config.limits.child_timeout_sec
        if deadline is not None:
            timeout = min(timeout, deadline.remaining())
        timeout = max(0.001, timeout)

        request = DispatchRequest(
            agent=self.agent.name,
            task_objective=task_objective.strip(),
            expected_output=expected_output.strip(),
            context_summary=context_summary.strip(),
            trace_id=context.trace_id,
            parent_span_id=context.span_id,
            depth=depth,
            model=self.agent.model,
            context=self.agent.context,
            timeout_sec=timeout,
            parent_messages=context.parent_messages
            if self.agent.context == "fork"
            else (),
            output_schema=output_schema,
            constraints=tuple(self.constraint_source())
            if self.constraint_source is not None
            else (),
        )

        await self.events.publish(
            Event(
                EventType.CHILD_LAUNCHED,
                context.trace_id,
                {
                    "agent": self.agent.name,
                    "depth": depth,
                    "objective_chars": len(request.task_objective),
                    "timeout_sec": round(timeout, 3),
                },
                span_id=context.span_id,
            )
        )

        started = time.monotonic()
        try:
            result = await asyncio.wait_for(
                self.dispatcher.run(
                    request,
                    principal=context.principal,
                    session_id=context.session_id,
                ),
                timeout=timeout,
            )
        except asyncio.TimeoutError:
            result = SubAgentResult.failure(
                f"子 Agent（{self.agent.name}）执行超时（>{timeout:.3f}s）。",
                "SIDE_EFFECT_UNCERTAIN" if self.agent.acceptance_role == "writer" else "SUB_AGENT_TIMEOUT",
                child_status="timed_out",
                trace_id=context.trace_id,
                agent=self.agent.name,
            )
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            decision = classify_exception(exc)
            result = SubAgentResult.failure(
                f"子 Agent（{self.agent.name}）执行异常："
                f"{type(exc).__name__}: {str(exc)[:200]}",
                f"SUB_AGENT_{decision.kind.value.upper()}",
                trace_id=context.trace_id,
                agent=self.agent.name,
            )

        await self.events.publish(
            Event(
                EventType.CHILD_COMPLETED,
                context.trace_id,
                {
                    "agent": self.agent.name,
                    "depth": depth,
                    "status": result.status,
                    "error_code": result.error_code,
                    "duration_ms": int((time.monotonic() - started) * 1000),
                },
                span_id=context.span_id,
            )
        )
        return result
