"""Workflow engine: keyed runs, parallel batches, and sequential lanes.

The engine is the Python equivalent of pi-subagents' ``runs.run`` / ``runs.all``
/ ``runs.lanes``. It owns no policy of its own beyond launch bounds and the
shared deadline; agent selection, budgets, and approvals stay in existing
runtime layers.
"""

from __future__ import annotations

import asyncio
import time
from collections.abc import AsyncIterator, Mapping, Sequence
from contextlib import asynccontextmanager
from dataclasses import dataclass, field

from ..agents.preflight import resolve_launch_contract
from ..agents.registry import AgentRegistry
from ..core.config import RuntimeConfig
from ..core.events import Event, EventBus, EventType
from ..core.models import Principal, SubAgentResult, Usage
from ..core.ports import SpanLike, Tracer
from ..core.state import SharedState
from ..core.storage import ArtifactStore
from ..core.tools import ToolContext, ToolRegistry
from ..runtime.deadline import Deadline
from ..runtime.delegation import SubAgentTool
from .specs import (
    AllStep,
    ChildOutcome,
    ChildSpec,
    LaneResult,
    LaneSpec,
    LanesStep,
    RunStep,
    WorkflowLimitError,
    WorkflowPlan,
    WorkflowResult,
    WorkflowValidationError,
)

DEFAULT_MAX_CHILDREN = 64
_TIMEOUT_CODES = {
    "WORKFLOW_TIMEOUT",
    "SUB_AGENT_TIMEOUT",
    "DEADLINE_EXCEEDED",
}
_BLOCK_VERDICTS = {"BLOCKED", "BLOCK"}


@dataclass
class WorkflowSession:
    engine: "WorkflowEngine"
    name: str
    task: str
    principal: Principal
    session_id: str
    trace_id: str
    deadline: Deadline
    max_children: int
    parent_messages: tuple
    span: SpanLike
    semaphore: asyncio.Semaphore
    _key_order: dict[str, int] = field(default_factory=dict)
    _children: list[ChildOutcome] = field(default_factory=list)
    _lanes: list[LaneResult] = field(default_factory=list)
    _used_keys: set[str] = field(default_factory=set)
    _launched: int = 0

    @property
    def children(self) -> tuple[ChildOutcome, ...]:
        return tuple(
            sorted(
                self._children,
                key=lambda outcome: self._key_order.get(
                    outcome.key, len(self._key_order)
                ),
            )
        )

    async def run(
        self,
        spec: ChildSpec,
        *,
        previous: ChildOutcome | None = None,
    ) -> ChildOutcome:
        spec.validate()
        self._register_key(spec.key)
        self._reserve(1)
        return await self._launch(
            spec, key=spec.key, previous=previous, lane=None
        )

    async def all(
        self,
        specs: Sequence[ChildSpec],
        *,
        previous: ChildOutcome | None = None,
    ) -> tuple[ChildOutcome, ...]:
        specs = tuple(specs)
        if not specs:
            return ()
        for spec in specs:
            spec.validate()
            self._register_key(spec.key)
        self._reserve(len(specs))
        outcomes = await asyncio.gather(
            *(
                self._launch(spec, key=spec.key, previous=previous, lane=None)
                for spec in specs
            )
        )
        return tuple(outcomes)

    async def run_lanes(
        self, lanes: Sequence[LaneSpec]
    ) -> tuple[LaneResult, ...]:
        lanes = tuple(lanes)
        if not lanes:
            return ()
        lane_keys: set[str] = set()
        total_stages = 0
        for lane in lanes:
            lane.validate()
            if lane.key in lane_keys:
                raise WorkflowValidationError(
                    f"duplicate lane key {lane.key!r}"
                )
            lane_keys.add(lane.key)
            total_stages += len(lane.stages)
            for stage in lane.stages:
                self._register_key(self._lane_child_key(lane, stage))
        self._reserve(total_stages)

        firsts = await asyncio.gather(
            *(
                self._launch(
                    lane.stages[0],
                    key=self._lane_child_key(lane, lane.stages[0]),
                    previous=None,
                    lane=lane.key,
                )
                for lane in lanes
            )
        )
        lane_results = await asyncio.gather(
            *(
                self._continue_lane(lane, first)
                for lane, first in zip(lanes, firsts)
            )
        )
        self._lanes.extend(lane_results)
        return tuple(lane_results)

    async def finish(
        self,
        *,
        ok: bool | None = None,
        value=None,
        error: str | None = None,
        failure_kind: str | None = None,
        terminal: str | None = None,
    ) -> WorkflowResult:
        children = self.children
        lanes = tuple(self._lanes)
        if ok is None:
            ok = (
                error is None
                and all(child.ok for child in children)
                and all(lane.ok for lane in lanes)
            )
        if terminal is None:
            terminal = self._terminal(children, lanes, ok)
        usage = Usage()
        for child in children:
            if child.result is not None and child.result.usage is not None:
                usage = usage + child.result.usage
        if not ok:
            reason = error or failure_kind or "workflow did not complete cleanly"
            self.span.set_status("ERROR", reason[:300])
        self.span.set_attribute("workflow.name", self.name)
        self.span.set_attribute("workflow.ok", ok)
        self.span.set_attribute("workflow.terminal", terminal)
        self.span.set_attribute("workflow.children", len(children))
        self.span.set_attribute(
            "workflow.failed_children",
            sum(
                1
                for child in children
                if not child.ok and not child.skipped
            ),
        )
        await self._publish(
            "completed" if ok else "failed",
            status=terminal,
            error=error,
        )
        return WorkflowResult(
            name=self.name,
            trace_id=self.trace_id,
            ok=ok,
            children=children,
            lanes=lanes,
            value=value,
            error=error,
            failure_kind=failure_kind or ("runtime" if error else None),
            terminal=terminal,
            usage=usage,
        )

    def _terminal(
        self,
        children: tuple[ChildOutcome, ...],
        lanes: tuple[LaneResult, ...],
        ok: bool,
    ) -> str:
        if ok:
            return "complete"
        if children and all(
            child.error_code in _TIMEOUT_CODES for child in children
        ):
            return "timeout"
        if any(child.ok for child in children) or any(
            lane.ok for lane in lanes
        ):
            return "partial"
        return "failed"

    async def _launch(
        self,
        spec: ChildSpec,
        *,
        key: str,
        previous: ChildOutcome | None,
        lane: str | None,
    ) -> ChildOutcome:
        started_wall = time.time()
        started = time.monotonic()
        if self.deadline.expired():
            return await self._failure(
                spec,
                key=key,
                lane=lane,
                code="WORKFLOW_TIMEOUT",
                message="工作流 deadline 已到期，未启动该子步骤。",
                started=started,
                started_wall=started_wall,
            )

        preflight = resolve_launch_contract(
            agent=spec.agent,
            registry=self.engine.registry,
            tool_registry=self.engine.tool_registry,
            config=self.engine.config,
            principal=self.principal,
            depth=0,
        )
        if not preflight.ok:
            return await self._failure(
                spec,
                key=key,
                lane=lane,
                code=preflight.code.upper(),
                message=preflight.message,
                started=started,
                started_wall=started_wall,
            )

        agent = self.engine.registry.get(spec.agent)
        task = self._compose_task(spec, previous)
        async with self.engine.tracer.span(
            f"workflow.child.{key}",
            trace_id=self.trace_id,
            parent=self.span.span_id,
            span_type="agent",
            workflow=self.name,
            child_key=key,
            agent=spec.agent,
            lane=lane,
        ) as child_span:
            context = ToolContext(
                principal=self.principal,
                session_id=self.session_id,
                trace_id=self.trace_id,
                span_id=child_span.span_id,
                depth=0,
                state=self.engine.state,
                store=self.engine.store,
                events=self.engine.events,
                tracer=self.engine.tracer,
                parent_messages=self.parent_messages,
            )
            tool = SubAgentTool(
                agent,
                self.engine.runner,
                self.engine.config,
                self.engine.events,
                self.engine.tracer,
            )
            try:
                async with self.semaphore:
                    result = await tool.dispatch(
                        task_objective=task,
                        expected_output=spec.expected_output,
                        context_summary=spec.context_summary,
                        context=context,
                        deadline=self.deadline,
                        output_schema=spec.output_schema,
                    )
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                result = SubAgentResult.failure(
                    f"工作流子步骤异常：{type(exc).__name__}: {str(exc)[:200]}",
                    "WORKFLOW_RUNTIME",
                    trace_id=self.trace_id,
                    agent=spec.agent,
                )
            child_span.set_attribute("workflow.child.ok", result.is_success)
            if not result.is_success:
                child_span.set_status(
                    "ERROR",
                    f"{result.error_code}: {result.summary[:200]}",
                )

        outcome = ChildOutcome(
            key=key,
            agent=spec.agent,
            status=result.status,
            result=result,
            lane=lane,
            started_at=started_wall,
            duration_ms=int((time.monotonic() - started) * 1000),
        )
        self._children.append(outcome)
        await self._publish(
            "child_completed",
            key=key,
            lane=lane,
            agent=spec.agent,
            status=result.status,
            error_code=result.error_code,
        )
        return outcome

    async def _continue_lane(
        self, lane: LaneSpec, first: ChildOutcome
    ) -> LaneResult:
        stages = [first]
        previous = first
        for index, stage in enumerate(lane.stages[1:], start=1):
            if not previous.ok or previous.verdict in _BLOCK_VERDICTS:
                for rest in lane.stages[index:]:
                    stages.append(self._skipped(lane, rest))
                return self._lane_result(lane, stages)
            previous = await self._launch(
                stage,
                key=self._lane_child_key(lane, stage),
                previous=previous,
                lane=lane.key,
            )
            stages.append(previous)
        return self._lane_result(lane, stages)

    def _lane_result(
        self, lane: LaneSpec, stages: list[ChildOutcome]
    ) -> LaneResult:
        blocked = next(
            (
                stage
                for stage in stages
                if stage.verdict in _BLOCK_VERDICTS
            ),
            None,
        )
        failed = next((stage for stage in stages if not stage.ok), None)
        if blocked is not None:
            status = "blocked"
            failed_key = blocked.key
        elif failed is not None:
            status = "failed"
            failed_key = failed.key
        else:
            status = "completed"
            failed_key = None
        return LaneResult(
            key=lane.key,
            status=status,
            stages=tuple(stages),
            failed_stage=failed_key,
        )

    def _skipped(self, lane: LaneSpec, spec: ChildSpec) -> ChildOutcome:
        return ChildOutcome(
            key=self._lane_child_key(lane, spec),
            agent=spec.agent,
            status="skipped",
            lane=lane.key,
        )

    async def _failure(
        self,
        spec: ChildSpec,
        *,
        key: str,
        lane: str | None,
        code: str,
        message: str,
        started: float,
        started_wall: float,
    ) -> ChildOutcome:
        result = SubAgentResult.failure(
            message,
            code,
            child_status="timed_out"
            if code in _TIMEOUT_CODES
            else "invalid_request",
            trace_id=self.trace_id,
            agent=spec.agent,
        )
        outcome = ChildOutcome(
            key=key,
            agent=spec.agent,
            status=result.status,
            result=result,
            lane=lane,
            started_at=started_wall,
            duration_ms=int((time.monotonic() - started) * 1000),
        )
        self._children.append(outcome)
        await self._publish(
            "child_failed",
            key=key,
            lane=lane,
            agent=spec.agent,
            status=result.status,
            error_code=code,
        )
        return outcome

    def _compose_task(
        self, spec: ChildSpec, previous: ChildOutcome | None
    ) -> str:
        task = spec.task.strip()
        if not spec.use_previous:
            return task
        if previous is None:
            suffix = "【上一阶段输出】无（这是流程的第一步）。"
        elif previous.skipped or previous.result is None:
            suffix = f"【上一阶段输出：{previous.key}】未执行或没有产出。"
        else:
            suffix = (
                f"【上一阶段输出：{previous.key}】\n"
                f"{previous.output_text}"
            )
        return f"{task}\n\n{suffix}"

    def _register_key(self, key: str) -> None:
        if key in self._used_keys:
            raise WorkflowValidationError(f"duplicate child key {key!r}")
        self._used_keys.add(key)
        self._key_order[key] = len(self._key_order)

    def _reserve(self, count: int) -> None:
        if count < 0:
            raise WorkflowLimitError("cannot reserve a negative child count")
        if self._launched + count > self.max_children:
            raise WorkflowLimitError(
                f"workflow child limit {self.max_children} exceeded: "
                f"already launched {self._launched}, requested {count}"
            )
        self._launched += count

    async def _publish(self, phase: str, **payload) -> None:
        await self.engine.events.publish(
            Event(
                EventType.WORKFLOW_PROGRESS,
                self.trace_id,
                {
                    "workflow": self.name,
                    "phase": phase,
                    "launched": self._launched,
                    **payload,
                },
                span_id=self.span.span_id,
            )
        )

    @staticmethod
    def _lane_child_key(lane: LaneSpec, stage: ChildSpec) -> str:
        return f"{lane.key}.{stage.key}"


class WorkflowEngine:
    def __init__(
        self,
        *,
        runner,
        registry: AgentRegistry,
        tool_registry: ToolRegistry,
        config: RuntimeConfig | None = None,
        tracer: Tracer,
        events: EventBus,
        store: ArtifactStore,
        state: SharedState,
    ) -> None:
        self.runner = runner
        self.registry = registry
        self.tool_registry = tool_registry
        self.config = config or RuntimeConfig()
        self.config.validate()
        self.tracer = tracer
        self.events = events
        self.store = store
        self.state = state

    @asynccontextmanager
    async def workflow(
        self,
        name: str,
        *,
        task: str = "",
        principal: Principal,
        session_id: str,
        trace_id: str | None = None,
        timeout_sec: float | None = None,
        max_children: int | None = None,
        parent_messages: tuple = (),
    ) -> AsyncIterator[WorkflowSession]:
        trace_id = trace_id or self.tracer.new_trace_id()
        timeout = (
            timeout_sec
            if timeout_sec is not None
            else self.config.limits.orchestrator_timeout_sec
        )
        if timeout <= 0:
            raise WorkflowValidationError("workflow timeout_sec must be > 0")
        max_children = (
            max_children if max_children is not None else DEFAULT_MAX_CHILDREN
        )
        if max_children < 1:
            raise WorkflowValidationError("max_children must be >= 1")
        async with self.tracer.span(
            f"workflow.{name}",
            trace_id=trace_id,
            span_type="agent",
            workflow=name,
            session_id=session_id,
            task_chars=len(task),
        ) as span:
            session = WorkflowSession(
                engine=self,
                name=name,
                task=task,
                principal=principal,
                session_id=session_id,
                trace_id=trace_id,
                deadline=Deadline.after(timeout),
                max_children=max_children,
                parent_messages=parent_messages,
                span=span,
                semaphore=asyncio.Semaphore(
                    self.config.limits.global_concurrency_limit
                ),
            )
            await session._publish("started", task_chars=len(task))
            yield session

    async def run_plan(
        self,
        plan: WorkflowPlan,
        *,
        principal: Principal,
        session_id: str,
        trace_id: str | None = None,
        timeout_sec: float | None = None,
        max_children: int | None = None,
        parent_messages: tuple = (),
    ) -> WorkflowResult:
        async with self.workflow(
            plan.name,
            task=plan.task,
            principal=principal,
            session_id=session_id,
            trace_id=trace_id,
            timeout_sec=timeout_sec,
            max_children=max_children,
            parent_messages=parent_messages,
        ) as session:
            try:
                await self._preflight_plan(
                    plan,
                    principal=principal,
                    max_children=max_children,
                )
            except WorkflowValidationError as exc:
                return await session.finish(
                    ok=False,
                    error=str(exc),
                    failure_kind="validation",
                )
            step_values: list[Mapping[str, object]] = []
            previous: ChildOutcome | None = None
            try:
                for step in plan.steps:
                    if isinstance(step, RunStep):
                        outcome = await session.run(
                            step.child, previous=previous
                        )
                        step_values.append({outcome.key: outcome})
                        previous = outcome
                    elif isinstance(step, AllStep):
                        outcomes = await session.all(
                            step.children, previous=previous
                        )
                        step_values.append(
                            {outcome.key: outcome for outcome in outcomes}
                        )
                        if outcomes:
                            previous = outcomes[-1]
                    elif isinstance(step, LanesStep):
                        lane_results = await session.run_lanes(step.lanes)
                        step_values.append(
                            {lane.key: lane for lane in lane_results}
                        )
                        if lane_results:
                            last = lane_results[-1]
                            if last.stages:
                                previous = last.stages[-1]
                    else:
                        raise WorkflowValidationError(
                            f"unknown workflow step: {type(step).__name__}"
                        )
            except WorkflowValidationError as exc:
                return await session.finish(
                    ok=False,
                    value=tuple(step_values),
                    error=str(exc),
                    failure_kind="validation",
                )
            return await session.finish(value=tuple(step_values))

    async def _preflight_plan(
        self,
        plan: WorkflowPlan,
        *,
        principal: Principal,
        max_children: int | None,
    ) -> None:
        plan.validate()
        specs: list[tuple[str, ChildSpec]] = []
        lane_keys: set[str] = set()
        for step in plan.steps:
            if isinstance(step, RunStep):
                specs.append((step.child.key, step.child))
            elif isinstance(step, AllStep):
                specs.extend((child.key, child) for child in step.children)
            elif isinstance(step, LanesStep):
                for lane in step.lanes:
                    if lane.key in lane_keys:
                        raise WorkflowValidationError(
                            f"duplicate lane key {lane.key!r}"
                        )
                    lane_keys.add(lane.key)
                    specs.extend(
                        (f"{lane.key}.{stage.key}", stage)
                        for stage in lane.stages
                    )
        seen: set[str] = set()
        for key, _ in specs:
            if key in seen:
                raise WorkflowValidationError(f"duplicate child key {key!r}")
            seen.add(key)
        limit = max_children if max_children is not None else DEFAULT_MAX_CHILDREN
        if len(specs) > limit:
            raise WorkflowLimitError(
                f"workflow declares {len(specs)} children, limit is {limit}"
            )
        for _, spec in specs:
            preflight = resolve_launch_contract(
                agent=spec.agent,
                registry=self.registry,
                tool_registry=self.tool_registry,
                config=self.config,
                principal=principal,
                depth=0,
            )
            if not preflight.ok:
                raise WorkflowValidationError(
                    f"{spec.key}: [{preflight.code}] {preflight.message}"
                )
