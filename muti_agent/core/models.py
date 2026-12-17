"""Core data contracts shared by the orchestrator, router, children, and workflows."""

from __future__ import annotations

import json
import uuid
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, Literal

ContextMode = Literal["fresh", "fork"]
AcceptanceRole = Literal["writer", "read-only", "advisory"]
EnvelopeStatus = Literal["success", "partial_success", "need_clarification", "failed"]
AuthorityDecision = Literal["auto", "confirm", "forbid"]

# Mirrors the terminal statuses of pi-subagents' structured delegation protocol.
ChildStatus = Literal[
    "completed",
    "failed",
    "timed_out",
    "cancelled",
    "interrupted",
    "tool_budget_exhausted",
    "structured_output_failed",
    "acceptance_failed",
    "invalid_request",
    "unavailable_context",
    "duplicate_node",
]

ArtifactType = Literal["chart_url", "file_id", "table_json", "text_report", "log_excerpt"]

SUMMARY_RECOMMENDED_CHARS = 300


def new_id(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex[:16]}"


@dataclass(frozen=True)
class Usage:
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0
    cost_usd: float = 0.0
    turns: int = 0
    tool_calls: int = 0
    duration_ms: int = 0

    def __add__(self, other: Usage) -> Usage:
        if not isinstance(other, Usage):
            return NotImplemented
        return Usage(
            input_tokens=self.input_tokens + other.input_tokens,
            output_tokens=self.output_tokens + other.output_tokens,
            cache_read_tokens=self.cache_read_tokens + other.cache_read_tokens,
            cache_write_tokens=self.cache_write_tokens + other.cache_write_tokens,
            cost_usd=self.cost_usd + other.cost_usd,
            turns=self.turns + other.turns,
            tool_calls=self.tool_calls + other.tool_calls,
            duration_ms=self.duration_ms + other.duration_ms,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "cache_read_tokens": self.cache_read_tokens,
            "cache_write_tokens": self.cache_write_tokens,
            "cost_usd": round(self.cost_usd, 6),
            "turns": self.turns,
            "tool_calls": self.tool_calls,
            "duration_ms": self.duration_ms,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> Usage:
        return cls(
            input_tokens=int(data.get("input_tokens", 0)),
            output_tokens=int(data.get("output_tokens", 0)),
            cache_read_tokens=int(data.get("cache_read_tokens", 0)),
            cache_write_tokens=int(data.get("cache_write_tokens", 0)),
            cost_usd=float(data.get("cost_usd", 0.0)),
            turns=int(data.get("turns", 0)),
            tool_calls=int(data.get("tool_calls", 0)),
            duration_ms=int(data.get("duration_ms", 0)),
        )


@dataclass(frozen=True)
class Artifact:
    type: ArtifactType
    ref: str
    description: str

    def to_dict(self) -> dict[str, str]:
        return {"type": self.type, "ref": self.ref, "description": self.description}

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> Artifact:
        return cls(
            type=data["type"],
            ref=str(data["ref"]),
            description=str(data.get("description", "")),
        )


@dataclass
class SubAgentResult:
    """The only shape a child is allowed to hand back to its parent."""

    status: EnvelopeStatus
    summary: str
    artifacts: list[Artifact] = field(default_factory=list)
    missing_info: str | None = None
    error_code: str | None = None
    structured_output: Mapping[str, Any] | None = None
    child_status: ChildStatus | None = None
    usage: Usage | None = None
    run_id: str | None = None
    trace_id: str | None = None
    agent: str | None = None
    warnings: tuple[str, ...] = ()

    @property
    def is_complete(self) -> bool:
        return self.status == "success"

    @property
    def is_success(self) -> bool:
        return self.status in ("success", "partial_success")

    @property
    def is_failure(self) -> bool:
        return self.status == "failed"

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {"status": self.status, "summary": self.summary}
        if self.artifacts:
            payload["artifacts"] = [artifact.to_dict() for artifact in self.artifacts]
        if self.status == "need_clarification" and self.missing_info:
            payload["missing_info"] = self.missing_info
        if self.error_code:
            payload["error_code"] = self.error_code
        if self.structured_output is not None:
            payload["structured_output"] = dict(self.structured_output)
        if self.child_status:
            payload["child_status"] = self.child_status
        if self.usage is not None:
            payload["usage"] = self.usage.to_dict()
        if self.run_id:
            payload["run_id"] = self.run_id
        if self.trace_id:
            payload["trace_id"] = self.trace_id
        if self.agent:
            payload["agent"] = self.agent
        if self.warnings:
            payload["warnings"] = list(self.warnings)
        return payload

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False)

    @classmethod
    def from_json(cls, raw: str) -> SubAgentResult:
        data = json.loads(raw)
        if not isinstance(data, dict):
            raise ValueError("SubAgentResult must be a JSON object")
        return cls.from_dict(data)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> SubAgentResult:
        status = data.get("status")
        if status not in ("success", "partial_success", "need_clarification", "failed"):
            raise ValueError(f"invalid envelope status: {status!r}")
        artifacts = [
            Artifact.from_dict(item)
            for item in data.get("artifacts", [])
            if isinstance(item, Mapping)
        ]
        usage_data = data.get("usage")
        usage = Usage.from_dict(usage_data) if isinstance(usage_data, Mapping) else None
        return cls(
            status=status,
            summary=str(data.get("summary", "")),
            artifacts=artifacts,
            missing_info=data.get("missing_info"),
            error_code=data.get("error_code"),
            structured_output=data.get("structured_output"),
            child_status=data.get("child_status"),
            usage=usage,
            run_id=data.get("run_id"),
            trace_id=data.get("trace_id"),
            agent=data.get("agent"),
            warnings=tuple(data.get("warnings", ())),
        )

    @classmethod
    def success(
        cls,
        summary: str,
        *,
        artifacts: list[Artifact] | None = None,
        structured_output: Mapping[str, Any] | None = None,
        usage: Usage | None = None,
        run_id: str | None = None,
        trace_id: str | None = None,
        agent: str | None = None,
        warnings: tuple[str, ...] = (),
    ) -> SubAgentResult:
        return cls(
            status="success",
            summary=summary,
            artifacts=artifacts or [],
            structured_output=structured_output,
            child_status="completed",
            usage=usage,
            run_id=run_id,
            trace_id=trace_id,
            agent=agent,
            warnings=warnings,
        )

    @classmethod
    def need_clarification(
        cls,
        missing_info: str,
        *,
        summary: str = "",
        trace_id: str | None = None,
        agent: str | None = None,
    ) -> SubAgentResult:
        return cls(
            status="need_clarification",
            summary=summary or f"缺少必要信息：{missing_info}",
            missing_info=missing_info,
            trace_id=trace_id,
            agent=agent,
        )

    @classmethod
    def failure(
        cls,
        summary: str,
        error_code: str,
        *,
        child_status: ChildStatus = "failed",
        usage: Usage | None = None,
        run_id: str | None = None,
        trace_id: str | None = None,
        agent: str | None = None,
    ) -> SubAgentResult:
        return cls(
            status="failed",
            summary=summary,
            error_code=error_code,
            child_status=child_status,
            usage=usage,
            run_id=run_id,
            trace_id=trace_id,
            agent=agent,
        )


@dataclass(frozen=True)
class TaskGoal:
    goal_id: str
    task_objective: str = ""
    expected_output: str = ""
    required: bool = True
    output_schema: Mapping[str, Any] | None = None
    depends_on: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "goal_id": self.goal_id,
            "task_objective": self.task_objective,
            "expected_output": self.expected_output,
            "required": self.required,
            "output_schema": dict(self.output_schema)
            if self.output_schema is not None else None,
            "depends_on": list(self.depends_on),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> TaskGoal:
        return cls(
            goal_id=str(data["goal_id"]),
            task_objective=str(data.get("task_objective", "")),
            expected_output=str(data.get("expected_output", "")),
            required=data.get("required", True),
            output_schema=data.get("output_schema"),
            depends_on=tuple(data.get("depends_on", ())),
        )


@dataclass
class TaskAttempt:
    goal_id: str
    tool_call_id: str
    agent: str
    required: bool
    result: SubAgentResult | None = None
    run_id: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "goal_id": self.goal_id,
            "tool_call_id": self.tool_call_id,
            "agent": self.agent,
            "required": self.required,
            "run_id": self.run_id,
            "result": self.result.to_dict() if self.result is not None else None,
        }


@dataclass(frozen=True)
class TaskAssessment:
    status: EnvelopeStatus | None
    execution_status: str = "completed"
    error_code: str | None = None
    unmet_goals: tuple[str, ...] = ()
    warnings: tuple[str, ...] = ()


class TaskLedger:
    def __init__(self, goals: tuple[TaskGoal, ...] = ()) -> None:
        self.goals = {goal.goal_id: goal for goal in goals}
        if len(self.goals) != len(goals):
            raise ValueError("goal_id 必须唯一")
        self.declared = bool(goals)
        self.attempts: list[TaskAttempt] = []
        self.missing_info: str | None = None
        self.uncertain_side_effect = False

    def start(self, arguments: Mapping[str, Any], call_id: str, agent: str) -> TaskAttempt:
        if not isinstance(arguments, Mapping):
            arguments = {}
        goal_id = arguments.get("goal_id") or call_id
        if not isinstance(goal_id, str):
            goal_id = call_id
        existing = self.goals.get(goal_id)
        required = existing.required if existing is not None else arguments.get("required", True)
        if not isinstance(required, bool):
            required = True
        attempt = TaskAttempt(goal_id, call_id, agent, required)
        self.attempts.append(attempt)
        objective = arguments.get("task_objective", "")
        expected = arguments.get("expected_output", "")
        schema = arguments.get("output_schema", existing.output_schema if existing else None)
        dependencies = arguments.get("depends_on", existing.depends_on if existing else ())
        depends_on = tuple(dependencies) if isinstance(dependencies, (list, tuple)) else ()
        goal = TaskGoal(goal_id, objective, expected, required, schema, depends_on)
        if self.declared and existing is None:
            attempt.result = SubAgentResult.failure(
                f"未声明的目标：{goal_id}", "INVALID_GOAL", agent=agent,
                child_status="invalid_request",
            )
        elif existing is not None and (
            ("required" in arguments and arguments["required"] != existing.required)
            or (existing.task_objective and objective != existing.task_objective)
            or (existing.expected_output and expected != existing.expected_output)
            or schema != existing.output_schema
            or depends_on != existing.depends_on
        ):
            attempt.result = SubAgentResult.failure(
                f"目标 {goal_id} 的验收约定不可在重试时变更", "GOAL_CONTRACT_CHANGED",
                agent=agent, child_status="invalid_request",
            )
        elif existing is None:
            self.goals[goal_id] = goal
        elif not existing.task_objective or not existing.expected_output:
            self.goals[goal_id] = TaskGoal(
                goal_id, existing.task_objective or objective,
                existing.expected_output or expected, existing.required, existing.output_schema, existing.depends_on,
            )
        if attempt.result is None and any(
            not any(item.goal_id == dependency and item.result is not None and item.result.is_complete
                    for item in self.attempts)
            for dependency in depends_on
        ):
            attempt.result = SubAgentResult.failure(
                "前置目标尚未通过验收，未执行依赖任务。", "DEPENDENCY_UNMET", agent=agent,
            )
        if attempt.result is None and any(
            item.goal_id == goal_id and item.result is not None
            and item.result.error_code == "SIDE_EFFECT_UNCERTAIN" for item in self.attempts
        ):
            attempt.result = SubAgentResult.failure(
                "同目标存在未确认的副作用，禁止盲目重试。", "SIDE_EFFECT_UNCERTAIN", agent=agent,
            )
        return attempt

    def assess(self, *, allow_partial: bool = False) -> TaskAssessment:
        warnings = tuple(
            f"{attempt.agent} [{attempt.goal_id}] "
            f"({attempt.result.error_code or attempt.result.status}): {attempt.result.summary}"
            for attempt in self.attempts
            if attempt.result is not None and attempt.result.status != "success"
        )
        warnings += tuple(
            warning for item in self.attempts if item.result is not None for warning in item.result.warnings
        )
        warnings += tuple(
            f"{item.agent} [{item.goal_id}] 辅助任务仍在运行"
            for item in self.attempts if not item.required and item.result is None
        )
        unmet = []
        pending = False
        clarification = False
        useful = False
        for goal in self.goals.values():
            attempts = [item for item in self.attempts if item.goal_id == goal.goal_id]
            satisfied = any(item.result is not None and item.result.status == "success" for item in attempts)
            if goal.required:
                useful = useful or satisfied or any(
                    item.result is not None and item.result.status == "partial_success" for item in attempts
                )
                pending = pending or any(item.result is None for item in attempts)
                if not satisfied:
                    unmet.append(goal.goal_id)
                    clarification = clarification or bool(
                        attempts and attempts[-1].result is not None
                        and attempts[-1].result.status == "need_clarification"
                    )
        uncertain = self.uncertain_side_effect or any(
            item.result is not None and item.result.error_code == "SIDE_EFFECT_UNCERTAIN"
            for item in self.attempts
        )
        if uncertain:
            return TaskAssessment(None, "waiting", "SIDE_EFFECT_UNCERTAIN", tuple(unmet), warnings)
        if self.missing_info or clarification:
            return TaskAssessment("need_clarification", "waiting", "MISSING_INFORMATION", tuple(unmet), warnings)
        if pending:
            return TaskAssessment(None, "running", "BACKGROUND_PENDING", tuple(unmet), warnings)
        if unmet:
            status = "partial_success" if allow_partial and useful else "failed"
            return TaskAssessment(status, "completed", "REQUIRED_GOAL_UNMET", tuple(unmet), warnings)
        return TaskAssessment("success", warnings=warnings)


@dataclass(frozen=True)
class ToolSpec:
    name: str
    description: str
    parameters: Mapping[str, Any]

    def to_function_declaration(self) -> dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": dict(self.parameters),
            },
        }


CLARIFICATION_SPEC = ToolSpec(
    name="request_clarification",
    description="缺少必要信息时停止执行并向用户请求补充；必须单独调用。",
    parameters={
        "type": "object", "properties": {"missing_info": {"type": "string", "minLength": 1}},
        "required": ["missing_info"], "additionalProperties": False,
    },
)


@dataclass(frozen=True)
class ToolCall:
    id: str
    name: str
    arguments: Mapping[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {"id": self.id, "name": self.name, "arguments": dict(self.arguments)}

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ToolCall:
        return cls(
            id=str(data["id"]),
            name=str(data["name"]),
            arguments=dict(data.get("arguments") or {}),
        )


@dataclass(frozen=True)
class ChatMessage:
    role: Literal["system", "user", "assistant", "tool"]
    content: str
    tool_calls: tuple[ToolCall, ...] = ()
    tool_call_id: str | None = None
    name: str | None = None
    is_error: bool = False
    exit_code: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "role": self.role,
            "content": self.content,
            "tool_calls": [call.to_dict() for call in self.tool_calls],
            "tool_call_id": self.tool_call_id,
            "name": self.name,
            "is_error": self.is_error,
            "exit_code": self.exit_code,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ChatMessage:
        return cls(
            role=data["role"],
            content=str(data.get("content", "")),
            tool_calls=tuple(
                ToolCall.from_dict(call)
                for call in data.get("tool_calls", [])
                if isinstance(call, Mapping)
            ),
            tool_call_id=data.get("tool_call_id"),
            name=data.get("name"),
            is_error=bool(data.get("is_error", False)),
            exit_code=data.get("exit_code"),
        )


DISPATCH_PARAMETERS: Mapping[str, Any] = {
    "type": "object",
    "properties": {
        "task_objective": {
            "type": "string",
            "description": (
                "清晰、无歧义的子任务目标。必须补全代词指代"
                "（例如将“上个月”替换为“2026年10月”）。"
            ),
        },
        "context_summary": {
            "type": "string",
            "description": (
                "完成该任务所需的最小背景信息（如用户ID、已确认的筛选条件），"
                "禁止传入无关闲聊或完整对话历史。"
            ),
        },
        "expected_output": {
            "type": "string",
            "description": "期望返回的结果形态，如“Markdown 汇总表格 + 核心结论”。",
        },
        "goal_id": {
            "type": "string", "minLength": 1,
            "description": "稳定的目标标识；重试或替代方案必须复用，不能变更验收条件。",
        },
        "required": {
            "type": "boolean",
            "description": "是否为必需目标，默认 true；已声明目标的必需性不可变更。",
        },
        "output_schema": {
            "type": "object", "description": "结构化结果必须满足的 Schema 约束。",
        },
        "depends_on": {
            "type": "array", "items": {"type": "string", "minLength": 1},
            "description": "必须先通过验收的目标 ID；依赖任务不得并行启动。",
        },
    },
    "required": ["task_objective", "expected_output"],
    "additionalProperties": False,
}


@dataclass(frozen=True)
class AgentDefinition:
    name: str
    description: str
    system_prompt: str
    tools: tuple[str, ...] = ()
    allowed_agents: tuple[str, ...] | None = None
    model: str | None = None
    context: ContextMode = "fresh"
    acceptance_role: AcceptanceRole = "read-only"
    max_turns: int = 12
    max_subagent_depth: int = 0
    allowed_roles: tuple[str, ...] | None = None
    tags: tuple[str, ...] = ()
    skills: tuple[str, ...] = ()
    requires_mutation_evidence: bool = False
    high_risk: bool = False
    evidence_tier: int = 1

    def dispatch_tool_name(self) -> str:
        return f"dispatch_{self.name}"

    def dispatch_tool_spec(self) -> ToolSpec:
        return ToolSpec(
            name=self.dispatch_tool_name(),
            description=(
                f"{self.description.strip()}\n"
                "【入参要求】task_objective 必须补全代词指代与时间范围；"
                "context_summary 只传最小必要背景；禁止透传完整对话历史。"
            ),
            parameters=DISPATCH_PARAMETERS,
        )


@dataclass(frozen=True)
class Principal:
    user_id: str
    roles: frozenset[str] = frozenset()
    tenant: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "user_id": self.user_id,
            "roles": sorted(self.roles),
            "tenant": self.tenant,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> Principal:
        return cls(
            user_id=str(data["user_id"]),
            roles=frozenset(str(role) for role in data.get("roles", [])),
            tenant=data.get("tenant"),
        )


@dataclass(frozen=True)
class DispatchRequest:
    agent: str
    task_objective: str
    expected_output: str
    context_summary: str = ""
    trace_id: str = ""
    parent_span_id: str | None = None
    depth: int = 0
    model: str | None = None
    context: ContextMode = "fresh"
    timeout_sec: float | None = None
    parent_messages: tuple[ChatMessage, ...] = ()
    output_schema: Mapping[str, Any] | None = None
    goals: tuple[TaskGoal, ...] = ()
    allow_partial: bool = False
    goal_id: str | None = None
    required: bool = True
    constraints: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "agent": self.agent,
            "task_objective": self.task_objective,
            "expected_output": self.expected_output,
            "context_summary": self.context_summary,
            "trace_id": self.trace_id,
            "parent_span_id": self.parent_span_id,
            "depth": self.depth,
            "model": self.model,
            "context": self.context,
            "timeout_sec": self.timeout_sec,
            "parent_messages": [
                message.to_dict() for message in self.parent_messages
            ],
            "output_schema": dict(self.output_schema)
            if self.output_schema is not None
            else None,
            "goals": [goal.to_dict() for goal in self.goals],
            "allow_partial": self.allow_partial,
            "goal_id": self.goal_id,
            "required": self.required,
            "constraints": list(self.constraints),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> DispatchRequest:
        return cls(
            agent=str(data["agent"]),
            task_objective=str(data["task_objective"]),
            expected_output=str(data["expected_output"]),
            context_summary=str(data.get("context_summary", "")),
            trace_id=str(data.get("trace_id", "")),
            parent_span_id=data.get("parent_span_id"),
            depth=int(data.get("depth", 0)),
            model=data.get("model"),
            context=data.get("context", "fresh"),
            timeout_sec=data.get("timeout_sec"),
            parent_messages=tuple(
                ChatMessage.from_dict(message)
                for message in data.get("parent_messages", [])
                if isinstance(message, Mapping)
            ),
            output_schema=data.get("output_schema"),
            goals=tuple(TaskGoal.from_dict(goal) for goal in data.get("goals", ())),
            allow_partial=data.get("allow_partial", False),
            goal_id=data.get("goal_id"),
            required=data.get("required", True),
            constraints=tuple(str(item) for item in data.get("constraints", ())),
        )


@dataclass(frozen=True)
class UserRequest:
    text: str
    session_id: str
    principal: Principal
    chat_history: tuple[ChatMessage, ...] = ()
    goals: tuple[TaskGoal, ...] = ()
    allow_partial: bool = False
    output_schema: Mapping[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "text": self.text,
            "session_id": self.session_id,
            "principal": self.principal.to_dict(),
            "chat_history": [message.to_dict() for message in self.chat_history],
            "goals": [goal.to_dict() for goal in self.goals],
            "allow_partial": self.allow_partial,
            "output_schema": dict(self.output_schema) if self.output_schema is not None else None,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> UserRequest:
        return cls(
            text=str(data["text"]),
            session_id=str(data["session_id"]),
            principal=Principal.from_dict(data["principal"]),
            chat_history=tuple(
                ChatMessage.from_dict(message)
                for message in data.get("chat_history", [])
                if isinstance(message, Mapping)
            ),
            goals=tuple(TaskGoal.from_dict(goal) for goal in data.get("goals", ())),
            allow_partial=data.get("allow_partial", False),
            output_schema=data.get("output_schema"),
        )
