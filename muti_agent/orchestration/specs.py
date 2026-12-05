"""Declarative workflow contracts.

A workflow is data: keyed child specs, a parallel batch, or sequential lanes.
The engine owns execution; presets compose these primitives for common loops.
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

from ..core.models import SubAgentResult, Usage

_KEY_PATTERN = re.compile(r"^[a-z][a-z0-9_.-]{0,63}$")
_LANE_KEY_PATTERN = re.compile(r"^[a-z][a-z0-9_-]{0,31}$")

DEFAULT_EXPECTED_OUTPUT = (
    "返回简洁、可验证的结论：关键证据（文件路径与行号或来源链接）、"
    "置信度、缺口，以及建议的下一步。不要修改文件。"
)


class WorkflowValidationError(ValueError):
    """The plan is invalid before any child could be launched."""


class WorkflowLimitError(WorkflowValidationError):
    """The plan exceeds a hard orchestration bound."""


def _require_text(value: Any, label: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise WorkflowValidationError(f"{label} must be a non-empty string")
    return value.strip()


@dataclass(frozen=True)
class ChildSpec:
    key: str
    agent: str
    task: str
    expected_output: str = DEFAULT_EXPECTED_OUTPUT
    context_summary: str = ""
    model: str | None = None
    output_schema: Mapping[str, Any] | None = None
    use_previous: bool = False
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def validate(self) -> None:
        if not isinstance(self.key, str) or not _KEY_PATTERN.match(self.key):
            raise WorkflowValidationError(
                "child key must match [a-z][a-z0-9_.-]{0,63}: "
                f"{self.key!r}"
            )
        _require_text(self.agent, f"child {self.key!r} agent")
        _require_text(self.task, f"child {self.key!r} task")
        _require_text(self.expected_output, f"child {self.key!r} expected_output")
        if self.model is not None and not self.model.strip():
            raise WorkflowValidationError(
                f"child {self.key!r} model must be non-empty or None"
            )
        if self.output_schema is not None and not isinstance(
            self.output_schema, Mapping
        ):
            raise WorkflowValidationError(
                f"child {self.key!r} output_schema must be a mapping"
            )

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ChildSpec:
        if not isinstance(data, Mapping):
            raise WorkflowValidationError("child spec must be a mapping")
        return cls(
            key=str(data.get("key", "")),
            agent=str(data.get("agent", "")),
            task=str(data.get("task", "")),
            expected_output=str(
                data.get("expected_output", data.get("expectedOutput", DEFAULT_EXPECTED_OUTPUT))
            ),
            context_summary=str(
                data.get("context_summary", data.get("contextSummary", ""))
            ),
            model=data.get("model"),
            output_schema=data.get("output_schema", data.get("outputSchema")),
            use_previous=bool(
                data.get("use_previous", data.get("usePrevious", False))
            ),
            metadata=dict(data.get("metadata") or {}),
        )


@dataclass(frozen=True)
class LaneSpec:
    key: str
    stages: tuple[ChildSpec, ...]

    def validate(self) -> None:
        if not isinstance(self.key, str) or not _LANE_KEY_PATTERN.match(self.key):
            raise WorkflowValidationError(
                "lane key must match [a-z][a-z0-9_-]{0,31}: "
                f"{self.key!r}"
            )
        if not self.stages:
            raise WorkflowValidationError(f"lane {self.key!r} needs stages")
        seen: set[str] = set()
        for stage in self.stages:
            stage.validate()
            if stage.key in seen:
                raise WorkflowValidationError(
                    f"lane {self.key!r} has duplicate stage key {stage.key!r}"
                )
            seen.add(stage.key)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> LaneSpec:
        if not isinstance(data, Mapping):
            raise WorkflowValidationError("lane spec must be a mapping")
        stages = data.get("stages")
        if not isinstance(stages, Sequence) or isinstance(stages, (str, bytes)):
            raise WorkflowValidationError("lane stages must be a list")
        return cls(
            key=str(data.get("key", "")),
            stages=tuple(ChildSpec.from_dict(item) for item in stages),
        )


@dataclass(frozen=True)
class RunStep:
    child: ChildSpec


@dataclass(frozen=True)
class AllStep:
    children: tuple[ChildSpec, ...]


@dataclass(frozen=True)
class LanesStep:
    lanes: tuple[LaneSpec, ...]


WorkflowStep = RunStep | AllStep | LanesStep


@dataclass(frozen=True)
class WorkflowPlan:
    name: str
    steps: tuple[WorkflowStep, ...]
    task: str = ""

    def validate(self) -> None:
        _require_text(self.name, "workflow name")
        if not self.steps:
            raise WorkflowValidationError("workflow needs at least one step")
        for step in self.steps:
            if isinstance(step, RunStep):
                step.child.validate()
            elif isinstance(step, AllStep):
                if not step.children:
                    raise WorkflowValidationError("all step needs children")
                for child in step.children:
                    child.validate()
            elif isinstance(step, LanesStep):
                if not step.lanes:
                    raise WorkflowValidationError("lanes step needs lanes")
                for lane in step.lanes:
                    lane.validate()
            else:
                raise WorkflowValidationError(
                    f"unknown workflow step: {type(step).__name__}"
                )

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> WorkflowPlan:
        if not isinstance(data, Mapping):
            raise WorkflowValidationError("workflow plan must be a mapping")
        raw_steps = data.get("steps")
        if not isinstance(raw_steps, Sequence) or isinstance(
            raw_steps, (str, bytes)
        ):
            raise WorkflowValidationError("workflow steps must be a list")
        steps: list[WorkflowStep] = []
        for raw in raw_steps:
            if not isinstance(raw, Mapping):
                raise WorkflowValidationError("workflow step must be a mapping")
            kind = str(raw.get("type", "")).lower()
            if kind == "run":
                steps.append(RunStep(ChildSpec.from_dict(raw.get("child") or {})))
            elif kind == "all":
                children = raw.get("children")
                if not isinstance(children, Sequence) or isinstance(
                    children, (str, bytes)
                ):
                    raise WorkflowValidationError("all.children must be a list")
                steps.append(
                    AllStep(tuple(ChildSpec.from_dict(item) for item in children))
                )
            elif kind == "lanes":
                lanes = raw.get("lanes")
                if not isinstance(lanes, Sequence) or isinstance(
                    lanes, (str, bytes)
                ):
                    raise WorkflowValidationError("lanes.lanes must be a list")
                steps.append(
                    LanesStep(tuple(LaneSpec.from_dict(item) for item in lanes))
                )
            else:
                raise WorkflowValidationError(
                    f"unknown workflow step type {kind!r}; use run/all/lanes"
                )
        return cls(
            name=str(data.get("name", "")),
            steps=tuple(steps),
            task=str(data.get("task", "")),
        )


@dataclass
class ChildOutcome:
    key: str
    agent: str
    status: str
    result: SubAgentResult | None = None
    lane: str | None = None
    started_at: float = 0.0
    duration_ms: int = 0

    @property
    def ok(self) -> bool:
        return self.result is not None and self.result.is_success

    @property
    def skipped(self) -> bool:
        return self.status == "skipped"

    @property
    def summary(self) -> str:
        return self.result.summary if self.result is not None else ""

    @property
    def error_code(self) -> str | None:
        if self.result is None:
            return "SKIPPED" if self.skipped else None
        return self.result.error_code

    @property
    def structured(self) -> Mapping[str, Any] | None:
        if self.result is None:
            return None
        return self.result.structured_output

    @property
    def verdict(self) -> str | None:
        data = self.structured
        if not isinstance(data, Mapping):
            return None
        value = data.get("verdict")
        return value.strip().upper() if isinstance(value, str) else None

    @property
    def output_text(self) -> str:
        if self.result is None:
            return ""
        if self.result.structured_output is not None:
            return json.dumps(
                dict(self.result.structured_output), ensure_ascii=False
            )
        return self.result.summary

    def to_dict(self) -> dict[str, Any]:
        return {
            "key": self.key,
            "agent": self.agent,
            "status": self.status,
            "lane": self.lane,
            "ok": self.ok,
            "error_code": self.error_code,
            "summary": self.summary,
            "structured": dict(self.structured) if self.structured else None,
            "duration_ms": self.duration_ms,
            "result": self.result.to_dict() if self.result else None,
        }


@dataclass
class LaneResult:
    key: str
    status: Literal["completed", "failed", "blocked"]
    stages: tuple[ChildOutcome, ...]
    failed_stage: str | None = None

    @property
    def ok(self) -> bool:
        return self.status == "completed"

    def stage(self, key: str) -> ChildOutcome | None:
        for stage in self.stages:
            if stage.key == key or stage.key.endswith(f".{key}"):
                return stage
        return None

    def to_dict(self) -> dict[str, Any]:
        return {
            "key": self.key,
            "status": self.status,
            "ok": self.ok,
            "failed_stage": self.failed_stage,
            "stages": [stage.to_dict() for stage in self.stages],
        }


@dataclass
class WorkflowResult:
    name: str
    trace_id: str
    ok: bool
    children: tuple[ChildOutcome, ...] = ()
    lanes: tuple[LaneResult, ...] = ()
    value: Any = None
    error: str | None = None
    failure_kind: str | None = None
    terminal: str = "complete"
    usage: Usage = field(default_factory=Usage)

    def child(self, key: str) -> ChildOutcome | None:
        for outcome in self.children:
            if outcome.key == key:
                return outcome
        return None

    def lane(self, key: str) -> LaneResult | None:
        for lane in self.lanes:
            if lane.key == key:
                return lane
        return None

    @property
    def failures(self) -> tuple[ChildOutcome, ...]:
        return tuple(
            child
            for child in self.children
            if not child.ok and not child.skipped
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "trace_id": self.trace_id,
            "ok": self.ok,
            "terminal": self.terminal,
            "failure_kind": self.failure_kind,
            "error": self.error,
            "usage": self.usage.to_dict(),
            "children": [child.to_dict() for child in self.children],
            "lanes": [lane.to_dict() for lane in self.lanes],
        }
