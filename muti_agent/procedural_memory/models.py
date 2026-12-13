"""Procedural memory data model: playbooks, not raw trajectories.

A playbook is the cleaned, parameterised skeleton of a successful tool
sequence. It carries its preconditions, verification evidence and usage stats
so retrieval can decide whether it still applies.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class ToolCallRecord:
    name: str
    arguments: Mapping[str, Any] = field(default_factory=dict)
    is_error: bool = False


@dataclass(frozen=True)
class RunTrace:
    """A finished run. Only successful traces with evidence become playbooks."""

    task: str
    tool_calls: tuple[ToolCallRecord, ...] = ()
    success: bool = False
    evidence: str = ""
    trace_id: str = ""
    tenant: str | None = None
    role: str | None = None
    tool_versions: Mapping[str, str] = field(default_factory=dict)
    created_at: float = 0.0


@dataclass(frozen=True)
class PlaybookStep:
    tool: str
    arguments: Mapping[str, Any] = field(default_factory=dict)
    verify: str = ""


@dataclass(frozen=True)
class PlaybookStats:
    success_count: int = 0
    failure_count: int = 0
    last_used_at: float = 0.0

    @property
    def uses(self) -> int:
        return self.success_count + self.failure_count

    @property
    def success_rate(self) -> float:
        # Laplace smoothing: a fresh playbook is neutral, not "perfect".
        return (self.success_count + 1) / (self.uses + 2)

    def with_outcome(self, *, success: bool, now: float) -> "PlaybookStats":
        return PlaybookStats(
            success_count=self.success_count + (1 if success else 0),
            failure_count=self.failure_count + (0 if success else 1),
            last_used_at=now,
        )


@dataclass(frozen=True)
class Playbook:
    playbook_id: str
    signature: str
    title: str
    description: str
    steps: tuple[PlaybookStep, ...]
    preconditions: tuple[str, ...]
    verification: str
    tool_versions: Mapping[str, str]
    tenant: str | None
    role: str | None
    created_at: float
    embedding: tuple[float, ...]
    stats: PlaybookStats = field(default_factory=PlaybookStats)

    def required_tools(self) -> frozenset[str]:
        return frozenset(step.tool for step in self.steps)


@dataclass(frozen=True)
class PlaybookHint:
    playbook_id: str
    title: str
    description: str
    steps: tuple[PlaybookStep, ...]
    success_rate: float
    uses: int
    score: float

    def render(self) -> str:
        lines = [f"- {self.title}（成功率 {self.success_rate:.0%}，使用 {self.uses} 次）"]
        lines.extend(f"  {index}. {step.tool}" for index, step in enumerate(self.steps, 1))
        return "\n".join(lines)
