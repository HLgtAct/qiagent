"""Deterministic limits, budgets, and authority policy.

Core semantic decisions stay with the LLM; everything in this module is enforced
by code so a prompt cannot widen its own permissions.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from .models import AuthorityDecision, ContextMode

if TYPE_CHECKING:
    from .tool_access import ToolAccessPolicy


@dataclass(frozen=True)
class Limits:
    max_depth: int = 2
    max_handoffs: int = 5
    max_retries: int = 2
    max_parallel_dispatches_per_turn: int = 4
    global_concurrency_limit: int = 8
    child_timeout_sec: float = 30.0
    orchestrator_timeout_sec: float = 600.0
    main_agent_max_turns: int = 8


@dataclass(frozen=True)
class ToolBudget:
    soft: int | None = None
    hard: int = 20
    block_after_hard: tuple[str, ...] = ("*",)


@dataclass(frozen=True)
class BudgetLimit:
    soft: float | None = None
    hard: float = 0.0


@dataclass(frozen=True)
class UsageBudget:
    tokens: BudgetLimit | None = None
    cost_usd: BudgetLimit | None = None


AUTHORITY_ACTIONS: tuple[str, ...] = (
    "discard_worktree",
    "destructive_cleanup",
    "spawn_budget_grant",
    "schedule_create",
    "stop_run",
    "steer_run",
    "inspector_open",
    "project_open",
    "execute_mutation",
    "external_send",
    "financial_transfer",
)

DEFAULT_AUTHORITY: Mapping[str, AuthorityDecision] = {
    "discard_worktree": "confirm",
    "destructive_cleanup": "confirm",
    "spawn_budget_grant": "confirm",
    "schedule_create": "auto",
    "stop_run": "auto",
    "steer_run": "auto",
    "inspector_open": "auto",
    "project_open": "confirm",
    "execute_mutation": "confirm",
    "external_send": "confirm",
    "financial_transfer": "confirm",
}


@dataclass(frozen=True)
class AuthorityPolicy:
    decisions: Mapping[str, AuthorityDecision] = field(
        default_factory=lambda: dict(DEFAULT_AUTHORITY)
    )

    def resolve(self, action: str) -> AuthorityDecision:
        # Unknown actions fail closed instead of silently becoming "auto".
        return self.decisions.get(action, "confirm")

    def validate(self) -> None:
        unknown = sorted(set(self.decisions) - set(AUTHORITY_ACTIONS))
        if unknown:
            raise ValueError(f"unknown authority actions: {', '.join(unknown)}")
        for action, decision in self.decisions.items():
            if decision not in ("auto", "confirm", "forbid"):
                raise ValueError(
                    f"authority decision for {action!r} must be auto/confirm/forbid"
                )


@dataclass(frozen=True)
class RuntimeConfig:
    limits: Limits = field(default_factory=Limits)
    authority: AuthorityPolicy = field(default_factory=AuthorityPolicy)
    tool_budget: ToolBudget = field(default_factory=ToolBudget)
    tool_access: "ToolAccessPolicy | None" = None
    tool_output_max_chars: int = 8000
    validate_tool_arguments: bool = True
    usage_budget: UsageBudget | None = None
    tool_rag_top_k: int = 4
    direct_agent_limit: int = 10
    artifact_inline_threshold_chars: int = 8000
    artifact_preview_rows: int = 5
    default_context: ContextMode = "fresh"
    async_by_default: bool = True
    tool_timeout_sec: float = 300.0
    approval_timeout_sec: float = 600.0
    retry_backoff_sec: float = 0.5

    def validate(self) -> None:
        if self.limits.max_depth < 0:
            raise ValueError("limits.max_depth must be >= 0")
        if self.limits.max_handoffs < 1:
            raise ValueError("limits.max_handoffs must be >= 1")
        if self.limits.max_parallel_dispatches_per_turn < 1:
            raise ValueError("limits.max_parallel_dispatches_per_turn must be >= 1")
        if self.limits.global_concurrency_limit < 1:
            raise ValueError("limits.global_concurrency_limit must be >= 1")
        if self.limits.main_agent_max_turns < 1:
            raise ValueError("limits.main_agent_max_turns must be >= 1")
        if self.direct_agent_limit < 1:
            raise ValueError("direct_agent_limit must be >= 1")
        if self.tool_rag_top_k < 1:
            raise ValueError("tool_rag_top_k must be >= 1")
        if self.tool_budget.hard < 1:
            raise ValueError("tool_budget.hard must be >= 1")
        if self.tool_output_max_chars < 1:
            raise ValueError("tool_output_max_chars must be >= 1")
        if self.tool_access is not None:
            self.tool_access.validate()
        if (
            self.tool_budget.soft is not None
            and self.tool_budget.soft > self.tool_budget.hard
        ):
            raise ValueError("tool_budget.soft must be <= tool_budget.hard")
        if self.usage_budget is not None:
            for label, limit in (
                ("tokens", self.usage_budget.tokens),
                ("cost_usd", self.usage_budget.cost_usd),
            ):
                if limit is None:
                    continue
                if limit.hard <= 0:
                    raise ValueError(f"usage_budget.{label}.hard must be > 0")
                if limit.soft is not None and limit.soft > limit.hard:
                    raise ValueError(
                        f"usage_budget.{label}.soft must be <= hard"
                    )
        self.authority.validate()
