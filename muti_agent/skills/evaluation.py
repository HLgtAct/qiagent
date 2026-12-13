"""Gold-set comparison: adopt a skill flow only when it measurably wins."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass


@dataclass(frozen=True)
class GoldCase:
    case_id: str
    task: str
    expected: str


@dataclass(frozen=True)
class CaseOutcome:
    case_id: str
    success: bool
    steps: int = 0
    tokens: int = 0


@dataclass(frozen=True)
class StrategyMetrics:
    label: str
    cases: int
    success_rate: float
    avg_steps: float
    avg_tokens: float


@dataclass(frozen=True)
class StrategyComparison:
    free: StrategyMetrics
    guided: StrategyMetrics
    adopt: bool
    reason: str


def summarize(label: str, outcomes: Sequence[CaseOutcome]) -> StrategyMetrics:
    if not outcomes:
        raise ValueError("outcomes must not be empty")
    cases = len(outcomes)
    return StrategyMetrics(
        label=label,
        cases=cases,
        success_rate=sum(1 for item in outcomes if item.success) / cases,
        avg_steps=sum(item.steps for item in outcomes) / cases,
        avg_tokens=sum(item.tokens for item in outcomes) / cases,
    )


def compare_strategies(
    free: Sequence[CaseOutcome],
    guided: Sequence[CaseOutcome],
    *,
    min_success_gain: float = 0.05,
    max_cost_ratio: float = 1.2,
) -> StrategyComparison:
    free_ids = {item.case_id for item in free}
    guided_ids = {item.case_id for item in guided}
    if free_ids != guided_ids:
        raise ValueError("both strategies must cover the same case ids")
    free_metrics = summarize("free", free)
    guided_metrics = summarize("guided", guided)

    gain = guided_metrics.success_rate - free_metrics.success_rate
    if gain >= min_success_gain:
        return StrategyComparison(
            free_metrics,
            guided_metrics,
            True,
            f"success rate +{gain:.1%}",
        )

    if abs(gain) < min_success_gain:
        cheaper = (
            guided_metrics.avg_tokens <= free_metrics.avg_tokens * max_cost_ratio
            and guided_metrics.avg_steps < free_metrics.avg_steps
        )
        if cheaper:
            return StrategyComparison(
                free_metrics,
                guided_metrics,
                True,
                "same success rate with fewer steps",
            )

    return StrategyComparison(
        free_metrics,
        guided_metrics,
        False,
        "no measurable gain; keep free tool selection",
    )
