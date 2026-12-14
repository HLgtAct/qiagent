"""评测闭环：离线回归门禁 + 线上监控告警 + 失败用例脱敏回流。

离线门禁只承认两类证据：同标尺（BenchmarkManifest 指纹一致）下的配对检验，
以及通过 Golden Set 准入的判官；门禁只在有显著回退时拦截，默认允许
"证据不足"通过，require_improvement=True 时要求显著提升才放行。
线上监控按滑动窗口统计并告警，失败 trace 经归因与脱敏后进入回归用例队列。
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Sequence

from tracing.models import SpanRecord, group_by_parent

from .attribution import Attribution, attribute_trace, extract_case
from .cases import EvalCase, dump_cases, load_cases
from .judge import JudgeReliabilityReport
from .manifest import BenchmarkManifest, assert_comparable
from .metrics import percentile
from .stats import PairedBinaryResult, paired_binary_comparison


@dataclass(frozen=True)
class RegressionDecision:
    passed: bool
    reasons: tuple[str, ...]
    comparison: PairedBinaryResult | None = None


def regression_gate(
    baseline_outcomes: Mapping[str, bool],
    candidate_outcomes: Mapping[str, bool],
    *,
    judge_report: JudgeReliabilityReport | None = None,
    baseline_benchmark: BenchmarkManifest | None = None,
    candidate_benchmark: BenchmarkManifest | None = None,
    confidence: float = 0.95,
    alpha: float | None = None,
    require_improvement: bool = False,
) -> RegressionDecision:
    """离线回归门禁：用例对齐 + 标尺对齐 + 判官准入 + 配对显著性。"""
    reasons: list[str] = []
    if set(baseline_outcomes) != set(candidate_outcomes):
        diff = sorted(set(baseline_outcomes) ^ set(candidate_outcomes))
        return RegressionDecision(False, (f"用例集合不一致: {diff}",), None)
    if not baseline_outcomes:
        return RegressionDecision(False, ("用例集合为空",), None)

    if (baseline_benchmark is None) != (candidate_benchmark is None):
        reasons.append("BenchmarkManifest 必须成对提供")
    elif baseline_benchmark is not None and candidate_benchmark is not None:
        try:
            assert_comparable(baseline_benchmark, candidate_benchmark)
        except ValueError as exc:
            reasons.append(str(exc))

    if judge_report is not None and not judge_report.passed:
        reasons.append(
            "判官可靠性未达标: "
            f"kappa={judge_report.kappa:.4f} < {judge_report.threshold:.2f}"
        )

    keys = sorted(baseline_outcomes)
    comparison = paired_binary_comparison(
        [baseline_outcomes[key] for key in keys],
        [candidate_outcomes[key] for key in keys],
        confidence=confidence,
        alpha=alpha,
    )
    if comparison.verdict == "baseline_better":
        reasons.append(
            "候选显著回退: "
            f"delta={comparison.delta:.4f}, p={comparison.p_value:.4f}, "
            f"CI=[{comparison.ci_low:.4f}, {comparison.ci_high:.4f}]"
        )
    elif require_improvement and comparison.verdict != "candidate_better":
        reasons.append(
            "未达到显著提升: "
            f"delta={comparison.delta:.4f}, p={comparison.p_value:.4f}"
        )

    return RegressionDecision(
        passed=not reasons,
        reasons=tuple(reasons),
        comparison=comparison,
    )


@dataclass(frozen=True)
class OnlineThresholds:
    max_error_rate: float = 0.05
    max_circuit_breaker_rate: float = 0.02
    max_negative_feedback_rate: float = 0.10
    max_p95_latency_ms: float | None = None


@dataclass(frozen=True)
class OnlineSample:
    trace_id: str
    success: bool
    tool_error: bool = False
    circuit_breaker: bool = False
    negative_feedback: bool = False
    latency_ms: float | None = None


@dataclass(frozen=True)
class OnlineSnapshot:
    total: int
    success_rate: float
    error_rate: float
    circuit_breaker_rate: float
    negative_feedback_rate: float
    p95_latency_ms: float | None
    alerts: tuple[str, ...]


class OnlineMonitor:
    """滑动窗口线上监控，超过阈值即返回可读告警。"""

    def __init__(
        self,
        *,
        window_size: int = 200,
        thresholds: OnlineThresholds | None = None,
    ) -> None:
        if window_size <= 0:
            raise ValueError("window_size 必须大于 0")
        self._window: deque[OnlineSample] = deque(maxlen=window_size)
        self._thresholds = thresholds or OnlineThresholds()

    def observe(self, sample: OnlineSample) -> OnlineSnapshot:
        self._window.append(sample)
        return self.snapshot()

    def snapshot(self) -> OnlineSnapshot:
        samples = list(self._window)
        total = len(samples)
        if total == 0:
            return OnlineSnapshot(0, 0.0, 0.0, 0.0, 0.0, None, ())
        success_rate = sum(1 for s in samples if s.success) / total
        error_rate = 1.0 - success_rate
        breaker_rate = sum(1 for s in samples if s.circuit_breaker) / total
        feedback_rate = sum(1 for s in samples if s.negative_feedback) / total
        latencies = [s.latency_ms for s in samples if s.latency_ms is not None]
        p95 = percentile(latencies, 0.95)

        thresholds = self._thresholds
        alerts: list[str] = []
        if error_rate > thresholds.max_error_rate:
            alerts.append(
                f"错误率 {error_rate:.3f} 超过阈值 {thresholds.max_error_rate:.3f}"
            )
        if breaker_rate > thresholds.max_circuit_breaker_rate:
            alerts.append(
                f"熔断率 {breaker_rate:.3f} 超过阈值 "
                f"{thresholds.max_circuit_breaker_rate:.3f}"
            )
        if feedback_rate > thresholds.max_negative_feedback_rate:
            alerts.append(
                f"负反馈率 {feedback_rate:.3f} 超过阈值 "
                f"{thresholds.max_negative_feedback_rate:.3f}"
            )
        if (
            thresholds.max_p95_latency_ms is not None
            and p95 is not None
            and p95 > thresholds.max_p95_latency_ms
        ):
            alerts.append(
                f"P95 延迟 {p95:.2f}ms 超过阈值 "
                f"{thresholds.max_p95_latency_ms:.2f}ms"
            )
        return OnlineSnapshot(
            total=total,
            success_rate=success_rate,
            error_rate=error_rate,
            circuit_breaker_rate=breaker_rate,
            negative_feedback_rate=feedback_rate,
            p95_latency_ms=p95,
            alerts=tuple(alerts),
        )


@dataclass(frozen=True)
class RefluxItem:
    attribution: Attribution
    case: EvalCase


def collect_reflux_cases(
    traces: Sequence[Sequence[SpanRecord]],
    *,
    failed_trace_ids: set[str] | None = None,
    existing_source_trace_ids: set[str] | None = None,
) -> list[RefluxItem]:
    """从失败 trace 归因并脱敏提取回归用例，按 source_trace_id 去重。

    failed_trace_ids 为 None 时只收集能由工具/检索/熔断证据定位的失败；
    显式传入时把这些 trace 视为判负，落入主 Agent 推理/幻觉兜底归因。
    """
    known = set(existing_source_trace_ids or ())
    items: list[RefluxItem] = []
    for spans in traces:
        if not spans:
            continue
        root = group_by_parent(spans)[None][0]
        trace_id = root.trace_id
        if failed_trace_ids is not None and trace_id not in failed_trace_ids:
            continue
        if trace_id in known:
            continue
        attribution = attribute_trace(
            spans,
            judge_lost=failed_trace_ids is not None and trace_id in failed_trace_ids,
        )
        if attribution is None:
            continue
        items.append(RefluxItem(attribution=attribution, case=extract_case(spans)))
        known.add(trace_id)
    return items


def append_reflux_cases(
    path: str | Path, items: Sequence[RefluxItem]
) -> list[EvalCase]:
    """把回流用例追加进 JSONL 队列，跳过已存在的 source_trace_id。"""
    target = Path(path)
    existing = load_cases(target) if target.exists() else []
    known = {
        case.source_trace_id
        for case in existing
        if case.source_trace_id is not None
    }
    added: list[EvalCase] = []
    for item in items:
        source = item.case.source_trace_id
        if source is not None and source in known:
            continue
        existing.append(item.case)
        added.append(item.case)
        if source is not None:
            known.add(source)
    if added:
        dump_cases(target, existing)
    return added
