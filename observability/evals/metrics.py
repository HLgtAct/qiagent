"""确定性工程指标：从 SpanRecord 按 trace 聚合，不需要 LLM 参与。

口径说明：
* 步数 = 单条 trace 内 llm Span 数量
* 工具准确率 = status==OK 的 tool Span / 全部 tool Span
* TTFT = 最早的 gen_ai.first_token 事件时间 - Root Span start_time
* P95 用 nearest-rank：排序后取第 ceil(0.95*n) 个（1-based）
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

from tracing.models import SpanRecord, group_by_parent


@dataclass(frozen=True)
class TraceMetrics:
    trace_id: str
    steps: int
    tool_total: int
    tool_ok: int
    tokens: int
    ttft_ms: float | None
    e2e_ms: float | None
    circuit_breaker: str


def group_traces(spans: list[SpanRecord]) -> list[list[SpanRecord]]:
    grouped: dict[str, list[SpanRecord]] = {}
    for span in spans:
        grouped.setdefault(span.trace_id, []).append(span)
    return list(grouped.values())


def measure_trace(spans: list[SpanRecord]) -> TraceMetrics:
    root = group_by_parent(spans)[None][0]
    llms = [s for s in spans if s.span_type == "llm"]
    tools = [s for s in spans if s.span_type == "tool"]
    first_token_times = [
        event.timestamp
        for span in llms
        for event in span.events
        if event.name == "gen_ai.first_token"
    ]
    ttft = (
        (min(first_token_times) - root.start_time) * 1000
        if first_token_times
        else None
    )
    return TraceMetrics(
        trace_id=root.trace_id,
        steps=len(llms),
        tool_total=len(tools),
        tool_ok=sum(1 for s in tools if s.status == "OK"),
        tokens=sum(
            s.attributes.get("gen_ai.usage.input_tokens", 0)
            + s.attributes.get("gen_ai.usage.output_tokens", 0)
            for s in llms
        ),
        ttft_ms=ttft,
        e2e_ms=root.duration_ms,
        circuit_breaker=root.attributes.get("qiagent.circuit_breaker", ""),
    )


def percentile(values: list[float], p: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    rank = max(1, math.ceil(p * len(ordered)))
    return ordered[rank - 1]


def aggregate(traces: list[list[SpanRecord]]) -> dict[str, Any]:
    measured = [measure_trace(spans) for spans in traces]
    n = len(measured)
    if n == 0:
        return {"trace_count": 0}
    tool_total = sum(m.tool_total for m in measured)
    tool_ok = sum(m.tool_ok for m in measured)
    return {
        "trace_count": n,
        "avg_steps": sum(m.steps for m in measured) / n,
        "tool_accuracy": tool_ok / tool_total if tool_total else None,
        "circuit_breaker_rate": sum(1 for m in measured if m.circuit_breaker) / n,
        "ttft_p95_ms": percentile(
            [m.ttft_ms for m in measured if m.ttft_ms is not None], 0.95
        ),
        "e2e_p95_ms": percentile(
            [m.e2e_ms for m in measured if m.e2e_ms is not None], 0.95
        ),
        "avg_tokens": sum(m.tokens for m in measured) / n,
    }