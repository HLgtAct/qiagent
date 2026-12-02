"""Span 数据模型：Trace -> Span 树的最小工作单元。

字段对齐 OpenTelemetry 规范与 GenAI 语义约定：
trace_id 整条链路共享（等于 run_id），span_id 节点唯一，
parent_span_id 指向父节点，落盘后据此重构调用树。
"""

from __future__ import annotations

import time
from typing import Any, Literal

from pydantic import BaseModel, Field

SpanType = Literal["agent", "llm", "tool", "retrieval", "judge"]
SpanKind = Literal["INTERNAL", "CLIENT", "SERVER"]
SpanStatus = Literal["OK", "ERROR", "TIMEOUT", "CANCELLED"]


class SpanEvent(BaseModel):
    name: str
    timestamp: float
    attributes: dict[str, Any] = Field(default_factory=dict)


class SpanRecord(BaseModel):
    trace_id: str
    span_id: str
    parent_span_id: str | None = None
    span_type: SpanType
    name: str
    kind: SpanKind = "INTERNAL"

    start_time: float
    end_time: float | None = None
    status: SpanStatus = "OK"
    error_message: str | None = None

    attributes: dict[str, Any] = Field(default_factory=dict)
    events: list[SpanEvent] = Field(default_factory=list)

    def set_attribute(self, key: str, value: Any) -> None:
        self.attributes[key] = value

    def add_event(self, name: str, **attributes: Any) -> None:
        self.events.append(
            SpanEvent(name=name, timestamp=time.time(), attributes=attributes)
        )

    @property
    def duration_ms(self) -> float | None:
        if self.end_time is None:
            return None
        return round((self.end_time - self.start_time) * 1000, 2)


def group_by_parent(spans: list[SpanRecord]) -> dict[str | None, list[SpanRecord]]:
    """按 parent_span_id 分组，None 键下是 Root Span，用于重构调用树。"""
    tree: dict[str | None, list[SpanRecord]] = {}
    for span in sorted(spans, key=lambda s: s.start_time):
        tree.setdefault(span.parent_span_id, []).append(span)
    return tree