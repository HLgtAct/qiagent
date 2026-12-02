"""QiAgent 全链路执行轨迹记录（Tracing）。

模块地图：

* ``models``      -- SpanEvent / SpanRecord（Pydantic），按 parent_span_id 建树
* ``context``     -- contextvars 埋点，trace_span 异步上下文管理器
* ``exporter``    -- 异步攒批导出 + 背压丢弃，Memory / JSONL 两种 Sink
* ``sanitize``    -- 落盘前正则脱敏（API Key / Token / 手机号 / 身份证）
* ``truncate``    -- 大字段截断 + 外置引用（ref://bb/{session_id}/{key}）
* ``propagation`` -- W3C traceparent 跨服务注入 / 解析
* ``demo``        -- 可运行走查：``python -m tracing.demo``

依赖：pydantic（项目 .venv 内安装），其余为标准库。
"""

from .context import (
    current_span_id,
    current_trace_id,
    init_trace_context,
    new_trace_id,
    trace_span,
)
from .exporter import (
    JsonlSpanSink,
    MemorySpanSink,
    SpanExporter,
    SpanSink,
    get_default_exporter,
    set_default_exporter,
)
from .models import SpanEvent, SpanRecord, group_by_parent
from .propagation import inject, server_context
from .sanitize import mask_text, sanitize_span
from .truncate import ExternalStore, InMemoryExternalStore, truncate_span

__all__ = [
    "ExternalStore",
    "InMemoryExternalStore",
    "JsonlSpanSink",
    "MemorySpanSink",
    "SpanEvent",
    "SpanExporter",
    "SpanRecord",
    "SpanSink",
    "current_span_id",
    "current_trace_id",
    "get_default_exporter",
    "group_by_parent",
    "init_trace_context",
    "inject",
    "mask_text",
    "new_trace_id",
    "sanitize_span",
    "server_context",
    "set_default_exporter",
    "trace_span",
    "truncate_span",
]