"""W3C Trace Context 跨服务透传。

ContextVar 无法跨网络边界：调用方把 trace_id/span_id 拼进 HTTP 头
traceparent: 00-{32位trace_id}-{16位span_id}-01；被调方解析后初始化
本地 ContextVar，再开 kind="SERVER" 的 Span，挂到同一棵 Trace 树下。
"""

from __future__ import annotations

import re
from contextlib import contextmanager
from typing import Iterator, MutableMapping

from .context import _span_id_ctx, _trace_id_ctx, current_span_id, current_trace_id

_TRACEPARENT = re.compile(r"^00-([0-9a-f]{32})-([0-9a-f]{16})-[0-9a-f]{2}$")


def inject(headers: MutableMapping[str, str]) -> MutableMapping[str, str]:
    trace_id = current_trace_id()
    span_id = current_span_id()
    if trace_id is not None and span_id is not None:
        candidate = f"00-{trace_id}-{span_id}-01"
        if _TRACEPARENT.match(candidate):
            headers["traceparent"] = candidate
    return headers


@contextmanager
def server_context(headers: MutableMapping[str, str]) -> Iterator[str | None]:
    """被调方入口：解析 traceparent 并压入本地上下文，yield 上游 trace_id。

    头缺失或格式非法时不设置上下文，后续 trace_span 会另起新 Trace。
    """
    raw = headers.get("traceparent", "")
    matched = _TRACEPARENT.match(raw)
    if matched is None:
        yield None
        return

    trace_id, upstream_span_id = matched.group(1), matched.group(2)
    trace_token = _trace_id_ctx.set(trace_id)
    span_token = _span_id_ctx.set(upstream_span_id)
    try:
        yield trace_id
    finally:
        _span_id_ctx.reset(span_token)
        _trace_id_ctx.reset(trace_token)