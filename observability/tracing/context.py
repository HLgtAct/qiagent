"""基于 contextvars 的无侵入埋点。

asyncio 单线程事件循环里，threading.local 会串台；ContextVar 为每个
Task 维护独立上下文：横向隔离不同请求，向下继承——create_task/gather
调度子协程时自动浅拷贝父上下文，子协程天然拿到同一个 trace_id 和
parent_span_id，业务函数无需层层传参。
"""

from __future__ import annotations

import asyncio
import contextvars
import time
import uuid
from contextlib import asynccontextmanager
from typing import AsyncIterator

from .exporter import get_default_exporter
from .models import SpanKind, SpanRecord, SpanType

_trace_id_ctx: contextvars.ContextVar[str | None] = contextvars.ContextVar(
    "trace_id", default=None
)
_span_id_ctx: contextvars.ContextVar[str | None] = contextvars.ContextVar(
    "span_id", default=None
)


def new_trace_id() -> str:
    """32 位 hex，满足 W3C traceparent 对 trace-id 的长度要求。"""
    return uuid.uuid4().hex


def init_trace_context(trace_id: str | None = None) -> contextvars.Token:
    """请求入口处初始化 trace_id（等于 run_id）。"""
    return _trace_id_ctx.set(trace_id if trace_id is not None else new_trace_id())


def current_trace_id() -> str | None:
    return _trace_id_ctx.get()


def current_span_id() -> str | None:
    return _span_id_ctx.get()


@asynccontextmanager
async def trace_span(
    span_type: SpanType,
    name: str,
    kind: SpanKind = "INTERNAL",
    **initial_attrs,
) -> AsyncIterator[SpanRecord]:
    trace_id = _trace_id_ctx.get()
    if trace_id is None:
        trace_id = new_trace_id()
        _trace_id_ctx.set(trace_id)

    parent_id = _span_id_ctx.get()
    current_id = uuid.uuid4().hex[:16]
    token = _span_id_ctx.set(current_id)

    span = SpanRecord(
        trace_id=trace_id,
        span_id=current_id,
        parent_span_id=parent_id,
        span_type=span_type,
        name=name,
        kind=kind,
        start_time=time.time(),
        attributes=initial_attrs,
    )
    try:
        yield span
    except asyncio.CancelledError:
        span.status = "CANCELLED"
        raise
    except TimeoutError:
        span.status = "TIMEOUT"
        span.error_message = "TimeoutError"
        raise
    except Exception as exc:
        span.status = "ERROR"
        span.error_message = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        # 正常/异常/取消都必须闭合时间戳、还原父上下文、异步入队
        span.end_time = time.time()
        _span_id_ctx.reset(token)
        get_default_exporter().enqueue_nowait(span)