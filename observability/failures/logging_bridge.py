"""标准库 logging 与 trace 上下文绑定。

Filter 从 contextvars 读取当前 trace_id / span_id 写入 LogRecord，
Formatter 输出单行 JSON 并复用 tracing 的脱敏规则，日志可直接按
trace_id 与 Span、FailureRecord 关联。
"""

from __future__ import annotations

import json
import logging
import sys

from ..tracing import current_span_id, current_trace_id
from ..tracing.sanitize import mask_text


class TraceContextFilter(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        if getattr(record, "trace_id", None) is None:
            record.trace_id = current_trace_id()
        if getattr(record, "span_id", None) is None:
            record.span_id = current_span_id()
        return True


class JsonLogFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        payload = {
            "ts": round(record.created, 3),
            "level": record.levelname,
            "logger": record.name,
            "event": mask_text(record.getMessage()),
            "trace_id": getattr(record, "trace_id", None),
            "span_id": getattr(record, "span_id", None),
        }
        if record.exc_info:
            payload["exception"] = mask_text(self.formatException(record.exc_info))
        return json.dumps(payload, ensure_ascii=False)


def configure_trace_logging(
    *,
    logger: logging.Logger | None = None,
    stream=None,
    level: int = logging.INFO,
) -> logging.Handler:
    target = logger or logging.getLogger()
    handler = logging.StreamHandler(stream if stream is not None else sys.stderr)
    handler.setLevel(level)
    handler.setFormatter(JsonLogFormatter())
    handler.addFilter(TraceContextFilter())
    target.addHandler(handler)
    return handler
