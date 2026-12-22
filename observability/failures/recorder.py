"""故障账本落盘：失败记录不参与 SpanExporter 的背压丢弃。

记录在业务路径上同步写入（失败频率低、单条小）；Sink 异常只计数并向
stderr 兜底输出一行 JSON，绝不打断正在执行的 Agent 循环。
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Protocol

from ..tracing.sanitize import mask_text, mask_value
from .fingerprint import compute_fingerprint
from .models import FailureRecord

_MAX_MESSAGE_CHARS = 1000


class FailureSink(Protocol):
    def write(self, record: FailureRecord) -> None: ...


class MemoryFailureSink:
    def __init__(self) -> None:
        self.records: list[FailureRecord] = []

    def write(self, record: FailureRecord) -> None:
        self.records.append(record)


class JsonlFailureSink:
    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def write(self, record: FailureRecord) -> None:
        line = json.dumps(record.model_dump(mode="json"), ensure_ascii=False)
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(line + "\n")


def sanitize_failure(record: FailureRecord) -> FailureRecord:
    record.message = mask_text(record.message)[:_MAX_MESSAGE_CHARS]
    record.attributes = mask_value(record.attributes)
    if record.tool_name is not None:
        record.tool_name = mask_text(record.tool_name)
    if record.agent_name is not None:
        record.agent_name = mask_text(record.agent_name)
    for frame in record.stack_frames:
        frame.file = mask_text(frame.file)
        frame.function = mask_text(frame.function)
    return record


class FailureRecorder:
    def __init__(self, sink: FailureSink | None = None) -> None:
        self.sink = sink
        self.errors = 0

    def record(self, record: FailureRecord) -> FailureRecord:
        sanitized = sanitize_failure(record)
        if not sanitized.fingerprint:
            sanitized.fingerprint = compute_fingerprint(
                error_code=sanitized.error_code,
                message=sanitized.message,
                tool_name=sanitized.tool_name,
                stack_frames=sanitized.stack_frames,
            )
        if self.sink is None:
            return sanitized
        try:
            self.sink.write(sanitized)
        except Exception:
            self.errors += 1
            self._write_fallback(sanitized)
        return sanitized

    @staticmethod
    def _write_fallback(record: FailureRecord) -> None:
        try:
            payload = {"fallback": True, **record.model_dump(mode="json")}
            print(json.dumps(payload, ensure_ascii=False), file=sys.stderr)
        except Exception:
            pass


_default_recorder: FailureRecorder | None = None


def get_default_failure_recorder() -> FailureRecorder:
    global _default_recorder
    if _default_recorder is None:
        _default_recorder = FailureRecorder()
    return _default_recorder


def set_default_failure_recorder(recorder: FailureRecorder | None) -> None:
    global _default_recorder
    _default_recorder = recorder
