"""异步攒批导出器：观测链路绝不阻塞主业务。

enqueue_nowait 只做微秒级内存队列写入；后台 Worker 协程攒够
batch_size 条或每隔 flush_interval 秒批量写 Sink。队列满时直接
丢弃并计数告警（背压保护），绝不让存储抖动拖死 Agent 响应。
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any, Callable, Protocol

from .models import SpanRecord
from .sanitize import sanitize_span
from .truncate import ExternalStore, truncate_span


class SpanSink(Protocol):
    async def write_batch(self, spans: list[SpanRecord]) -> None: ...


class MemorySpanSink:
    def __init__(self) -> None:
        self.spans: list[SpanRecord] = []

    async def write_batch(self, spans: list[SpanRecord]) -> None:
        self.spans.extend(spans)


class JsonlSpanSink:
    """逐行 JSON 落盘；文件 IO 放线程池，不占用事件循环。"""

    def __init__(self, path: str | Path) -> None:
        self._path = Path(path)

    async def write_batch(self, spans: list[SpanRecord]) -> None:
        lines = [
            json.dumps(span.model_dump(), ensure_ascii=False) for span in spans
        ]
        await asyncio.to_thread(self._append, "\n".join(lines) + "\n")

    def _append(self, text: str) -> None:
        with self._path.open("a", encoding="utf-8") as handle:
            handle.write(text)


class SpanExporter:
    def __init__(
        self,
        sink: SpanSink,
        *,
        queue_maxsize: int = 10000,
        batch_size: int = 50,
        flush_interval: float = 2.0,
        external_store: ExternalStore | None = None,
        max_field_chars: int = 1000,
        preview_chars: int = 300,
        on_drop: Callable[[SpanRecord], None] | None = None,
    ) -> None:
        self._sink = sink
        self._queue: asyncio.Queue[SpanRecord | None] = asyncio.Queue(queue_maxsize)
        self._batch_size = batch_size
        self._flush_interval = flush_interval
        self._external_store = external_store
        self._max_field_chars = max_field_chars
        self._preview_chars = preview_chars
        self._on_drop = on_drop
        self._worker: asyncio.Task[None] | None = None
        self.dropped = 0
        self.export_errors = 0

    def enqueue_nowait(self, span: SpanRecord) -> None:
        try:
            self._queue.put_nowait(span)
        except asyncio.QueueFull:
            self.dropped += 1
            if self._on_drop is not None:
                self._on_drop(span)

    def start(self) -> None:
        if self._worker is None or self._worker.done():
            self._worker = asyncio.create_task(self._run(), name="span-exporter")

    async def aclose(self) -> None:
        """投递结束哨兵，等 Worker 把剩余批次刷完再退出。"""
        if self._worker is None:
            return
        await self._queue.put(None)
        await self._worker
        self._worker = None

    async def _run(self) -> None:
        batch: list[SpanRecord] = []
        while True:
            try:
                span = await asyncio.wait_for(
                    self._queue.get(), timeout=self._flush_interval
                )
            except TimeoutError:
                span = None
                timed_out = True
            else:
                timed_out = False

            if span is None:
                if batch:
                    await self._flush(batch)
                    batch = []
                if not timed_out:
                    return
                continue

            batch.append(span)
            if len(batch) >= self._batch_size:
                await self._flush(batch)
                batch = []

    async def _flush(self, batch: list[SpanRecord]) -> None:
        prepared = [
            truncate_span(
                sanitize_span(span),
                store=self._external_store,
                max_chars=self._max_field_chars,
                preview_chars=self._preview_chars,
            )
            for span in batch
        ]
        try:
            await self._sink.write_batch(prepared)
        except Exception:
            # Sink 故障只计数，Worker 继续消费，不影响业务协程
            self.export_errors += 1


_default_exporter: SpanExporter | None = None


def get_default_exporter() -> SpanExporter:
    global _default_exporter
    if _default_exporter is None:
        _default_exporter = SpanExporter(MemorySpanSink())
    return _default_exporter


def set_default_exporter(exporter: SpanExporter | None) -> None:
    global _default_exporter
    _default_exporter = exporter