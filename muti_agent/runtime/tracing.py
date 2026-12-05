"""Adapter from ``observability.tracing`` onto the core Tracer protocol.

Nesting follows the current asyncio context: child tasks inherit the parent span
id at creation, so callers do not need to thread span ids through arguments.
"""

from __future__ import annotations

from contextlib import asynccontextmanager
from typing import Any

from observability.tracing import (
    current_trace_id,
    init_trace_context,
    new_trace_id,
    trace_span,
)

from ..core.models import Usage
from ..core.ports import SpanLike

_SPAN_TYPES = {"agent", "llm", "tool", "retrieval", "judge"}
_KINDS = {"INTERNAL", "CLIENT", "SERVER"}
_STATUSES = {"OK", "ERROR", "TIMEOUT", "CANCELLED"}


class ObservabilityTracer:
    """Core Tracer protocol backed by the Pydantic span exporter."""

    def new_trace_id(self) -> str:
        return new_trace_id()

    def span(
        self,
        name: str,
        *,
        trace_id: str,
        parent: str | None = None,
        span_type: str = "agent",
        kind: str = "INTERNAL",
        **attributes: Any,
    ):
        return self._span(name, trace_id, span_type, kind, attributes)

    @asynccontextmanager
    async def _span(
        self,
        name: str,
        trace_id: str,
        span_type: str,
        kind: str,
        attributes: dict[str, Any],
    ):
        if trace_id and current_trace_id() != trace_id:
            # trace_id is set once at the request boundary; never reset here so
            # sibling tasks keep the same trace.
            init_trace_context(trace_id)
        safe_type = span_type if span_type in _SPAN_TYPES else "agent"
        safe_kind = kind if kind in _KINDS else "INTERNAL"
        async with trace_span(
            safe_type,  # type: ignore[arg-type]
            name,
            safe_kind,  # type: ignore[arg-type]
            **attributes,
        ) as record:
            yield _SpanAdapter(record)


class _SpanAdapter:
    def __init__(self, record: Any) -> None:
        self._record = record
        self._usage = Usage()

    @property
    def span_id(self) -> str:
        return self._record.span_id

    @property
    def record(self) -> Any:
        return self._record

    def set_attribute(self, key: str, value: Any) -> None:
        self._record.set_attribute(key, value)

    def set_status(self, status: str, error_message: str | None = None) -> None:
        if status not in _STATUSES:
            raise ValueError(f"invalid span status: {status!r}")
        self._record.status = status
        if error_message is not None:
            self._record.error_message = error_message

    def add_event(self, name: str, **attributes: Any) -> None:
        self._record.add_event(name, **attributes)

    def add_usage(self, usage: Usage) -> None:
        self._usage = self._usage + usage
        self._record.set_attribute(
            "gen_ai.usage.input_tokens", self._usage.input_tokens
        )
        self._record.set_attribute(
            "gen_ai.usage.output_tokens", self._usage.output_tokens
        )
        self._record.set_attribute(
            "gen_ai.usage.cache_read_tokens", self._usage.cache_read_tokens
        )
        self._record.set_attribute(
            "gen_ai.usage.cache_write_tokens", self._usage.cache_write_tokens
        )
        self._record.set_attribute(
            "gen_ai.usage.cost_usd", round(self._usage.cost_usd, 6)
        )


class _NoopSpan:
    span_id = "noop"

    def set_attribute(self, key: str, value: Any) -> None:
        pass

    def set_status(self, status: str, error_message: str | None = None) -> None:
        pass

    def add_event(self, name: str, **attributes: Any) -> None:
        pass

    def add_usage(self, usage: Usage) -> None:
        pass


class NoopTracer:
    """Test/demo tracer that satisfies the protocol without exporting spans."""

    def new_trace_id(self) -> str:
        return "noop-trace"

    def span(
        self,
        name: str,
        *,
        trace_id: str,
        parent: str | None = None,
        **attributes: Any,
    ):
        @asynccontextmanager
        async def _cm():
            yield _NoopSpan()

        return _cm()
