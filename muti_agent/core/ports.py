"""Dependency protocols used by core-level code.

Core never imports a concrete tracer. The runtime injects either the legacy
reference tracer or an adapter over ``observability.tracing``, so both satisfy
the same minimal surface.
"""

from __future__ import annotations

from contextlib import AbstractAsyncContextManager
from typing import Any, Protocol


class SpanLike(Protocol):
    span_id: str

    def add_usage(self, usage: Any) -> None: ...

    def set_attribute(self, key: str, value: Any) -> None: ...

    def set_status(
        self, status: str, error_message: str | None = None
    ) -> None: ...

    def add_event(self, name: str, **attributes: Any) -> None: ...


class Tracer(Protocol):
    def new_trace_id(self) -> str: ...

    def span(
        self,
        name: str,
        *,
        trace_id: str,
        parent: str | None = None,
        **attributes: Any,
    ) -> AbstractAsyncContextManager[SpanLike]: ...
