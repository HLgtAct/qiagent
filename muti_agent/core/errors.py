"""Classify provider/tool failures before deciding whether to retry."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from enum import Enum


class ErrorKind(str, Enum):
    RETRY = "retry"
    QUOTA = "quota"
    DEGRADE = "degrade"
    FATAL = "fatal"


@dataclass(frozen=True)
class ErrorDecision:
    kind: ErrorKind
    retryable: bool
    reason: str


def classify_exception(exc: BaseException) -> ErrorDecision:
    if isinstance(exc, asyncio.CancelledError):
        return ErrorDecision(ErrorKind.FATAL, False, "cancelled")

    explicit = getattr(exc, "retryable", None)
    if explicit is True:
        return ErrorDecision(ErrorKind.RETRY, True, "explicit_retryable")
    if explicit is False:
        return ErrorDecision(ErrorKind.FATAL, False, "explicit_fatal")

    code = _status_code(exc)
    name = type(exc).__name__.lower()

    if code == 429 or "ratelimit" in name or "quota" in name:
        return ErrorDecision(ErrorKind.QUOTA, True, "quota_or_rate_limit")
    if code in (408, 500, 502, 503, 504):
        return ErrorDecision(ErrorKind.RETRY, True, f"http_{code}")
    if code is not None and 400 <= code < 500:
        return ErrorDecision(ErrorKind.FATAL, False, f"http_{code}")

    if isinstance(exc, TimeoutError):
        return ErrorDecision(ErrorKind.RETRY, True, "timeout")
    if "timeout" in name or "connection" in name or "transient" in name:
        return ErrorDecision(ErrorKind.RETRY, True, name)

    return ErrorDecision(ErrorKind.FATAL, False, type(exc).__name__)


def _status_code(exc: BaseException) -> int | None:
    for attribute in ("status_code", "status"):
        raw = getattr(exc, attribute, None)
        if raw is None:
            continue
        try:
            return int(raw)
        except (TypeError, ValueError):
            continue
    return None
