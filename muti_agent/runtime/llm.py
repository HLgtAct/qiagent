"""Retry only at the LLM call site, never by re-running a whole child agent."""

from __future__ import annotations

import asyncio
import random
from collections.abc import Awaitable, Callable, Sequence

from ..core.llm import LLMProvider, LLMResponse
from ..core.models import ChatMessage, ToolSpec
from ..core.errors import ErrorDecision, ErrorKind, classify_exception

Sleeper = Callable[[float], Awaitable[None]]


class RetryingLLM:
    """Wrap a provider with whitelist retries, full jitter, and no side effects.

    A whole-child retry would replay tool calls and requires the same run id to
    stay journal-safe; retrying here keeps the failure boundary at the request
    that actually failed.
    """

    def __init__(
        self,
        provider: LLMProvider,
        *,
        max_attempts: int = 3,
        base_delay: float = 0.5,
        max_delay: float = 8.0,
        sleep: Sleeper = asyncio.sleep,
        random_source: Callable[[], float] = random.random,
    ) -> None:
        if max_attempts < 1:
            raise ValueError("max_attempts must be >= 1")
        if base_delay < 0 or max_delay < 0:
            raise ValueError("delays must be >= 0")
        self.provider = provider
        self.max_attempts = max_attempts
        self.base_delay = base_delay
        self.max_delay = max_delay
        self._sleep = sleep
        self._random = random_source

    async def complete(
        self,
        messages: Sequence[ChatMessage],
        *,
        tools: Sequence[ToolSpec] = (),
        model: str | None = None,
        temperature: float = 0.0,
    ) -> LLMResponse:
        attempt = 0
        while True:
            try:
                return await self.provider.complete(
                    messages, tools=tools, model=model, temperature=temperature
                )
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                attempt += 1
                decision = classify_exception(exc)
                if not decision.retryable or attempt >= self.max_attempts:
                    raise
                delay = self._delay(attempt, decision)
                if delay > 0:
                    await self._sleep(delay)

    def _delay(self, attempt: int, decision: ErrorDecision) -> float:
        if self.base_delay <= 0:
            return 0.0
        ceiling = min(self.max_delay, self.base_delay * (2 ** (attempt - 1)))
        if decision.kind is ErrorKind.QUOTA:
            ceiling *= 2
        # Full jitter keeps parallel children from retrying in lockstep.
        return self._random() * ceiling
