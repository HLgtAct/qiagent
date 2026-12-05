"""Provider-neutral LLM interface plus a scripted implementation for wiring and evals."""

from __future__ import annotations

from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass, field
from typing import Protocol

from .models import ChatMessage, ToolCall, ToolSpec, Usage


@dataclass(frozen=True)
class LLMResponse:
    content: str = ""
    tool_calls: tuple[ToolCall, ...] = ()
    usage: Usage = field(default_factory=Usage)
    finish_reason: str = "stop"
    model: str | None = None


class LLMProvider(Protocol):
    async def complete(
        self,
        messages: Sequence[ChatMessage],
        *,
        tools: Sequence[ToolSpec] = (),
        model: str | None = None,
        temperature: float = 0.0,
    ) -> LLMResponse: ...


LLMResponder = Callable[
    [Sequence[ChatMessage], Sequence[ToolSpec], str | None],
    LLMResponse | Awaitable[LLMResponse],
]


class ScriptedLLM:
    """Deterministic provider for demos, routing evals, and regression tests."""

    def __init__(
        self,
        *,
        responses: Sequence[LLMResponse] | None = None,
        responder: LLMResponder | None = None,
    ) -> None:
        if responses is None and responder is None:
            raise ValueError("ScriptedLLM needs responses or a responder")
        self._responses = list(responses or [])
        self._responder = responder

    async def complete(
        self,
        messages: Sequence[ChatMessage],
        *,
        tools: Sequence[ToolSpec] = (),
        model: str | None = None,
        temperature: float = 0.0,
    ) -> LLMResponse:
        if self._responder is not None:
            outcome = self._responder(messages, tools, model)
            if isinstance(outcome, LLMResponse):
                return outcome
            return await outcome
        if not self._responses:
            raise RuntimeError("ScriptedLLM ran out of responses")
        return self._responses.pop(0)
