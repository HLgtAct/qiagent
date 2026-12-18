"""Context governance for the generic harness.

This module is an adapter, not a replacement for ``agent_memory``:

* the existing SessionStore/Ledger/Compaction implementation stays unchanged;
* the harness transcript is mirrored into a SessionStore;
* a compaction result becomes a ``TurnPatch`` for the next LLM call only;
* the full harness transcript is never rewritten.

System messages are kept outside the compacted history because harness rules
and explicit user constraints must survive every compaction boundary.
"""

from __future__ import annotations

import asyncio
import json
import logging
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any

from agent_memory.compaction import (
    CompactionSettings,
    compact,
    context_tokens,
    microcompact_items,
)
from agent_memory.extract import (
    ConstraintExtractor,
    ToolResult as MemoryToolResult,
    extract_from_tool_result,
    extract_user_facts,
)
from agent_memory.ledger import (
    LedgerView,
    active_constraints,
    apply_record,
    fact_to_dict,
    replay,
)
from agent_memory.provider import Provider, estimate_tokens
from agent_memory.recall import format_hits, recall
from agent_memory.session import SessionStore

from ..core.models import ChatMessage, ToolSpec
from .loop import HarnessHooks, LLMFailure, TurnPatch, TurnSnapshot
from .tools import FunctionToolExecutor, HarnessToolContext

logger = logging.getLogger(__name__)

RECALL_TOOL_NAME = "session_recall"
OVERFLOW_MARKERS = (
    "context_length",
    "maximum context",
    "too many tokens",
    "context window",
    "reduce the length",
)


def is_context_overflow(error: BaseException | str) -> bool:
    lowered = str(error).lower()
    return any(marker in lowered for marker in OVERFLOW_MARKERS)


RECALL_TOOL_PARAMETERS: Mapping[str, Any] = {
    "type": "object",
    "properties": {
        "query": {"type": "string"},
        "entry_type": {"type": "string"},
        "path": {"type": "string"},
        "top_k": {"type": "integer"},
    },
    "required": ["query"],
}


@dataclass(frozen=True)
class CompactionEvent:
    kind: str
    tokens_before: int
    tokens_after: int
    micro_replaced: int = 0


class CompactionPolicy:
    """Bridge ``agent_memory`` compaction into a harness ``prepare_next_turn``.

    ``provider`` is the synchronous provider expected by ``agent_memory``
    (``FauxProvider`` or ``OpenAICompatProvider``). Compaction does not run on
    the event loop thread; it is offloaded with ``asyncio.to_thread``.
    """

    def __init__(
        self,
        *,
        store: SessionStore,
        provider: Provider,
        settings: CompactionSettings | None = None,
        extract_facts: bool = True,
        overhead_tokens: int = 0,
        constraint_extractor: ConstraintExtractor = extract_user_facts,
    ) -> None:
        self.store = store
        self.provider = provider
        self.settings = settings or CompactionSettings()
        self.extract_facts = extract_facts
        self.overhead_tokens = max(0, overhead_tokens)
        self.constraint_extractor = constraint_extractor
        self.view: LedgerView = replay(store.fact_records())
        self.events: list[CompactionEvent] = []
        self.last_error: str | None = None
        self._synced = 0
        self._user_count = 0
        self._tool_calls: dict[str, tuple[str, dict[str, Any]]] = {}
        self._system_messages: list[ChatMessage] = []

    def as_hooks(self) -> HarnessHooks:
        return HarnessHooks(
            prepare_next_turn=self.prepare_next_turn,
            on_llm_error=self.on_llm_error,
        )

    def active_constraints(self) -> tuple[str, ...]:
        return active_constraints(self.view)

    async def on_llm_error(self, failure: LLMFailure) -> TurnPatch | None:
        if not is_context_overflow(failure.error):
            return None
        patch = await self.handle_overflow(failure.messages, tool_specs=failure.tool_specs)
        if patch is not None and patch.messages is not None:
            before = context_tokens([message.to_dict() for message in failure.context_messages])
            after = context_tokens([message.to_dict() for message in patch.messages])
            if after < before:
                return patch
        return None

    async def handle_overflow(
        self, messages: Sequence[ChatMessage], *, tool_specs: Sequence[ToolSpec] = ()
    ) -> TurnPatch | None:
        try:
            return await asyncio.to_thread(self._recover_sync, tuple(messages), tuple(tool_specs))
        except Exception as exc:
            self.last_error = f"{type(exc).__name__}: {str(exc)[:300]}"
            logger.exception("overflow compaction failed")
            return None

    def _recover_sync(
        self, messages: tuple[ChatMessage, ...], tool_specs: tuple[ToolSpec, ...]
    ) -> TurnPatch | None:
        self._sync(messages)
        overhead = self._overhead_tokens(tool_specs)
        result = compact(
            self.store,
            self.view,
            self.provider,
            replace(self.settings, keep_recent_tokens=max(1, self.settings.keep_recent_tokens // 2)),
            extra_tokens=overhead,
            force=True,
        )
        if result is None or result.tokens_after >= result.tokens_before:
            return None
        self.events.append(CompactionEvent(
            kind="overflow", tokens_before=result.tokens_before, tokens_after=result.tokens_after,
        ))
        return TurnPatch(messages=self._context_messages())

    def register_recall_tool(self, executor: FunctionToolExecutor) -> None:
        """microcompact 占位符会指向 session_recall，启用压缩时应一并注册。"""

        def handler(args: Mapping[str, Any], _: HarnessToolContext) -> str:
            hits = recall(
                self.store.branch(),
                str(args.get("query", "")),
                args.get("entry_type"),
                args.get("path"),
                int(args.get("top_k") or 5),
            )
            return format_hits(hits)

        executor.register(
            name=RECALL_TOOL_NAME,
            description="检索本会话被压缩或清理掉的原文，返回带 entry id 的命中",
            parameters=RECALL_TOOL_PARAMETERS,
            handler=handler,
        )

    def export_state(self) -> dict[str, Any]:
        """Cursor persisted in a turn checkpoint so resume does not re-sync."""

        return {
            "synced": self._synced,
            "user_count": self._user_count,
        }

    def restore_state(
        self, state: Mapping[str, Any], messages: Sequence[Any]
    ) -> None:
        """Align the policy with a resumed transcript.

        If the durable ``SessionStore`` was lost while the checkpoint survived,
        the message prefix is replayed into it so the ledger stays complete.
        """
        self._system_messages = [
            message for message in messages if message.role == "system"
        ]
        non_system = [
            message for message in messages if message.role != "system"
        ]
        self._tool_calls = {}
        for message in non_system:
            if message.role == "assistant":
                for call in message.tool_calls:
                    self._tool_calls[call.id] = (
                        call.name,
                        dict(call.arguments),
                    )
        self.view = replay(self.store.fact_records())
        requested = max(0, int(state.get("synced", 0) or 0))
        synced = min(requested, len(non_system))
        existing = sum(
            1 for entry in self.store.branch() if entry.type == "message"
        )
        if existing < synced:
            for message in non_system[existing:synced]:
                entry_id = self.store.append("message", message.to_dict())
                if self.extract_facts:
                    self._extract(message, entry_id)
        self._synced = synced
        self._user_count = max(
            self._user_count, int(state.get("user_count", 0) or 0)
        )

    async def prepare_next_turn(
        self, snapshot: TurnSnapshot
    ) -> TurnPatch | None:
        try:
            return await asyncio.to_thread(self._prepare_sync, snapshot)
        except Exception as exc:
            # Context management is an optimization; it must not kill a run.
            self.last_error = f"{type(exc).__name__}: {str(exc)[:300]}"
            logger.exception("context compaction failed")
            return None

    def _prepare_sync(self, snapshot: TurnSnapshot) -> TurnPatch | None:
        self._sync(snapshot.messages)
        overhead = self._overhead_tokens(snapshot.tool_specs)
        result = compact(
            self.store,
            self.view,
            self.provider,
            self.settings,
            extra_tokens=overhead,
        )
        if result is not None:
            self.events.append(
                CompactionEvent(
                    kind=result.kind,
                    tokens_before=result.tokens_before,
                    tokens_after=result.tokens_after,
                )
            )
            return TurnPatch(messages=self._context_messages())

        items = self.store.context_items()
        tokens = (
            context_tokens([item.message for item in items]) + overhead
        )
        if tokens >= self.settings.micro_ratio * self.settings.context_window:
            items, replaced = microcompact_items(items, self.settings)
            if replaced:
                self.events.append(
                    CompactionEvent(
                        kind="micro",
                        tokens_before=tokens,
                        tokens_after=context_tokens(
                            [item.message for item in items]
                        )
                        + overhead,
                        micro_replaced=replaced,
                    )
                )
                return TurnPatch(
                    messages=self._context_messages(items)
                )
        return None

    def _sync(self, messages: tuple[ChatMessage, ...]) -> None:
        self._system_messages = [
            message for message in messages if message.role == "system"
        ]
        non_system = [
            message for message in messages if message.role != "system"
        ]
        stored = [
            dict(entry.data)
            for entry in self.store.branch()
            if entry.type == "message"
        ]
        incoming = [message.to_dict() for message in non_system]
        # The harness transcript may be a suffix of the stored history when a
        # context projector trims old messages. Align on the stored tail instead
        # of assuming the incoming list starts at the first stored entry.
        overlap = 0
        for k in range(min(len(incoming), len(stored)), 0, -1):
            if incoming[:k] == stored[-k:]:
                overlap = k
                break

        self._tool_calls = {}
        for message in non_system:
            if message.role == "assistant":
                for call in message.tool_calls:
                    self._tool_calls[call.id] = (
                        call.name,
                        dict(call.arguments),
                    )
        self._user_count = sum(
            1 for message in stored if message.get("role") == "user"
        )
        for message in non_system[overlap:]:
            entry_id = self.store.append(
                "message", message.to_dict()
            )
            if self.extract_facts:
                self._extract(message, entry_id)
        self._synced = len(stored) + (len(non_system) - overlap)

    def _extract(self, message: ChatMessage, entry_id: str) -> None:
        if message.role == "user":
            records = self.constraint_extractor(
                message.content,
                entry_id,
                ts=self.store.now(),
                is_first=self._user_count == 0,
                active=self.view.active,
            )
            self._user_count += 1
        elif message.role == "tool" and message.tool_call_id:
            name, arguments = self._tool_calls.get(
                message.tool_call_id, (message.name or "", {})
            )
            records = extract_from_tool_result(
                name,
                arguments,
                MemoryToolResult(
                    content=message.content,
                    is_error=message.is_error,
                    exit_code=message.exit_code,
                ),
                entry_id,
                ts=self.store.now(),
            )
        else:
            return
        for record in records:
            verdict = apply_record(self.view, record)
            if verdict.kind in ("accept", "contested"):
                self.store.append("fact", fact_to_dict(record))

    def _context_messages(self, items=None) -> list[ChatMessage]:
        if items is None:
            items = self.store.context_items()
        kept = [ChatMessage.from_dict(item.message) for item in items]
        return [*self._system_messages, *kept]

    def _overhead_tokens(self, tool_specs: Sequence[ToolSpec]) -> int:
        overhead = self.overhead_tokens + sum(
            estimate_tokens(message.content)
            for message in self._system_messages
        )
        if tool_specs:
            declarations = [
                spec.to_function_declaration()
                for spec in tool_specs
            ]
            overhead += estimate_tokens(
                json.dumps(declarations, ensure_ascii=False)
            )
        return overhead
