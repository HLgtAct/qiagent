"""Tool intent write-ahead log and crash-safe recovery decisions.

A tool call is not executed on sight. The runtime first persists the structured
intent (arguments + idempotency key), then marks it dispatched, then records the
outcome. On recovery the persisted intent - never the model - decides whether to
replay a cached result, retry, reconcile with a downstream lookup, or pause for a
human.
"""

from __future__ import annotations

import asyncio
import hashlib
import inspect
import json
from collections.abc import Awaitable, Callable, Collection, Mapping
from dataclasses import dataclass, field, replace
from typing import Any, Literal, Protocol

from ..core.models import ToolCall, ToolSpec
from ..harness.tools import (
    HarnessToolContext,
    HarnessToolResult,
    ToolExecutor,
)
from .errors import StaleEpochError
from .models import SideEffectLevel, ToolIntent, new_id
from .store import SessionRepository

RecoveryAction = Literal["execute", "replay", "wait_human"]
ReconcileOutcome = Literal["applied", "not_applied", "unknown"]


def compute_idempotency_key(
    turn_id: str,
    tool_call_id: str,
    tool_name: str,
    arguments: Mapping[str, Any],
) -> str:
    canonical = json.dumps(
        {
            "turn_id": turn_id,
            "tool_call_id": tool_call_id,
            "tool_name": tool_name,
            "arguments": arguments,
        },
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class Reconciliation:
    outcome: ReconcileOutcome
    content: str = ""
    external_ref_id: str | None = None
    note: str = ""


class IntentReconciler(Protocol):
    async def reconcile(
        self, intent: ToolIntent
    ) -> Reconciliation | None: ...


@dataclass(frozen=True)
class RecoveryDecision:
    action: RecoveryAction
    reason: str
    content: str = ""
    external_ref_id: str | None = None


@dataclass
class RunFlags:
    cancel_requested: bool = False
    pause_requested: bool = False
    pause_reason: str = ""
    awaiting_human: list[str] = field(default_factory=list)
    replayed_intents: int = 0
    lease_lost: bool = False
    lease_error: str | None = None


class ToolIntentJournal:
    def __init__(self, repository: SessionRepository) -> None:
        self.repository = repository

    async def get(
        self, turn_id: str, tool_call_id: str
    ) -> ToolIntent | None:
        return await self.repository.load_intent(turn_id, tool_call_id)

    async def find_resumable(
        self,
        turn_id: str,
        tool_name: str,
        arguments: Mapping[str, Any],
        *,
        include_terminal: bool = False,
        exclude_call_ids: Collection[str] = (),
    ) -> ToolIntent | None:
        """Find a prior intent when a restarted model changed the call id.

        Default eligibility is in-flight intents only, so a legitimately
        repeated call cannot hit a completed intent. ``include_terminal`` is for
        recovery without a checkpoint: the model re-reasons from the user input,
        so a new call id with identical arguments must replay the committed or
        reconciled outcome instead of dispatching the side effect again.
        """

        eligible = {"planned", "dispatched", "uncertain"}
        if include_terminal:
            eligible |= {"committed", "reconciled", "failed"}
        target = _canonical_arguments(arguments)
        for intent in await self.repository.list_intents(turn_id):
            if intent.tool_call_id in exclude_call_ids:
                continue
            if intent.status not in eligible:
                continue
            if intent.tool_name != tool_name:
                continue
            if _canonical_arguments(intent.arguments) == target:
                return intent
        return None

    async def list(self, turn_id: str) -> list[ToolIntent]:
        return await self.repository.list_intents(turn_id)

    async def pending(self, turn_id: str) -> list[ToolIntent]:
        return [
            intent
            for intent in await self.repository.list_intents(turn_id)
            if intent.status in ("planned", "dispatched", "uncertain")
        ]

    async def plan(
        self,
        *,
        thread_id: str,
        turn_id: str,
        epoch: int,
        tool_call_id: str,
        step_seq: int,
        tool_name: str,
        arguments: Mapping[str, Any],
        side_effect_level: SideEffectLevel,
    ) -> ToolIntent:
        existing = await self.repository.load_intent(turn_id, tool_call_id)
        if existing is not None:
            return existing
        intent = ToolIntent(
            intent_id=new_id("ti"),
            thread_id=thread_id,
            turn_id=turn_id,
            tool_call_id=tool_call_id,
            step_seq=step_seq,
            epoch=epoch,
            tool_name=tool_name,
            side_effect_level=side_effect_level,
            idempotency_key=compute_idempotency_key(
                turn_id, tool_call_id, tool_name, arguments
            ),
            arguments=dict(arguments),
            status="planned",
        )
        await self.repository.save_intent(intent, expected_epoch=epoch)
        return intent

    async def mark_dispatched(
        self, intent: ToolIntent, epoch: int
    ) -> ToolIntent:
        intent.status = "dispatched"
        intent.attempt_count += 1
        intent.epoch = epoch
        intent.dispatched_at = _now()
        intent.updated_at = intent.dispatched_at
        await self.repository.save_intent(intent, expected_epoch=epoch)
        return intent

    async def commit(
        self,
        intent: ToolIntent,
        epoch: int,
        content: str,
        *,
        is_error: bool = False,
        external_ref_id: str | None = None,
    ) -> ToolIntent:
        intent.status = "committed"
        intent.epoch = epoch
        intent.result_content = content
        intent.is_error = is_error
        intent.external_ref_id = external_ref_id or intent.external_ref_id
        intent.updated_at = _now()
        await self.repository.save_intent(intent, expected_epoch=epoch)
        return intent

    async def mark_failed(
        self, intent: ToolIntent, epoch: int, error: str
    ) -> ToolIntent:
        intent.status = "failed"
        intent.epoch = epoch
        intent.note = error[:500]
        intent.updated_at = _now()
        await self.repository.save_intent(intent, expected_epoch=epoch)
        return intent

    async def mark_uncertain(
        self, intent: ToolIntent, epoch: int, note: str
    ) -> ToolIntent:
        intent.status = "uncertain"
        intent.epoch = epoch
        intent.note = note[:500]
        intent.updated_at = _now()
        await self.repository.save_intent(intent, expected_epoch=epoch)
        return intent

    async def reset_for_retry(
        self, intent: ToolIntent, epoch: int, note: str = ""
    ) -> ToolIntent:
        intent.status = "planned"
        intent.epoch = epoch
        intent.note = note[:500]
        intent.updated_at = _now()
        await self.repository.save_intent(intent, expected_epoch=epoch)
        return intent

    async def reconcile(
        self,
        intent: ToolIntent,
        epoch: int,
        *,
        content: str,
        external_ref_id: str | None = None,
        note: str = "",
    ) -> ToolIntent:
        intent.status = "reconciled"
        intent.epoch = epoch
        intent.result_content = content
        intent.is_error = False
        intent.external_ref_id = external_ref_id or intent.external_ref_id
        intent.note = note[:500]
        intent.updated_at = _now()
        await self.repository.save_intent(intent, expected_epoch=epoch)
        return intent

    async def decide(
        self,
        intent: ToolIntent,
        reconciler: IntentReconciler | None = None,
    ) -> RecoveryDecision:
        if intent.status in ("committed", "reconciled"):
            return RecoveryDecision(
                "replay",
                f"intent {intent.status}",
                content=intent.result_content or "",
                external_ref_id=intent.external_ref_id,
            )
        if intent.status == "planned":
            return RecoveryDecision("execute", "intent planned, never sent")
        if intent.side_effect_level in ("read_only", "idempotent_write"):
            return RecoveryDecision(
                "execute",
                f"{intent.side_effect_level} retry is safe"
                "（read-only or idempotent downstream）",
            )
        # A side-effecting write may or may not have reached downstream.
        if reconciler is None:
            return RecoveryDecision(
                "wait_human",
                "side-effect write was dispatched but no reconciler is wired"
                "；不允许盲目重试",
            )
        try:
            outcome = reconciler.reconcile(intent)
            if inspect.isawaitable(outcome):
                outcome = await outcome
        except Exception as exc:  # reconciliation outage must not retry
            return RecoveryDecision(
                "wait_human",
                f"reconciler failed: {type(exc).__name__}: {str(exc)[:200]}",
            )
        if outcome is None or outcome.outcome == "unknown":
            return RecoveryDecision(
                "wait_human",
                "reconciler could not prove whether the side effect landed",
            )
        if outcome.outcome == "applied":
            return RecoveryDecision(
                "replay",
                "reconciler proved the side effect landed",
                content=outcome.content,
                external_ref_id=outcome.external_ref_id,
            )
        return RecoveryDecision(
            "execute", "reconciler proved the side effect did not land"
        )


class JournaledToolExecutor:
    """Wrap a ``ToolExecutor`` with intent logging and fenced writes."""

    def __init__(
        self,
        base: ToolExecutor,
        journal: ToolIntentJournal,
        *,
        thread_id: str,
        turn_id: str,
        epoch: int,
        side_effects: Mapping[str, SideEffectLevel] | None = None,
        default_side_effect: SideEffectLevel = "read_only",
        reconciler: IntentReconciler | None = None,
        flags: RunFlags | None = None,
        match_terminal_by_args: bool = False,
        emit: Callable[[str, Mapping[str, Any]], Awaitable[None] | None]
        | None = None,
        is_cancelled: Callable[[], Awaitable[bool]] | None = None,
    ) -> None:
        self.base = base
        self.journal = journal
        self.thread_id = thread_id
        self.turn_id = turn_id
        self.epoch = epoch
        self.side_effects = dict(side_effects or {})
        self.default_side_effect = default_side_effect
        self.reconciler = reconciler
        self.flags = flags or RunFlags()
        self.match_terminal_by_args = match_terminal_by_args
        self.emit = emit
        self.is_cancelled = is_cancelled
        self._step_seq: int | None = None
        self._intent_lock = asyncio.Lock()
        self._intent_aliases: dict[str, str] = {}

    def specs(self) -> list[ToolSpec]:
        return list(self.base.specs())

    async def execute(
        self, call: ToolCall, context: HarnessToolContext
    ) -> HarnessToolResult:
        if await self._is_cancelled(context):
            return self._cancelled_result(call)
        if self._side_effect(call.name) != "read_only":
            if self.flags.awaiting_human:
                return HarnessToolResult(
                    content="存在未确认的副作用，未执行新的写入。", is_error=True, terminate=True,
                )
            for pending in await self.journal.list(self.turn_id):
                if pending.side_effect_level != "side_effect_write" or pending.status not in ("failed", "uncertain"):
                    continue
                if pending.tool_name == call.name and (
                    _canonical_arguments(pending.arguments) == _canonical_arguments(call.arguments)
                ):
                    continue
                self._mark_awaiting(pending)
                return HarnessToolResult(
                    content="存在未确认的副作用，未执行新的写入。", is_error=True, terminate=True,
                )
        try:
            intent = await self._get_or_plan(call)
        except StaleEpochError as exc:
            self._lease_lost(exc)
            return self._stale_result(call)
        decision = await self.journal.decide(intent, self.reconciler)
        if decision.action == "replay":
            if intent.status not in ("committed", "reconciled"):
                try:
                    await self.journal.reconcile(
                        intent, self.epoch, content=decision.content,
                        external_ref_id=decision.external_ref_id,
                        note=decision.reason,
                    )
                except StaleEpochError as exc:
                    self._lease_lost(exc)
                    return self._stale_result(call)
            self.flags.replayed_intents += 1
            await self._emit("tool.intent.replayed", {"intent": intent.to_dict()})
            return HarnessToolResult(
                content=decision.content,
                is_error=intent.is_error,
            )
        if decision.action == "wait_human":
            await self._best_effort(
                self.journal.mark_uncertain(intent, self.epoch, decision.reason)
            )
            self._mark_awaiting(intent)
            await self._emit(
                "tool.intent.uncertain",
                {"intent": intent.to_dict(), "reason": decision.reason},
            )
            return HarnessToolResult(
                content=(
                    f"工具 {call.name} 的副作用状态无法确认，"
                    f"已暂停等待人工核对（幂等键 "
                    f"{intent.idempotency_key[:12]}…）。"
                ),
                is_error=True,
            )
        if intent.status in ("failed", "uncertain", "dispatched"):
            await self._best_effort(
                self.journal.reset_for_retry(intent, self.epoch, decision.reason)
            )
        if await self._is_cancelled(context):
            return self._cancelled_result(call)

        try:
            await self.journal.mark_dispatched(intent, self.epoch)
        except StaleEpochError as exc:
            self._lease_lost(exc)
            return self._stale_result(call)
        await self._emit("tool.intent", {"intent": intent.to_dict()})
        if await self._is_cancelled(context):
            return self._cancelled_result(call)

        scoped_context = replace(
            context,
            metadata={
                **dict(context.metadata),
                "qiagent.intent_id": intent.intent_id,
                "qiagent.idempotency_key": intent.idempotency_key,
            },
        )
        try:
            outcome = await self.base.execute(call, scoped_context)
            if isinstance(outcome, HarnessToolResult):
                result = outcome
            elif isinstance(outcome, str):
                result = HarnessToolResult(content=outcome)
            else:
                result = HarnessToolResult(content=str(outcome))
        except asyncio.CancelledError:
            await self._best_effort(
                self.journal.mark_uncertain(
                    intent, self.epoch, "cancelled while dispatched"
                )
            )
            self._release_intent(intent)
            raise
        except StaleEpochError as exc:
            self._lease_lost(exc)
            return self._stale_result(call)
        except Exception as exc:
            await self._best_effort(
                self.journal.mark_failed(
                    intent, self.epoch, f"{type(exc).__name__}: {str(exc)[:300]}"
                )
            )
            self._release_intent(intent)
            raise

        details = getattr(result, "details", None)
        external_ref_id = (
            details.get("external_ref_id")
            if isinstance(details, Mapping)
            else None
        )
        try:
            await self.journal.commit(
                intent,
                self.epoch,
                result.content,
                is_error=result.is_error,
                external_ref_id=external_ref_id,
            )
        except StaleEpochError as exc:
            self._lease_lost(exc)
            return self._stale_result(call)
        await self._emit(
            "tool.intent",
            {"intent": intent.to_dict(), "result_preview": result.content[:300]},
        )
        return result

    def _side_effect(self, tool_name: str) -> SideEffectLevel:
        return self.side_effects.get(tool_name, self.default_side_effect)

    async def _get_or_plan(self, call: ToolCall) -> ToolIntent:
        async with self._intent_lock:
            if self._step_seq is None:
                intents = await self.journal.list(self.turn_id)
                self._step_seq = max((intent.step_seq for intent in intents), default=0)
            intent = await self.journal.get(
                self.turn_id, self._intent_aliases.get(call.id, call.id)
            )
            if intent is None:
                intent = await self.journal.find_resumable(
                    self.turn_id, call.name, call.arguments,
                    include_terminal=self.match_terminal_by_args,
                    exclude_call_ids=tuple(self._intent_aliases.values()),
                )
            if intent is not None:
                if intent.tool_name != call.name or (
                    _canonical_arguments(intent.arguments)
                    != _canonical_arguments(call.arguments)
                ):
                    raise ValueError(f"tool call id {call.id!r} was reused with a different request")
            else:
                self._step_seq += 1
                intent = await self.journal.plan(
                    thread_id=self.thread_id, turn_id=self.turn_id, epoch=self.epoch,
                    tool_call_id=call.id, step_seq=self._step_seq,
                    tool_name=call.name, arguments=call.arguments,
                    side_effect_level=self._side_effect(call.name),
                )
            # 同一历史意图只能由一个新 call id 认领，不能吞掉合法的重复调用。
            self._intent_aliases[call.id] = intent.tool_call_id
            return intent

    def _release_intent(self, intent: ToolIntent) -> None:
        self._intent_aliases = {
            alias: original for alias, original in self._intent_aliases.items()
            if original != intent.tool_call_id
        }

    async def _is_cancelled(self, context: HarnessToolContext) -> bool:
        if self.flags.cancel_requested or self.flags.lease_lost:
            return True
        if context.cancel_event is not None and context.cancel_event.is_set():
            return True
        if self.is_cancelled is not None:
            try:
                return await self.is_cancelled()
            except asyncio.CancelledError:
                raise
            except Exception:
                pass
        return False

    def _mark_awaiting(self, intent: ToolIntent) -> None:
        if intent.tool_call_id not in self.flags.awaiting_human:
            self.flags.awaiting_human.append(intent.tool_call_id)

    def _lease_lost(self, exc: BaseException) -> None:
        self.flags.lease_lost = True
        self.flags.lease_error = f"{type(exc).__name__}: {str(exc)[:200]}"

    def _stale_result(self, call: ToolCall) -> HarnessToolResult:
        return HarnessToolResult(
            content=(
                f"工具 {call.name} 的执行权已被其他 Worker 接管，"
                "本次写入被 fencing token 拒绝。"
            ),
            is_error=True,
        )

    def _cancelled_result(self, call: ToolCall) -> HarnessToolResult:
        reason = "运行租约已丢失" if self.flags.lease_lost else "运行已取消"
        return HarnessToolResult(
            content=f"{reason}，未执行工具 {call.name}。",
            is_error=True,
            terminate=True,
        )

    async def _best_effort(self, awaitable: Awaitable[Any]) -> None:
        try:
            await awaitable
        except StaleEpochError as exc:
            self._lease_lost(exc)
        except Exception:
            pass

    async def _emit(
        self, kind: str, payload: Mapping[str, Any]
    ) -> None:
        if self.emit is None:
            return
        try:
            outcome = self.emit(kind, payload)
            if inspect.isawaitable(outcome):
                await outcome
        except Exception:
            # Observers must not break tool execution.
            pass


def _canonical_arguments(arguments: Mapping[str, Any]) -> str:
    return json.dumps(
        dict(arguments),
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )


def _now() -> float:
    import time

    return time.time()


__all__ = [
    "IntentReconciler",
    "JournaledToolExecutor",
    "RecoveryDecision",
    "Reconciliation",
    "RunFlags",
    "ToolIntentJournal",
    "compute_idempotency_key",
]
