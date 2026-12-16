"""Durable turn runner: Session/Thread/Turn, intents, checkpoints, replay.

The runner wraps the generic ``AgentHarness``. It adds what the harness
deliberately does not own:

* persistent Session / Thread / Turn identity and queue policy;
* an append-only item log plus a snapshot/event stream for reconnect replay;
* a tool intent WAL with crash recovery by side-effect level;
* a per-turn checkpoint so a restarted worker continues instead of replaying;
* lease renewal, fencing, pause/resume, cancel, and steer.

Honest boundary: a crash before the first turn-boundary checkpoint cannot skip
the LLM call on resume. The intent WAL still prevents a second side effect: a
re-emitted call is matched by call id, or by tool name plus canonical arguments
for an in-flight intent.
"""

from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import (
    AsyncIterator,
    Awaitable,
    Callable,
    Iterable,
    Mapping,
    Sequence,
)
from dataclasses import dataclass
from typing import Any, Literal

from ..core.llm import LLMProvider
from ..core.models import ChatMessage, ToolSpec, Usage
from ..harness.context import CompactionPolicy
from ..harness.events import HarnessEvent
from ..harness.loop import (
    AgentHarness,
    HarnessHooks,
    HarnessLimits,
    HarnessResult,
    HarnessStop,
    TurnSnapshot,
    compose_hooks,
)
from ..harness.tools import HarnessToolContext, HarnessToolResult, ToolExecutor
from .errors import (
    InvalidTurnState,
    LeaseError,
    LeaseHeldError,
    ResumeTokenError,
    StaleEpochError,
    ThreadBusyError,
)
from .events import (
    DurableEventLog,
    InMemorySnapshotStore,
    ReplayGateway,
    ReplayResult,
    SnapshotStore,
    ThreadSnapshotter,
)
from .intents import (
    IntentReconciler,
    JournaledToolExecutor,
    RunFlags,
    ToolIntentJournal,
)
from .lease import LeaseGrant, LeaseManager, default_owner
from .models import (
    ACTIVE_TURN_STATUSES,
    TERMINAL_TURN_STATUSES,
    EventFrame,
    SessionRecord,
    SideEffectLevel,
    ThreadRecord,
    ThreadSnapshot,
    TurnCheckpoint,
    TurnRecord,
    TurnStatus,
    new_id,
)
from .store import SessionRepository

logger = logging.getLogger(__name__)

SubmitPolicy = Literal["queue", "cancel", "reject"]


@dataclass(frozen=True)
class TurnOutcome:
    turn: TurnRecord
    status: TurnStatus
    result: HarnessResult | None = None
    final_message: ChatMessage | None = None
    checkpoint_used: bool = False
    lease_lost: bool = False


class _EmptyTools:
    def specs(self) -> Sequence[ToolSpec]:
        return ()

    async def execute(
        self, call, context: HarnessToolContext
    ) -> HarnessToolResult:
        raise KeyError(f"unknown tool: {call.name}")


class _EventRecorder:
    """Persist harness lifecycle into the append-only item and event logs."""

    def __init__(
        self,
        repository: SessionRepository,
        events: DurableEventLog,
        *,
        thread_id: str,
        turn_id: str,
        skip_initial: int,
        base_tool_calls: int,
        flags: RunFlags,
    ) -> None:
        self.repository = repository
        self.events = events
        self.thread_id = thread_id
        self.turn_id = turn_id
        self._skip = max(0, skip_initial)
        self.tool_calls_seen = base_tool_calls
        self.flags = flags

    async def __call__(self, event: HarnessEvent) -> None:
        if self.flags.lease_lost:
            return
        if event.type == "message_end" and event.message is not None:
            if self._skip > 0:
                self._skip -= 1
                return
            message = event.message
            await self.repository.append_item(
                self.thread_id,
                self.turn_id,
                "message",
                {"message": message.to_dict()},
            )
            if message.role == "tool":
                self.tool_calls_seen += 1
                await self.events.append(
                    self.thread_id,
                    "tool.result",
                    {
                        "tool_call_id": message.tool_call_id,
                        "name": message.name,
                        "is_error": message.is_error,
                        "content": message.content,
                    },
                    turn_id=self.turn_id,
                )
            else:
                await self.events.append(
                    self.thread_id,
                    "message.completed",
                    {
                        "role": message.role,
                        "content": message.content,
                        "tool_calls": len(message.tool_calls),
                    },
                    turn_id=self.turn_id,
                )
        elif event.type == "turn_start":
            await self.events.append(
                self.thread_id,
                "step.started",
                {"step": event.turn},
                turn_id=self.turn_id,
            )
        elif event.type == "agent_end":
            await self.events.append(
                self.thread_id,
                "agent.finished",
                {
                    "status": event.payload.get("status"),
                    "steps": event.turn,
                },
                turn_id=self.turn_id,
            )


class DurableTurnRunner:
    def __init__(
        self,
        *,
        repository: SessionRepository,
        events: DurableEventLog,
        llm: LLMProvider,
        tools: ToolExecutor | None = None,
        snapshots: SnapshotStore | None = None,
        leases: LeaseManager | None = None,
        system_prompt: str | None = None,
        owner: str | None = None,
        lease_ttl_sec: float = 30.0,
        heartbeat_interval_sec: float | None = None,
        side_effects: Mapping[str, SideEffectLevel] | None = None,
        default_side_effect: SideEffectLevel = "read_only",
        reconciler: IntentReconciler | None = None,
        snapshot_every_events: int = 50,
        context_message_limit: int = 40,
        tool_timeout_sec: float = 60.0,
        run_timeout_sec: float | None = None,
        context_projector: (
            Callable[[list[ChatMessage]], list[ChatMessage]] | None
        ) = None,
        transform_messages: (
            Callable[
                [tuple[ChatMessage, ...]],
                Sequence[ChatMessage] | Awaitable[Sequence[ChatMessage]],
            ]
            | None
        ) = None,
        compaction: CompactionPolicy | None = None,
        clock: Callable[[], float] = time.time,
        cancel_poll_interval_sec: float = 0.25,
    ) -> None:
        self.repository = repository
        self.events = events
        self.llm = llm
        self.tools: ToolExecutor = tools or _EmptyTools()
        self.snapshots: SnapshotStore = snapshots or InMemorySnapshotStore()
        self.leases = leases or LeaseManager(repository, clock=clock)
        self.system_prompt = system_prompt
        self.owner = owner or default_owner()
        self.lease_ttl_sec = lease_ttl_sec
        if heartbeat_interval_sec is None and lease_ttl_sec >= 3.0:
            heartbeat_interval_sec = lease_ttl_sec / 3.0
        self.heartbeat_interval_sec = heartbeat_interval_sec
        self.side_effects = dict(side_effects or {})
        self.default_side_effect = default_side_effect
        self.reconciler = reconciler
        self.context_message_limit = max(1, context_message_limit)
        self.tool_timeout_sec = tool_timeout_sec
        self.run_timeout_sec = run_timeout_sec
        self.context_projector = context_projector
        self.transform_messages = transform_messages
        self.compaction = compaction
        self.journal = ToolIntentJournal(repository)
        self.gateway = ReplayGateway(events, self.snapshots)
        self.snapshotter = ThreadSnapshotter(
            repository,
            events,
            self.snapshots,
            every_n_events=snapshot_every_events,
        )
        self.clock = clock
        self.cancel_poll_interval_sec = max(0.01, cancel_poll_interval_sec)
        self._tasks: dict[str, asyncio.Task] = {}
        self._cancel_events: dict[str, asyncio.Event] = {}

    # ------------------------------------------------------------------ setup
    async def create_session(
        self,
        *,
        user_id: str | None = None,
        tenant: str | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> SessionRecord:
        session = SessionRecord(
            session_id=new_id("sess"),
            user_id=user_id,
            tenant=tenant,
            metadata=dict(metadata or {}),
        )
        return await self.repository.create_session(session)

    async def create_thread(
        self,
        session_id: str,
        *,
        parent_thread_id: str | None = None,
        parent_tool_call_id: str | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> ThreadRecord:
        if await self.repository.load_session(session_id) is None:
            raise KeyError(f"unknown session: {session_id}")
        if (
            parent_thread_id is not None
            and await self.repository.load_thread(parent_thread_id) is None
        ):
            raise KeyError(f"unknown parent thread: {parent_thread_id}")
        thread = ThreadRecord(
            thread_id=new_id("th"),
            session_id=session_id,
            parent_thread_id=parent_thread_id,
            parent_tool_call_id=parent_tool_call_id,
            metadata=dict(metadata or {}),
        )
        return await self.repository.create_thread(thread)

    # ----------------------------------------------------------------- submit
    async def submit(
        self,
        thread_id: str,
        text: str,
        *,
        policy: SubmitPolicy = "queue",
        max_turns: int = 8,
        max_tool_calls: int = 20,
    ) -> TurnRecord:
        if policy not in ("queue", "cancel", "reject"):
            raise ValueError(f"unknown submit policy: {policy}")
        thread = await self.repository.load_thread(thread_id)
        if thread is None:
            raise KeyError(f"unknown thread: {thread_id}")
        turns = await self.repository.list_turns(thread_id)
        active = [
            turn for turn in turns if turn.status in ACTIVE_TURN_STATUSES
        ]
        if active and policy == "reject":
            raise ThreadBusyError(
                f"thread {thread_id} already runs turn {active[0].turn_id}"
            )
        if active and policy == "cancel":
            for turn in active:
                await self.cancel(turn.turn_id, hard=True)
        turn = TurnRecord(
            turn_id=new_id("tn"),
            thread_id=thread_id,
            input_text=text,
            trace_id=new_id("trace"),
            max_turns=max(1, max_turns),
            max_tool_calls=max(0, max_tool_calls),
        )
        await self.repository.create_turn(turn)
        await self._event(
            turn,
            "turn.queued",
            {"input_chars": len(text), "policy": policy},
        )
        return turn

    # ------------------------------------------------------------------- run
    async def run_turn(self, turn_id: str) -> TurnOutcome:
        turn = await self._require_turn(turn_id)
        if turn.status in TERMINAL_TURN_STATUSES:
            return TurnOutcome(turn=turn, status=turn.status)
        for other in await self.repository.list_turns(turn.thread_id):
            if (
                other.turn_id != turn_id
                and other.status in (
                    "running",
                    "waiting_input",
                    "waiting_human",
                )
            ):
                raise ThreadBusyError(
                    f"thread {turn.thread_id} is held by active turn "
                    f"{other.turn_id} ({other.status})"
                )

        grant = await self.leases.acquire(
            turn_id, self.owner, ttl_sec=self.lease_ttl_sec
        )
        flags = RunFlags()
        cancel_event = asyncio.Event()
        current = asyncio.current_task()
        self._cancel_events[turn_id] = cancel_event
        checkpoint_used = False
        base_turn_index = 0
        base_tool_calls = 0
        recorder: _EventRecorder | None = None
        heartbeat = self._start_heartbeat(grant, flags, current)
        watcher = self._start_cancel_watcher(
            turn_id, current, flags, cancel_event
        )
        try:
            turn = await self.repository.update_turn(
                turn_id, self._mark_running, expected_epoch=grant.epoch
            )
            await self._set_thread_active(turn.thread_id, turn_id)
            await self._event(
                turn, "turn.started", {"epoch": grant.epoch}
            )

            if turn.cancel_requested:
                flags.cancel_requested = True
                cancel_event.set()
                return await self._finalize(
                    turn=turn,
                    grant=grant,
                    flags=flags,
                    status="cancelled",
                    result=None,
                    checkpoint_used=False,
                    base_turn_index=0,
                    recorder=None,
                    error="RUN_CANCELLED",
                )
            if turn.pause_requested:
                flags.pause_requested = True
                flags.pause_reason = turn.pause_reason
                return await self._finalize(
                    turn=turn,
                    grant=grant,
                    flags=flags,
                    status="waiting_input",
                    result=None,
                    checkpoint_used=False,
                    base_turn_index=0,
                    recorder=None,
                )

            blocked = await self._reconcile_pending(turn, grant.epoch, flags)
            if flags.lease_lost:
                return await self._stale_outcome(turn_id, flags)
            if blocked:
                checkpoint = await self.repository.load_checkpoint(turn_id)
                return await self._finalize(
                    turn=turn,
                    grant=grant,
                    flags=flags,
                    status="waiting_human",
                    result=None,
                    checkpoint_used=checkpoint is not None,
                    base_turn_index=checkpoint.turn_index if checkpoint else 0,
                    base_tool_calls=checkpoint.tool_calls if checkpoint else 0,
                    recorder=None,
                )

            checkpoint = await self.repository.load_checkpoint(turn_id)
            base_turn_index = (
                checkpoint.turn_index if checkpoint is not None else 0
            )
            base_tool_calls = (
                checkpoint.tool_calls if checkpoint is not None else 0
            )
            checkpoint_used = checkpoint is not None
            if checkpoint is not None:
                messages = [
                    ChatMessage.from_dict(message)
                    for message in checkpoint.messages
                ]
            else:
                messages = await self._build_thread_context(turn.thread_id)

            if (
                checkpoint_used
                and messages
                and messages[-1].role == "assistant"
            ):
                if not messages[-1].tool_calls:
                    pending_writes = any(
                        intent.side_effect_level == "side_effect_write"
                        for intent in await self.journal.pending(turn_id)
                    )
                    if not turn.resume_inputs and not pending_writes:
                        return await self._finalize(
                            turn=turn,
                            grant=grant,
                            flags=flags,
                            status="completed",
                            result=None,
                            checkpoint_used=True,
                            base_turn_index=base_turn_index,
                            base_tool_calls=base_tool_calls,
                            recorder=None,
                            final_message=messages[-1],
                        )
                    if pending_writes:
                        # 未生效的写操作不能由历史最终回答证明完成。
                        messages.pop()
                else:
                    messages.pop()

            if base_turn_index >= turn.max_turns:
                return await self._finalize(
                    turn=turn,
                    grant=grant,
                    flags=flags,
                    status="failed",
                    result=None,
                    checkpoint_used=checkpoint_used,
                    base_turn_index=base_turn_index,
                    base_tool_calls=base_tool_calls,
                    recorder=None,
                    error="MAX_TURNS_EXCEEDED",
                )

            skip_initial = len(messages)
            if not checkpoint_used:
                messages.append(
                    ChatMessage(role="user", content=turn.input_text)
                )
            if turn.resume_inputs:
                inputs = list(turn.resume_inputs)
                messages.extend(
                    ChatMessage(role="user", content=text) for text in inputs
                )
                await self.repository.update_turn(
                    turn_id,
                    self._clear_resume_inputs,
                    expected_epoch=grant.epoch,
                )

            if self.system_prompt and (
                not messages or messages[0].role != "system"
            ):
                messages.insert(
                    0,
                    ChatMessage(role="system", content=self.system_prompt),
                )
                skip_initial += 1

            if not any(message.role != "system" for message in messages):
                messages.append(
                    ChatMessage(role="user", content=turn.input_text)
                )

            initial_usage = (
                Usage.from_dict(checkpoint.usage)
                if checkpoint is not None and checkpoint.usage
                else Usage()
            )
            if (
                self.compaction is not None
                and checkpoint is not None
                and checkpoint.compaction
            ):
                self.compaction.restore_state(
                    checkpoint.compaction, messages
                )

            remaining_turns = turn.max_turns - base_turn_index
            limits = HarnessLimits(
                max_turns=max(1, remaining_turns),
                max_tool_calls=max(
                    0, turn.max_tool_calls - base_tool_calls
                ),
                tool_timeout_sec=self.tool_timeout_sec,
                run_timeout_sec=self.run_timeout_sec,
            )

            recorder = _EventRecorder(
                self.repository,
                self.events,
                thread_id=turn.thread_id,
                turn_id=turn_id,
                skip_initial=skip_initial,
                base_tool_calls=base_tool_calls,
                flags=flags,
            )
            executor = JournaledToolExecutor(
                self.tools,
                self.journal,
                thread_id=turn.thread_id,
                turn_id=turn_id,
                epoch=grant.epoch,
                side_effects=self.side_effects,
                default_side_effect=self.default_side_effect,
                reconciler=self.reconciler,
                flags=flags,
                match_terminal_by_args=not checkpoint_used,
                emit=self._intent_emitter(turn, flags),
                is_cancelled=self._cancel_checker(
                    turn_id, flags, cancel_event
                ),
            )
            hooks = self._build_hooks(
                turn=turn,
                grant=grant,
                flags=flags,
                recorder=recorder,
                base_turn_index=base_turn_index,
                cancel_event=cancel_event,
            )
            if self.compaction is not None:
                # Compaction runs first so the checkpoint records the cursor
                # that the next LLM call will actually use.
                hooks = compose_hooks(self.compaction.as_hooks(), hooks)
            harness = AgentHarness(
                llm=self.llm,
                tools=executor,
                limits=limits,
                hooks=hooks,
                event_sink=recorder,
                initial_usage=initial_usage,
                cancel_event=cancel_event,
            )

            result: HarnessResult | None
            try:
                if messages and messages[-1].role in ("user", "tool"):
                    result = await harness.continue_(
                        messages, trace_id=turn.trace_id
                    )
                else:
                    result = await harness.run(
                        messages, trace_id=turn.trace_id
                    )
            except asyncio.CancelledError:
                flags.cancel_requested = True
                cancel_event.set()
                result = None

            if flags.lease_lost:
                return await self._stale_outcome(turn_id, flags)

            latest = await self.repository.load_turn(turn_id)
            if latest is not None and latest.cancel_requested:
                flags.cancel_requested = True
            if latest is not None and latest.pause_requested:
                flags.pause_requested = True
                flags.pause_reason = latest.pause_reason

            status, error = self._classify(flags, result)
            return await self._finalize(
                turn=turn,
                grant=grant,
                flags=flags,
                status=status,
                result=result,
                checkpoint_used=checkpoint_used,
                base_turn_index=base_turn_index,
                base_tool_calls=base_tool_calls,
                recorder=recorder,
                error=error,
            )
        except StaleEpochError as exc:
            flags.lease_lost = True
            flags.lease_error = f"{type(exc).__name__}: {str(exc)[:200]}"
            return await self._stale_outcome(turn_id, flags)
        except asyncio.CancelledError:
            flags.cancel_requested = True
            cancel_event.set()
            return await self._finalize(
                turn=turn,
                grant=grant,
                flags=flags,
                status="cancelled",
                result=None,
                checkpoint_used=checkpoint_used,
                base_turn_index=base_turn_index,
                base_tool_calls=base_tool_calls,
                recorder=recorder,
                error="RUN_CANCELLED",
            )
        except (LeaseHeldError, LeaseError):
            raise
        finally:
            background = [
                task for task in (heartbeat, watcher) if task is not None
            ]
            for task in background:
                task.cancel()
            if background:
                await asyncio.gather(*background, return_exceptions=True)
            self._cancel_events.pop(turn_id, None)
            try:
                await self.leases.release(grant)
            except Exception:
                logger.exception("failed to release lease for %s", turn_id)
            self._tasks.pop(turn_id, None)

    def launch(self, turn_id: str) -> asyncio.Task:
        task = asyncio.create_task(
            self.run_turn(turn_id), name=f"turn:{turn_id}"
        )
        self._tasks[turn_id] = task
        return task

    # --------------------------------------------------------------- control
    async def steer(self, turn_id: str, text: str) -> bool:
        if not text.strip():
            return False
        holder: dict[str, bool] = {}

        def enqueue(turn: TurnRecord) -> TurnRecord:
            if turn.status != "running":
                holder["ok"] = False
                return turn
            turn.steer_messages.append(text.strip())
            holder["ok"] = True
            return turn

        turn = await self.repository.update_turn(turn_id, enqueue)
        if not holder.get("ok"):
            return False
        await self._event(
            turn, "turn.steer", {"chars": len(text.strip())}
        )
        return True

    async def request_pause(
        self, turn_id: str, reason: str = ""
    ) -> bool:
        turn = await self._require_turn(turn_id)
        if turn.status in TERMINAL_TURN_STATUSES:
            return False

        def pause(turn: TurnRecord) -> TurnRecord:
            turn.pause_requested = True
            turn.pause_reason = reason[:300]
            return turn

        await self.repository.update_turn(turn_id, pause)
        await self._event(
            turn, "turn.pause_requested", {"reason": reason[:300]}
        )
        return True

    async def cancel(self, turn_id: str, *, hard: bool = True) -> bool:
        holder: dict[str, bool] = {}

        def cancel(turn: TurnRecord) -> TurnRecord:
            if turn.status in TERMINAL_TURN_STATUSES:
                holder["ok"] = False
                return turn
            if turn.status in ("queued", "waiting_input", "waiting_human"):
                turn.status = "cancelled"
                turn.ended_at = self.clock()
                turn.resume_token = None
            else:
                turn.cancel_requested = True
            holder["ok"] = True
            return turn

        turn = await self.repository.update_turn(turn_id, cancel)
        if not holder.get("ok"):
            return False
        await self._event(turn, "turn.cancel_requested", {"hard": hard})
        cancel_event = self._cancel_events.get(turn_id)
        if cancel_event is not None:
            cancel_event.set()
        if hard:
            task = self._tasks.get(turn_id)
            if task is not None and not task.done():
                task.cancel()
        return True

    async def resume_turn(
        self,
        turn_id: str,
        resume_token: str,
        *,
        input_text: str | None = None,
    ) -> TurnOutcome:
        turn = await self._require_turn(turn_id)
        if not resume_token or turn.resume_token != resume_token:
            raise ResumeTokenError(f"bad resume token for {turn_id}")
        if turn.status not in ("waiting_input", "waiting_human"):
            raise InvalidTurnState(
                f"turn {turn_id} is {turn.status}, not resumable"
            )
        turn = await self.repository.update_turn(
            turn_id, self._requeue(input_text)
        )
        await self._event(turn, "turn.resumed", {"with_input": bool(input_text)})
        return await self.run_turn(turn_id)

    async def resolve_intent(
        self,
        turn_id: str,
        tool_call_id: str,
        *,
        content: str,
        external_ref_id: str | None = None,
        note: str = "resolved by human",
    ) -> TurnRecord:
        turn = await self._require_turn(turn_id)
        if turn.status not in ("waiting_human", "waiting_input", "running"):
            raise InvalidTurnState(
                f"turn {turn_id} is {turn.status}; cannot resolve intent"
            )
        intent = await self.repository.load_intent(turn_id, tool_call_id)
        if intent is None:
            raise KeyError(f"unknown intent {tool_call_id} in {turn_id}")
        await self.journal.reconcile(
            intent,
            turn.epoch,
            content=content,
            external_ref_id=external_ref_id,
            note=note,
        )
        await self._patch_checkpoint_tool_result(
            turn_id, tool_call_id, content, epoch=turn.epoch
        )

        def mark_resolved(turn: TurnRecord) -> TurnRecord:
            turn.awaiting_human = [
                item for item in turn.awaiting_human if item != tool_call_id
            ]
            return turn

        updated = await self.repository.update_turn(
            turn_id, mark_resolved, expected_epoch=turn.epoch
        )
        await self._event(
            updated,
            "turn.intent_resolved",
            {"tool_call_id": tool_call_id},
        )
        return updated

    # -------------------------------------------------------------- recovery
    async def recover_turn(self, turn_id: str) -> TurnOutcome:
        turn = await self._require_turn(turn_id)
        if turn.status in TERMINAL_TURN_STATUSES:
            return TurnOutcome(turn=turn, status=turn.status)
        if turn.status == "waiting_input":
            return TurnOutcome(turn=turn, status="waiting_input")
        if turn.status == "running":
            live = (
                turn.lease_owner is not None
                and turn.lease_expire_at is not None
                and turn.lease_expire_at > self.clock()
            )
            if live and turn.lease_owner != self.owner:
                raise LeaseHeldError(
                    f"turn {turn_id} is still leased by {turn.lease_owner}"
                )

            def interrupt(current: TurnRecord) -> TurnRecord:
                current.status = "interrupted"
                current.lease_owner = None
                current.lease_expire_at = None
                current.ended_at = None
                return current

            turn = await self.repository.update_turn(turn_id, interrupt)
            await self._event(
                turn,
                "turn.interrupted",
                {"reason": "lease expired or owner lost"},
            )
        return await self.run_turn(turn_id)

    async def recover_thread(self, thread_id: str) -> list[TurnOutcome]:
        turns = await self.repository.list_turns(thread_id)
        waiting = [
            turn
            for turn in turns
            if turn.status in ("waiting_input", "waiting_human")
        ]
        if waiting:
            return [await self.recover_turn(waiting[0].turn_id)]
        outcomes: list[TurnOutcome] = []
        for turn in turns:
            if turn.status not in ("running", "interrupted", "queued"):
                continue
            try:
                outcome = await self.recover_turn(turn.turn_id)
            except (LeaseHeldError, LeaseError):
                break
            outcomes.append(outcome)
            if outcome.status != "completed":
                break
        return outcomes

    async def run_thread(self, thread_id: str) -> list[TurnOutcome]:
        turns = await self.repository.list_turns(thread_id)
        if any(
            turn.status in ("running", "waiting_input", "waiting_human")
            for turn in turns
        ):
            return []
        outcomes: list[TurnOutcome] = []
        for turn in turns:
            if turn.status != "queued":
                continue
            outcome = await self.run_turn(turn.turn_id)
            outcomes.append(outcome)
            if outcome.status != "completed":
                break
        return outcomes

    # ---------------------------------------------------------------- replay
    async def replay(
        self, thread_id: str, cursor: int = 0
    ) -> ReplayResult:
        return await self.gateway.replay(thread_id, cursor)

    async def resume(
        self, thread_id: str, *cursors: Any
    ) -> ReplayResult:
        return await self.gateway.resume(thread_id, *cursors)

    async def follow(
        self,
        thread_id: str,
        cursor: int = 0,
        *,
        poll_interval: float = 0.25,
        stop: asyncio.Event | None = None,
    ) -> AsyncIterator[EventFrame]:
        async for frame in self.gateway.follow(
            thread_id,
            cursor,
            poll_interval=poll_interval,
            stop=stop,
        ):
            yield frame

    async def stream_sse(
        self,
        thread_id: str,
        cursor: int = 0,
        *,
        poll_interval: float = 0.25,
        stop: asyncio.Event | None = None,
    ) -> AsyncIterator[str]:
        async for chunk in self.gateway.stream_sse(
            thread_id,
            cursor,
            poll_interval=poll_interval,
            stop=stop,
        ):
            yield chunk

    async def maintain_snapshots(
        self, thread_ids: Iterable[str], *, force: bool = False
    ) -> list[ThreadSnapshot]:
        """Capture due snapshots; call from a periodic sweeper, not per event."""

        captured: list[ThreadSnapshot] = []
        for thread_id in thread_ids:
            snapshot = await self.snapshotter.maybe_capture(
                thread_id, force=force
            )
            if snapshot is not None:
                captured.append(snapshot)
        return captured

    async def snapshot(
        self, thread_id: str
    ) -> ThreadSnapshot | None:
        return await self.snapshotter.capture(thread_id)

    # -------------------------------------------------------------- internal
    def _build_hooks(
        self,
        *,
        turn: TurnRecord,
        grant: LeaseGrant,
        flags: RunFlags,
        recorder: _EventRecorder,
        base_turn_index: int,
        cancel_event: asyncio.Event,
    ) -> HarnessHooks:
        async def before_llm(context):
            if flags.lease_lost:
                return HarnessStop(
                    kind="lease_lost",
                    status="stopped",
                    error="运行租约已丢失。",
                    attributes={"qiagent.circuit_breaker": "lease_lost"},
                )
            latest = await self.repository.load_turn(turn.turn_id)
            if latest is not None and (
                latest.cancel_requested or latest.status == "cancelled"
            ):
                flags.cancel_requested = True
                cancel_event.set()
                return HarnessStop(
                    kind="cancel",
                    status="stopped",
                    error="运行已取消。",
                    attributes={"qiagent.circuit_breaker": "cancelled"},
                )
            return None

        async def prepare_next_turn(
            snapshot: TurnSnapshot,
        ) -> None:
            if flags.lease_lost:
                return None
            cumulative_turn = base_turn_index + snapshot.turn
            checkpoint = TurnCheckpoint(
                checkpoint_id=new_id("cp"),
                thread_id=turn.thread_id,
                turn_id=turn.turn_id,
                epoch=grant.epoch,
                turn_index=cumulative_turn,
                messages=[
                    message.to_dict() for message in snapshot.messages
                ],
                tool_calls=recorder.tool_calls_seen,
                usage=snapshot.usage.to_dict(),
                compaction=(
                    self.compaction.export_state()
                    if self.compaction is not None
                    else {}
                ),
            )
            try:
                await self.repository.save_checkpoint(checkpoint)
                await self.repository.update_turn(
                    turn.turn_id,
                    lambda current: self._record_checkpoint(
                        current, cumulative_turn, recorder.tool_calls_seen
                    ),
                    expected_epoch=grant.epoch,
                )
            except StaleEpochError as exc:
                flags.lease_lost = True
                flags.lease_error = f"{type(exc).__name__}: {str(exc)[:200]}"
                return None
            await self._event(
                turn,
                "checkpoint.saved",
                {
                    "turn_index": cumulative_turn,
                    "tool_calls": recorder.tool_calls_seen,
                },
            )
            await self.snapshotter.maybe_capture(turn.thread_id)
            return None

        async def should_stop_after_turn(
            snapshot: TurnSnapshot,
        ) -> bool:
            if flags.lease_lost:
                return True
            latest = await self.repository.load_turn(turn.turn_id)
            if latest is None:
                return True
            if latest.cancel_requested:
                flags.cancel_requested = True
                cancel_event.set()
            if latest.pause_requested:
                flags.pause_requested = True
                flags.pause_reason = latest.pause_reason
            return bool(
                flags.cancel_requested
                or flags.pause_requested
                or flags.awaiting_human
            )

        async def get_steering_messages() -> list[ChatMessage]:
            if flags.lease_lost:
                return []
            holder: dict[str, list[str]] = {"texts": []}

            def consume(current: TurnRecord) -> TurnRecord:
                holder["texts"] = list(current.steer_messages)
                current.steer_messages.clear()
                return current

            try:
                await self.repository.update_turn(
                    turn.turn_id, consume, expected_epoch=grant.epoch
                )
            except StaleEpochError as exc:
                flags.lease_lost = True
                flags.lease_error = f"{type(exc).__name__}: {str(exc)[:200]}"
                return []
            return [
                ChatMessage(role="user", content=f"[steer] {text}")
                for text in holder["texts"]
            ]

        return HarnessHooks(
            before_llm=before_llm,
            prepare_next_turn=prepare_next_turn,
            should_stop_after_turn=should_stop_after_turn,
            get_steering_messages=get_steering_messages,
            transform_messages=self.transform_messages,
        )

    async def _build_thread_context(
        self, thread_id: str
    ) -> list[ChatMessage]:
        items = await self.repository.list_items(thread_id)
        messages = [
            ChatMessage.from_dict(item.payload["message"])
            for item in items
            if item.kind == "message"
            and isinstance(item.payload.get("message"), Mapping)
        ]
        messages = [
            message for message in messages if message.role != "system"
        ]
        if self.context_projector is not None:
            messages = list(self.context_projector(messages))
        else:
            messages = messages[-self.context_message_limit :]
        while messages and messages[0].role != "user":
            messages.pop(0)
        return messages

    async def _reconcile_pending(
        self,
        turn: TurnRecord,
        epoch: int,
        flags: RunFlags,
        *,
        completing: bool = False,
    ) -> bool:
        blocked = False
        for intent in await self.journal.list(turn.turn_id):
            if flags.cancel_requested or flags.lease_lost:
                return blocked
            if intent.status not in ("planned", "dispatched", "uncertain") and not (
                intent.status == "failed"
                and intent.side_effect_level == "side_effect_write"
            ):
                continue
            if completing and intent.side_effect_level != "side_effect_write":
                continue
            decision = await self.journal.decide(intent, self.reconciler)
            if decision.action == "replay":
                try:
                    await self.journal.reconcile(
                        intent,
                        epoch,
                        content=decision.content
                        or (intent.result_content or ""),
                        external_ref_id=decision.external_ref_id,
                        note=decision.reason,
                    )
                    await self._patch_checkpoint_tool_result(
                        turn.turn_id,
                        intent.tool_call_id,
                        decision.content or (intent.result_content or ""),
                        epoch=epoch,
                    )
                except StaleEpochError as exc:
                    flags.lease_lost = True
                    flags.lease_error = (
                        f"{type(exc).__name__}: {str(exc)[:200]}"
                    )
                    return True
                await self._event(
                    turn,
                    "tool.intent.reconciled",
                    {
                        "tool_call_id": intent.tool_call_id,
                        "reason": decision.reason,
                    },
                )
            elif decision.action == "wait_human":
                try:
                    await self.journal.mark_uncertain(
                        intent, epoch, decision.reason
                    )
                except StaleEpochError as exc:
                    flags.lease_lost = True
                    flags.lease_error = (
                        f"{type(exc).__name__}: {str(exc)[:200]}"
                    )
                    return True
                if intent.tool_call_id not in flags.awaiting_human:
                    flags.awaiting_human.append(intent.tool_call_id)
                await self._event(
                    turn,
                    "tool.intent.uncertain",
                    {
                        "tool_call_id": intent.tool_call_id,
                        "reason": decision.reason,
                    },
                )
                blocked = True
            elif intent.status != "planned":
                try:
                    await self.journal.reset_for_retry(
                        intent, epoch, decision.reason
                    )
                except StaleEpochError as exc:
                    flags.lease_lost = True
                    flags.lease_error = (
                        f"{type(exc).__name__}: {str(exc)[:200]}"
                    )
                    return True
            if completing and decision.action == "execute":
                # 可安全重试不等于已有执行成功的证据。
                if intent.tool_call_id not in flags.awaiting_human:
                    flags.awaiting_human.append(intent.tool_call_id)
                blocked = True
        return blocked

    async def _finalize(self, **kwargs) -> TurnOutcome:
        inner = asyncio.create_task(self._finalize_impl(**kwargs))
        while True:
            try:
                return await asyncio.shield(inner)
            except asyncio.CancelledError:
                if inner.done():
                    return inner.result()

    async def _finalize_impl(
        self,
        *,
        turn: TurnRecord,
        grant: LeaseGrant,
        flags: RunFlags,
        status: TurnStatus,
        result: HarnessResult | None,
        checkpoint_used: bool,
        base_turn_index: int,
        recorder: _EventRecorder | None,
        base_tool_calls: int = 0,
        error: str | None = None,
        final_message: ChatMessage | None = None,
    ) -> TurnOutcome:
        if flags.lease_lost:
            return await self._stale_outcome(turn.turn_id, flags)

        if result is not None and result.messages:
            checkpoint = TurnCheckpoint(
                checkpoint_id=new_id("cp"),
                thread_id=turn.thread_id,
                turn_id=turn.turn_id,
                epoch=grant.epoch,
                turn_index=base_turn_index + result.turns,
                messages=[
                    message.to_dict() for message in result.messages
                ],
                tool_calls=(
                    recorder.tool_calls_seen
                    if recorder is not None
                    else base_tool_calls
                ),
                usage=result.usage.to_dict(),
                compaction=(
                    self.compaction.export_state()
                    if self.compaction is not None
                    else {}
                ),
            )
            try:
                await self.repository.save_checkpoint(checkpoint)
            except StaleEpochError as exc:
                flags.lease_lost = True
                flags.lease_error = (
                    f"{type(exc).__name__}: {str(exc)[:200]}"
                )
                return await self._stale_outcome(turn.turn_id, flags)

        latest = await self.repository.load_turn(turn.turn_id)
        if flags.cancel_requested or (
            latest is not None
            and (latest.cancel_requested or latest.status == "cancelled")
        ):
            flags.cancel_requested = True
            status, error = "cancelled", "RUN_CANCELLED"
        elif status == "completed":
            # 两条完成路径都必须验证持久化写意图。
            blocked = await self._reconcile_pending(
                turn, grant.epoch, flags, completing=True
            )
            if flags.lease_lost:
                return await self._stale_outcome(turn.turn_id, flags)
            if blocked:
                status, error = "waiting_human", None

        summary = None
        if final_message is not None:
            summary = final_message.content[:500]
        elif result is not None and result.final_message is not None:
            final_message = result.final_message
            summary = final_message.content[:500]
        if error is None and status == "failed" and result is not None:
            error = result.error or result.status

        def apply(current: TurnRecord) -> TurnRecord:
            nonlocal status, error
            # Cancellation can arrive while the shielded finalizer reconciles.
            if (
                flags.cancel_requested
                or current.cancel_requested
                or current.status == "cancelled"
            ):
                status, error = "cancelled", "RUN_CANCELLED"
            current.status = status
            current.error = error
            current.result_summary = summary
            if status in ("waiting_input", "waiting_human"):
                current.resume_token = new_id("resume")
                if status == "waiting_human":
                    current.awaiting_human = list(flags.awaiting_human)
                else:
                    current.pause_reason = flags.pause_reason
            else:
                current.resume_token = None
                current.awaiting_human = []
                current.ended_at = self.clock()
            if result is not None:
                current.checkpoint_turn_index = (
                    base_turn_index + result.turns
                )
                if recorder is not None:
                    current.checkpoint_tool_calls = recorder.tool_calls_seen
            return current

        try:
            turn = await self.repository.update_turn(
                turn.turn_id, apply, expected_epoch=grant.epoch
            )
        except StaleEpochError as exc:
            flags.lease_lost = True
            flags.lease_error = f"{type(exc).__name__}: {str(exc)[:200]}"
            return await self._stale_outcome(turn.turn_id, flags)

        await self._clear_thread_active(turn.thread_id, turn.turn_id)
        event_type = {
            "completed": "turn.finished",
            "failed": "turn.failed",
            "cancelled": "turn.cancelled",
            "waiting_input": "turn.waiting",
            "waiting_human": "turn.waiting",
        }.get(status, "turn.updated")
        await self._event(
            turn,
            event_type,
            {
                "status": status,
                "error": error,
                "resume_token": turn.resume_token,
                "awaiting_human": list(turn.awaiting_human),
            },
        )
        await self.snapshotter.maybe_capture(turn.thread_id, force=True)
        return TurnOutcome(
            turn=turn,
            status=status,
            result=result,
            final_message=final_message,
            checkpoint_used=checkpoint_used,
        )

    def _classify(
        self, flags: RunFlags, result: HarnessResult | None
    ) -> tuple[TurnStatus, str | None]:
        if flags.cancel_requested:
            return "cancelled", "RUN_CANCELLED"
        if flags.awaiting_human:
            return "waiting_human", None
        if result is None:
            return "cancelled", "RUN_CANCELLED"
        if flags.pause_requested:
            return "waiting_input", None
        if result.status == "completed":
            return "completed", None
        if result.status == "stopped":
            return "cancelled", "RUN_STOPPED"
        return "failed", result.error or result.status

    async def _stale_outcome(
        self, turn_id: str, flags: RunFlags
    ) -> TurnOutcome:
        current = await self.repository.load_turn(turn_id)
        if current is None:
            raise KeyError(f"unknown turn: {turn_id}")
        return TurnOutcome(
            turn=current,
            status=current.status,
            checkpoint_used=False,
            lease_lost=True,
        )

    async def _patch_checkpoint_tool_result(
        self, turn_id: str, tool_call_id: str, content: str, *, epoch: int
    ) -> None:
        checkpoint = await self.repository.load_checkpoint(turn_id)
        if checkpoint is None:
            return
        changed = False
        for message in checkpoint.messages:
            if (
                message.get("role") == "tool"
                and message.get("tool_call_id") == tool_call_id
            ):
                message["content"] = content
                message["is_error"] = False
                changed = True
        if changed:
            checkpoint.epoch = epoch
            await self.repository.save_checkpoint(checkpoint)

    def _intent_emitter(
        self, turn: TurnRecord, flags: RunFlags
    ) -> Callable[[str, Mapping[str, Any]], Awaitable[None]]:
        async def emit(kind: str, payload: Mapping[str, Any]) -> None:
            if flags.lease_lost:
                return
            try:
                full = payload.get("intent")
                if isinstance(full, Mapping):
                    if kind == "tool.intent":
                        await self.repository.append_item(
                            turn.thread_id,
                            turn.turn_id,
                            "tool_intent",
                            dict(full),
                        )
                    safe = dict(payload)
                    safe["intent"] = _intent_event_card(full)
                    await self._event(turn, kind, safe)
                    return
                await self._event(turn, kind, payload)
            except Exception:
                logger.exception("intent event emit failed for %s", kind)

        return emit

    def _cancel_checker(
        self,
        turn_id: str,
        flags: RunFlags,
        cancel_event: asyncio.Event,
    ):
        async def is_cancelled() -> bool:
            if flags.cancel_requested or flags.lease_lost:
                cancel_event.set()
                return True
            latest = await self.repository.load_turn(turn_id)
            if latest is None:
                return False
            if latest.cancel_requested or latest.status == "cancelled":
                flags.cancel_requested = True
                cancel_event.set()
                return True
            return False

        return is_cancelled

    def _start_cancel_watcher(
        self,
        turn_id: str,
        task: asyncio.Task | None,
        flags: RunFlags,
        cancel_event: asyncio.Event,
    ) -> asyncio.Task | None:
        if task is None:
            return None

        async def watch() -> None:
            while not task.done():
                await asyncio.sleep(self.cancel_poll_interval_sec)
                if flags.cancel_requested or flags.lease_lost:
                    return
                try:
                    latest = await self.repository.load_turn(turn_id)
                except asyncio.CancelledError:
                    raise
                except Exception:
                    logger.exception(
                        "cancel watcher failed to read turn %s", turn_id
                    )
                    continue
                if latest is None:
                    return
                if latest.cancel_requested or latest.status == "cancelled":
                    flags.cancel_requested = True
                    cancel_event.set()
                    if not task.done():
                        task.cancel()
                    return

        return asyncio.create_task(watch(), name=f"cancel-watch:{turn_id}")

    def _start_heartbeat(
        self,
        grant: LeaseGrant,
        flags: RunFlags,
        task: asyncio.Task | None = None,
    ) -> asyncio.Task | None:
        if not self.heartbeat_interval_sec:
            return None

        def on_lost(exc: BaseException) -> None:
            flags.lease_lost = True
            flags.lease_error = f"{type(exc).__name__}: {str(exc)[:200]}"
            if task is not None and not task.done():
                task.cancel()

        return self.leases.heartbeat(
            grant,
            interval_sec=self.heartbeat_interval_sec,
            ttl_sec=self.lease_ttl_sec,
            on_lost=on_lost,
        )

    async def _event(
        self, turn: TurnRecord, event_type: str, payload: Mapping[str, Any]
    ) -> None:
        await self.events.append(
            turn.thread_id, event_type, payload, turn_id=turn.turn_id
        )

    async def _set_thread_active(
        self, thread_id: str, turn_id: str
    ) -> None:
        thread = await self.repository.load_thread(thread_id)
        if thread is None:
            return
        thread.active_turn_id = turn_id
        await self.repository.save_thread(thread)

    async def _clear_thread_active(
        self, thread_id: str, turn_id: str
    ) -> None:
        thread = await self.repository.load_thread(thread_id)
        if thread is None or thread.active_turn_id != turn_id:
            return
        thread.active_turn_id = None
        await self.repository.save_thread(thread)

    async def _require_turn(self, turn_id: str) -> TurnRecord:
        turn = await self.repository.load_turn(turn_id)
        if turn is None:
            raise KeyError(f"unknown turn: {turn_id}")
        return turn

    def _mark_running(self, turn: TurnRecord) -> TurnRecord:
        turn.status = "running"
        turn.error = None
        turn.ended_at = None
        if turn.started_at is None:
            turn.started_at = self.clock()
        return turn

    def _record_checkpoint(
        self, turn: TurnRecord, turn_index: int, tool_calls: int
    ) -> TurnRecord:
        turn.checkpoint_turn_index = turn_index
        turn.checkpoint_tool_calls = tool_calls
        return turn

    def _clear_resume_inputs(self, turn: TurnRecord) -> TurnRecord:
        turn.resume_inputs.clear()
        return turn

    def _requeue(
        self, input_text: str | None
    ) -> Callable[[TurnRecord], TurnRecord]:
        def requeue(turn: TurnRecord) -> TurnRecord:
            turn.status = "queued"
            turn.ended_at = None
            turn.resume_token = None
            turn.pause_requested = False
            turn.pause_reason = ""
            if input_text and input_text.strip():
                turn.resume_inputs.append(input_text.strip())
            return turn

        return requeue


def _intent_event_card(intent: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "intent_id": intent.get("intent_id"),
        "turn_id": intent.get("turn_id"),
        "tool_call_id": intent.get("tool_call_id"),
        "tool_name": intent.get("tool_name"),
        "side_effect_level": intent.get("side_effect_level"),
        "status": intent.get("status"),
        "attempt_count": intent.get("attempt_count"),
        "external_ref_id": intent.get("external_ref_id"),
        "is_error": intent.get("is_error"),
        "result_preview": (intent.get("result_content") or "")[:300],
    }


__all__ = ["DurableTurnRunner", "SubmitPolicy", "TurnOutcome"]
