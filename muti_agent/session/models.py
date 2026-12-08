"""Domain records for the durable Session / Thread / Turn state machine.

Layering mirrors the production runtime design:

* ``SessionRecord``  -- tenant, user, environment, cross-thread memory index.
* ``ThreadRecord``   -- one independent context line; single-writer serial.
* ``TurnRecord``     -- one execution lifecycle (queue / run / wait / done).
* ``ItemRecord``     -- append-only atomic step inside a turn.
* ``ToolIntent``     -- write-ahead record for a tool call with a side effect.
* ``TurnCheckpoint`` -- execution resume point (not user-visible).
* ``ThreadSnapshot`` -- materialised client view used by replay fallback.
* ``EventFrame``     -- monotonic event in the replay stream.
"""

from __future__ import annotations

import time
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, Literal

TurnStatus = Literal[
    "queued",
    "running",
    "waiting_input",
    "waiting_human",
    "completed",
    "failed",
    "cancelled",
    "interrupted",
]
TERMINAL_TURN_STATUSES: tuple[TurnStatus, ...] = (
    "completed",
    "failed",
    "cancelled",
)
ACTIVE_TURN_STATUSES: tuple[TurnStatus, ...] = (
    "queued",
    "running",
    "waiting_input",
    "waiting_human",
)

ThreadStatus = Literal["active", "completed", "archived"]

IntentStatus = Literal[
    "planned",
    "dispatched",
    "committed",
    "failed",
    "uncertain",
    "reconciled",
]
SideEffectLevel = Literal["read_only", "idempotent_write", "side_effect_write"]

ItemKind = Literal[
    "message", "reasoning", "tool_intent", "tool_result", "control", "checkpoint"
]

SNAPSHOT_EVENT = "snapshot.sync"


def new_id(prefix: str) -> str:
    import uuid

    return f"{prefix}_{uuid.uuid4().hex[:16]}"


@dataclass
class SessionRecord:
    session_id: str
    user_id: str | None = None
    tenant: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
    created_at: float = field(default_factory=time.time)
    updated_at: float = field(default_factory=time.time)

    def to_dict(self) -> dict[str, Any]:
        return {
            "session_id": self.session_id,
            "user_id": self.user_id,
            "tenant": self.tenant,
            "metadata": dict(self.metadata),
            "created_at": self.created_at,
            "updated_at": self.updated_at,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> SessionRecord:
        return cls(
            session_id=str(data["session_id"]),
            user_id=data.get("user_id"),
            tenant=data.get("tenant"),
            metadata=dict(data.get("metadata") or {}),
            created_at=float(data.get("created_at", time.time())),
            updated_at=float(data.get("updated_at", time.time())),
        )


@dataclass
class ThreadRecord:
    thread_id: str
    session_id: str
    parent_thread_id: str | None = None
    parent_tool_call_id: str | None = None
    status: ThreadStatus = "active"
    active_turn_id: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
    created_at: float = field(default_factory=time.time)
    updated_at: float = field(default_factory=time.time)

    def to_dict(self) -> dict[str, Any]:
        return {
            "thread_id": self.thread_id,
            "session_id": self.session_id,
            "parent_thread_id": self.parent_thread_id,
            "parent_tool_call_id": self.parent_tool_call_id,
            "status": self.status,
            "active_turn_id": self.active_turn_id,
            "metadata": dict(self.metadata),
            "created_at": self.created_at,
            "updated_at": self.updated_at,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ThreadRecord:
        return cls(
            thread_id=str(data["thread_id"]),
            session_id=str(data["session_id"]),
            parent_thread_id=data.get("parent_thread_id"),
            parent_tool_call_id=data.get("parent_tool_call_id"),
            status=data.get("status", "active"),
            active_turn_id=data.get("active_turn_id"),
            metadata=dict(data.get("metadata") or {}),
            created_at=float(data.get("created_at", time.time())),
            updated_at=float(data.get("updated_at", time.time())),
        )


@dataclass
class TurnRecord:
    turn_id: str
    thread_id: str
    input_text: str
    status: TurnStatus = "queued"
    trace_id: str = ""
    epoch: int = 0
    lease_owner: str | None = None
    lease_expire_at: float | None = None
    cancel_requested: bool = False
    pause_requested: bool = False
    pause_reason: str = ""
    resume_token: str | None = None
    resume_inputs: list[str] = field(default_factory=list)
    steer_messages: list[str] = field(default_factory=list)
    awaiting_human: list[str] = field(default_factory=list)
    max_turns: int = 8
    max_tool_calls: int = 20
    checkpoint_turn_index: int = 0
    checkpoint_tool_calls: int = 0
    result_summary: str | None = None
    error: str | None = None
    created_at: float = field(default_factory=time.time)
    updated_at: float = field(default_factory=time.time)
    started_at: float | None = None
    ended_at: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "turn_id": self.turn_id,
            "thread_id": self.thread_id,
            "input_text": self.input_text,
            "status": self.status,
            "trace_id": self.trace_id,
            "epoch": self.epoch,
            "lease_owner": self.lease_owner,
            "lease_expire_at": self.lease_expire_at,
            "cancel_requested": self.cancel_requested,
            "pause_requested": self.pause_requested,
            "pause_reason": self.pause_reason,
            "resume_token": self.resume_token,
            "resume_inputs": list(self.resume_inputs),
            "steer_messages": list(self.steer_messages),
            "awaiting_human": list(self.awaiting_human),
            "max_turns": self.max_turns,
            "max_tool_calls": self.max_tool_calls,
            "checkpoint_turn_index": self.checkpoint_turn_index,
            "checkpoint_tool_calls": self.checkpoint_tool_calls,
            "result_summary": self.result_summary,
            "error": self.error,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "started_at": self.started_at,
            "ended_at": self.ended_at,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> TurnRecord:
        return cls(
            turn_id=str(data["turn_id"]),
            thread_id=str(data["thread_id"]),
            input_text=str(data.get("input_text", "")),
            status=data.get("status", "queued"),
            trace_id=str(data.get("trace_id", "")),
            epoch=int(data.get("epoch", 0)),
            lease_owner=data.get("lease_owner"),
            lease_expire_at=data.get("lease_expire_at"),
            cancel_requested=bool(data.get("cancel_requested", False)),
            pause_requested=bool(data.get("pause_requested", False)),
            pause_reason=str(data.get("pause_reason", "")),
            resume_token=data.get("resume_token"),
            resume_inputs=[str(item) for item in data.get("resume_inputs", [])],
            steer_messages=[str(item) for item in data.get("steer_messages", [])],
            awaiting_human=[
                str(item) for item in data.get("awaiting_human", [])
            ],
            max_turns=int(data.get("max_turns", 8)),
            max_tool_calls=int(data.get("max_tool_calls", 20)),
            checkpoint_turn_index=int(data.get("checkpoint_turn_index", 0)),
            checkpoint_tool_calls=int(data.get("checkpoint_tool_calls", 0)),
            result_summary=data.get("result_summary"),
            error=data.get("error"),
            created_at=float(data.get("created_at", time.time())),
            updated_at=float(data.get("updated_at", time.time())),
            started_at=data.get("started_at"),
            ended_at=data.get("ended_at"),
        )


@dataclass
class ItemRecord:
    item_id: str
    thread_id: str
    turn_id: str
    seq: int
    kind: ItemKind
    payload: dict[str, Any] = field(default_factory=dict)
    created_at: float = field(default_factory=time.time)

    def to_dict(self) -> dict[str, Any]:
        return {
            "item_id": self.item_id,
            "thread_id": self.thread_id,
            "turn_id": self.turn_id,
            "seq": self.seq,
            "kind": self.kind,
            "payload": dict(self.payload),
            "created_at": self.created_at,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ItemRecord:
        return cls(
            item_id=str(data["item_id"]),
            thread_id=str(data["thread_id"]),
            turn_id=str(data["turn_id"]),
            seq=int(data["seq"]),
            kind=data.get("kind", "message"),
            payload=dict(data.get("payload") or {}),
            created_at=float(data.get("created_at", time.time())),
        )


@dataclass
class ToolIntent:
    intent_id: str
    thread_id: str
    turn_id: str
    tool_call_id: str
    step_seq: int
    epoch: int
    tool_name: str
    side_effect_level: SideEffectLevel
    idempotency_key: str
    arguments: dict[str, Any] = field(default_factory=dict)
    status: IntentStatus = "planned"
    attempt_count: int = 0
    external_ref_id: str | None = None
    result_content: str | None = None
    is_error: bool = False
    note: str = ""
    dispatched_at: float | None = None
    created_at: float = field(default_factory=time.time)
    updated_at: float = field(default_factory=time.time)

    def to_dict(self) -> dict[str, Any]:
        return {
            "intent_id": self.intent_id,
            "thread_id": self.thread_id,
            "turn_id": self.turn_id,
            "tool_call_id": self.tool_call_id,
            "step_seq": self.step_seq,
            "epoch": self.epoch,
            "tool_name": self.tool_name,
            "side_effect_level": self.side_effect_level,
            "idempotency_key": self.idempotency_key,
            "arguments": dict(self.arguments),
            "status": self.status,
            "attempt_count": self.attempt_count,
            "external_ref_id": self.external_ref_id,
            "result_content": self.result_content,
            "is_error": self.is_error,
            "note": self.note,
            "dispatched_at": self.dispatched_at,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ToolIntent:
        return cls(
            intent_id=str(data["intent_id"]),
            thread_id=str(data["thread_id"]),
            turn_id=str(data["turn_id"]),
            tool_call_id=str(data["tool_call_id"]),
            step_seq=int(data.get("step_seq", 0)),
            epoch=int(data.get("epoch", 0)),
            tool_name=str(data["tool_name"]),
            side_effect_level=data.get("side_effect_level", "read_only"),
            idempotency_key=str(data["idempotency_key"]),
            arguments=dict(data.get("arguments") or {}),
            status=data.get("status", "planned"),
            attempt_count=int(data.get("attempt_count", 0)),
            external_ref_id=data.get("external_ref_id"),
            result_content=data.get("result_content"),
            is_error=bool(data.get("is_error", False)),
            note=str(data.get("note", "")),
            dispatched_at=data.get("dispatched_at"),
            created_at=float(data.get("created_at", time.time())),
            updated_at=float(data.get("updated_at", time.time())),
        )


@dataclass
class TurnCheckpoint:
    checkpoint_id: str
    thread_id: str
    turn_id: str
    epoch: int
    turn_index: int
    messages: list[dict[str, Any]] = field(default_factory=list)
    tool_calls: int = 0
    usage: dict[str, Any] = field(default_factory=dict)
    compaction: dict[str, Any] = field(default_factory=dict)
    created_at: float = field(default_factory=time.time)

    def to_dict(self) -> dict[str, Any]:
        return {
            "checkpoint_id": self.checkpoint_id,
            "thread_id": self.thread_id,
            "turn_id": self.turn_id,
            "epoch": self.epoch,
            "turn_index": self.turn_index,
            "messages": [dict(message) for message in self.messages],
            "tool_calls": self.tool_calls,
            "usage": dict(self.usage),
            "compaction": dict(self.compaction),
            "created_at": self.created_at,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> TurnCheckpoint:
        return cls(
            checkpoint_id=str(data["checkpoint_id"]),
            thread_id=str(data["thread_id"]),
            turn_id=str(data["turn_id"]),
            epoch=int(data.get("epoch", 0)),
            turn_index=int(data.get("turn_index", 0)),
            messages=[
                dict(message)
                for message in data.get("messages", [])
                if isinstance(message, Mapping)
            ],
            tool_calls=int(data.get("tool_calls", 0)),
            usage=dict(data.get("usage") or {}),
            compaction=dict(data.get("compaction") or {}),
            created_at=float(data.get("created_at", time.time())),
        )


@dataclass
class ThreadSnapshot:
    snapshot_id: str
    thread_id: str
    seq: int
    turn_id: str | None = None
    state: dict[str, Any] = field(default_factory=dict)
    created_at: float = field(default_factory=time.time)

    def to_dict(self) -> dict[str, Any]:
        return {
            "snapshot_id": self.snapshot_id,
            "thread_id": self.thread_id,
            "seq": self.seq,
            "turn_id": self.turn_id,
            "state": dict(self.state),
            "created_at": self.created_at,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ThreadSnapshot:
        return cls(
            snapshot_id=str(data["snapshot_id"]),
            thread_id=str(data["thread_id"]),
            seq=int(data.get("seq", 0)),
            turn_id=data.get("turn_id"),
            state=dict(data.get("state") or {}),
            created_at=float(data.get("created_at", time.time())),
        )


@dataclass(frozen=True)
class EventFrame:
    seq: int
    thread_id: str
    turn_id: str | None
    type: str
    payload: Mapping[str, Any] = field(default_factory=dict)
    at: float = field(default_factory=time.time)

    def to_dict(self) -> dict[str, Any]:
        return {
            "seq": self.seq,
            "thread_id": self.thread_id,
            "turn_id": self.turn_id,
            "type": self.type,
            "payload": dict(self.payload),
            "at": self.at,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> EventFrame:
        return cls(
            seq=int(data["seq"]),
            thread_id=str(data["thread_id"]),
            turn_id=data.get("turn_id"),
            type=str(data["type"]),
            payload=dict(data.get("payload") or {}),
            at=float(data.get("at", time.time())),
        )

    def to_sse(self) -> str:
        import json

        body = json.dumps(self.to_dict(), ensure_ascii=False)
        return f"id: {self.seq}\nevent: {self.type}\ndata: {body}\n\n"
