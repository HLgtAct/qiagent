"""Persistence for sessions, threads, turns, items, intents, checkpoints.

Two implementations share one protocol:

* ``InMemoryRepository`` -- tests and single-process demos.
* ``JsonFileRepository`` -- crash-safe local files: JSON documents written with
  ``os.replace`` and append-only JSONL item logs.

The file repository is single-host by design. Cross-process ownership is
enforced by the turn lease and fencing token, not by file locks.
"""

from __future__ import annotations

import json
import os
import re
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any, Protocol

from .errors import StaleEpochError
from .locks import KeyLocks
from .models import (
    ItemKind,
    ItemRecord,
    SessionRecord,
    ThreadRecord,
    ToolIntent,
    TurnCheckpoint,
    TurnRecord,
    new_id,
)

TurnMutator = Callable[[TurnRecord], TurnRecord | None]


class SessionRepository(Protocol):
    async def create_session(self, session: SessionRecord) -> SessionRecord: ...

    async def load_session(self, session_id: str) -> SessionRecord | None: ...

    async def create_thread(self, thread: ThreadRecord) -> ThreadRecord: ...

    async def load_thread(self, thread_id: str) -> ThreadRecord | None: ...

    async def save_thread(self, thread: ThreadRecord) -> None: ...

    async def create_turn(self, turn: TurnRecord) -> TurnRecord: ...

    async def load_turn(self, turn_id: str) -> TurnRecord | None: ...

    async def save_turn(
        self, turn: TurnRecord, *, expected_epoch: int | None = None
    ) -> None: ...

    async def update_turn(
        self,
        turn_id: str,
        mutate: TurnMutator,
        *,
        expected_epoch: int | None = None,
    ) -> TurnRecord: ...

    async def list_turns(self, thread_id: str) -> list[TurnRecord]: ...

    async def append_item(
        self,
        thread_id: str,
        turn_id: str,
        kind: ItemKind,
        payload: Mapping[str, Any],
    ) -> ItemRecord: ...

    async def list_items(
        self, thread_id: str, *, after_seq: int = 0
    ) -> list[ItemRecord]: ...

    async def save_intent(
        self, intent: ToolIntent, *, expected_epoch: int | None = None
    ) -> None: ...

    async def load_intent(
        self, turn_id: str, tool_call_id: str
    ) -> ToolIntent | None: ...

    async def list_intents(self, turn_id: str) -> list[ToolIntent]: ...

    async def save_checkpoint(self, checkpoint: TurnCheckpoint) -> None: ...

    async def load_checkpoint(self, turn_id: str) -> TurnCheckpoint | None: ...


def _safe(value: str) -> str:
    safe = re.sub(r"[^A-Za-z0-9_.-]", "_", value)
    return safe[:120] or "_"


def _copy(record: Any) -> Any:
    return type(record).from_dict(record.to_dict())


class InMemoryRepository:
    def __init__(self, *, locks: KeyLocks | None = None) -> None:
        self.locks = locks or KeyLocks()
        self._sessions: dict[str, SessionRecord] = {}
        self._threads: dict[str, ThreadRecord] = {}
        self._turns: dict[str, TurnRecord] = {}
        self._items: dict[str, list[ItemRecord]] = {}
        self._intents: dict[tuple[str, str], ToolIntent] = {}
        self._checkpoints: dict[str, TurnCheckpoint] = {}

    async def create_session(self, session: SessionRecord) -> SessionRecord:
        self._sessions[session.session_id] = _copy(session)
        return _copy(session)

    async def load_session(self, session_id: str) -> SessionRecord | None:
        found = self._sessions.get(session_id)
        return _copy(found) if found is not None else None

    async def create_thread(self, thread: ThreadRecord) -> ThreadRecord:
        self._threads[thread.thread_id] = _copy(thread)
        return _copy(thread)

    async def load_thread(self, thread_id: str) -> ThreadRecord | None:
        found = self._threads.get(thread_id)
        return _copy(found) if found is not None else None

    async def save_thread(self, thread: ThreadRecord) -> None:
        thread.updated_at = _now()
        self._threads[thread.thread_id] = _copy(thread)

    async def create_turn(self, turn: TurnRecord) -> TurnRecord:
        if turn.turn_id in self._turns:
            raise ValueError(f"turn already exists: {turn.turn_id}")
        self._turns[turn.turn_id] = _copy(turn)
        return _copy(turn)

    async def load_turn(self, turn_id: str) -> TurnRecord | None:
        found = self._turns.get(turn_id)
        return _copy(found) if found is not None else None

    async def save_turn(
        self, turn: TurnRecord, *, expected_epoch: int | None = None
    ) -> None:
        async with self.locks.get(f"turn:{turn.turn_id}"):
            self._save_turn_locked(turn, expected_epoch)

    def _save_turn_locked(
        self, turn: TurnRecord, expected_epoch: int | None
    ) -> None:
        stored = self._turns.get(turn.turn_id)
        if expected_epoch is not None and (
            stored is None or stored.epoch != expected_epoch
        ):
            raise StaleEpochError(
                f"turn {turn.turn_id} epoch changed before write"
            )
        turn.updated_at = _now()
        self._turns[turn.turn_id] = _copy(turn)

    async def update_turn(
        self,
        turn_id: str,
        mutate: TurnMutator,
        *,
        expected_epoch: int | None = None,
    ) -> TurnRecord:
        async with self.locks.get(f"turn:{turn_id}"):
            stored = self._turns.get(turn_id)
            if stored is None:
                raise KeyError(f"unknown turn: {turn_id}")
            if expected_epoch is not None and stored.epoch != expected_epoch:
                raise StaleEpochError(
                    f"turn {turn_id} epoch {stored.epoch} != {expected_epoch}"
                )
            working = _copy(stored)
            outcome = mutate(working)
            updated = outcome if outcome is not None else working
            updated.updated_at = _now()
            self._turns[turn_id] = _copy(updated)
            return _copy(updated)

    async def list_turns(self, thread_id: str) -> list[TurnRecord]:
        turns = [
            _copy(turn)
            for turn in self._turns.values()
            if turn.thread_id == thread_id
        ]
        return sorted(turns, key=lambda turn: turn.created_at)

    async def append_item(
        self,
        thread_id: str,
        turn_id: str,
        kind: ItemKind,
        payload: Mapping[str, Any],
    ) -> ItemRecord:
        async with self.locks.get(f"thread:{thread_id}"):
            items = self._items.setdefault(thread_id, [])
            seq = (items[-1].seq + 1) if items else 1
            item = ItemRecord(
                item_id=new_id("it"),
                thread_id=thread_id,
                turn_id=turn_id,
                seq=seq,
                kind=kind,
                payload=dict(payload),
            )
            items.append(item)
            return _copy(item)

    async def list_items(
        self, thread_id: str, *, after_seq: int = 0
    ) -> list[ItemRecord]:
        return [
            _copy(item)
            for item in self._items.get(thread_id, [])
            if item.seq > after_seq
        ]

    async def save_intent(
        self, intent: ToolIntent, *, expected_epoch: int | None = None
    ) -> None:
        async with self.locks.get(f"turn:{intent.turn_id}"):
            turn = self._turns.get(intent.turn_id)
            if expected_epoch is not None and (
                turn is None or turn.epoch != expected_epoch
            ):
                raise StaleEpochError(
                    f"intent {intent.intent_id} epoch changed before write"
                )
            intent.updated_at = _now()
            self._intents[(intent.turn_id, intent.tool_call_id)] = _copy(intent)

    async def load_intent(
        self, turn_id: str, tool_call_id: str
    ) -> ToolIntent | None:
        found = self._intents.get((turn_id, tool_call_id))
        return _copy(found) if found is not None else None

    async def list_intents(self, turn_id: str) -> list[ToolIntent]:
        return sorted(
            (
                _copy(intent)
                for (owner, _), intent in self._intents.items()
                if owner == turn_id
            ),
            key=lambda intent: (intent.step_seq, intent.created_at),
        )

    async def save_checkpoint(self, checkpoint: TurnCheckpoint) -> None:
        async with self.locks.get(f"turn:{checkpoint.turn_id}"):
            turn = self._turns.get(checkpoint.turn_id)
            if turn is not None and turn.epoch != checkpoint.epoch:
                raise StaleEpochError(
                    f"checkpoint for {checkpoint.turn_id} epoch "
                    f"{checkpoint.epoch} != {turn.epoch}"
                )
            self._checkpoints[checkpoint.turn_id] = _copy(checkpoint)

    async def load_checkpoint(self, turn_id: str) -> TurnCheckpoint | None:
        found = self._checkpoints.get(turn_id)
        return _copy(found) if found is not None else None


class JsonFileRepository:
    def __init__(self, root: str | Path, *, locks: KeyLocks | None = None) -> None:
        self.root = Path(root)
        self.locks = locks or KeyLocks()
        self._item_seq: dict[str, int] = {}

    def _path(self, *parts: str) -> Path:
        return self.root.joinpath(*parts)

    def _thread_dir(self, thread_id: str) -> Path:
        return self._path("threads", _safe(thread_id))

    def _turn_path(self, turn_id: str) -> Path:
        return self._path("turns", f"{_safe(turn_id)}.json")

    def _intent_path(self, turn_id: str, tool_call_id: str) -> Path:
        return self._path(
            "intents", _safe(turn_id), f"{_safe(tool_call_id)}.json"
        )

    async def create_session(self, session: SessionRecord) -> SessionRecord:
        _write_json(self._path("sessions", f"{_safe(session.session_id)}.json"), session.to_dict())
        return _copy(session)

    async def load_session(self, session_id: str) -> SessionRecord | None:
        data = _read_json(self._path("sessions", f"{_safe(session_id)}.json"))
        return SessionRecord.from_dict(data) if data else None

    async def create_thread(self, thread: ThreadRecord) -> ThreadRecord:
        _write_json(
            self._path("threads", f"{_safe(thread.thread_id)}.json"),
            thread.to_dict(),
        )
        return _copy(thread)

    async def load_thread(self, thread_id: str) -> ThreadRecord | None:
        data = _read_json(
            self._path("threads", f"{_safe(thread_id)}.json")
        )
        return ThreadRecord.from_dict(data) if data else None

    async def save_thread(self, thread: ThreadRecord) -> None:
        thread.updated_at = _now()
        _write_json(
            self._path("threads", f"{_safe(thread.thread_id)}.json"),
            thread.to_dict(),
        )

    async def create_turn(self, turn: TurnRecord) -> TurnRecord:
        async with self.locks.get(f"thread:{turn.thread_id}"):
            _write_json(self._turn_path(turn.turn_id), turn.to_dict())
            index_path = self._thread_dir(turn.thread_id) / "turns.json"
            index = _read_json(index_path) or {"turn_ids": []}
            ids = list(index.get("turn_ids", []))
            if turn.turn_id not in ids:
                ids.append(turn.turn_id)
            _write_json(index_path, {"turn_ids": ids})
        return _copy(turn)

    async def load_turn(self, turn_id: str) -> TurnRecord | None:
        data = _read_json(self._turn_path(turn_id))
        return TurnRecord.from_dict(data) if data else None

    async def save_turn(
        self, turn: TurnRecord, *, expected_epoch: int | None = None
    ) -> None:
        async with self.locks.get(f"turn:{turn.turn_id}"):
            self._save_turn_locked(turn, expected_epoch)

    def _save_turn_locked(
        self, turn: TurnRecord, expected_epoch: int | None
    ) -> None:
        stored = _read_json(self._turn_path(turn.turn_id))
        if expected_epoch is not None and (
            stored is None or int(stored.get("epoch", 0)) != expected_epoch
        ):
            raise StaleEpochError(
                f"turn {turn.turn_id} epoch changed before write"
            )
        turn.updated_at = _now()
        _write_json(self._turn_path(turn.turn_id), turn.to_dict())

    async def update_turn(
        self,
        turn_id: str,
        mutate: TurnMutator,
        *,
        expected_epoch: int | None = None,
    ) -> TurnRecord:
        async with self.locks.get(f"turn:{turn_id}"):
            data = _read_json(self._turn_path(turn_id))
            if data is None:
                raise KeyError(f"unknown turn: {turn_id}")
            stored = TurnRecord.from_dict(data)
            if expected_epoch is not None and stored.epoch != expected_epoch:
                raise StaleEpochError(
                    f"turn {turn_id} epoch {stored.epoch} != {expected_epoch}"
                )
            outcome = mutate(stored)
            updated = outcome if outcome is not None else stored
            updated.updated_at = _now()
            _write_json(self._turn_path(turn_id), updated.to_dict())
            return _copy(updated)

    async def list_turns(self, thread_id: str) -> list[TurnRecord]:
        index = _read_json(self._thread_dir(thread_id) / "turns.json") or {}
        turns: list[TurnRecord] = []
        for turn_id in index.get("turn_ids", []):
            data = _read_json(self._turn_path(str(turn_id)))
            if data:
                turns.append(TurnRecord.from_dict(data))
        return sorted(turns, key=lambda turn: turn.created_at)

    async def append_item(
        self,
        thread_id: str,
        turn_id: str,
        kind: ItemKind,
        payload: Mapping[str, Any],
    ) -> ItemRecord:
        async with self.locks.get(f"thread:{thread_id}"):
            path = self._thread_dir(thread_id) / "items.jsonl"
            if thread_id not in self._item_seq:
                self._item_seq[thread_id] = max(
                    (
                        int(record.get("seq", 0))
                        for record in _read_jsonl(path)
                    ),
                    default=0,
                )
            seq = self._item_seq[thread_id] + 1
            item = ItemRecord(
                item_id=new_id("it"),
                thread_id=thread_id,
                turn_id=turn_id,
                seq=seq,
                kind=kind,
                payload=dict(payload),
            )
            _append_jsonl(path, item.to_dict())
            self._item_seq[thread_id] = seq
            return _copy(item)

    async def list_items(
        self, thread_id: str, *, after_seq: int = 0
    ) -> list[ItemRecord]:
        records = _read_jsonl(self._thread_dir(thread_id) / "items.jsonl")
        return [
            ItemRecord.from_dict(record)
            for record in records
            if int(record.get("seq", 0)) > after_seq
        ]

    async def save_intent(
        self, intent: ToolIntent, *, expected_epoch: int | None = None
    ) -> None:
        async with self.locks.get(f"turn:{intent.turn_id}"):
            turn_data = _read_json(self._turn_path(intent.turn_id))
            if expected_epoch is not None and (
                turn_data is None
                or int(turn_data.get("epoch", 0)) != expected_epoch
            ):
                raise StaleEpochError(
                    f"intent {intent.intent_id} epoch changed before write"
                )
            intent.updated_at = _now()
            _write_json(
                self._intent_path(intent.turn_id, intent.tool_call_id),
                intent.to_dict(),
            )

    async def load_intent(
        self, turn_id: str, tool_call_id: str
    ) -> ToolIntent | None:
        data = _read_json(self._intent_path(turn_id, tool_call_id))
        return ToolIntent.from_dict(data) if data else None

    async def list_intents(self, turn_id: str) -> list[ToolIntent]:
        directory = self._path("intents", _safe(turn_id))
        if not directory.is_dir():
            return []
        intents = [
            ToolIntent.from_dict(data)
            for path in directory.glob("*.json")
            if (data := _read_json(path)) is not None
        ]
        return sorted(
            intents, key=lambda intent: (intent.step_seq, intent.created_at)
        )

    async def save_checkpoint(self, checkpoint: TurnCheckpoint) -> None:
        async with self.locks.get(f"turn:{checkpoint.turn_id}"):
            turn_data = _read_json(self._turn_path(checkpoint.turn_id))
            if (
                turn_data is not None
                and int(turn_data.get("epoch", 0)) != checkpoint.epoch
            ):
                raise StaleEpochError(
                    f"checkpoint for {checkpoint.turn_id} epoch "
                    f"{checkpoint.epoch} != {turn_data.get('epoch')}"
                )
            _write_json(
                self._path("checkpoints", f"{_safe(checkpoint.turn_id)}.json"),
                checkpoint.to_dict(),
            )

    async def load_checkpoint(self, turn_id: str) -> TurnCheckpoint | None:
        data = _read_json(
            self._path("checkpoints", f"{_safe(turn_id)}.json")
        )
        return TurnCheckpoint.from_dict(data) if data else None


def _now() -> float:
    import time

    return time.time()


def _read_json(path: Path) -> dict[str, Any] | None:
    try:
        raw = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        return None
    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        return None
    return data if isinstance(data, dict) else None


def _write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(
        f".{path.name}.tmp-{os.getpid()}-{new_id('w')}"
    )
    temp.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    os.replace(temp, path)


def _append_jsonl(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(payload, ensure_ascii=False) + "\n")


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    try:
        raw = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        return []
    records: list[dict[str, Any]] = []
    for line in raw.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            data = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(data, dict):
            records.append(data)
    return records


__all__ = [
    "InMemoryRepository",
    "JsonFileRepository",
    "SessionRepository",
    "TurnMutator",
]
