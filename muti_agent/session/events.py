"""Monotonic event stream, cursor replay, and snapshot fallback.

Execution and delivery are decoupled: the runner appends fine-grained events
with a per-thread monotonic ``seq``; a gateway (SSE/WS) only reads. A client
that reconnects with ``Last-Event-ID``/``cursor`` either gets the missed hot
events or a ``snapshot.sync`` frame followed by increments when the hot window
was truncated or the client is too far behind.
"""

from __future__ import annotations

import asyncio
import json
import os
from collections import deque
from collections.abc import AsyncIterator, Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, Protocol

from .locks import KeyLocks
from .models import (
    EventFrame,
    SNAPSHOT_EVENT,
    ThreadRecord,
    ThreadSnapshot,
    ToolIntent,
    TurnRecord,
    new_id,
)
from .store import SessionRepository


class EventArchive(Protocol):
    def append(self, thread_id: str, frame: EventFrame) -> None: ...

    def load(self, thread_id: str) -> list[EventFrame]: ...


class JsonlEventArchive:
    """Cold audit log for every event; harmless when absent."""

    def __init__(self, root: str | Path) -> None:
        self.root = Path(root)

    def _path(self, thread_id: str) -> Path:
        safe = "".join(
            ch if ch.isalnum() or ch in "_.-" else "_" for ch in thread_id
        )[:120] or "_"
        return self.root / "threads" / safe / "events.jsonl"

    def append(self, thread_id: str, frame: EventFrame) -> None:
        path = self._path(thread_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as handle:
            handle.write(
                json.dumps(frame.to_dict(), ensure_ascii=False) + "\n"
            )

    def load(self, thread_id: str) -> list[EventFrame]:
        try:
            raw = self._path(thread_id).read_text(encoding="utf-8")
        except FileNotFoundError:
            return []
        frames: list[EventFrame] = []
        for line in raw.splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                data = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(data, dict):
                frames.append(EventFrame.from_dict(data))
        frames.sort(key=lambda frame: frame.seq)
        return frames


class DurableEventLog:
    def __init__(
        self,
        *,
        hot_limit: int = 2000,
        archive: EventArchive | None = None,
        locks: KeyLocks | None = None,
    ) -> None:
        if hot_limit < 1:
            raise ValueError("hot_limit must be >= 1")
        self.hot_limit = hot_limit
        self.archive = archive
        self.locks = locks or KeyLocks()
        self._hot: dict[str, deque[EventFrame]] = {}
        self._latest: dict[str, int] = {}
        self._loaded: set[str] = set()

    async def append(
        self,
        thread_id: str,
        event_type: str,
        payload: Mapping[str, Any] | None = None,
        *,
        turn_id: str | None = None,
    ) -> EventFrame:
        async with self.locks.get(f"events:{thread_id}"):
            self._ensure_loaded(thread_id)
            seq = self._latest.get(thread_id, 0) + 1
            frame = EventFrame(
                seq=seq,
                thread_id=thread_id,
                turn_id=turn_id,
                type=event_type,
                payload=dict(payload or {}),
            )
            if self.archive is not None:
                self.archive.append(thread_id, frame)
            hot = self._hot.setdefault(thread_id, deque())
            hot.append(frame)
            while len(hot) > self.hot_limit:
                hot.popleft()
            self._latest[thread_id] = seq
            return frame

    async def latest_seq(self, thread_id: str) -> int:
        self._ensure_loaded(thread_id)
        return self._latest.get(thread_id, 0)

    async def min_hot_seq(self, thread_id: str) -> int:
        self._ensure_loaded(thread_id)
        hot = self._hot.get(thread_id)
        if not hot:
            return self._latest.get(thread_id, 0) + 1
        return hot[0].seq

    async def hot_size(self, thread_id: str) -> int:
        self._ensure_loaded(thread_id)
        return len(self._hot.get(thread_id, ()))

    async def has_gap(self, thread_id: str, cursor: int) -> bool:
        """True when events ``(cursor, min_hot_seq)`` were evicted."""

        recent = await self.min_hot_seq(thread_id)
        return cursor < recent - 1

    async def read(
        self,
        thread_id: str,
        *,
        after_seq: int = 0,
        limit: int | None = None,
    ) -> list[EventFrame]:
        async with self.locks.get(f"events:{thread_id}"):
            self._ensure_loaded(thread_id)
            hot = self._hot.get(thread_id)
            if not hot:
                return []
            frames = [frame for frame in hot if frame.seq > after_seq]
            if limit is not None:
                frames = frames[: max(0, limit)]
            return frames

    async def replay_from_archive(
        self, thread_id: str, *, after_seq: int = 0
    ) -> list[EventFrame]:
        if self.archive is None:
            return []
        return [
            frame
            for frame in self.archive.load(thread_id)
            if frame.seq > after_seq
        ]

    def _ensure_loaded(self, thread_id: str) -> None:
        if thread_id in self._loaded:
            return
        self._loaded.add(thread_id)
        if self.archive is None:
            return
        frames = self.archive.load(thread_id)
        if not frames:
            return
        hot = deque(frames[-self.hot_limit :])
        self._hot[thread_id] = hot
        self._latest[thread_id] = max(frame.seq for frame in frames)


class SnapshotStore(Protocol):
    async def save(self, snapshot: ThreadSnapshot) -> None: ...

    async def latest(self, thread_id: str) -> ThreadSnapshot | None: ...

    async def get(
        self, thread_id: str, seq: int
    ) -> ThreadSnapshot | None: ...


class InMemorySnapshotStore:
    def __init__(self, *, keep_latest: int | None = 3) -> None:
        if keep_latest is not None and keep_latest < 1:
            raise ValueError("keep_latest must be >= 1 or None")
        self.keep_latest = keep_latest
        self._items: dict[str, dict[int, ThreadSnapshot]] = {}

    async def save(self, snapshot: ThreadSnapshot) -> None:
        by_seq = self._items.setdefault(snapshot.thread_id, {})
        by_seq[snapshot.seq] = snapshot
        if self.keep_latest is not None and len(by_seq) > self.keep_latest:
            for old_seq in sorted(by_seq)[: -self.keep_latest]:
                del by_seq[old_seq]

    async def latest(self, thread_id: str) -> ThreadSnapshot | None:
        by_seq = self._items.get(thread_id) or {}
        if not by_seq:
            return None
        return by_seq[max(by_seq)]

    async def get(
        self, thread_id: str, seq: int
    ) -> ThreadSnapshot | None:
        return (self._items.get(thread_id) or {}).get(seq)


class JsonFileSnapshotStore:
    def __init__(
        self,
        root: str | Path,
        *,
        locks: KeyLocks | None = None,
        keep_latest: int | None = 3,
    ) -> None:
        if keep_latest is not None and keep_latest < 1:
            raise ValueError("keep_latest must be >= 1 or None")
        self.root = Path(root)
        self.locks = locks or KeyLocks()
        self.keep_latest = keep_latest

    def _path(self, thread_id: str, seq: int) -> Path:
        safe = "".join(
            ch if ch.isalnum() or ch in "_.-" else "_" for ch in thread_id
        )[:120] or "_"
        return self.root / "threads" / safe / "snapshots" / f"{seq:012d}.json"

    async def save(self, snapshot: ThreadSnapshot) -> None:
        async with self.locks.get(f"snapshots:{snapshot.thread_id}"):
            path = self._path(snapshot.thread_id, snapshot.seq)
            path.parent.mkdir(parents=True, exist_ok=True)
            temp = path.with_name(
                f".{path.name}.tmp-{os.getpid()}-{new_id('w')}"
            )
            temp.write_text(
                json.dumps(snapshot.to_dict(), ensure_ascii=False),
                encoding="utf-8",
            )
            os.replace(temp, path)
            self._prune(path.parent)

    def _prune(self, directory: Path) -> None:
        if self.keep_latest is None:
            return
        files = sorted(directory.glob("*.json"), reverse=True)
        for stale in files[self.keep_latest :]:
            try:
                stale.unlink()
            except OSError:
                continue

    async def latest(self, thread_id: str) -> ThreadSnapshot | None:
        async with self.locks.get(f"snapshots:{thread_id}"):
            directory = self._path(thread_id, 0).parent
            if not directory.is_dir():
                return None
            files = sorted(directory.glob("*.json"), reverse=True)
            if not files:
                return None
            return self._load(files[0])

    async def get(
        self, thread_id: str, seq: int
    ) -> ThreadSnapshot | None:
        async with self.locks.get(f"snapshots:{thread_id}"):
            path = self._path(thread_id, seq)
            return self._load(path) if path.exists() else None

    @staticmethod
    def _load(path: Path) -> ThreadSnapshot | None:
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return None
        return ThreadSnapshot.from_dict(data) if isinstance(data, dict) else None


ReplayMode = Literal["snapshot", "incremental", "cold_start", "truncated", "empty"]


@dataclass(frozen=True)
class ReplayResult:
    thread_id: str
    mode: ReplayMode
    frames: tuple[EventFrame, ...]
    last_seq: int
    snapshot_seq: int | None = None
    # Hot window was truncated; frames are rebuilt from snapshot + cold archive
    # when available, otherwise they start at the surviving hot boundary.
    truncated: bool = False

    def to_sse(self) -> str:
        return "".join(frame.to_sse() for frame in self.frames)


class ReplayGateway:
    def __init__(
        self,
        events: DurableEventLog,
        snapshots: SnapshotStore,
        *,
        max_lag: int = 2000,
    ) -> None:
        self.events = events
        self.snapshots = snapshots
        self.max_lag = max(1, max_lag)

    async def replay(
        self, thread_id: str, cursor: int = 0
    ) -> ReplayResult:
        cursor = max(0, int(cursor))
        latest = await self.events.latest_seq(thread_id)
        snapshot = await self.snapshots.latest(thread_id)
        if latest == 0 and snapshot is None:
            return ReplayResult(thread_id, "empty", (), 0)

        gap = await self.events.has_gap(thread_id, cursor)
        lagged = snapshot is not None and latest - cursor > self.max_lag
        wants_snapshot = cursor == 0 or gap or lagged

        if wants_snapshot and snapshot is not None:
            snapshot_frame = _snapshot_frame(snapshot)
            after = max(cursor, snapshot.seq)
            deltas = await self._read_after(thread_id, after)
            frames = [snapshot_frame, *deltas]
            return ReplayResult(
                thread_id,
                "snapshot",
                tuple(frames),
                last_seq=max(latest, snapshot.seq),
                snapshot_seq=snapshot.seq,
                truncated=gap,
            )

        if cursor == 0:
            min_seq = await self.events.min_hot_seq(thread_id)
            frames = await self._read_after(thread_id, 0)
            truncated = min_seq > 1
            return ReplayResult(
                thread_id,
                "truncated" if truncated else "cold_start",
                tuple(frames),
                latest,
                truncated=truncated,
            )

        frames = await self._read_after(thread_id, cursor)
        return ReplayResult(
            thread_id,
            "truncated" if gap else "incremental",
            tuple(frames),
            latest,
            truncated=gap,
        )

    async def resume(
        self, thread_id: str, *cursors: Any
    ) -> ReplayResult:
        """Replay using ``Last-Event-ID`` / query cursor values directly."""

        return await self.replay(thread_id, parse_cursor(*cursors))

    async def follow(
        self,
        thread_id: str,
        cursor: int = 0,
        *,
        poll_interval: float = 0.25,
        stop: asyncio.Event | None = None,
    ) -> AsyncIterator[EventFrame]:
        """Replay from ``cursor``, then tail new frames until ``stop`` is set.

        A slow consumer can fall out of the hot window.  When that happens the
        gateway re-syncs from the snapshot/cold archive instead of silently
        skipping the evicted range.  Frames are not deduplicated here; the
        client ``ClientCursor`` owns that.
        """

        interval = max(0.001, float(poll_interval))
        initial = await self.replay(thread_id, cursor)
        last = max(0, int(cursor))
        for frame in initial.frames:
            if frame.seq <= last:
                continue
            last = frame.seq
            yield frame

        while stop is None or not stop.is_set():
            frames = await self._read_after(thread_id, last)
            if await self.events.has_gap(thread_id, last):
                # The hot window moved while we were reading.  Replay is the
                # authoritative path: snapshot first, then archive/hot tails.
                resync = await self.replay(thread_id, last)
                frames = [
                    frame for frame in resync.frames if frame.seq > last
                ]
            if not frames:
                await asyncio.sleep(interval)
                continue
            for frame in frames:
                if frame.seq <= last:
                    continue
                last = frame.seq
                yield frame

    async def stream_sse(
        self,
        thread_id: str,
        cursor: int = 0,
        *,
        poll_interval: float = 0.25,
        stop: asyncio.Event | None = None,
    ) -> AsyncIterator[str]:
        """SSE-ready frames; each chunk carries ``id``, ``event`` and ``data``."""

        async for frame in self.follow(
            thread_id,
            cursor,
            poll_interval=poll_interval,
            stop=stop,
        ):
            yield frame.to_sse()

    async def _read_after(
        self, thread_id: str, after_seq: int
    ) -> list[EventFrame]:
        """Prefer the hot window; fall back to the cold archive to avoid holes.

        A snapshot can be older than ``min_hot_seq`` when a long turn fills the
        hot window before the next turn-boundary snapshot. Reading only the hot
        window would drop ``(snapshot_seq, min_hot_seq)``; the append-only
        archive is authoritative and fills that gap.
        """

        if await self.events.has_gap(thread_id, after_seq):
            archived = await self.events.replay_from_archive(
                thread_id, after_seq=after_seq
            )
            if archived:
                return archived
        return await self.events.read(thread_id, after_seq=after_seq)


def parse_cursor(*values: Any) -> int:
    """Read ``Last-Event-ID`` / query ``cursor`` robustly (first valid wins)."""

    for value in values:
        if value is None or value == "":
            continue
        try:
            return max(0, int(str(value).strip()))
        except (TypeError, ValueError):
            continue
    return 0


@dataclass
class ClientCursor:
    """Client-side idempotency: drop frames at or below ``applied_seq``."""

    applied_seq: int = 0
    seen: list[EventFrame] = field(default_factory=list)

    def accept(self, frames: Iterable[EventFrame]) -> list[EventFrame]:
        accepted: list[EventFrame] = []
        for frame in frames:
            if frame.seq <= self.applied_seq:
                continue
            self.applied_seq = frame.seq
            accepted.append(frame)
            self.seen.append(frame)
        return accepted


def _thread_view(thread: ThreadRecord | None) -> dict[str, Any] | None:
    if thread is None:
        return None
    return {
        "thread_id": thread.thread_id,
        "session_id": thread.session_id,
        "parent_thread_id": thread.parent_thread_id,
        "parent_tool_call_id": thread.parent_tool_call_id,
        "status": thread.status,
        "active_turn_id": thread.active_turn_id,
        "created_at": thread.created_at,
        "updated_at": thread.updated_at,
    }


def _turn_view(turn: TurnRecord) -> dict[str, Any]:
    return {
        "turn_id": turn.turn_id,
        "status": turn.status,
        "input_preview": turn.input_text[:300],
        "error": turn.error,
        "result_summary": turn.result_summary,
        "awaiting_human": list(turn.awaiting_human),
        "pause_reason": turn.pause_reason,
        "created_at": turn.created_at,
        "updated_at": turn.updated_at,
        "started_at": turn.started_at,
        "ended_at": turn.ended_at,
    }


def _intent_view(intent: ToolIntent) -> dict[str, Any]:
    return {
        "intent_id": intent.intent_id,
        "turn_id": intent.turn_id,
        "tool_call_id": intent.tool_call_id,
        "tool_name": intent.tool_name,
        "side_effect_level": intent.side_effect_level,
        "status": intent.status,
        "attempt_count": intent.attempt_count,
        "external_ref_id": intent.external_ref_id,
        "is_error": intent.is_error,
        "result_preview": (intent.result_content or "")[:300],
        "created_at": intent.created_at,
        "updated_at": intent.updated_at,
    }


def _snapshot_frame(snapshot: ThreadSnapshot) -> EventFrame:
    return EventFrame(
        seq=snapshot.seq,
        thread_id=snapshot.thread_id,
        turn_id=snapshot.turn_id,
        type=SNAPSHOT_EVENT,
        payload={
            "snapshot_id": snapshot.snapshot_id,
            "snapshot_seq_id": snapshot.seq,
            "state": dict(snapshot.state),
        },
        at=snapshot.created_at,
    )


class ThreadSnapshotter:
    """Materialise the client view from the append-only item log and intents.

    It runs at turn boundaries (single writer), so ``seq`` and content are
    aligned. Events after the captured ``seq`` remain in the hot stream and are
    appended by the gateway on reconnect.
    """

    def __init__(
        self,
        repository: SessionRepository,
        events: DurableEventLog,
        snapshots: SnapshotStore,
        *,
        every_n_events: int = 50,
        message_limit: int = 200,
    ) -> None:
        self.repository = repository
        self.events = events
        self.snapshots = snapshots
        self.every_n_events = max(1, every_n_events)
        self.message_limit = max(1, message_limit)

    async def maybe_capture(
        self, thread_id: str, *, force: bool = False
    ) -> ThreadSnapshot | None:
        latest = await self.events.latest_seq(thread_id)
        if latest == 0:
            return None
        previous = await self.snapshots.latest(thread_id)
        if not force and previous is not None:
            previous_seq = previous.seq
            if latest - previous_seq < self.every_n_events:
                # No snapshot is the real fallback hole.  A snapshot that has
                # fallen behind the hot window is also too old to replay from.
                if not await self.events.has_gap(thread_id, previous_seq):
                    return None
        return await self.capture(thread_id)

    async def capture(self, thread_id: str) -> ThreadSnapshot | None:
        latest = await self.events.latest_seq(thread_id)
        if latest == 0:
            return None
        thread = await self.repository.load_thread(thread_id)
        turns = await self.repository.list_turns(thread_id)
        items = await self.repository.list_items(thread_id)
        messages = [
            dict(item.payload.get("message") or {})
            for item in items
            if item.kind == "message"
        ][-self.message_limit :]
        tool_cards: dict[str, dict[str, Any]] = {}
        intents: list[dict[str, Any]] = []
        for turn in turns:
            for intent in await self.repository.list_intents(turn.turn_id):
                intents.append(_intent_view(intent))
                tool_cards[intent.tool_call_id] = {
                    "tool_name": intent.tool_name,
                    "status": intent.status,
                    "side_effect_level": intent.side_effect_level,
                    "external_ref_id": intent.external_ref_id,
                    "result_preview": (intent.result_content or "")[:300],
                }
        active_turn = next(
            (
                turn
                for turn in reversed(turns)
                if turn.status in ("running", "waiting_input", "waiting_human")
            ),
            turns[-1] if turns else None,
        )
        state = {
            "thread": _thread_view(thread),
            "turns": [_turn_view(turn) for turn in turns],
            "messages": messages,
            "tool_cards": tool_cards,
            "intents": intents,
            "counts": {
                "turns": len(turns),
                "messages": len(messages),
                "intents": len(intents),
                "items": len(items),
            },
        }
        snapshot = ThreadSnapshot(
            snapshot_id=new_id("snap"),
            thread_id=thread_id,
            seq=latest,
            turn_id=active_turn.turn_id if active_turn else None,
            state=state,
        )
        await self.snapshots.save(snapshot)
        return snapshot


__all__ = [
    "ClientCursor",
    "DurableEventLog",
    "EventArchive",
    "InMemorySnapshotStore",
    "JsonFileSnapshotStore",
    "JsonlEventArchive",
    "ReplayGateway",
    "ReplayResult",
    "SnapshotStore",
    "ThreadSnapshotter",
    "parse_cursor",
]
