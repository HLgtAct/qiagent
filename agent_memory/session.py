"""会话树日志：append-only JSONL + byId + leaf 指针，账本的真值载体。"""
from __future__ import annotations

import json
import os
import time
import uuid
from dataclasses import dataclass
from typing import Callable

from .ledger import FactRecord, fact_from_dict


@dataclass
class Entry:
    id: str
    parent_id: str | None
    ts: float
    type: str
    data: dict


@dataclass(frozen=True)
class ContextItem:
    entry_id: str | None
    message: dict
    kind: str = "message"


class SessionStore:
    def __init__(
        self,
        path: str,
        cwd: str | None = None,
        version: int = 1,
        id_factory: Callable[[], str] | None = None,
        clock: Callable[[], float] | None = None,
    ) -> None:
        self.path = path
        self.cwd = cwd or os.getcwd()
        self.version = version
        self._by_id: dict[str, Entry] = {}
        self._leaf_id: str | None = None
        self._id_factory = id_factory or (lambda: uuid.uuid4().hex[:12])
        self._clock = clock or time.time
        self._header_written = False

    def now(self) -> float:
        return self._clock()

    def _write_header(self) -> None:
        header = {
            "type": "session",
            "id": self._id_factory(),
            "cwd": self.cwd,
            "version": self.version,
        }
        with open(self.path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(header, ensure_ascii=False) + "\n")
        self._header_written = True

    def append(self, entry_type: str, data: dict) -> str:
        if not self._header_written:
            self._write_header()
        entry = Entry(self._id_factory(), self._leaf_id, self._clock(), entry_type, dict(data))
        line = {
            "id": entry.id,
            "parent_id": entry.parent_id,
            "ts": entry.ts,
            "type": entry.type,
            "data": entry.data,
        }
        with open(self.path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(line, ensure_ascii=False) + "\n")
        self._by_id[entry.id] = entry
        self._leaf_id = entry.id
        return entry.id

    def load(self, path: str) -> None:
        self.path = path
        self._by_id = {}
        self._leaf_id = None
        self._header_written = False
        with open(path, "r", encoding="utf-8") as fh:
            lines = [line for line in fh.read().splitlines() if line.strip()]
        if not lines:
            raise ValueError("会话文件为空，缺 header")
        try:
            header = json.loads(lines[0])
        except json.JSONDecodeError as exc:
            raise ValueError("header 不是合法 JSON") from exc
        if not isinstance(header, dict) or header.get("type") != "session":
            raise ValueError("header 非法：type 必须为 session")
        self.cwd = header.get("cwd", self.cwd)
        self.version = header.get("version", self.version)
        self._header_written = True
        for line in lines[1:]:
            try:
                raw = json.loads(line)
                entry = Entry(
                    raw["id"],
                    raw.get("parent_id"),
                    float(raw["ts"]),
                    raw["type"],
                    raw.get("data") or {},
                )
            except (json.JSONDecodeError, KeyError, TypeError, ValueError):
                continue
            self._by_id[entry.id] = entry
            self._leaf_id = entry.id

    def branch(self) -> list[Entry]:
        out: list[Entry] = []
        seen: set[str] = set()
        current = self._by_id.get(self._leaf_id) if self._leaf_id else None
        while current is not None and current.id not in seen:
            out.append(current)
            seen.add(current.id)
            current = self._by_id.get(current.parent_id) if current.parent_id else None
        out.reverse()
        return out

    def branch_index(self) -> dict[str, Entry]:
        return {entry.id: entry for entry in self.branch()}

    def fork(self, entry_id: str) -> None:
        if entry_id not in self._by_id:
            raise KeyError(f"未知 entry: {entry_id}")
        self._leaf_id = entry_id

    def fact_records(self) -> list[FactRecord]:
        return [fact_from_dict(entry.data) for entry in self.branch() if entry.type == "fact"]

    def _slice_from(self, path: list[Entry], first_kept_id: str | None) -> list[Entry]:
        if not first_kept_id:
            return []
        for index, entry in enumerate(path):
            if entry.id == first_kept_id:
                return path[index:]
        return []

    def context_items(self, entries: list[Entry] | None = None) -> list[ContextItem]:
        path = list(entries) if entries is not None else self.branch()
        compaction = None
        for entry in path:
            if entry.type == "compaction":
                compaction = entry
        items: list[ContextItem] = []
        if compaction is not None:
            summary = compaction.data.get("summary", "")
            items.append(ContextItem(None, {"role": "user", "content": summary}, "summary"))
            kept = self._slice_from(path, compaction.data.get("first_kept_entry_id"))
        else:
            kept = path
        for entry in kept:
            if entry.type == "message":
                items.append(ContextItem(entry.id, dict(entry.data), "message"))
        return items

    def build_context(self, entries: list[Entry] | None = None) -> list[dict]:
        return [item.message for item in self.context_items(entries)]
