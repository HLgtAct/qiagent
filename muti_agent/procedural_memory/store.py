"""Playbook persistence: in-memory for tests, SQLite for a runnable skeleton.

Cosine search is brute force on purpose. When the store outgrows a few thousand
rows, replace the scan with sqlite-vec while keeping this interface.
"""

from __future__ import annotations

import json
import sqlite3
from dataclasses import replace
from pathlib import Path
from typing import Protocol

from .models import Playbook, PlaybookStats, PlaybookStep


class PlaybookStore(Protocol):
    def upsert(self, playbook: Playbook) -> Playbook: ...

    def get(self, playbook_id: str) -> Playbook | None: ...

    def list_for(
        self, tenant: str | None = None, role: str | None = None
    ) -> list[Playbook]: ...

    def update_stats(
        self, playbook_id: str, *, success: bool, now: float
    ) -> Playbook | None: ...


class InMemoryPlaybookStore:
    def __init__(self) -> None:
        self._by_id: dict[str, Playbook] = {}
        self._by_key: dict[tuple[str, str, str], str] = {}

    def upsert(self, playbook: Playbook) -> Playbook:
        key = (playbook.tenant or "", playbook.role or "", playbook.signature)
        existing_id = self._by_key.get(key)
        if existing_id is not None:
            old = self._by_id[existing_id]
            merged = replace(
                playbook,
                playbook_id=old.playbook_id,
                created_at=old.created_at,
                stats=old.stats,
            )
            self._by_id[merged.playbook_id] = merged
            return merged
        self._by_id[playbook.playbook_id] = playbook
        self._by_key[key] = playbook.playbook_id
        return playbook

    def get(self, playbook_id: str) -> Playbook | None:
        return self._by_id.get(playbook_id)

    def list_for(
        self, tenant: str | None = None, role: str | None = None
    ) -> list[Playbook]:
        return [
            playbook
            for playbook in self._by_id.values()
            if (tenant is None or playbook.tenant == tenant)
            and (role is None or playbook.role == role)
        ]

    def update_stats(
        self, playbook_id: str, *, success: bool, now: float
    ) -> Playbook | None:
        playbook = self._by_id.get(playbook_id)
        if playbook is None:
            return None
        updated = replace(
            playbook, stats=playbook.stats.with_outcome(success=success, now=now)
        )
        self._by_id[playbook_id] = updated
        return updated


class SqlitePlaybookStore:
    def __init__(self, path: str | Path) -> None:
        self.path = str(path)
        self._conn = sqlite3.connect(self.path)
        self._conn.execute(
            """
            CREATE TABLE IF NOT EXISTS playbooks (
                id TEXT PRIMARY KEY,
                tenant TEXT NOT NULL,
                role TEXT NOT NULL,
                signature TEXT NOT NULL,
                payload TEXT NOT NULL
            )
            """
        )
        self._conn.execute(
            "CREATE UNIQUE INDEX IF NOT EXISTS playbooks_scope "
            "ON playbooks(tenant, role, signature)"
        )
        self._conn.commit()

    def close(self) -> None:
        self._conn.close()

    def upsert(self, playbook: Playbook) -> Playbook:
        tenant = playbook.tenant or ""
        role = playbook.role or ""
        row = self._conn.execute(
            "SELECT id, payload FROM playbooks "
            "WHERE tenant=? AND role=? AND signature=?",
            (tenant, role, playbook.signature),
        ).fetchone()
        if row is not None:
            old = _from_payload(row[1])
            merged = replace(
                playbook,
                playbook_id=old.playbook_id,
                created_at=old.created_at,
                stats=old.stats,
            )
            self._conn.execute(
                "UPDATE playbooks SET payload=? WHERE id=?",
                (_to_payload(merged), merged.playbook_id),
            )
            self._conn.commit()
            return merged
        self._conn.execute(
            "INSERT INTO playbooks(id, tenant, role, signature, payload) "
            "VALUES (?, ?, ?, ?, ?)",
            (
                playbook.playbook_id,
                tenant,
                role,
                playbook.signature,
                _to_payload(playbook),
            ),
        )
        self._conn.commit()
        return playbook

    def get(self, playbook_id: str) -> Playbook | None:
        row = self._conn.execute(
            "SELECT payload FROM playbooks WHERE id=?", (playbook_id,)
        ).fetchone()
        return _from_payload(row[0]) if row else None

    def list_for(
        self, tenant: str | None = None, role: str | None = None
    ) -> list[Playbook]:
        clauses: list[str] = []
        params: list[str] = []
        if tenant is not None:
            clauses.append("tenant=?")
            params.append(tenant)
        if role is not None:
            clauses.append("role=?")
            params.append(role)
        where = f" WHERE {' AND '.join(clauses)}" if clauses else ""
        rows = self._conn.execute(
            f"SELECT payload FROM playbooks{where}", params
        ).fetchall()
        return [_from_payload(row[0]) for row in rows]

    def update_stats(
        self, playbook_id: str, *, success: bool, now: float
    ) -> Playbook | None:
        playbook = self.get(playbook_id)
        if playbook is None:
            return None
        updated = replace(
            playbook, stats=playbook.stats.with_outcome(success=success, now=now)
        )
        self._conn.execute(
            "UPDATE playbooks SET payload=? WHERE id=?",
            (_to_payload(updated), playbook_id),
        )
        self._conn.commit()
        return updated


def _to_payload(playbook: Playbook) -> str:
    data = {
        "playbook_id": playbook.playbook_id,
        "signature": playbook.signature,
        "title": playbook.title,
        "description": playbook.description,
        "steps": [
            {
                "tool": step.tool,
                "arguments": dict(step.arguments),
                "verify": step.verify,
            }
            for step in playbook.steps
        ],
        "preconditions": list(playbook.preconditions),
        "verification": playbook.verification,
        "tool_versions": dict(playbook.tool_versions),
        "tenant": playbook.tenant,
        "role": playbook.role,
        "created_at": playbook.created_at,
        "embedding": list(playbook.embedding),
        "stats": {
            "success_count": playbook.stats.success_count,
            "failure_count": playbook.stats.failure_count,
            "last_used_at": playbook.stats.last_used_at,
        },
    }
    return json.dumps(data, ensure_ascii=False, sort_keys=True)


def _from_payload(payload: str) -> Playbook:
    data = json.loads(payload)
    return Playbook(
        playbook_id=data["playbook_id"],
        signature=data["signature"],
        title=data["title"],
        description=data["description"],
        steps=tuple(
            PlaybookStep(
                tool=item["tool"],
                arguments=item.get("arguments", {}),
                verify=item.get("verify", ""),
            )
            for item in data["steps"]
        ),
        preconditions=tuple(data.get("preconditions", ())),
        verification=data.get("verification", ""),
        tool_versions=dict(data.get("tool_versions", {})),
        tenant=data.get("tenant"),
        role=data.get("role"),
        created_at=float(data.get("created_at", 0.0)),
        embedding=tuple(float(value) for value in data.get("embedding", ())),
        stats=PlaybookStats(
            success_count=int(data.get("stats", {}).get("success_count", 0)),
            failure_count=int(data.get("stats", {}).get("failure_count", 0)),
            last_used_at=float(data.get("stats", {}).get("last_used_at", 0.0)),
        ),
    )
