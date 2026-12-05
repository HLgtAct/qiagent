"""Pass-by-reference artifact storage for large child outputs."""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Protocol

from .models import Artifact, ArtifactType, new_id

MAX_PREVIEW_ROWS = 50


class ArtifactStore(Protocol):
    async def put(
        self,
        payload: Any,
        *,
        kind: ArtifactType,
        description: str,
        trace_id: str,
    ) -> Artifact: ...

    async def get(self, ref: str) -> Any: ...


class InMemoryArtifactStore:
    """Local store used by the reference wiring and tests."""

    def __init__(self) -> None:
        self._items: dict[str, Any] = {}
        self._meta: dict[str, dict[str, str]] = {}

    async def put(
        self,
        payload: Any,
        *,
        kind: ArtifactType,
        description: str,
        trace_id: str,
    ) -> Artifact:
        ref = f"mem://{trace_id}/{new_id('artifact')}"
        serialized = payload if isinstance(payload, str) else json.dumps(payload, ensure_ascii=False)
        self._items[ref] = serialized
        self._meta[ref] = {"kind": kind, "description": description}
        return Artifact(type=kind, ref=ref, description=description)

    async def get(self, ref: str) -> Any:
        try:
            return self._items[ref]
        except KeyError as exc:
            raise ValueError(f"unknown artifact ref: {ref}") from exc


class JsonFileArtifactStore:
    """Filesystem-backed store; production would use Redis/OSS/S3 behind the same protocol."""

    def __init__(self, root: str | Path) -> None:
        self.root = Path(root)

    async def put(
        self,
        payload: Any,
        *,
        kind: ArtifactType,
        description: str,
        trace_id: str,
    ) -> Artifact:
        self.root.mkdir(parents=True, exist_ok=True)
        path = self.root / f"{trace_id}_{new_id('artifact')}.json"
        body = {
            "kind": kind,
            "description": description,
            "payload": payload if isinstance(payload, str) else json.dumps(payload, ensure_ascii=False),
        }
        path.write_text(json.dumps(body, ensure_ascii=False), encoding="utf-8")
        return Artifact(type=kind, ref=f"file://{path.as_posix()}", description=description)

    async def get(self, ref: str) -> Any:
        if not ref.startswith("file://"):
            raise ValueError(f"unsupported artifact ref: {ref}")
        path = Path(ref.removeprefix("file://"))
        body = json.loads(path.read_text(encoding="utf-8"))
        return body["payload"]


def preview_rows(payload: Any, limit: int = 5) -> list[Any]:
    """Return a small inline sample so the parent can reason without the full payload."""

    bounded = max(0, min(limit, MAX_PREVIEW_ROWS))
    if isinstance(payload, list):
        return payload[:bounded]
    if isinstance(payload, Mapping):
        rows = payload.get("rows")
        if isinstance(rows, list):
            return rows[:bounded]
    return []
