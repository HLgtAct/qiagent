"""Value objects shared by the blackboard modules.

The package is self-contained: it depends on the standard library only, so it
can be read, copied, or tested without touching the rest of ``muti_agent``.
"""

from __future__ import annotations

import json
import re
import uuid
from dataclasses import dataclass
from typing import Any

from muti_agent.blackboard.errors import BlackboardError, InvalidRefError

SLOT_NS_PATTERN = re.compile(r"^[a-z0-9_]{1,32}$")
SLOT_KEY_PATTERN = re.compile(r"^[A-Za-z0-9_.-]{1,128}$")
REF_PATTERN = re.compile(
    r"^bb://(?P<ns>[a-z0-9_]+)/(?P<key>[A-Za-z0-9_.-]+)(?:@v(?P<version>[1-9][0-9]*))?$"
)

MAX_SUMMARY_CHARS = 600

# Versions above this number are issued by the in-process fallback. A disjoint
# range means a degraded-mode handle can never equal a Redis handle, and the
# facade can route a pinned ref by its version alone.
LOCAL_VERSION_BASE = 1_000_000_000


def new_id(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex[:12]}"


@dataclass(frozen=True, order=True)
class Slot:
    """One addressable cell of the blackboard, e.g. ``drafts/sec_1``."""

    ns: str
    key: str

    def __post_init__(self) -> None:
        if not SLOT_NS_PATTERN.fullmatch(self.ns):
            raise ValueError(f"invalid slot namespace: {self.ns!r} (expected [a-z0-9_])")
        if not SLOT_KEY_PATTERN.fullmatch(self.key):
            raise ValueError(f"invalid slot key: {self.key!r} (expected [A-Za-z0-9_.-])")

    @property
    def member(self) -> str:
        return f"{self.ns}/{self.key}"

    @classmethod
    def parse_member(cls, raw: str) -> Slot:
        ns, separator, key = raw.partition("/")
        if not separator or "/" in key:
            raise ValueError(f"invalid slot member: {raw!r}")
        return cls(ns=ns, key=key)


@dataclass(frozen=True)
class Ref:
    """A handle to a slot, optionally pinned to one immutable version."""

    slot: Slot
    version: int | None = None

    def __post_init__(self) -> None:
        if self.version is not None and self.version < 1:
            raise ValueError(f"version must be >= 1, got {self.version}")

    @property
    def handle(self) -> str:
        base = f"bb://{self.slot.member}"
        return base if self.version is None else f"{base}@v{self.version}"

    def pinned(self, version: int) -> Ref:
        return Ref(slot=self.slot, version=version)

    def is_local(self) -> bool:
        return self.version is not None and self.version > LOCAL_VERSION_BASE

    @classmethod
    def parse(cls, raw: str) -> Ref:
        match = REF_PATTERN.fullmatch(raw.strip())
        if match is None:
            raise InvalidRefError(raw)
        version = match.group("version")
        try:
            return cls(
                slot=Slot(ns=match.group("ns"), key=match.group("key")),
                version=int(version) if version is not None else None,
            )
        except ValueError as exc:
            raise InvalidRefError(raw) from exc

    def __str__(self) -> str:
        return self.handle


@dataclass(frozen=True)
class VersionMeta:
    """Small, uncompressed metadata that the parent is allowed to read.

    Payloads are compressed and may live in object storage; metadata stays a few
    hundred bytes so a master can route on summaries without paying the payload
    transfer cost.
    """

    version: int
    summary: str
    source: str
    kind: str
    created_at: float
    size_bytes: int
    compressed_bytes: int
    storage: str = "redis"
    object_url: str | None = None
    preview: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "version": self.version,
            "summary": self.summary,
            "source": self.source,
            "kind": self.kind,
            "created_at": self.created_at,
            "size_bytes": self.size_bytes,
            "compressed_bytes": self.compressed_bytes,
            "storage": self.storage,
            "object_url": self.object_url,
            "preview": self.preview,
        }

    def to_bytes(self) -> bytes:
        return json.dumps(
            self.to_dict(), ensure_ascii=False, separators=(",", ":")
        ).encode("utf-8")

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> VersionMeta:
        return cls(
            version=int(data["version"]),
            summary=str(data.get("summary", "")),
            source=str(data.get("source", "")),
            kind=str(data.get("kind", "json")),
            created_at=float(data.get("created_at", 0.0)),
            size_bytes=int(data.get("size_bytes", 0)),
            compressed_bytes=int(data.get("compressed_bytes", 0)),
            storage=str(data.get("storage", "redis")),
            object_url=data.get("object_url"),
            preview=data.get("preview"),
        )

    @classmethod
    def from_bytes(cls, raw: bytes | bytearray | str) -> VersionMeta:
        try:
            data = json.loads(raw.decode("utf-8") if isinstance(raw, (bytes, bytearray)) else raw)
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise BlackboardError(f"corrupt version metadata: {exc}") from exc
        if not isinstance(data, dict):
            raise BlackboardError("version metadata must be a JSON object")
        return cls.from_dict(data)


@dataclass(frozen=True)
class SlotSummary:
    """What the master sees: a handle plus a short summary, never the payload."""

    ref: Ref
    summary: str
    source: str
    kind: str
    updated_at: float
    storage: str = "redis"

    @property
    def handle(self) -> str:
        return self.ref.handle

    def to_dict(self) -> dict[str, Any]:
        return {
            "ref_id": self.handle,
            "summary": self.summary,
            "source": self.source,
            "kind": self.kind,
            "updated_at": self.updated_at,
            "storage": self.storage,
        }


@dataclass(frozen=True)
class RankedRef:
    ref: Ref
    score: float


@dataclass(frozen=True)
class ResolvedEntry:
    """A resolved read. ``requested`` keeps the original handle (maybe unpinned)."""

    requested: Ref
    version: int
    value: Any

    @property
    def pinned_ref(self) -> Ref:
        return self.requested.pinned(self.version)


@dataclass(frozen=True)
class VersionRecord:
    version: int
    meta: VersionMeta
    score: float | None
    value: Any | None = None


@dataclass(frozen=True)
class SlotHistory:
    slot: Slot
    latest_version: int | None
    versions: tuple[VersionRecord, ...]
