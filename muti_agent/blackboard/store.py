"""Redis-backed blackboard: versioned slots, metadata, ranking, and spill."""

from __future__ import annotations

import asyncio
import time
import uuid
from collections.abc import Sequence
from typing import Any

from muti_agent.blackboard.codec import (
    as_text,
    decode_payload,
    encode_bytes,
    encode_payload,
    json_bytes,
    json_loads,
    normalize_summary,
    preview,
)
from muti_agent.blackboard.errors import (
    BlackboardError,
    MissingRefError,
    PayloadTooLargeError,
)
from muti_agent.blackboard.keys import BlackboardKeys
from muti_agent.blackboard.lua import (
    BB_RESTORE,
    BB_SET_SCORE,
    BB_WRITE,
    META_VERSION_PLACEHOLDER,
)
from muti_agent.blackboard.models import (
    RankedRef,
    Ref,
    ResolvedEntry,
    Slot,
    SlotHistory,
    SlotSummary,
    VersionMeta,
    VersionRecord,
)
from muti_agent.blackboard.ports import ObjectStore, RedisLike
from muti_agent.blackboard.spill import object_key

DEFAULT_TTL_S = 3600
MAX_INLINE_BYTES = 512 * 1024


def rank_member(version: int) -> str:
    # ZSet ties break on member bytes; unpadded "v9" would outrank "v10".
    return f"v{version:010d}"


def _score_arg(score: float | None) -> str:
    return "" if score is None else repr(float(score))


class RedisBlackboard:
    """One blackboard per trace.

    Layout per slot (all keys share the ``{trace_id}`` hash tag):

    * ``seq``:   String, the latest committed version of the slot.
    * ``data``:  Hash, ``vN`` holds the compressed payload (or an object-store
                 pointer when spilled), ``mN`` holds the small uncompressed
                 metadata. Two field families keep metadata readable without
                 decompressing the payload.
    * ``rank``:  ZSet, ``v0000000N -> critic score``; ``ZREVRANGE 0 0`` is
                 best-of-N, and equal scores resolve to the newer version.
    * ``lock``:  String, ``SET NX PX`` owner token for read-modify-write paths.
    * ``index``: ZSet, ``slot -> last write time``, so "most recent N slots" is
                 one ``ZREVRANGE`` instead of a scan.

    ``seq`` and ``data`` are only ever mutated together inside a Lua script
    (``BB_WRITE`` / ``BB_RESTORE``): a reader that sees ``seq == N`` can rely on
    ``vN`` existing.
    """

    def __init__(
        self,
        redis: RedisLike,
        trace_id: str,
        *,
        ttl_s: int = DEFAULT_TTL_S,
        object_store: ObjectStore | None = None,
        max_inline_bytes: int = MAX_INLINE_BYTES,
    ) -> None:
        self._redis = redis
        self.keys = BlackboardKeys(trace_id)
        self.trace_id = self.keys.trace_id
        self.ttl_s = ttl_s
        self.object_store = object_store
        self.max_inline_bytes = max_inline_bytes

    # -- writes --------------------------------------------------------
    async def write(
        self,
        slot: Slot,
        value: Any,
        *,
        summary: str,
        source: str,
        kind: str = "json",
        score: float | None = None,
        ttl_s: int | None = None,
    ) -> Ref:
        ttl = self.ttl_s if ttl_s is None else ttl_s
        blob, meta = await self._encode(
            slot,
            value,
            summary=summary,
            source=source,
            kind=kind,
            created_at=time.time(),
        )
        meta_bytes = meta.to_bytes()
        if not meta_bytes.startswith(META_VERSION_PLACEHOLDER):
            raise BlackboardError("metadata must start with the version field")
        version = await self._redis.eval(
            BB_WRITE,
            4,
            *self._slot_script_keys(slot),
            blob,
            meta_bytes,
            str(ttl),
            slot.member,
            repr(meta.created_at),
            _score_arg(score),
        )
        return Ref(slot=slot, version=int(version))

    async def restore(
        self,
        slot: Slot,
        version: int,
        value: Any,
        *,
        meta: VersionMeta,
        score: float | None = None,
        ttl_s: int | None = None,
    ) -> bool:
        """Write an archived version back under its original number.

        Returns False when that version already exists (restore is idempotent).
        """

        if version < 1:
            raise ValueError("version must be >= 1")
        ttl = self.ttl_s if ttl_s is None else ttl_s
        blob, stored_meta = await self._encode(
            slot,
            value,
            summary=meta.summary,
            source=meta.source,
            kind=meta.kind,
            created_at=meta.created_at,
            version=version,
        )
        restored = await self._redis.eval(
            BB_RESTORE,
            4,
            *self._slot_script_keys(slot),
            str(version),
            blob,
            stored_meta.to_bytes(),
            str(ttl),
            slot.member,
            repr(stored_meta.created_at),
            _score_arg(score),
        )
        return bool(restored)

    def _slot_script_keys(self, slot: Slot) -> tuple[str, str, str, str]:
        return (
            self.keys.seq(slot),
            self.keys.data(slot),
            self.keys.rank(slot),
            self.keys.index,
        )

    async def _encode(
        self,
        slot: Slot,
        value: Any,
        *,
        summary: str,
        source: str,
        kind: str,
        created_at: float,
        version: int = 0,
    ) -> tuple[bytes, VersionMeta]:
        raw_bytes = json_bytes(value)  # also validates JSON serializability
        payload_blob = encode_bytes(raw_bytes)
        # The guard is on compressed size: a 5 MB text that compresses to 300 KB
        # fits Redis fine, while an incompressible 600 KB blob must spill.
        oversized = len(payload_blob) > self.max_inline_bytes
        storage = "redis"
        object_url: str | None = None
        if oversized:
            if self.object_store is None:
                raise PayloadTooLargeError(
                    f"compressed payload for {slot.member} is {len(payload_blob)} bytes "
                    f"(limit {self.max_inline_bytes}); configure an ObjectStore"
                )
            object_url = await self.object_store.put(
                object_key(self.trace_id, slot, uuid.uuid4().hex),
                raw_bytes,
            )
            storage = "object"
            blob = encode_payload(
                {
                    "__bb_storage__": "object",
                    "url": object_url,
                    "kind": kind,
                    "preview": preview(value),
                }
            )
        else:
            blob = payload_blob
        meta = VersionMeta(
            version=version,
            summary=normalize_summary(summary, value),
            source=source,
            kind=kind,
            created_at=created_at,
            size_bytes=len(raw_bytes),
            compressed_bytes=len(payload_blob),
            storage=storage,
            object_url=object_url,
            preview=preview(value) if storage == "object" else None,
        )
        return blob, meta

    # -- reads ---------------------------------------------------------
    async def _resolve_version(self, ref: Ref) -> int:
        if ref.version is not None:
            return ref.version
        version = await self.latest_version(ref.slot)
        if version is None:
            raise MissingRefError(ref.handle)
        return version

    async def _read_envelope(self, slot: Slot, version: int) -> Any:
        blob = await self._redis.hget(self.keys.data(slot), f"v{version}")
        if blob is None:
            raise MissingRefError(f"bb://{slot.member}@v{version}")
        return await self._decode_blob(blob)

    async def _decode_blob(self, blob: bytes) -> Any:
        envelope = decode_payload(blob)
        # ``__bb_storage__`` is reserved; user payloads never carry it.
        if isinstance(envelope, dict) and envelope.get("__bb_storage__") == "object":
            url = envelope.get("url")
            if not isinstance(url, str) or self.object_store is None:
                raise BlackboardError(
                    "payload lives in object storage but no ObjectStore is configured"
                )
            return json_loads(await self.object_store.get(url))
        return envelope

    async def read(self, ref: Ref) -> Any:
        version = await self._resolve_version(ref)
        return await self._read_envelope(ref.slot, version)

    async def read_many(self, refs: Sequence[Ref]) -> list[ResolvedEntry]:
        unique: list[Ref] = []
        seen: set[str] = set()
        for ref in refs:
            if ref.handle not in seen:
                seen.add(ref.handle)
                unique.append(ref)
        if not unique:
            return []

        versions: dict[Ref, int] = {}
        unpinned = [ref for ref in unique if ref.version is None]
        if unpinned:
            pipe = self._redis.pipeline(transaction=False)
            for ref in unpinned:
                pipe.get(self.keys.seq(ref.slot))
            raw_versions = await pipe.execute()
            for ref, raw in zip(unpinned, raw_versions):
                if raw is None:
                    raise MissingRefError(ref.handle)
                versions[ref] = int(as_text(raw))
        for ref in unique:
            if ref.version is not None:
                versions[ref] = ref.version

        pipe = self._redis.pipeline(transaction=False)
        for ref in unique:
            pipe.hget(self.keys.data(ref.slot), f"v{versions[ref]}")
        blobs = await pipe.execute()

        missing = [
            ref.handle
            for ref, blob in zip(unique, blobs)
            if blob is None
        ]
        if missing:
            raise MissingRefError(", ".join(missing))
        values = await asyncio.gather(*(self._decode_blob(blob) for blob in blobs))
        return [
            ResolvedEntry(requested=ref, version=versions[ref], value=value)
            for ref, value in zip(unique, values)
        ]

    async def exists(self, ref: Ref) -> bool:
        data_key = self.keys.data(ref.slot)
        if ref.version is not None:
            return bool(await self._redis.hexists(data_key, f"v{ref.version}"))
        return bool(await self._redis.exists(data_key))

    async def meta(self, ref: Ref) -> VersionMeta:
        version = await self._resolve_version(ref)
        raw = await self._redis.hget(self.keys.data(ref.slot), f"m{version}")
        if raw is None:
            raise MissingRefError(f"bb://{ref.slot.member}@v{version}")
        return VersionMeta.from_bytes(raw)

    async def latest_version(self, slot: Slot) -> int | None:
        raw = await self._redis.get(self.keys.seq(slot))
        if raw is not None:
            return int(as_text(raw))
        # Seq is gone but the hash survived: derive the latest version instead of
        # pretending the slot never existed.
        fields = await self._redis.hkeys(self.keys.data(slot))
        versions = [
            int(as_text(field)[1:])
            for field in fields
            if as_text(field).startswith("v") and as_text(field)[1:].isdigit()
        ]
        return max(versions) if versions else None

    # -- ranking -------------------------------------------------------
    async def set_score(self, ref: Ref, score: float) -> None:
        version = await self._resolve_version(ref)
        ranked = await self._redis.eval(
            BB_SET_SCORE,
            2,
            self.keys.data(ref.slot),
            self.keys.rank(ref.slot),
            f"v{version}",
            rank_member(version),
            repr(float(score)),
        )
        if not ranked:
            raise MissingRefError(f"bb://{ref.slot.member}@v{version}")

    async def get_score(self, ref: Ref) -> float | None:
        version = await self._resolve_version(ref)
        score = await self._redis.zscore(
            self.keys.rank(ref.slot), rank_member(version)
        )
        return None if score is None else float(score)

    async def best_version(self, slot: Slot) -> RankedRef | None:
        rows = await self._redis.zrevrange(
            self.keys.rank(slot), 0, 0, withscores=True
        )
        if not rows:
            return None
        member, score = rows[0]
        return RankedRef(
            ref=Ref(slot=slot, version=int(as_text(member)[1:])),
            score=float(score),
        )

    # -- inventory -----------------------------------------------------
    async def list_slots(self) -> list[Slot]:
        members = await self._redis.zrevrange(self.keys.index, 0, -1)
        return sorted(Slot.parse_member(as_text(member)) for member in members)

    async def latest_summaries(self, *, limit: int | None = None) -> list[SlotSummary]:
        # Truncate on recency, not on slot name: the master must see the N most
        # recently touched slots, which a name-sorted cut does not guarantee.
        end = -1 if limit is None else limit - 1
        if limit is not None and limit <= 0:
            return []
        members = await self._redis.zrevrange(self.keys.index, 0, end)
        slots = [Slot.parse_member(as_text(member)) for member in members]
        if not slots:
            return []

        pipe = self._redis.pipeline(transaction=False)
        for slot in slots:
            pipe.get(self.keys.seq(slot))
        raw_versions = await pipe.execute()

        pairs: list[tuple[Slot, int]] = []
        for slot, raw in zip(slots, raw_versions):
            if raw is not None:
                pairs.append((slot, int(as_text(raw))))
        if not pairs:
            return []

        pipe = self._redis.pipeline(transaction=False)
        for slot, version in pairs:
            pipe.hget(self.keys.data(slot), f"m{version}")
        raw_metas = await pipe.execute()

        summaries: list[SlotSummary] = []
        for (slot, version), raw in zip(pairs, raw_metas):
            if raw is None:
                continue
            meta = VersionMeta.from_bytes(raw)
            summaries.append(
                SlotSummary(
                    ref=Ref(slot=slot, version=version),
                    summary=meta.summary,
                    source=meta.source,
                    kind=meta.kind,
                    updated_at=meta.created_at,
                    storage=meta.storage,
                )
            )
        summaries.sort(key=lambda item: item.updated_at, reverse=True)
        return summaries

    async def version_history(
        self, *, include_payload: bool = False
    ) -> list[SlotHistory]:
        slots = await self.list_slots()
        if not slots:
            return []

        pipe = self._redis.pipeline(transaction=False)
        for slot in slots:
            pipe.hkeys(self.keys.data(slot))
            pipe.zrevrange(self.keys.rank(slot), 0, -1, withscores=True)
            pipe.get(self.keys.seq(slot))
        rows = await pipe.execute()

        plan: list[tuple[Slot, list[int], dict[int, float], int | None]] = []
        for index, slot in enumerate(slots):
            fields, rank_rows, raw_seq = rows[index * 3 : index * 3 + 3]
            versions = sorted(
                {
                    int(as_text(field)[1:])
                    for field in fields
                    if as_text(field).startswith("m") and as_text(field)[1:].isdigit()
                },
                reverse=True,
            )
            scores = {
                int(as_text(member)[1:]): float(score) for member, score in rank_rows
            }
            latest = int(as_text(raw_seq)) if raw_seq is not None else (
                versions[0] if versions else None
            )
            plan.append((slot, versions, scores, latest))

        pipe = self._redis.pipeline(transaction=False)
        for slot, versions, _scores, _latest in plan:
            for version in versions:
                pipe.hget(self.keys.data(slot), f"m{version}")
                if include_payload:
                    pipe.hget(self.keys.data(slot), f"v{version}")
        raw_fields = await pipe.execute()

        histories: list[SlotHistory] = []
        cursor = 0
        for slot, versions, scores, latest in plan:
            records: list[VersionRecord] = []
            for version in versions:
                meta_raw = raw_fields[cursor]
                cursor += 1
                value: Any | None = None
                if include_payload:
                    payload_raw = raw_fields[cursor]
                    cursor += 1
                    if payload_raw is not None:
                        value = await self._decode_blob(payload_raw)
                if meta_raw is None:
                    continue
                records.append(
                    VersionRecord(
                        version=version,
                        meta=VersionMeta.from_bytes(meta_raw),
                        score=scores.get(version),
                        value=value,
                    )
                )
            histories.append(
                SlotHistory(slot=slot, latest_version=latest, versions=tuple(records))
            )
        return histories

    async def purge(self) -> None:
        """Explicit cleanup for demos/tests.

        TTLs handle production expiry. Spilled objects are left to the bucket's
        lifecycle policy, which is the usual S3/OSS pattern.
        """

        slots = await self.list_slots()
        keys = [self.keys.index, self.keys.plan_state]
        for slot in slots:
            keys.extend(self.keys.all_slot_keys(slot))
        await self._redis.delete(*keys)

    async def ping(self) -> bool:
        return bool(await self._redis.ping())
