"""Object-storage spill support for payloads too large for Redis.

Only an in-memory implementation ships here. In production, implement
``ObjectStore`` with boto3 (S3) or oss2 (OSS); the blackboard treats the store as
opaque and the hydration path fetches transparently.
"""

from __future__ import annotations

from muti_agent.blackboard.errors import BlackboardError
from muti_agent.blackboard.models import Slot


def object_key(trace_id: str, slot: Slot, token: str) -> str:
    # The version is allocated inside the write script, after the upload, so
    # the object is named by a random token rather than by version.
    return f"blackboard/{trace_id}/{slot.ns}/{slot.key}/{token}.json"


class InMemoryObjectStore:
    scheme = "mem://"

    def __init__(self) -> None:
        self._objects: dict[str, bytes] = {}

    async def put(self, key: str, data: bytes) -> str:
        url = f"{self.scheme}{key}"
        self._objects[url] = bytes(data)
        return url

    async def get(self, url: str) -> bytes:
        try:
            return self._objects[url]
        except KeyError as exc:
            raise BlackboardError(f"object not found: {url}") from exc

    async def delete(self, url: str) -> int:
        return int(self._objects.pop(url, None) is not None)

    @property
    def total_bytes(self) -> int:
        return sum(len(data) for data in self._objects.values())
