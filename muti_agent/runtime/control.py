"""File-based control channel: atomic writes and consume-once reads.

A file inbox works across processes and survives a restart, unlike an in-memory
asyncio queue. Each control file is claimed with ``os.replace`` before it is
read, so two readers cannot both consume the same request.
"""

from __future__ import annotations

import json
import os
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

ControlKind = Literal["steer", "stop", "interrupt"]


@dataclass(frozen=True)
class ControlMessage:
    kind: ControlKind
    message: str = ""
    source: str = "supervisor"


class RunControl:
    def __init__(
        self, directory: str | Path, *, max_steer_requests: int = 20
    ) -> None:
        self.directory = Path(directory)
        self.control_dir = self.directory / "control"
        self.steer_dir = self.control_dir / "steer-requests"
        self.stop_file = self.control_dir / "stop.json"
        self.interrupt_file = self.control_dir / "interrupt.json"
        self.max_steer_requests = max(1, max_steer_requests)
        self._sequence = 0

    def request_stop(self, reason: str = "") -> Path:
        return atomic_write_json(
            self.stop_file, {"kind": "stop", "reason": reason}
        )

    def request_interrupt(self, reason: str = "") -> Path:
        return atomic_write_json(
            self.interrupt_file, {"kind": "interrupt", "reason": reason}
        )

    def request_steer(self, message: str) -> Path:
        self._prune_steer()
        self._sequence += 1
        name = (
            f"{time.time_ns():020d}-{self._sequence:06d}-"
            f"{uuid.uuid4().hex[:6]}.json"
        )
        return atomic_write_json(
            self.steer_dir / name, {"kind": "steer", "message": message}
        )

    def drain(self) -> tuple[ControlMessage, ...]:
        messages: list[ControlMessage] = []
        for path, kind in (
            (self.stop_file, "stop"),
            (self.interrupt_file, "interrupt"),
        ):
            payload = _claim(path)
            if payload is not None:
                messages.append(
                    ControlMessage(kind, str(payload.get("reason", "")))
                )
        if self.steer_dir.is_dir():
            for path in sorted(self.steer_dir.glob("*.json")):
                payload = _claim(path)
                if payload is not None:
                    messages.append(
                        ControlMessage("steer", str(payload.get("message", "")))
                    )
        return tuple(messages)

    def pending(self) -> int:
        count = int(self.stop_file.exists()) + int(self.interrupt_file.exists())
        if self.steer_dir.is_dir():
            count += sum(1 for _ in self.steer_dir.glob("*.json"))
        return count

    def clear(self) -> None:
        for path in (self.stop_file, self.interrupt_file):
            path.unlink(missing_ok=True)
        if self.steer_dir.is_dir():
            for path in self.steer_dir.glob("*.json"):
                path.unlink(missing_ok=True)

    def _prune_steer(self) -> None:
        if not self.steer_dir.is_dir():
            return
        pending = sorted(self.steer_dir.glob("*.json"))
        overflow = len(pending) - self.max_steer_requests + 1
        for path in pending[: max(0, overflow)]:
            path.unlink(missing_ok=True)


def atomic_write_json(path: str | Path, payload) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    temp = target.with_name(
        f"{target.name}.tmp-{os.getpid()}-{uuid.uuid4().hex[:6]}"
    )
    temp.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    os.replace(temp, target)
    return target


def _claim(path: Path) -> dict | None:
    if not path.exists():
        return None
    claimed = path.with_name(
        f"{path.name}.claimed-{os.getpid()}-{uuid.uuid4().hex[:6]}"
    )
    try:
        os.replace(path, claimed)
    except FileNotFoundError:
        return None
    try:
        payload = json.loads(claimed.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    finally:
        claimed.unlink(missing_ok=True)
    return payload if isinstance(payload, dict) else None
