"""Absolute deadlines so nested layers cannot multiply their own timeouts."""

from __future__ import annotations

import time
from dataclasses import dataclass


@dataclass(frozen=True)
class Deadline:
    expires_at: float

    @classmethod
    def after(cls, seconds: float) -> Deadline:
        return cls(time.monotonic() + max(0.0, seconds))

    def remaining(self) -> float:
        return max(0.0, self.expires_at - time.monotonic())

    def expired(self) -> bool:
        return self.remaining() <= 0.0

    def child(self, reserve_sec: float = 0.0) -> Deadline:
        """Leave the parent time to wrap up after the child is cut off."""
        return Deadline(self.expires_at - max(0.0, reserve_sec))
