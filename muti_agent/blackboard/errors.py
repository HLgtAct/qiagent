"""Blackboard error types.

They deliberately avoid importing redis-py: the store layer only needs to raise
errors that a caller can act on, not transport-specific exception classes.
"""

from __future__ import annotations


class BlackboardError(Exception):
    """Base class for blackboard failures."""


class InvalidRefError(BlackboardError, ValueError):
    """A string is not a well-formed ``bb://ns/key[@vN]`` handle."""

    def __init__(self, raw: str) -> None:
        super().__init__(f"invalid blackboard ref: {raw!r}")
        self.raw = raw


class MissingRefError(BlackboardError, KeyError):
    """A handle points at a slot or version that does not exist."""

    def __init__(self, ref: str) -> None:
        super().__init__(f"blackboard ref not found: {ref}")
        self.ref = ref

    def __str__(self) -> str:
        # KeyError.__str__ repr()s its argument; logs do not need the quotes.
        return str(self.args[0]) if self.args else "blackboard ref not found"


class PayloadTooLargeError(BlackboardError):
    """Inline payload exceeds the configured limit and no object store is wired."""


class LockNotHeldError(BlackboardError):
    """A lock operation was attempted without owning the lock."""
