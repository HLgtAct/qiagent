"""Errors raised by the durable session layer."""

from __future__ import annotations


class SessionLayerError(Exception):
    """Base error for durable session operations."""


class StaleEpochError(SessionLayerError):
    """A writer lost ownership: the turn's fencing token moved on."""


class LeaseError(SessionLayerError):
    """Base error for lease acquisition and ownership."""


class LeaseHeldError(LeaseError):
    """Another live worker still owns the turn lease."""


class InvalidTurnState(SessionLayerError):
    """The requested transition is not legal for the current turn status."""


class ThreadBusyError(SessionLayerError):
    """A thread already has an active turn and the policy is ``reject``."""


class ResumeTokenError(SessionLayerError):
    """The supplied resume token does not match the suspended turn."""
