"""Durable Session / Thread / Turn runtime with replay and crash recovery.

Module map:

* ``models``  -- domain records and status enums.
* ``store``   -- repository protocol, in-memory and JSON-file implementations.
* ``lease``   -- leased ownership plus a monotonic fencing token (epoch).
* ``intents`` -- tool intent WAL and side-effect-aware recovery decisions.
* ``events``  -- monotonic event stream, cursor replay, snapshot fallback.
* ``runner``  -- harness integration: queue, checkpoints, pause/cancel/steer.
"""

from .errors import (
    InvalidTurnState,
    LeaseError,
    LeaseHeldError,
    ResumeTokenError,
    SessionLayerError,
    StaleEpochError,
    ThreadBusyError,
)
from .events import (
    ClientCursor,
    DurableEventLog,
    InMemorySnapshotStore,
    JsonFileSnapshotStore,
    JsonlEventArchive,
    ReplayGateway,
    ReplayResult,
    ThreadSnapshotter,
    parse_cursor,
)
from .intents import (
    IntentReconciler,
    JournaledToolExecutor,
    Reconciliation,
    RecoveryDecision,
    RunFlags,
    ToolIntentJournal,
    compute_idempotency_key,
)
from .lease import LeaseGrant, LeaseManager, default_owner
from .models import (
    ACTIVE_TURN_STATUSES,
    TERMINAL_TURN_STATUSES,
    EventFrame,
    ItemRecord,
    SessionRecord,
    SideEffectLevel,
    ThreadRecord,
    ThreadSnapshot,
    ToolIntent,
    TurnCheckpoint,
    TurnRecord,
    TurnStatus,
)
from .runner import DurableTurnRunner, SubmitPolicy, TurnOutcome
from .store import (
    InMemoryRepository,
    JsonFileRepository,
    SessionRepository,
)

__all__ = [
    "ACTIVE_TURN_STATUSES",
    "ClientCursor",
    "DurableEventLog",
    "DurableTurnRunner",
    "EventFrame",
    "InMemoryRepository",
    "InMemorySnapshotStore",
    "IntentReconciler",
    "InvalidTurnState",
    "ItemRecord",
    "JournaledToolExecutor",
    "JsonFileRepository",
    "JsonFileSnapshotStore",
    "JsonlEventArchive",
    "LeaseError",
    "LeaseGrant",
    "LeaseHeldError",
    "LeaseManager",
    "Reconciliation",
    "RecoveryDecision",
    "ReplayGateway",
    "ReplayResult",
    "ResumeTokenError",
    "RunFlags",
    "SessionLayerError",
    "SessionRecord",
    "SessionRepository",
    "SideEffectLevel",
    "StaleEpochError",
    "SubmitPolicy",
    "TERMINAL_TURN_STATUSES",
    "ThreadBusyError",
    "ThreadRecord",
    "ThreadSnapshot",
    "ThreadSnapshotter",
    "ToolIntent",
    "ToolIntentJournal",
    "TurnCheckpoint",
    "TurnOutcome",
    "TurnRecord",
    "TurnStatus",
    "compute_idempotency_key",
    "default_owner",
    "parse_cursor",
]
