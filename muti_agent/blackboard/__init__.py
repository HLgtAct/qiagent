"""Redis-backed shared blackboard for master/worker agent handoff.

Module map:

* ``models``    -- Slot, Ref (``bb://ns/key[@vN]``), metadata and history types
* ``keys``      -- ``bb:{trace_id}:...`` layout with a cluster hash tag
* ``codec``     -- JSON + zlib payload encoding
* ``lua``       -- atomic plan convergence, lock release and renewal
* ``ports``     -- RedisLike / ObjectStore / Blackboard protocols
* ``fake``      -- in-process Redis subset used by the demo
* ``store``     -- RedisBlackboard: INCR versions, Hash payloads, ZSet ranking
* ``inmemory``  -- degrade target with the same contract
* ``refs``      -- handle parsing, two-pipeline hydration, fabricated-ref audit
* ``hooks``     -- entry denoiser and exit fold-and-commit
* ``tools``     -- the single explicit ``search_blackboard`` tool
* ``plan``      -- DAG convergence and distributed lock
* ``fallback``  -- Best-of-N retry and downgrade policy
* ``spill``     -- object-storage overflow for big payloads
* ``snapshot``  -- HITL pause/resume archive
* ``trace``     -- offline trace export
* ``facade``    -- health probe and automatic in-memory degrade
* ``bridge``    -- parent-to-child hydration and child-to-parent envelopes
* ``demo``      -- runnable walkthrough: ``python -m muti_agent.blackboard.demo``

The package uses the standard library only. Plug ``redis.asyncio.Redis`` into
``RedisBlackboard`` in production; ``FakeRedis`` is for reading and demos.
"""

from muti_agent.blackboard.bridge import (
    BlackboardHandoff,
    HandoffResult,
    run_child_with_blackboard,
)
from muti_agent.blackboard.errors import (
    BlackboardError,
    InvalidRefError,
    LockNotHeldError,
    MissingRefError,
    PayloadTooLargeError,
)
from muti_agent.blackboard.facade import BlackboardFacade, FacadeStats, HealthPolicy
from muti_agent.blackboard.fake import FakeRedis
from muti_agent.blackboard.fallback import BestOfNPolicy, CriticVerdict
from muti_agent.blackboard.hooks import (
    ChildEnvelope,
    DenoisedObservation,
    ObservationDenoiser,
    fold_and_commit,
)
from muti_agent.blackboard.inmemory import InMemoryBlackboard
from muti_agent.blackboard.keys import BlackboardKeys
from muti_agent.blackboard.models import (
    LOCAL_VERSION_BASE,
    RankedRef,
    Ref,
    Slot,
    SlotSummary,
    VersionMeta,
    new_id,
)
from muti_agent.blackboard.plan import DistributedLock, PlanStateMachine
from muti_agent.blackboard.refs import (
    HydrationPolicy,
    HydrationResult,
    ReferenceAudit,
    audit_refs,
    extract_refs,
    resolve_refs_in_payload,
)
from muti_agent.blackboard.snapshot import (
    InMemorySnapshotStore,
    SlotSnapshot,
    SnapshotService,
    SnapshotStore,
    TraceSnapshot,
)
from muti_agent.blackboard.spill import InMemoryObjectStore
from muti_agent.blackboard.store import RedisBlackboard
from muti_agent.blackboard.tools import SearchBlackboardTool
from muti_agent.blackboard.trace import (
    MemoryTraceSink,
    TraceExporter,
    TraceRecord,
    TraceSink,
)

__all__ = [
    "BestOfNPolicy",
    "BlackboardError",
    "BlackboardFacade",
    "BlackboardHandoff",
    "BlackboardKeys",
    "ChildEnvelope",
    "CriticVerdict",
    "DenoisedObservation",
    "DistributedLock",
    "FacadeStats",
    "FakeRedis",
    "HandoffResult",
    "HealthPolicy",
    "HydrationPolicy",
    "HydrationResult",
    "InMemoryBlackboard",
    "InMemoryObjectStore",
    "InMemorySnapshotStore",
    "InvalidRefError",
    "LOCAL_VERSION_BASE",
    "LockNotHeldError",
    "MemoryTraceSink",
    "MissingRefError",
    "ObservationDenoiser",
    "PayloadTooLargeError",
    "PlanStateMachine",
    "RankedRef",
    "RedisBlackboard",
    "Ref",
    "ReferenceAudit",
    "SearchBlackboardTool",
    "Slot",
    "SlotSnapshot",
    "SlotSummary",
    "SnapshotService",
    "SnapshotStore",
    "TraceExporter",
    "TraceRecord",
    "TraceSink",
    "TraceSnapshot",
    "VersionMeta",
    "audit_refs",
    "extract_refs",
    "fold_and_commit",
    "new_id",
    "resolve_refs_in_payload",
    "run_child_with_blackboard",
]
