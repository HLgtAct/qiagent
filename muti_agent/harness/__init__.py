"""Generic agent harness independent of agents, permissions, and business tasks.

Module map:

* ``events``   -- agent/turn/message/tool lifecycle events
* ``tools``    -- ToolExecutor protocol and a small in-memory executor
* ``adapters`` -- bridge to the project's ToolRegistry
* ``context``  -- bridge to agent_memory compaction and fact extraction
* ``loop``     -- AgentHarness, limits, hooks, and run result
"""

from .adapters import ToolRegistryExecutor
from .context import CompactionEvent, CompactionPolicy
from .events import EventSink, HarnessEvent, HarnessEventType
from .loop import (
    AgentHarness,
    HarnessHooks,
    HarnessLimits,
    HarnessResult,
    HarnessStatus,
    TurnPatch,
    TurnSnapshot,
)
from .tools import (
    FunctionToolExecutor,
    HarnessToolContext,
    HarnessToolResult,
    ToolExecutor,
)

__all__ = [
    "AgentHarness",
    "CompactionEvent",
    "CompactionPolicy",
    "EventSink",
    "FunctionToolExecutor",
    "HarnessEvent",
    "HarnessEventType",
    "HarnessHooks",
    "HarnessLimits",
    "HarnessResult",
    "HarnessStatus",
    "HarnessToolContext",
    "HarnessToolResult",
    "ToolExecutor",
    "ToolRegistryExecutor",
    "TurnPatch",
    "TurnSnapshot",
]
