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
    BeforeLLM,
    BeforeLLMResult,
    HarnessHooks,
    HarnessLimits,
    HarnessResult,
    HarnessSpanNames,
    HarnessStatus,
    HarnessStop,
    LLMFailure,
    TurnPatch,
    TurnSnapshot,
    compose_hooks,
)
from .tools import (
    FunctionToolExecutor,
    HarnessToolContext,
    HarnessToolResult,
    ToolExecutor,
)

__all__ = [
    "AgentHarness",
    "BeforeLLM",
    "BeforeLLMResult",
    "CompactionEvent",
    "CompactionPolicy",
    "EventSink",
    "FunctionToolExecutor",
    "HarnessEvent",
    "HarnessEventType",
    "HarnessHooks",
    "HarnessLimits",
    "HarnessResult",
    "HarnessSpanNames",
    "HarnessStatus",
    "HarnessStop",
    "HarnessToolContext",
    "HarnessToolResult",
    "LLMFailure",
    "ToolExecutor",
    "ToolRegistryExecutor",
    "TurnPatch",
    "TurnSnapshot",
    "compose_hooks",
]
