"""Stable core contracts shared by the runtime, agents, and workflows.

This package is deliberately dependency-free (standard library only) and has no
imports from ``old`` or from the higher layers. ``old`` remains a reference
archive; new code builds on this package.
"""

from .config import (
    AuthorityPolicy,
    BudgetLimit,
    Limits,
    RuntimeConfig,
    ToolBudget,
    UsageBudget,
)
from .events import Event, EventBus, EventType
from .llm import LLMProvider, LLMResponse, ScriptedLLM
from .models import (
    AgentDefinition,
    Artifact,
    ChatMessage,
    DispatchRequest,
    Principal,
    SubAgentResult,
    ToolCall,
    ToolSpec,
    Usage,
    UserRequest,
    new_id,
)
from .prompts import (
    CHILD_BOUNDARY_INSTRUCTION,
    MAIN_AGENT_SYSTEM_PROMPT,
    ROUTER_SYSTEM_PROMPT,
    SYNTHESIS_SYSTEM_PROMPT,
    build_child_messages,
    build_synthesis_messages,
)
from .state import SharedState, StateEntry
from .storage import (
    ArtifactStore,
    InMemoryArtifactStore,
    JsonFileArtifactStore,
    preview_rows,
)
from .tools import (
    BudgetSignal,
    FunctionTool,
    Tool,
    ToolBudgetTracker,
    ToolContext,
    ToolRegistry,
    ToolResult,
)

__all__ = [
    "AgentDefinition",
    "Artifact",
    "ArtifactStore",
    "AuthorityPolicy",
    "BudgetLimit",
    "BudgetSignal",
    "CHILD_BOUNDARY_INSTRUCTION",
    "ChatMessage",
    "DispatchRequest",
    "Event",
    "EventBus",
    "EventType",
    "FunctionTool",
    "InMemoryArtifactStore",
    "JsonFileArtifactStore",
    "LLMProvider",
    "LLMResponse",
    "Limits",
    "MAIN_AGENT_SYSTEM_PROMPT",
    "Principal",
    "ROUTER_SYSTEM_PROMPT",
    "RuntimeConfig",
    "SYNTHESIS_SYSTEM_PROMPT",
    "ScriptedLLM",
    "SharedState",
    "StateEntry",
    "SubAgentResult",
    "Tool",
    "ToolBudget",
    "ToolBudgetTracker",
    "ToolCall",
    "ToolContext",
    "ToolRegistry",
    "ToolResult",
    "ToolSpec",
    "Usage",
    "UserRequest",
    "UsageBudget",
    "build_child_messages",
    "build_synthesis_messages",
    "new_id",
    "preview_rows",
]
