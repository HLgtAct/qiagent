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
    TaskGoal,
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
from .tool_access import ToolAccessError, ToolAccessPolicy, assemble_tools
from .tools import (
    BudgetSignal,
    FunctionTool,
    GuardedTool,
    Tool,
    ToolBudgetTracker,
    ToolContext,
    ToolRegistry,
    ToolResult,
    cap_tool_result,
    validate_arguments,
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
    "GuardedTool",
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
    "TaskGoal",
    "Tool",
    "ToolAccessError",
    "ToolAccessPolicy",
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
    "cap_tool_result",
    "assemble_tools",
    "new_id",
    "preview_rows",
    "validate_arguments",
]
