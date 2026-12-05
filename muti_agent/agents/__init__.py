"""Agent definitions, discovery, registry, and launch preflight."""

from .definition import AgentDefinitionError, definition_from_metadata
from .frontmatter import (
    FrontmatterDocument,
    FrontmatterError,
    parse_frontmatter,
)
from .loader import (
    DEFAULT_AGENTS_DIR,
    AgentSource,
    LoadDiagnostic,
    LoadResult,
    load_agents,
    load_builtin_agents,
)
from .preflight import LaunchContract, PreflightResult, resolve_launch_contract
from .registry import AgentRegistry

__all__ = [
    "AgentDefinitionError",
    "AgentRegistry",
    "AgentSource",
    "DEFAULT_AGENTS_DIR",
    "FrontmatterDocument",
    "FrontmatterError",
    "LaunchContract",
    "LoadDiagnostic",
    "LoadResult",
    "PreflightResult",
    "definition_from_metadata",
    "load_agents",
    "load_builtin_agents",
    "parse_frontmatter",
    "resolve_launch_contract",
]
