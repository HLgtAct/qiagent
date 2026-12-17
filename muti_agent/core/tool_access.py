"""Default-deny tool assembly: declared tools ∩ deployment role policy.

Agents declare the tools they need; a deployment-side policy caps what a
principal may use. The policy lives outside the agent definition so editing an
agent file cannot widen its own permissions.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field

from .config import RuntimeConfig
from .models import AgentDefinition, Principal
from .tools import GuardedTool, Tool, ToolRegistry

_SUBAGENT_TOOL = "subagent"
SKILL_SCRIPT_TOOL = "run_skill_script"
# Provided by the runtime rather than the ToolRegistry, so not existence-checked.
RUNTIME_TOOLS = frozenset({_SUBAGENT_TOOL, SKILL_SCRIPT_TOOL})


class ToolAccessError(ValueError):
    """Raised when an agent declares a tool that is unknown or not granted."""


@dataclass(frozen=True)
class ToolAccessPolicy:
    """Principal roles -> tool groups or tool names.

    An empty policy grants nothing. ``RuntimeConfig.tool_access = None`` means
    the deployment adds no extra restriction beyond the agent's declaration.
    """

    roles: Mapping[str, frozenset[str]] = field(default_factory=dict)
    groups: Mapping[str, frozenset[str]] = field(default_factory=dict)

    def allows(self, principal: Principal, tool_name: str) -> bool:
        granted: set[str] = set()
        for role in principal.roles:
            for item in self.roles.get(role, ()):
                granted.update(self.groups.get(item, (item,)))
        return tool_name in granted

    def validate(self) -> None:
        for role, items in self.roles.items():
            if not str(role).strip():
                raise ValueError("tool_access role must be non-empty")
            for item in items:
                if not str(item).strip():
                    raise ValueError(
                        f"tool_access[{role!r}] contains an empty entry"
                    )
        for group, names in self.groups.items():
            if not str(group).strip():
                raise ValueError("tool_access group name must be non-empty")
            for name in names:
                if not str(name).strip():
                    raise ValueError(
                        f"tool_access group {group!r} contains an empty name"
                    )


def assemble_tools(
    agent: AgentDefinition,
    principal: Principal,
    registry: ToolRegistry,
    policy: ToolAccessPolicy | None = None,
) -> dict[str, Tool]:
    """Resolve the effective tool set, failing fast on bad declarations."""
    return resolve_tools(
        agent.tools, principal, registry, policy, owner=f"Agent {agent.name}"
    )


def resolve_tools(
    names: Iterable[str],
    principal: Principal,
    registry: ToolRegistry,
    policy: ToolAccessPolicy | None = None,
    *,
    owner: str,
) -> dict[str, Tool]:
    """Single decision point for "declared ∩ role policy", shared by main and child agents."""
    names = tuple(names)
    declared = sorted({name for name in names if name not in RUNTIME_TOOLS})
    unknown = [name for name in declared if not registry.contains(name)]
    if unknown:
        raise ToolAccessError(f"{owner} 声明了未注册工具：{', '.join(unknown)}")
    if policy is not None:
        checked = declared + ([SKILL_SCRIPT_TOOL] if SKILL_SCRIPT_TOOL in names else [])
        denied = [name for name in checked if not policy.allows(principal, name)]
        if denied:
            raise ToolAccessError(f"{owner} 声明了角色越权工具：{', '.join(denied)}")
    return {name: registry.get(name) for name in declared}


def guard_tool(tool: Tool, config: RuntimeConfig) -> GuardedTool:
    return GuardedTool(
        tool,
        validate=config.validate_tool_arguments,
        max_output_chars=config.tool_output_max_chars,
    )


def authority_guard(tool: Tool, config: RuntimeConfig) -> str | None:
    """Return a denial message when the authority policy blocks this tool, else None."""
    action = tool.authority_action
    if action is None:
        return None
    decision = config.authority.resolve(action)
    if decision == "forbid":
        return f"权限策略禁止操作：{action}。"
    if decision == "confirm":
        return f"操作 {action} 需要人工审批，但当前运行未接入审批管理器，已拒绝执行。"
    return None
