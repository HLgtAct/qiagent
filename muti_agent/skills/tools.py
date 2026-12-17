"""Read-only skill loading plus a gateway-constrained script runner.

Scripts are never executed by the skill itself. ``run_skill_script`` is a normal
``Tool`` declaration: it carries ``mutation`` and ``authority_action`` so the
runtime's authority guard and ``GuardedTool`` still apply. The default runner is
a dry run, because executing arbitrary files is a separate sandbox decision.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any, Protocol

from ..core.tool_access import SKILL_SCRIPT_TOOL
from ..core.tools import FunctionTool, ToolContext, ToolResult
from .models import SkillDefinition
from .session import SkillSession

LOAD_SKILL_TOOL = "load_skill"
UNLOAD_SKILL_TOOL = "unload_skill"
RUN_SKILL_SCRIPT_TOOL = SKILL_SCRIPT_TOOL
SKILL_CONTROL_TOOLS = frozenset({LOAD_SKILL_TOOL, UNLOAD_SKILL_TOOL})


class SkillScriptRunner(Protocol):
    async def run(
        self,
        skill: SkillDefinition,
        script: str,
        arguments: str,
        context: ToolContext,
    ) -> ToolResult: ...


class DryRunScriptRunner:
    """Default runner: reports the exact command it would execute."""

    async def run(
        self,
        skill: SkillDefinition,
        script: str,
        arguments: str,
        context: ToolContext,
    ) -> ToolResult:
        return ToolResult(
            content=(
                f"[dry-run] python {skill.name}/{script}"
                + (f" {arguments}" if arguments else "")
            ),
            attributes={
                "skill.name": skill.name,
                "skill.script": script,
                "skill.dry_run": True,
            },
        )


def build_skill_tools(
    session: SkillSession,
    runner: SkillScriptRunner | None = None,
    *,
    include_scripts: bool = True,
    on_change: Callable[[SkillSession], None] | None = None,
) -> tuple[FunctionTool, ...]:
    """Build per-session tools; they close over one agent's visible skills.

    Never register these into a shared ``ToolRegistry``: the enum and the
    session binding belong to a single agent run.
    """
    runner = runner or DryRunScriptRunner()
    names = [entry.name for entry in session.index()]

    def changed() -> None:
        if on_change is not None:
            on_change(session)

    def surface_line() -> str:
        allowed = session.effective_tools()
        if allowed is None:
            return "当前未收窄工具。"
        return (
            f"当前激活 skill：{', '.join(session.active_names)}；"
            f"可用工具（收窄后）：{', '.join(sorted(allowed)) or '无'}"
        )

    async def load_skill(
        arguments: Mapping[str, Any], context: ToolContext
    ) -> ToolResult:
        name = str(arguments.get("name", ""))
        try:
            activation = session.activate(name)
        except ValueError as exc:
            return ToolResult(str(exc), is_error=True)
        changed()
        skill = activation.skill
        lines = [activation.body or "(empty body)"]
        if skill.scripts:
            lines.append("脚本：\n" + "\n".join(f"- {item}" for item in skill.scripts))
        if skill.resources:
            lines.append(
                "资源：\n" + "\n".join(f"- {item}" for item in skill.resources)
            )
        if activation.dropped_tools:
            lines.append(
                "注意：以下工具在 skill 中声明但当前 Agent 不可用，已忽略："
                + ", ".join(activation.dropped_tools)
            )
        lines.append(surface_line())
        return ToolResult(
            content="\n\n".join(lines),
            attributes={
                "skill.name": skill.name,
                "skill.version": skill.version,
                "skill.digest": skill.digest,
                "skill.narrowed": activation.narrowed,
                "skill.active": list(session.active_names),
                "skill.dropped_tools": list(activation.dropped_tools),
            },
        )

    async def unload_skill(
        arguments: Mapping[str, Any], context: ToolContext
    ) -> ToolResult:
        name = str(arguments.get("name", ""))
        if not session.deactivate(name):
            return ToolResult(f"skill 未激活：{name}", is_error=True)
        changed()
        return ToolResult(
            content=f"已卸载 skill：{name}。{surface_line()}",
            attributes={"skill.name": name, "skill.active": list(session.active_names)},
        )

    async def run_skill_script(
        arguments: Mapping[str, Any], context: ToolContext
    ) -> ToolResult:
        name = str(arguments.get("skill", ""))
        script = str(arguments.get("script", ""))
        extra = str(arguments.get("arguments", "") or "")
        if name not in session.active_names:
            return ToolResult(
                f"skill 未激活：{name}；请先调用 {LOAD_SKILL_TOOL}", is_error=True
            )
        try:
            activation = session.activation(name)
            resolve_script(activation.skill, script)
        except ValueError as exc:
            return ToolResult(str(exc), is_error=True)
        return await runner.run(activation.skill, script, extra, context)

    name_schema = {
        "type": "object",
        "properties": {"name": {"type": "string", "enum": names or [""]}},
        "required": ["name"],
        "additionalProperties": False,
    }
    load_tool = FunctionTool(
        name=LOAD_SKILL_TOOL,
        description=(
            "读取一个已装配 skill 的正文与资源清单，并把后续可用工具收窄到已激活"
            " skill 声明范围的并集。只读。【何时调用】需要按某套流程执行任务时。"
        ),
        parameters=name_schema,
        handler=load_skill,
    )
    unload_tool = FunctionTool(
        name=UNLOAD_SKILL_TOOL,
        description=(
            "卸载一个已激活的 skill，恢复其收窄前的工具范围。只读。"
            "【何时调用】该流程已完成、需要切换到其它工作时。"
        ),
        parameters=name_schema,
        handler=unload_skill,
    )
    if not include_scripts:
        return (load_tool, unload_tool)
    return (
        load_tool,
        unload_tool,
        FunctionTool(
            name=RUN_SKILL_SCRIPT_TOOL,
            description=(
                "运行 skill 目录内声明的脚本；脚本必须位于 scripts/ 且已登记。"
                "【何时调用】skill 正文要求执行某个脚本时。"
            ),
            parameters={
                "type": "object",
                "properties": {
                    "skill": {"type": "string", "enum": names or [""]},
                    "script": {"type": "string"},
                    "arguments": {"type": "string", "default": ""},
                },
                "required": ["skill", "script"],
                "additionalProperties": False,
            },
            handler=run_skill_script,
            mutation=True,
            authority_action="execute_mutation",
        ),
    )


def resolve_script(skill: SkillDefinition, script: str):
    """Resolve a declared script path and reject escapes and symlink tricks."""
    candidate = (skill.root / script).resolve()
    if candidate != skill.root and not candidate.is_relative_to(skill.root):
        raise ValueError(f"script escapes skill root: {script!r}")
    relative = candidate.relative_to(skill.root).as_posix()
    if relative not in skill.scripts:
        raise ValueError(f"script is not declared: {script!r}")
    return candidate
