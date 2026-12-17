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
from .session import SkillActivation, SkillSession

LOAD_SKILL_TOOL = "load_skill"
RUN_SKILL_SCRIPT_TOOL = SKILL_SCRIPT_TOOL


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
    on_activate: Callable[[SkillActivation], None] | None = None,
) -> tuple[FunctionTool, ...]:
    """Build per-session tools; they close over one agent's visible skills.

    Never register these into a shared ``ToolRegistry``: the enum and the
    session binding belong to a single agent run.
    """
    runner = runner or DryRunScriptRunner()
    names = [entry.name for entry in session.index()]

    async def load_skill(
        arguments: Mapping[str, Any], context: ToolContext
    ) -> ToolResult:
        name = str(arguments.get("name", ""))
        try:
            activation = session.activation(name)
        except ValueError as exc:
            return ToolResult(str(exc), is_error=True)
        if on_activate is not None:
            on_activate(activation)
        skill = activation.skill
        lines = [activation.body or "(empty body)"]
        if skill.scripts:
            lines.append("脚本：\n" + "\n".join(f"- {item}" for item in skill.scripts))
        if skill.resources:
            lines.append(
                "资源：\n" + "\n".join(f"- {item}" for item in skill.resources)
            )
        lines.append(
            f"可用工具（收窄后）：{', '.join(activation.tool_names) or '无'}"
        )
        return ToolResult(
            content="\n\n".join(lines),
            attributes={
                "skill.name": skill.name,
                "skill.version": skill.version,
                "skill.digest": skill.digest,
                "skill.narrowed": activation.narrowed,
            },
        )

    async def run_skill_script(
        arguments: Mapping[str, Any], context: ToolContext
    ) -> ToolResult:
        name = str(arguments.get("skill", ""))
        script = str(arguments.get("script", ""))
        extra = str(arguments.get("arguments", "") or "")
        try:
            activation = session.activation(name)
            resolve_script(activation.skill, script)
        except ValueError as exc:
            return ToolResult(str(exc), is_error=True)
        return await runner.run(activation.skill, script, extra, context)

    load_tool = FunctionTool(
        name=LOAD_SKILL_TOOL,
        description=(
            "读取一个已装配 skill 的正文与资源清单，并把后续可用工具收窄到该 skill"
            " 声明的范围。只读。【何时调用】需要按某套流程执行任务时。"
        ),
        parameters={
            "type": "object",
            "properties": {
                "name": {
                    "type": "string",
                    "enum": names or [""],
                }
            },
            "required": ["name"],
            "additionalProperties": False,
        },
        handler=load_skill,
    )
    if not include_scripts:
        return (load_tool,)
    return (
        load_tool,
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
