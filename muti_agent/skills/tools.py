"""Read-only skill loading plus a gateway-constrained script runner.

Scripts are never executed by the skill itself. ``run_skill_script`` is a normal
``Tool`` declaration: it carries ``mutation`` and ``authority_action`` so the
runtime's authority guard and ``GuardedTool`` still apply. The default runner is
a dry run, because executing arbitrary files is a separate sandbox decision.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Protocol

from ..core.tools import FunctionTool, ToolContext, ToolResult, ToolRegistry
from .models import SkillDefinition
from .session import SkillSession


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
) -> tuple[FunctionTool, ...]:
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

    return (
        FunctionTool(
            name="load_skill",
            description=(
                "读取一个已装配 skill 的正文与资源清单。只读。"
                "【何时调用】需要按某套流程执行任务时。"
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
        ),
        FunctionTool(
            name="run_skill_script",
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


def register_skill_tools(
    registry: ToolRegistry,
    session: SkillSession,
    runner: SkillScriptRunner | None = None,
) -> tuple[str, ...]:
    tools = build_skill_tools(session, runner)
    for tool in tools:
        registry.register(tool, replace=True)
    return tuple(tool.spec.name for tool in tools)
