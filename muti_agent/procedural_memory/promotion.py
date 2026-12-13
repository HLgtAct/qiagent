"""Promote a proven playbook into a skill draft.

Promotion is gated: enough uses, a healthy success rate, and (by default) a
Gold Set comparison that shows the guided flow beats free tool selection.
Writing the draft is separate from publishing; review and versioning stay human.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from ..skills.evaluation import StrategyComparison
from .models import Playbook


@dataclass(frozen=True)
class PromotionPolicy:
    min_uses: int = 3
    min_success_rate: float = 0.8
    require_eval: bool = True


@dataclass(frozen=True)
class SkillDraft:
    name: str
    description: str
    version: str
    allowed_tools: tuple[str, ...]
    body: str
    source_playbook: str

    def to_markdown(self) -> str:
        tools = ", ".join(self.allowed_tools)
        return (
            "---\n"
            f"name: {self.name}\n"
            f"description: {json.dumps(self.description, ensure_ascii=False)}\n"
            f"version: {self.version}\n"
            f"allowed-tools: [{tools}]\n"
            "---\n\n"
            f"{self.body}\n"
        )


@dataclass(frozen=True)
class PromotionResult:
    adopt: bool
    draft: SkillDraft | None
    reason: str


class PlaybookPromoter:
    def __init__(self, policy: PromotionPolicy | None = None) -> None:
        self.policy = policy or PromotionPolicy()

    def promote(
        self,
        playbook: Playbook,
        *,
        evaluation: StrategyComparison | None = None,
    ) -> PromotionResult:
        if playbook.stats.uses < self.policy.min_uses:
            return PromotionResult(False, None, "insufficient reuse evidence")
        if playbook.stats.success_rate < self.policy.min_success_rate:
            return PromotionResult(False, None, "success rate below threshold")
        if self.policy.require_eval and evaluation is None:
            return PromotionResult(False, None, "awaiting gold-set evaluation")
        if evaluation is not None and not evaluation.adopt:
            return PromotionResult(False, None, evaluation.reason)
        return PromotionResult(True, self._draft(playbook), "promoted to skill draft")

    def _draft(self, playbook: Playbook) -> SkillDraft:
        steps = "\n".join(
            f"{index}. 调用 `{step.tool}`，参数 "
            f"`{json.dumps(dict(step.arguments), ensure_ascii=False)}`"
            for index, step in enumerate(playbook.steps, 1)
        )
        preconditions = "\n".join(f"- {item}" for item in playbook.preconditions)
        body = (
            "## 适用条件\n"
            f"{preconditions or '- 无额外前置条件'}\n\n"
            "## 步骤\n"
            f"{steps}\n\n"
            "## 验证\n"
            f"{playbook.verification or '完成前必须核对输出与任务要求一致。'}\n"
        )
        return SkillDraft(
            name=f"playbook-{playbook.playbook_id[:8]}",
            description=playbook.description,
            version="0.1.0",
            allowed_tools=tuple(sorted(playbook.required_tools())),
            body=body,
            source_playbook=playbook.playbook_id,
        )


def write_skill_draft(draft: SkillDraft, skills_dir: str | Path) -> Path:
    root = Path(skills_dir) / draft.name
    root.mkdir(parents=True, exist_ok=True)
    path = root / "SKILL.md"
    path.write_text(draft.to_markdown(), encoding="utf-8")
    return path
