"""Turn a verified successful run into a candidate playbook.

Only clean data is kept: failed calls and consecutive duplicates are dropped,
and the raw transcript is never stored. Argument slot extraction is left as a
future step; this skeleton keeps literal values and records tool versions.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from time import time

from .embedding import DEFAULT_DIM, embed, task_signature
from .models import Playbook, PlaybookStep, RunTrace, ToolCallRecord


@dataclass(frozen=True)
class ExtractionPolicy:
    require_evidence: bool = True
    max_steps: int = 12


class PlaybookExtractor:
    def __init__(
        self,
        policy: ExtractionPolicy | None = None,
        *,
        dim: int = DEFAULT_DIM,
    ) -> None:
        self.policy = policy or ExtractionPolicy()
        self.dim = dim

    def extract(self, trace: RunTrace, *, now: float | None = None) -> Playbook | None:
        if not trace.success:
            return None
        if self.policy.require_evidence and not trace.evidence.strip():
            return None
        steps = self._steps(trace.tool_calls)
        if not steps:
            return None
        signature = task_signature(trace.task)
        digest = hashlib.sha256(
            "|".join(
                (signature, "->".join(step.tool for step in steps), trace.evidence)
            ).encode("utf-8")
        ).hexdigest()[:16]
        return Playbook(
            playbook_id=digest,
            signature=signature,
            title=(trace.task.strip() or "untitled")[:60],
            description=(
                f"{len(steps)} 步流程；验证：{trace.evidence.strip()[:120]}"
            ),
            steps=steps,
            preconditions=tuple(
                sorted(f"tool:{step.tool}" for step in steps)
            ),
            verification=trace.evidence.strip(),
            tool_versions=dict(trace.tool_versions),
            tenant=trace.tenant,
            role=trace.role,
            created_at=trace.created_at or (now if now is not None else time()),
            embedding=embed(trace.task, self.dim),
        )

    def _steps(
        self, calls: tuple[ToolCallRecord, ...]
    ) -> tuple[PlaybookStep, ...]:
        cleaned: list[ToolCallRecord] = []
        for call in calls:
            if call.is_error:
                continue
            if cleaned and _same_call(cleaned[-1], call):
                continue
            cleaned.append(call)
        return tuple(
            PlaybookStep(tool=call.name, arguments=dict(call.arguments))
            for call in cleaned[: self.policy.max_steps]
        )


def _same_call(left: ToolCallRecord, right: ToolCallRecord) -> bool:
    return left.name == right.name and dict(left.arguments) == dict(right.arguments)
