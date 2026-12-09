"""Optional bridge from the runtime onto the shared blackboard.

The blackboard package stays self-contained; this adapter is the only place
where the runtime decides to:
* externalise oversized tool observations into a ``bb://`` handle;
* hydrate exact handles inside a dispatch payload before the child sees it;
* fold a long child output into a handle instead of pasting it into the parent;
* audit a final draft for fabricated handles.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, replace
from typing import Any

from ..blackboard import (
    ChildEnvelope,
    HydrationPolicy,
    HydrationResult,
    ObservationDenoiser,
    ReferenceAudit,
    Slot,
    new_id,
)
from ..blackboard.bridge import BlackboardHandoff
from ..blackboard.ports import Blackboard
from ..core.models import ToolCall
from ..harness import HarnessHooks, HarnessToolResult


@dataclass(frozen=True)
class BlackboardHookSettings:
    denoise_threshold_chars: int = 2_500
    denoise_preview_chars: int = 1_200
    child_output_threshold_chars: int = 4_000
    child_slot_ns: str = "child_out"
    hydrate_dispatch: bool = True
    audit_answers: bool = True
    fail_on_dangling_refs: bool = False


class BlackboardHooks:
    """Harness hooks plus handoff helpers for one blackboard instance."""

    def __init__(
        self,
        blackboard: Blackboard,
        *,
        settings: BlackboardHookSettings | None = None,
        hydration_policy: HydrationPolicy | None = None,
        denoiser: ObservationDenoiser | None = None,
    ) -> None:
        self.settings = settings or BlackboardHookSettings()
        self.blackboard = blackboard
        self.handoff = BlackboardHandoff(
            blackboard,
            hydration_policy=hydration_policy,
            denoiser=denoiser
            or ObservationDenoiser(
                blackboard,
                threshold_chars=self.settings.denoise_threshold_chars,
                preview_chars=self.settings.denoise_preview_chars,
            ),
        )
        self.search_tool = self.handoff.search_tool()

    def as_hooks(self) -> HarnessHooks:
        return HarnessHooks(after_tool_result=self.after_tool_result)

    async def after_tool_result(
        self, call: ToolCall, result: HarnessToolResult
    ) -> HarnessToolResult:
        if result.is_error or not result.content:
            return result
        denoised = await self.handoff.denoise(
            tool_name=call.name,
            content=result.content,
            is_error=result.is_error,
        )
        if not denoised.truncated or denoised.ref is None:
            return result
        return replace(
            result,
            content=denoised.content,
            attributes={
                **result.attributes,
                "blackboard.ref": denoised.ref.handle,
                "blackboard.original_chars": denoised.original_chars,
                "blackboard.denoised": True,
            },
        )

    async def hydrate_dispatch(
        self, payload: dict[str, Any]
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        if not self.settings.hydrate_dispatch:
            return payload, {}
        hydration: HydrationResult = await self.handoff.outbound(payload)
        attributes = {
            "blackboard.hydrated_refs": len(hydration.injected),
            "blackboard.skipped_refs": len(hydration.skipped),
            "blackboard.hydrated_tokens": hydration.total_tokens,
            "blackboard.inline_refs": len(hydration.inline_refs),
        }
        return dict(hydration.payload), attributes

    async def fold_child_output(
        self,
        *,
        agent: str,
        output: str,
        summary: str,
        status: str = "success",
    ) -> ChildEnvelope | None:
        if len(output) < self.settings.child_output_threshold_chars:
            return None
        slot = Slot(
            self.settings.child_slot_ns,
            f"{_safe_key(agent)}_{new_id('out')}",
        )
        return await self.handoff.inbound(
            slot=slot,
            output=output,
            summary=summary,
            source=agent,
            kind="text",
        )

    async def audit(self, draft_text: str) -> ReferenceAudit:
        return await self.handoff.audit(draft_text)


def value_as_text(value: Any) -> str:
    if isinstance(value, str):
        return value
    return json.dumps(value, ensure_ascii=False)


def _safe_key(name: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_.-]+", "_", name).strip("._-")
    return (cleaned or "agent")[:48]
