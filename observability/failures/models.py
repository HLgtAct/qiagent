"""结构化故障记录：Span/Event 之外，排错账本专用的稳定数据结构。

一条 FailureRecord 只保留定位所需字段（错误码、栈帧、副作用状态、指纹、
证据引用），不内联大段日志或工具输出，目标单条 1-3KB。
"""

from __future__ import annotations

import time
import uuid
from typing import Any, Literal

from pydantic import BaseModel, Field

SideEffectState = Literal["none", "committed", "uncertain"]


class StackFrame(BaseModel):
    file: str
    line: int
    function: str = ""


class FailureRecord(BaseModel):
    failure_id: str = Field(default_factory=lambda: uuid.uuid4().hex)
    timestamp: float = Field(default_factory=time.time)

    trace_id: str | None = None
    run_id: str | None = None
    span_id: str | None = None
    parent_span_id: str | None = None

    stage: str = "tool"
    tool_name: str | None = None
    agent_name: str | None = None

    error_code: str
    exception_type: str | None = None
    message: str = ""
    stack_frames: list[StackFrame] = Field(default_factory=list)

    retryable: bool = False
    side_effect_state: SideEffectState | None = None
    attempt: int | None = None

    input_ref: str | None = None
    fingerprint: str = ""
    evidence_refs: list[str] = Field(default_factory=list)
    attributes: dict[str, Any] = Field(default_factory=dict)
