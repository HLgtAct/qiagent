"""Bad Case 自动归因 + 脱敏回流提取。

归因按优先级标记第一现场（与指导文档一致）：
工具执行异常 > RAG 召回缺失 > 规划死循环 > 主 Agent 推理/幻觉。
回流提取只取初始输入并脱敏，标准答案必须人工补齐后才可入测试集。
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass

from tracing.models import SpanRecord, group_by_parent
from tracing.sanitize import mask_text

from .cases import EvalCase


@dataclass(frozen=True)
class Attribution:
    trace_id: str
    category: str
    span_id: str | None
    evidence: str


def attribute_trace(
    spans: list[SpanRecord],
    *,
    judge_lost: bool = False,
    retrieval_threshold: float = 0.5,
) -> Attribution | None:
    """对失败 trace 定位根因；无失败信号返回 None。"""
    root = group_by_parent(spans)[None][0]

    bad_tools = sorted(
        (
            s
            for s in spans
            if s.span_type == "tool" and s.status in ("ERROR", "TIMEOUT")
        ),
        key=lambda s: s.start_time,
    )
    if bad_tools:
        first = bad_tools[0]
        return Attribution(
            root.trace_id,
            "工具执行异常",
            first.span_id,
            f"{first.name} status={first.status}: {first.error_message}",
        )

    for span in spans:
        if span.span_type != "retrieval":
            continue
        scores = span.attributes.get("rag.rerank_scores") or []
        if scores and max(scores) < retrieval_threshold:
            return Attribution(
                root.trace_id,
                "RAG召回缺失",
                span.span_id,
                f"最高相似度 {max(scores)} < 阈值 {retrieval_threshold}",
            )

    breaker = root.attributes.get("qiagent.circuit_breaker", "")
    if breaker:
        return Attribution(root.trace_id, "规划死循环", root.span_id, breaker)

    if judge_lost or root.status != "OK":
        return Attribution(
            root.trace_id,
            "主Agent推理/幻觉",
            root.span_id,
            "工具与检索均正常，但最终答案判错",
        )
    return None


def extract_case(spans: list[SpanRecord]) -> EvalCase:
    """从失败 trace 脱敏提取初始输入，沉淀为待补标的回归用例。"""
    tree = group_by_parent(spans)
    root = tree[None][0]
    question = root.attributes.get("qiagent.initial_input")
    if question is None:
        llms = sorted(
            (s for s in spans if s.span_type == "llm"),
            key=lambda s: s.start_time,
        )
        question = llms[0].attributes.get("gen_ai.prompt", "") if llms else ""
    return EvalCase(
        case_id=f"reflux-{uuid.uuid4().hex[:8]}",
        question=mask_text(str(question)),
        source_trace_id=root.trace_id,
    )