"""Packaged orchestration presets built on the workflow engine.

These mirror the prompt workflows shipped by pi-subagents, but the parent
remains the decision maker: presets gather evidence and return bounded
reports, they do not silently apply review findings or invent approvals.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from ..agents.registry import AgentRegistry
from ..core.models import Principal, Usage
from .engine import WorkflowEngine
from .specs import (
    ChildOutcome,
    ChildSpec,
    WorkflowResult,
    WorkflowValidationError,
)

RESEARCH_EXPECTED = (
    "返回简洁、有证据的结论：外部来源链接或文件路径与行号、置信度、"
    "缺口、建议的下一步。不要修改文件。"
)
REVIEW_EXPECTED = (
    "严格只输出一个 JSON 对象，字段为 verdict、p0、p1、p2、findings、notes。"
    "verdict 只能是 BLOCK、OK、OK_WITH_NOTES 之一；findings 必须是数组。"
    "不要输出 JSON 之外的文字，不要修改文件。"
)
FIX_EXPECTED = (
    "报告改动文件、执行的命令与退出码、验证证据、剩余风险；没有改动也要说明。"
)
MEMO_EXPECTED = (
    "输出决策备忘录：问题、共识、分歧、证据强度、风险、建议决定与待确认项。"
)

REVIEW_SCHEMA: Mapping[str, Any] = {
    "type": "object",
    "properties": {
        "verdict": {
            "type": "string",
            "enum": ["BLOCK", "OK", "OK_WITH_NOTES"],
        },
        "p0": {"type": "integer", "minimum": 0},
        "p1": {"type": "integer", "minimum": 0},
        "p2": {"type": "integer", "minimum": 0},
        "findings": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "severity": {
                        "type": "string",
                        "enum": ["P0", "P1", "P2"],
                    },
                    "summary": {"type": "string"},
                    "evidence": {"type": "string"},
                    "fix": {"type": "string"},
                },
                "required": ["severity", "summary", "evidence"],
            },
        },
        "notes": {"type": "string"},
    },
    "required": ["verdict", "p0", "p1", "p2", "findings"],
}

ADVISOR_SCHEMA: Mapping[str, Any] = {
    "type": "object",
    "properties": {
        "position": {"type": "string"},
        "evidence": {"type": "array", "items": {"type": "string"}},
        "risks": {"type": "array", "items": {"type": "string"}},
        "confidence": {"type": "number", "minimum": 0, "maximum": 1},
        "open_questions": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["position", "evidence", "risks", "confidence"],
}


@dataclass(frozen=True)
class ResearchAngle:
    key: str
    agent: str
    instruction: str


DEFAULT_RESEARCH_ANGLES: tuple[ResearchAngle, ...] = (
    ResearchAngle(
        "external",
        "researcher",
        "外部证据：查找当前权威来源，包括官方文档、规范、发布说明、"
        "issue 讨论与基准测试。给出链接、置信度和缺口。",
    ),
    ResearchAngle(
        "local",
        "scout",
        "本地代码上下文：检查仓库中的相关文件、既有模式、约束、测试与"
        "集成点。给出文件路径和行号。",
    ),
    ResearchAngle(
        "tradeoffs",
        "researcher",
        "实践权衡：比较候选方案的风险、边界情况、维护成本与验证方式，"
        "指出推荐方案和适用条件。不要修改文件。",
    ),
)


@dataclass
class ResearchReport:
    task: str
    findings: tuple[ChildOutcome, ...]
    workflow: WorkflowResult
    ok: bool
    failures: tuple[ChildOutcome, ...] = ()

    def finding(self, key: str) -> ChildOutcome | None:
        for outcome in self.findings:
            if outcome.key == key:
                return outcome
        return None

    def to_text(self) -> str:
        sections = [f"【研究问题】\n{self.task}"]
        for outcome in self.findings:
            title = f"{outcome.key}（{outcome.agent}）"
            if outcome.ok:
                sections.append(f"### {title}\n{outcome.output_text}")
            else:
                sections.append(
                    f"### {title}\n未完成：{outcome.error_code} "
                    f"{outcome.summary}"
                )
        if self.failures:
            names = ", ".join(outcome.key for outcome in self.failures)
            sections.append(f"【失败角度】{names}")
        return "\n\n".join(sections)


async def parallel_research(
    engine: WorkflowEngine,
    *,
    task: str,
    principal: Principal,
    session_id: str,
    angles: Sequence[ResearchAngle] | None = None,
    trace_id: str | None = None,
    timeout_sec: float | None = None,
    max_children: int | None = None,
) -> ResearchReport:
    angles = tuple(angles or DEFAULT_RESEARCH_ANGLES)
    specs = [
        ChildSpec(
            key=angle.key,
            agent=angle.agent,
            task=(
                f"【研究问题】\n{task}\n\n"
                f"【研究角度：{angle.key}】\n{angle.instruction}"
            ),
            expected_output=RESEARCH_EXPECTED,
        )
        for angle in angles
    ]
    async with engine.workflow(
        "parallel_research",
        task=task,
        principal=principal,
        session_id=session_id,
        trace_id=trace_id,
        timeout_sec=timeout_sec,
        max_children=max_children,
    ) as session:
        try:
            findings = await session.all(specs)
        except WorkflowValidationError as exc:
            workflow = await session.finish(
                ok=False, error=str(exc), failure_kind="validation"
            )
            return ResearchReport(
                task=task,
                findings=(),
                workflow=workflow,
                ok=False,
            )
        workflow = await session.finish()
    failures = tuple(item for item in findings if not item.ok)
    return ResearchReport(
        task=task,
        findings=findings,
        workflow=workflow,
        ok=workflow.ok,
        failures=failures,
    )


@dataclass(frozen=True)
class ReviewAngle:
    key: str
    instruction: str
    agent: str = "reviewer"


DEFAULT_REVIEW_ANGLES: tuple[ReviewAngle, ...] = (
    ReviewAngle(
        "correctness",
        "正确性与回归：变更是否满足请求、保持既有行为、处理边界情况、"
        "避免隐藏的运行时失败。",
    ),
    ReviewAngle(
        "tests",
        "测试与验证：测试或验证是否加在正确的层次、断言是否有意义、"
        "所选的验证命令是否足够。",
    ),
    ReviewAngle(
        "simplicity",
        "简洁与可维护性：不必要复杂度、重复结构、一次性包装、脆弱抽象、"
        "命名与冗余是否值得现在清理。",
    ),
)


@dataclass(frozen=True)
class ReviewCounts:
    verdict: str
    p0: int
    p1: int
    p2: int
    findings: tuple[Mapping[str, Any], ...] = ()


@dataclass
class ReviewReport:
    target: str
    reviews: tuple[ChildOutcome, ...]
    workflow: WorkflowResult | None = None

    @property
    def failures(self) -> tuple[ChildOutcome, ...]:
        return tuple(review for review in self.reviews if not review.ok)

    @property
    def counts(self) -> dict[str, ReviewCounts | None]:
        return {
            review.key: _review_counts(review) for review in self.reviews
        }

    @property
    def invalid(self) -> tuple[ChildOutcome, ...]:
        return tuple(
            review
            for review in self.reviews
            if _review_counts(review) is None
        )

    @property
    def contract_ok(self) -> bool:
        return not self.failures and not self.invalid

    @property
    def p0(self) -> int:
        return sum(
            count.p0 for count in self.counts.values() if count is not None
        )

    @property
    def p1(self) -> int:
        return sum(
            count.p1 for count in self.counts.values() if count is not None
        )

    @property
    def p2(self) -> int:
        return sum(
            count.p2 for count in self.counts.values() if count is not None
        )

    @property
    def blocked(self) -> bool:
        return any(
            count is not None
            and (count.verdict == "BLOCK" or count.p0 > 0)
            for count in self.counts.values()
        )

    @property
    def has_p1(self) -> bool:
        return self.p1 > 0

    @property
    def ok(self) -> bool:
        return self.contract_ok and not self.blocked and not self.has_p1

    def findings(self, severity: str | None = None) -> list[dict[str, Any]]:
        collected: list[dict[str, Any]] = []
        for review in self.reviews:
            counts = _review_counts(review)
            if counts is None:
                continue
            for finding in counts.findings:
                if not isinstance(finding, Mapping):
                    continue
                item = dict(finding)
                if severity is not None and item.get("severity") != severity:
                    continue
                item["reviewer"] = review.key
                collected.append(item)
        return collected

    def to_text(self) -> str:
        sections = [f"【审查目标】\n{self.target}"]
        for review in self.reviews:
            title = f"{review.key}（{review.agent}）"
            if not review.ok:
                sections.append(
                    f"### {title}\n审查失败：{review.error_code} "
                    f"{review.summary}"
                )
                continue
            counts = _review_counts(review)
            if counts is None:
                sections.append(
                    f"### {title}\n输出不符合审查 JSON 契约："
                    f"{review.summary}"
                )
                continue
            sections.append(
                f"### {title}\nverdict={counts.verdict}, "
                f"P0={counts.p0}, P1={counts.p1}, P2={counts.p2}\n"
                f"{review.output_text}"
            )
        return "\n\n".join(sections)


async def parallel_review(
    engine: WorkflowEngine,
    *,
    target: str,
    principal: Principal,
    session_id: str,
    angles: Sequence[ReviewAngle] | None = None,
    trace_id: str | None = None,
    timeout_sec: float | None = None,
    max_children: int | None = None,
) -> ReviewReport:
    angles = tuple(angles or DEFAULT_REVIEW_ANGLES)
    specs = _review_specs(target, angles)
    async with engine.workflow(
        "parallel_review",
        task=target,
        principal=principal,
        session_id=session_id,
        trace_id=trace_id,
        timeout_sec=timeout_sec,
        max_children=max_children,
    ) as session:
        try:
            reviews = await session.all(specs)
        except WorkflowValidationError as exc:
            workflow = await session.finish(
                ok=False, error=str(exc), failure_kind="validation"
            )
            return ReviewReport(target=target, reviews=(), workflow=workflow)
        workflow = await session.finish()
    return ReviewReport(target=target, reviews=reviews, workflow=workflow)


@dataclass
class ReviewLoopReport:
    task: str
    rounds: tuple[ReviewReport, ...]
    fixes: tuple[ChildOutcome, ...]
    stop_reason: str
    workflow: WorkflowResult
    ok: bool
    needs_approval: bool = False
    usage: Usage = field(default_factory=Usage)

    @property
    def final_review(self) -> ReviewReport | None:
        return self.rounds[-1] if self.rounds else None

    def to_text(self) -> str:
        lines = [
            f"【审查循环】{self.task}",
            f"轮次：{len(self.rounds)}；停止原因：{self.stop_reason}",
        ]
        for index, review in enumerate(self.rounds, start=1):
            lines.append(
                f"第 {index} 轮：P0={review.p0}, P1={review.p1}, "
                f"P2={review.p2}, contract_ok={review.contract_ok}"
            )
        for fix in self.fixes:
            status = "成功" if fix.ok else f"失败 {fix.error_code}"
            lines.append(f"修复 {fix.key}：{status}；{fix.summary}")
        if self.needs_approval:
            lines.append("存在 P0 或阻塞项，需要父 Agent 或人工先做决定。")
        return "\n".join(lines)


async def review_loop(
    engine: WorkflowEngine,
    *,
    task: str,
    principal: Principal,
    session_id: str,
    implement: bool = False,
    max_rounds: int = 3,
    fix_agent: str = "worker",
    angles: Sequence[ReviewAngle] | None = None,
    trace_id: str | None = None,
    timeout_sec: float | None = None,
    max_children: int | None = None,
) -> ReviewLoopReport:
    if not 1 <= max_rounds <= 5:
        raise ValueError("max_rounds must be between 1 and 5")
    angles = tuple(angles or DEFAULT_REVIEW_ANGLES)
    rounds: list[ReviewReport] = []
    fixes: list[ChildOutcome] = []
    stop_reason = "not_started"
    needs_approval = False

    async with engine.workflow(
        "review_loop",
        task=task,
        principal=principal,
        session_id=session_id,
        trace_id=trace_id,
        timeout_sec=timeout_sec,
        max_children=max_children,
    ) as session:
        previous_fix: ChildOutcome | None = None
        if implement:
            implement_outcome = await session.run(
                ChildSpec(
                    key="implement",
                    agent=fix_agent,
                    task=task,
                    expected_output=FIX_EXPECTED,
                )
            )
            if not implement_outcome.ok:
                stop_reason = "implement_failed"
                workflow = await session.finish(
                    ok=False,
                    value={"stop_reason": stop_reason},
                    failure_kind="child",
                )
                return _loop_report(
                    task, rounds, fixes, stop_reason, workflow, needs_approval
                )
            previous_fix = implement_outcome

        for round_no in range(1, max_rounds + 1):
            try:
                outcomes = await session.all(
                    _review_specs(
                        task,
                        angles,
                        round_no=round_no,
                        previous=previous_fix,
                    )
                )
            except WorkflowValidationError as exc:
                stop_reason = "validation"
                workflow = await session.finish(
                    ok=False, error=str(exc), failure_kind="validation"
                )
                return _loop_report(
                    task, rounds, fixes, stop_reason, workflow, needs_approval
                )
            review = ReviewReport(target=task, reviews=outcomes)
            rounds.append(review)

            if not review.contract_ok:
                stop_reason = "review_contract"
                break
            if review.blocked:
                stop_reason = "blocked"
                needs_approval = True
                break
            if not review.has_p1:
                stop_reason = "clean"
                break
            if round_no == max_rounds:
                stop_reason = "max_rounds"
                break

            try:
                fix = await session.run(
                    ChildSpec(
                        key=f"fix-{round_no}",
                        agent=fix_agent,
                        task=_fix_task(task, review),
                        expected_output=FIX_EXPECTED,
                    )
                )
            except WorkflowValidationError as exc:
                stop_reason = "validation"
                workflow = await session.finish(
                    ok=False, error=str(exc), failure_kind="validation"
                )
                return _loop_report(
                    task, rounds, fixes, stop_reason, workflow, needs_approval
                )
            fixes.append(fix)
            if not fix.ok:
                stop_reason = "fix_failed"
                break
            previous_fix = fix

        ok = stop_reason == "clean"
        failure_kind = (
            "child"
            if stop_reason
            in ("implement_failed", "fix_failed", "review_contract")
            else None
        )
        workflow = await session.finish(
            ok=ok,
            value={"stop_reason": stop_reason, "rounds": len(rounds)},
            failure_kind=failure_kind,
        )
    return _loop_report(
        task, rounds, fixes, stop_reason, workflow, needs_approval
    )


def _loop_report(
    task: str,
    rounds: list[ReviewReport],
    fixes: list[ChildOutcome],
    stop_reason: str,
    workflow: WorkflowResult,
    needs_approval: bool,
) -> ReviewLoopReport:
    return ReviewLoopReport(
        task=task,
        rounds=tuple(rounds),
        fixes=tuple(fixes),
        stop_reason=stop_reason,
        workflow=workflow,
        ok=stop_reason == "clean",
        needs_approval=needs_approval,
        usage=workflow.usage,
    )


def _review_specs(
    target: str,
    angles: Sequence[ReviewAngle],
    *,
    round_no: int | None = None,
    previous: ChildOutcome | None = None,
) -> list[ChildSpec]:
    specs: list[ChildSpec] = []
    for angle in angles:
        key = f"r{round_no}.{angle.key}" if round_no else angle.key
        task = (
            f"【审查目标】\n{target}\n\n"
            f"【审查角度：{angle.key}】\n{angle.instruction}\n\n"
            "只报告具体的当前问题，必须有文件/行号证据、测试或复现，"
            "或明确的契约矛盾。按 P0/P1/P2 标注；P0 阻塞合并，P1 发布前修复，"
            "P2 仅记录。严格只输出 JSON，不要修改文件。"
        )
        if round_no is not None:
            task += f"\n\n【轮次】第 {round_no} 轮。"
        if previous is not None and previous.result is not None:
            task += (
                f"\n\n【上一阶段产出摘要：{previous.key}】\n"
                f"{previous.output_text}"
            )
        specs.append(
            ChildSpec(
                key=key,
                agent=angle.agent,
                task=task,
                expected_output=REVIEW_EXPECTED,
                output_schema=REVIEW_SCHEMA,
            )
        )
    return specs


def _review_counts(outcome: ChildOutcome) -> ReviewCounts | None:
    data = outcome.structured
    if not isinstance(data, Mapping):
        return None
    verdict = data.get("verdict")
    if not isinstance(verdict, str):
        return None
    verdict = verdict.strip().upper()
    if verdict not in {"BLOCK", "OK", "OK_WITH_NOTES"}:
        return None
    try:
        p0 = int(data.get("p0", 0))
        p1 = int(data.get("p1", 0))
        p2 = int(data.get("p2", 0))
    except (TypeError, ValueError):
        return None
    if min(p0, p1, p2) < 0:
        return None
    raw_findings = data.get("findings", [])
    if not isinstance(raw_findings, list):
        return None
    findings = tuple(
        item for item in raw_findings if isinstance(item, Mapping)
    )
    return ReviewCounts(
        verdict=verdict,
        p0=p0,
        p1=p1,
        p2=p2,
        findings=findings,
    )


def _fix_task(target: str, review: ReviewReport) -> str:
    p1_findings = review.findings("P1")
    if p1_findings:
        payload: Any = p1_findings
    else:
        payload = [
            {
                "reviewer": item.key,
                "structured": item.structured,
            }
            for item in review.reviews
            if _review_counts(item) is not None
        ]
    return (
        f"【原始任务】\n{target}\n\n"
        "【本轮只做】只应用下列已筛选的 P1 修复项，保持已批准范围，"
        "不要处理 P2 或可选改进。至少运行一次聚焦验证。"
        "报告改动文件、命令与退出码、验证证据、剩余风险。\n\n"
        f"【修复依据 JSON】\n{json.dumps(payload, ensure_ascii=False)}"
    )


@dataclass
class CouncilReport:
    question: str
    advisors: tuple[str, ...]
    passes: tuple[tuple[ChildOutcome, ...], ...]
    memo: ChildOutcome | None
    workflow: WorkflowResult
    ok: bool

    @property
    def final_positions(self) -> tuple[ChildOutcome, ...]:
        return self.passes[-1] if self.passes else ()

    def to_text(self) -> str:
        lines = [
            f"【议事问题】{self.question}",
            f"顾问：{', '.join(self.advisors)}",
        ]
        for pass_no, outcomes in enumerate(self.passes, start=1):
            lines.append(f"## 第 {pass_no} 轮")
            for outcome in outcomes:
                if outcome.ok:
                    lines.append(
                        f"- {outcome.key}：{outcome.output_text}"
                    )
                else:
                    lines.append(
                        f"- {outcome.key}：失败 {outcome.error_code} "
                        f"{outcome.summary}"
                    )
        if self.memo is not None:
            lines.append(f"## 决策备忘录\n{self.memo.output_text}")
        else:
            lines.append(
                "## 决策备忘录\n未配置 chair；由父 Agent 基于以上材料撰写最终备忘录。"
            )
        return "\n\n".join(lines)


async def council(
    engine: WorkflowEngine,
    *,
    question: str,
    principal: Principal,
    session_id: str,
    advisors: Sequence[str] | None = None,
    max_passes: int = 2,
    chair: str | None = None,
    trace_id: str | None = None,
    timeout_sec: float | None = None,
    max_children: int | None = None,
) -> CouncilReport:
    if max_passes not in (2, 3):
        raise ValueError("max_passes must be 2 or 3")
    async with engine.workflow(
        "council",
        task=question,
        principal=principal,
        session_id=session_id,
        trace_id=trace_id,
        timeout_sec=timeout_sec,
        max_children=max_children,
    ) as session:
        try:
            roster = _select_advisors(engine.registry, advisors)
            passes: list[tuple[ChildOutcome, ...]] = []
            outcomes = await session.all(
                _advisor_specs(question, roster, pass_no=1)
            )
            passes.append(outcomes)
            for pass_no in range(2, max_passes + 1):
                packet = _curate_packet(question, outcomes)
                outcomes = await session.all(
                    _advisor_specs(
                        question,
                        roster,
                        pass_no=pass_no,
                        packet=packet,
                    )
                )
                passes.append(outcomes)
            memo: ChildOutcome | None = None
            if chair is not None:
                packet = _curate_packet(question, passes[-1])
                memo = await session.run(
                    ChildSpec(
                        key="memo",
                        agent=chair,
                        task=(
                            f"【议事问题】\n{question}\n\n"
                            "你是最终备忘录撰写者，不新增顾问。基于以下匿名材料"
                            "写出决策备忘录：共识、分歧、证据强度、风险、"
                            "建议决定、待确认项。\n\n"
                            f"{packet}"
                        ),
                        expected_output=MEMO_EXPECTED,
                    )
                )
        except WorkflowValidationError as exc:
            workflow = await session.finish(
                ok=False, error=str(exc), failure_kind="validation"
            )
            return CouncilReport(
                question=question,
                advisors=(),
                passes=(),
                memo=None,
                workflow=workflow,
                ok=False,
            )

        final_ok = sum(1 for outcome in passes[-1] if outcome.ok) >= 2
        memo_ok = memo is None or memo.ok
        all_ok = all(
            outcome.ok for pass_outcomes in passes for outcome in pass_outcomes
        )
        report_ok = final_ok and memo_ok and all_ok
        workflow = await session.finish(
            ok=report_ok,
            value={"passes": len(passes), "advisors": list(roster)},
            failure_kind=None if report_ok else "child",
        )
    return CouncilReport(
        question=question,
        advisors=roster,
        passes=tuple(passes),
        memo=memo,
        workflow=workflow,
        ok=report_ok,
    )


def _select_advisors(
    registry: AgentRegistry, requested: Sequence[str] | None
) -> tuple[str, ...]:
    if requested is not None:
        if isinstance(requested, str):
            raise WorkflowValidationError(
                "advisors must be a sequence of agent names, not a string"
            )
        names = tuple(dict.fromkeys(requested))
        if not 2 <= len(names) <= 4:
            raise WorkflowValidationError(
                "council needs 2 to 4 advisors"
            )
        for name in names:
            if not registry.contains(name):
                raise WorkflowValidationError(f"unknown advisor agent: {name}")
        return names

    names = [
        name
        for name in registry.names()
        if name.startswith("council_") or name.startswith("council-")
    ][:3]
    for fallback in ("oracle", "reviewer"):
        if len(names) >= 2:
            break
        if registry.contains(fallback) and fallback not in names:
            names.append(fallback)
    if len(names) < 2:
        raise WorkflowValidationError(
            "council needs at least two advisors; register council_* agents "
            "or provide oracle/reviewer"
        )
    return tuple(names[:4])


def _advisor_specs(
    question: str,
    advisors: Sequence[str],
    *,
    pass_no: int,
    packet: str | None = None,
) -> list[ChildSpec]:
    specs: list[ChildSpec] = []
    for index, name in enumerate(advisors):
        label = chr(ord("A") + index)
        task = (
            f"【议事问题】\n{question}\n\n"
            f"你是顾问 {label}（{name}）。独立给出你的判断，不得假设看到"
            "其他顾问的原始对话或转录。\n"
            f"【第 {pass_no} 轮】给出立场、证据、风险、置信度（0-1）和"
            "待确认问题。严格输出 JSON；不要修改文件。"
        )
        if packet:
            task += (
                "\n\n【父级整理的匿名跨顾问材料】\n"
                f"{packet}\n"
                "可以维持或修改立场，并指出你与其他立场的分歧。"
            )
        specs.append(
            ChildSpec(
                key=f"p{pass_no}.{name}",
                agent=name,
                task=task,
                expected_output=(
                    "严格输出 JSON：position、evidence、risks、confidence、"
                    "open_questions。"
                ),
                output_schema=ADVISOR_SCHEMA,
            )
        )
    return specs


def _curate_packet(
    question: str, outcomes: Sequence[ChildOutcome]
) -> str:
    lines = [
        f"问题：{question}",
        "以下为父级整理的匿名顾问摘要，不是原始对话或转录：",
    ]
    for index, outcome in enumerate(outcomes):
        label = f"顾问 {chr(ord('A') + index)}"
        if outcome.structured is not None:
            payload: Any = dict(outcome.structured)
        elif outcome.ok:
            payload = {"position": outcome.summary}
        else:
            payload = {
                "error": outcome.error_code,
                "message": outcome.summary,
            }
        lines.append(
            f"- {label}：{json.dumps(payload, ensure_ascii=False)}"
        )
    return "\n".join(lines)
