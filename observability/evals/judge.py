"""判官层：Judge 协议 + Pairwise 双向交换去偏 + Golden Set Kappa 准入。

ScriptedJudge 是确定性假判官，用于无真实模型时验证框架；
生产接入真实 LLM 时实现同一个 compare 协议即可替换。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Protocol, Sequence

from pydantic import BaseModel

Winner = Literal["A", "B", "TIE"]


class JudgeVerdict(BaseModel):
    choice: Literal["FIRST", "SECOND", "TIE"]
    reason: str = ""


class Judge(Protocol):
    async def compare(
        self, *, question: str, first: str, second: str, rubric: str
    ) -> JudgeVerdict: ...


class ScriptedJudge:
    """按关键词命中数打分；平分时恒选 FIRST，故意保留位置偏见。

    位置偏见用于验证双向交换机制能把它降级为 TIE。
    """

    def __init__(self, keywords: tuple[str, ...] = ("正确", "依据", "步骤")) -> None:
        self._keywords = keywords

    async def compare(
        self, *, question: str, first: str, second: str, rubric: str
    ) -> JudgeVerdict:
        score_first = sum(1 for word in self._keywords if word in first)
        score_second = sum(1 for word in self._keywords if word in second)
        if score_first > score_second:
            return JudgeVerdict(choice="FIRST", reason=f"关键词 {score_first}>{score_second}")
        if score_second > score_first:
            return JudgeVerdict(choice="SECOND", reason=f"关键词 {score_second}>{score_first}")
        return JudgeVerdict(choice="FIRST", reason="平分，位置偏见生效")


async def _swap_pairwise(
    judge: Judge,
    *,
    question: str,
    ans_a: str,
    ans_b: str,
    rubric: str,
) -> tuple[Winner, bool]:
    """A/B 正反各判一次，返回 (去偏后胜者, 是否发生位置翻转)。"""
    res_1 = await judge.compare(question=question, first=ans_a, second=ans_b, rubric=rubric)
    res_2 = await judge.compare(question=question, first=ans_b, second=ans_a, rubric=rubric)
    winner_1: Winner = {"FIRST": "A", "SECOND": "B", "TIE": "TIE"}[res_1.choice]
    winner_2: Winner = {"FIRST": "B", "SECOND": "A", "TIE": "TIE"}[res_2.choice]
    flipped = winner_1 != winner_2
    return (winner_1 if not flipped else "TIE"), flipped


async def reliable_pairwise_judge(
    judge: Judge,
    *,
    question: str,
    ans_a: str,
    ans_b: str,
    rubric: str,
) -> Winner:
    """交换 A/B 顺序测两次；结果反转说明受位置偏见影响，降级为 TIE。"""
    winner, _ = await _swap_pairwise(
        judge, question=question, ans_a=ans_a, ans_b=ans_b, rubric=rubric
    )
    return winner


def cyclic_criterion_orders(criteria: Sequence[str]) -> list[tuple[str, ...]]:
    """生成循环置换后的 rubric 维度顺序，使每个维度在各位置各出现一次。"""
    items = tuple(criteria)
    if not items:
        raise ValueError("criteria 不能为空")
    return [items[i:] + items[:i] for i in range(len(items))]


def _format_rubric(order: Sequence[str]) -> str:
    return "\n".join(
        f"{index}. {criterion}" for index, criterion in enumerate(order, start=1)
    )


def _majority_winner(votes: Sequence[Winner]) -> Winner:
    if not votes:
        raise ValueError("至少需要一票")
    counts = {choice: votes.count(choice) for choice in ("A", "B", "TIE")}
    best = max(counts.values())
    leaders = [choice for choice, count in counts.items() if count == best]
    return leaders[0] if len(leaders) == 1 else "TIE"


async def _permuted_with_stats(
    judge: Judge,
    *,
    question: str,
    ans_a: str,
    ans_b: str,
    criteria: Sequence[str],
) -> tuple[Winner, int, int]:
    votes: list[Winner] = []
    flips = 0
    orders = cyclic_criterion_orders(criteria)
    for order in orders:
        winner, flipped = await _swap_pairwise(
            judge,
            question=question,
            ans_a=ans_a,
            ans_b=ans_b,
            rubric=_format_rubric(order),
        )
        votes.append(winner)
        flips += int(flipped)
    return _majority_winner(votes), flips, len(orders)


async def permuted_pairwise_judge(
    judge: Judge,
    *,
    question: str,
    ans_a: str,
    ans_b: str,
    criteria: Sequence[str],
) -> Winner:
    """对 rubric 维度做循环置换，每个顺序内再 A/B 双向交换，最后多数票。"""
    winner, _, _ = await _permuted_with_stats(
        judge,
        question=question,
        ans_a=ans_a,
        ans_b=ans_b,
        criteria=criteria,
    )
    return winner


@dataclass(frozen=True)
class GoldenCase:
    case_id: str
    question: str
    answer_a: str
    answer_b: str
    human_winner: Winner
    rubric: str = ""
    criteria: tuple[str, ...] = ()


@dataclass(frozen=True)
class JudgeReliabilityReport:
    n: int
    kappa: float
    raw_agreement: float
    position_flip_rate: float
    threshold: float
    passed: bool
    judge_labels: tuple[str, ...]
    human_labels: tuple[str, ...]


async def validate_judge_reliability(
    judge: Judge,
    golden_set: Sequence[GoldenCase],
    *,
    threshold: float = 0.80,
) -> JudgeReliabilityReport:
    """Golden Set 对准：去偏后标注与人工标注算 Kappa，并记录位置翻转率。"""
    if not golden_set:
        raise ValueError("Golden Set 不能为空")
    judge_labels: list[Winner] = []
    human_labels: list[Winner] = []
    flips = 0
    swap_count = 0
    for case in golden_set:
        if case.criteria:
            winner, case_flips, case_swaps = await _permuted_with_stats(
                judge,
                question=case.question,
                ans_a=case.answer_a,
                ans_b=case.answer_b,
                criteria=case.criteria,
            )
        else:
            winner, flipped = await _swap_pairwise(
                judge,
                question=case.question,
                ans_a=case.answer_a,
                ans_b=case.answer_b,
                rubric=case.rubric,
            )
            case_flips, case_swaps = int(flipped), 1
        judge_labels.append(winner)
        human_labels.append(case.human_winner)
        flips += case_flips
        swap_count += case_swaps

    kappa = cohen_kappa(judge_labels, human_labels)
    agreement = sum(
        1 for judge_label, human_label in zip(judge_labels, human_labels)
        if judge_label == human_label
    ) / len(golden_set)
    return JudgeReliabilityReport(
        n=len(golden_set),
        kappa=kappa,
        raw_agreement=agreement,
        position_flip_rate=flips / swap_count if swap_count else 0.0,
        threshold=threshold,
        passed=kappa >= threshold,
        judge_labels=tuple(judge_labels),
        human_labels=tuple(human_labels),
    )


def cohen_kappa(rater_a: list[str], rater_b: list[str]) -> float:
    """手写 Cohen's Kappa（环境无 sklearn）：k = (po - pe) / (1 - pe)。

    po 为实际一致率，pe 为按双方各类别边际占比算出的期望一致率。
    """
    if len(rater_a) != len(rater_b):
        raise ValueError("两组标注长度不一致")
    n = len(rater_a)
    if n == 0:
        raise ValueError("空标注集")
    po = sum(1 for a, b in zip(rater_a, rater_b) if a == b) / n
    categories = set(rater_a) | set(rater_b)
    pe = sum((rater_a.count(c) / n) * (rater_b.count(c) / n) for c in categories)
    if pe == 1.0:
        return 1.0
    return (po - pe) / (1 - pe)


def golden_set_gate(
    judge_labels: list[str],
    human_labels: list[str],
    *,
    threshold: float = 0.80,
) -> tuple[float, bool]:
    """准入门槛：k >= 0.80 才允许该判官进入自动化回归流水线。"""
    kappa = cohen_kappa(judge_labels, human_labels)
    return kappa, kappa >= threshold