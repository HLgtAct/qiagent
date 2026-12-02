"""判官层：Judge 协议 + Pairwise 双向交换去偏 + Golden Set Kappa 准入。

ScriptedJudge 是确定性假判官，用于无真实模型时验证框架；
生产接入真实 LLM 时实现同一个 compare 协议即可替换。
"""

from __future__ import annotations

from typing import Literal, Protocol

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


async def reliable_pairwise_judge(
    judge: Judge,
    *,
    question: str,
    ans_a: str,
    ans_b: str,
    rubric: str,
) -> Winner:
    """交换 A/B 顺序测两次；结果反转说明受位置偏见影响，降级为 TIE。"""
    res_1 = await judge.compare(question=question, first=ans_a, second=ans_b, rubric=rubric)
    res_2 = await judge.compare(question=question, first=ans_b, second=ans_a, rubric=rubric)
    winner_1: Winner = {"FIRST": "A", "SECOND": "B", "TIE": "TIE"}[res_1.choice]
    winner_2: Winner = {"FIRST": "B", "SECOND": "A", "TIE": "TIE"}[res_2.choice]
    return winner_1 if winner_1 == winner_2 else "TIE"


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