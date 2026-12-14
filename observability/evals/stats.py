"""置信区间与配对检验：为指标差异给出抽样误差范围和显著性裁决。

口径约定：
* 比率区间用 Wilson，避免小样本或比例接近 0/1 时 Wald 区间越界
* 二值配对只统计不一致用例：b=基线失败候选通过，c=基线通过候选失败
* 差值 delta=(b-c)/n，CI 用配对方差的正态近似
* 显著性以精确双侧 McNemar 为准，并要求 CI 不跨 0，两个条件同时满足才判定显著
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from statistics import NormalDist
from typing import Literal, Sequence

Verdict = Literal["candidate_better", "baseline_better", "inconclusive"]


@dataclass(frozen=True)
class ConfidenceInterval:
    estimate: float
    low: float
    high: float
    confidence: float


@dataclass(frozen=True)
class PairedBinaryResult:
    n: int
    baseline_rate: float
    candidate_rate: float
    delta: float
    discordant_candidate: int
    discordant_baseline: int
    ci_low: float
    ci_high: float
    p_value: float
    confidence: float
    alpha: float
    verdict: Verdict

    @property
    def significant(self) -> bool:
        return self.verdict != "inconclusive"


def z_for_confidence(confidence: float) -> float:
    if not 0.0 < confidence < 1.0:
        raise ValueError("confidence 必须在 (0, 1) 内")
    return NormalDist().inv_cdf(1.0 - (1.0 - confidence) / 2.0)


def proportion_ci(
    successes: int, total: int, *, confidence: float = 0.95
) -> ConfidenceInterval:
    """单组通过率的 Wilson 置信区间，estimate 仍为普通点估计 successes/total。"""
    if total <= 0:
        raise ValueError("total 必须大于 0")
    if not 0 <= successes <= total:
        raise ValueError("successes 必须在 [0, total] 内")
    z = z_for_confidence(confidence)
    p = successes / total
    denominator = 1.0 + z * z / total
    center = (p + z * z / (2.0 * total)) / denominator
    margin = z * math.sqrt(p * (1.0 - p) / total + z * z / (4.0 * total * total)) / denominator
    return ConfidenceInterval(
        estimate=p,
        low=max(0.0, center - margin),
        high=min(1.0, center + margin),
        confidence=confidence,
    )


def mcnemar_exact_p(discordant_candidate: int, discordant_baseline: int) -> float:
    """精确双侧 McNemar 检验：不一致对 b/c 各服从 Binomial(b+c, 0.5)。"""
    if discordant_candidate < 0 or discordant_baseline < 0:
        raise ValueError("不一致对数不能为负")
    total = discordant_candidate + discordant_baseline
    if total == 0:
        return 1.0
    smaller = min(discordant_candidate, discordant_baseline)
    tail = sum(math.comb(total, k) for k in range(smaller + 1)) / (2**total)
    return min(1.0, 2.0 * tail)


def paired_binary_comparison(
    baseline: Sequence[bool],
    candidate: Sequence[bool],
    *,
    confidence: float = 0.95,
    alpha: float | None = None,
) -> PairedBinaryResult:
    """同一批用例上比较两版二值结果（如 pass/fail）的配对差异。"""
    if len(baseline) != len(candidate):
        raise ValueError("baseline 与 candidate 长度不一致")
    if not baseline:
        raise ValueError("空样本集")
    if alpha is None:
        alpha = 1.0 - confidence
    if not 0.0 < alpha < 1.0:
        raise ValueError("alpha 必须在 (0, 1) 内")

    n = len(baseline)
    b = sum(1 for base, cand in zip(baseline, candidate) if not base and cand)
    c = sum(1 for base, cand in zip(baseline, candidate) if base and not cand)
    delta = (b - c) / n
    variance = (b + c) / n - delta * delta
    se = math.sqrt(max(variance, 0.0) / n)
    z = z_for_confidence(confidence)
    ci_low = delta - z * se
    ci_high = delta + z * se
    p_value = mcnemar_exact_p(b, c)

    if p_value < alpha and ci_low > 0.0 and delta > 0.0:
        verdict: Verdict = "candidate_better"
    elif p_value < alpha and ci_high < 0.0 and delta < 0.0:
        verdict = "baseline_better"
    else:
        verdict = "inconclusive"

    return PairedBinaryResult(
        n=n,
        baseline_rate=sum(baseline) / n,
        candidate_rate=sum(candidate) / n,
        delta=delta,
        discordant_candidate=b,
        discordant_baseline=c,
        ci_low=ci_low,
        ci_high=ci_high,
        p_value=p_value,
        confidence=confidence,
        alpha=alpha,
        verdict=verdict,
    )
