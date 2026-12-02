"""评测报告组装与版本回归对比。

胜率口径：A=基线版本，B=候选版本；win_rate = B 胜场 / 总场数，
TIE 计入分母（弃权不算赢）。对比前强制通过 Benchmark 指纹门禁。
"""

from __future__ import annotations

import time
from dataclasses import asdict
from typing import Any

from pydantic import BaseModel, Field

from .attribution import Attribution
from .judge import Winner
from .manifest import BenchmarkManifest, SubjectManifest, assert_comparable


class PairwiseResult(BaseModel):
    case_id: str
    winner: Winner


class EvaluationReport(BaseModel):
    subject: SubjectManifest
    benchmark: BenchmarkManifest
    metrics: dict[str, Any]
    judgments: list[PairwiseResult] = Field(default_factory=list)
    attributions: list[dict[str, Any]] = Field(default_factory=list)
    generated_at: float = Field(default_factory=time.time)

    def add_attribution(self, attribution: Attribution) -> None:
        self.attributions.append(asdict(attribution))


def outcome_counts(report: EvaluationReport) -> dict[str, int]:
    counts = {"win": 0, "loss": 0, "tie": 0}
    for judgment in report.judgments:
        key = {"B": "win", "A": "loss", "TIE": "tie"}[judgment.winner]
        counts[key] += 1
    return counts


def win_rate(report: EvaluationReport) -> float | None:
    if not report.judgments:
        return None
    return outcome_counts(report)["win"] / len(report.judgments)


def compare_reports(
    baseline: EvaluationReport, candidate: EvaluationReport
) -> dict[str, Any]:
    assert_comparable(baseline.benchmark, candidate.benchmark)
    deltas: dict[str, float] = {}
    for key, base_value in baseline.metrics.items():
        cand_value = candidate.metrics.get(key)
        if isinstance(base_value, (int, float)) and isinstance(cand_value, (int, float)):
            deltas[key] = round(cand_value - base_value, 4)
    return {
        "benchmark_fingerprint": candidate.benchmark.fingerprint(),
        "subject_baseline": baseline.subject.fingerprint(),
        "subject_candidate": candidate.subject.fingerprint(),
        "metric_deltas": deltas,
        "candidate_outcomes": outcome_counts(candidate),
        "candidate_win_rate": win_rate(candidate),
    }