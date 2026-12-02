"""评测用例与 JSONL 读写。expected_answer 留空表示待人工补标。"""

from __future__ import annotations

from pathlib import Path

from pydantic import BaseModel


class EvalCase(BaseModel):
    case_id: str
    question: str
    expected_answer: str = ""
    expected_label: str | None = None  # 期望工具/路由/归因类别，供分类指标使用
    source_trace_id: str | None = None


def load_cases(path: str | Path) -> list[EvalCase]:
    return [
        EvalCase.model_validate_json(line)
        for line in Path(path).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def dump_cases(path: str | Path, cases: list[EvalCase]) -> None:
    Path(path).write_text(
        "\n".join(case.model_dump_json() for case in cases) + "\n",
        encoding="utf-8",
    )