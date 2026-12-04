"""探针验收：确定性出题（答案来自原始 entry）→ 只给摘要答题 → 召回率与幻觉率。"""
from __future__ import annotations

import argparse
import json
import os
import re
from dataclasses import dataclass, field
from typing import Any, Callable

from .provider import FauxProvider, OpenAICompatProvider, Provider

ABSTAIN_MARKERS = (
    "(unknown)",
    "unknown",
    "不知道",
    "无法确定",
    "无法回答",
    "没有信息",
    "no information",
)
ANSWER_SYSTEM_PROMPT = "只根据给定摘要回答；摘要没有依据就写 (unknown)，不要编造。"
CANNED_NARRATIVE = (
    "## Goal\n(unknown)\n## Progress\n(unknown)\n## Next Steps\n(unknown)\n## Key Decisions\n(unknown)"
)
_ERROR_LINE = re.compile(r"(?:error|exception|traceback|failed|assert|panic|报错|失败|异常)", re.I)
_ERROR_SIGNATURE = re.compile(r"[A-Za-z_][\w.]*(?:Error|Exception|Warning)")
_CANDIDATE_RE = re.compile(r"[\w.\-]*(?:/[\w.\-]+)+|[A-Za-z][\w.\-]*\.[A-Za-z0-9]{1,6}")
_MARKUP_RE = re.compile(r"</?[A-Za-z][\w.\-]*>")
_GOAL_STOPWORDS = frozenset({"the", "and", "for", "with", "this", "that", "给", "模块", "一个", "我们"})


@dataclass(frozen=True)
class ProbeTemplate:
    id: str
    match: Callable[[Any], bool]
    question: str
    answer: Callable[[list[Any]], list[str]]
    score: Callable[[str, tuple[str, ...]], str]
    weak: bool = False


@dataclass(frozen=True)
class ProbeQuestion:
    id: str
    template_id: str
    question: str
    expected: tuple[str, ...]
    weak: bool
    score: Callable[[str, tuple[str, ...]], str]


@dataclass
class ProbeReport:
    total: int
    hits: int
    answered: int
    hallucinated: int
    weak_total: int
    weak_hits: int
    details: list[dict] = field(default_factory=list)

    @property
    def recall(self) -> float:
        return self.hits / self.total if self.total else 0.0

    @property
    def hallucination_rate(self) -> float:
        return self.hallucinated / self.answered if self.answered else 0.0

    @property
    def weak_recall(self) -> float:
        return self.weak_hits / self.weak_total if self.weak_total else 0.0


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", str(text).replace("\\", "/")).strip().lower()


def entry_text(entry: Any) -> str:
    data = getattr(entry, "data", entry)
    if isinstance(data, dict):
        content = data.get("content")
        if isinstance(content, str):
            return content
        return json.dumps(data, ensure_ascii=False, sort_keys=True)
    return str(data)


def _tool_calls(entries: list[Any]) -> list[tuple[str, dict, str]]:
    out: list[tuple[str, dict, str]] = []
    for entry in entries:
        if entry.type != "message":
            continue
        for call in entry.data.get("tool_calls") or []:
            function = call.get("function") or {}
            try:
                args = json.loads(function.get("arguments") or "{}")
            except json.JSONDecodeError:
                args = {}
            out.append((function.get("name", ""), args, call.get("id", "")))
    return out


def _tool_results(entries: list[Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for entry in entries:
        if entry.type != "message":
            continue
        if entry.data.get("role") == "tool" or entry.data.get("tool_call_id"):
            out[entry.data.get("tool_call_id")] = entry
    return out


def _modified_files(entries: list[Any]) -> list[str]:
    return sorted(
        {
            _norm(args["path"])
            for name, args, _ in _tool_calls(entries)
            if name in ("write", "edit") and args.get("path")
        }
    )


def _failed_commands(entries: list[Any]) -> list[str]:
    results = _tool_results(entries)
    out: set[str] = set()
    for name, args, call_id in _tool_calls(entries):
        if name != "bash" or not args.get("command"):
            continue
        result = results.get(call_id)
        if result is None:
            continue
        code = result.data.get("exit_code")
        if isinstance(code, int) and code != 0:
            out.add(_norm(args["command"]))
    return sorted(out)


def _error_snippets(entries: list[Any], limit: int = 3) -> list[str]:
    out: list[str] = []
    for entry in entries:
        if entry.type != "message":
            continue
        for line in entry_text(entry).splitlines():
            candidate = line.strip()
            if candidate and _ERROR_LINE.search(candidate) and candidate not in out:
                out.append(candidate)
            if len(out) >= limit:
                return out
    return out


def _error_signatures(entries: list[Any]) -> list[str]:
    out: list[str] = []
    for snippet in _error_snippets(entries):
        match = _ERROR_SIGNATURE.search(snippet)
        signature = match.group(0).lower() if match else _norm(snippet)[:30]
        if signature not in out:
            out.append(signature)
    return out


def _goal_keywords(entries: list[Any], limit: int = 8) -> list[str]:
    first_user = next(
        (e for e in entries if e.type == "message" and e.data.get("role") == "user"), None
    )
    if first_user is None:
        return []
    seen: set[str] = set()
    out: list[str] = []
    for word in re.findall(r"[A-Za-z0-9_]{3,}|[一-鿿]{2,}", entry_text(first_user)):
        lowered = word.lower()
        if lowered in seen or lowered in _GOAL_STOPWORDS:
            continue
        seen.add(lowered)
        out.append(lowered)
        if len(out) >= limit:
            break
    return out


def _score_all_present(answer: str, expected: tuple[str, ...]) -> str:
    haystack = _norm(answer)
    return "hit" if all(_norm(item) in haystack for item in expected) else "miss"


def _score_keyword_overlap(answer: str, expected: tuple[str, ...]) -> str:
    if not expected:
        return "miss"
    haystack = _norm(answer)
    present = sum(1 for item in expected if _norm(item) in haystack)
    return "hit" if present / len(expected) >= 0.5 else "miss"


def _has_error_line(entry: Any) -> bool:
    return entry.type == "message" and any(
        _ERROR_LINE.search(line) for line in entry_text(entry).splitlines()
    )


TEMPLATES: tuple[ProbeTemplate, ...] = (
    ProbeTemplate(
        id="files-modified-v1",
        match=lambda entry: entry.type == "message"
        and any(
            (call.get("function") or {}).get("name") in ("write", "edit")
            for call in entry.data.get("tool_calls") or []
        ),
        question="本次会话修改过哪些文件？逐个列出路径。",
        answer=_modified_files,
        score=_score_all_present,
    ),
    ProbeTemplate(
        id="failed-commands-v1",
        match=lambda entry: entry.type == "message"
        and entry.data.get("role") == "tool"
        and isinstance(entry.data.get("exit_code"), int)
        and entry.data.get("exit_code") != 0,
        question="哪些命令执行失败了？逐个列出完整命令。",
        answer=_failed_commands,
        score=_score_all_present,
    ),
    ProbeTemplate(
        id="error-snippets-v1",
        match=_has_error_line,
        question="出现过哪些报错？列出错误类型或报错片段。",
        answer=_error_signatures,
        score=_score_all_present,
        weak=True,
    ),
    ProbeTemplate(
        id="user-goal-v1",
        match=lambda entry: entry.type == "message" and entry.data.get("role") == "user",
        question="用户的原始目标是什么？",
        answer=_goal_keywords,
        score=_score_keyword_overlap,
        weak=True,
    ),
)


def build_questions(region: list[Any]) -> list[ProbeQuestion]:
    out: list[ProbeQuestion] = []
    for template in TEMPLATES:
        if not any(template.match(entry) for entry in region):
            continue
        expected = tuple(template.answer(region))
        if not expected:
            continue
        out.append(
            ProbeQuestion(
                id=template.id,
                template_id=template.id,
                question=template.question,
                expected=expected,
                weak=template.weak,
                score=template.score,
            )
        )
    return out


def _is_abstain(answer: str) -> bool:
    lowered = answer.lower()
    return any(marker in lowered for marker in ABSTAIN_MARKERS)


def _unsupported_candidates(answer: str, archive_norm: str) -> list[str]:
    text = _MARKUP_RE.sub(" ", answer)
    candidates = {match.group(0).lower() for match in _CANDIDATE_RE.finditer(text)}
    return sorted(candidate for candidate in candidates if candidate and candidate not in archive_norm)


def judge(question: ProbeQuestion, answer: str, archive_norm: str) -> tuple[str, bool, bool]:
    normalized = _norm(answer)
    abstain = _is_abstain(answer) and not any(
        _norm(item) in normalized for item in question.expected
    )
    hallucinated = bool(_unsupported_candidates(answer, archive_norm))
    verdict = question.score(answer, question.expected)
    return verdict, hallucinated, abstain


def run_probe(
    questions: list[ProbeQuestion], summary: str, provider: Provider, archive_text: str
) -> ProbeReport:
    archive_norm = _norm(archive_text)
    hits = answered = hallucinated = weak_total = weak_hits = 0
    details: list[dict] = []
    for question in questions:
        response = provider.complete(
            [
                {"role": "system", "content": ANSWER_SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": f"摘要：\n{summary}\n\n问题：{question.question}",
                },
            ],
            max_tokens=512,
        )
        answer = response.text or ""
        if response.error:
            answer = "(unknown)"
        verdict, is_hallucinated, abstain = judge(question, answer, archive_norm)
        hit = verdict == "hit" and not abstain
        if hit:
            hits += 1
        if not abstain:
            answered += 1
            if is_hallucinated:
                hallucinated += 1
        if question.weak:
            weak_total += 1
            if hit:
                weak_hits += 1
        details.append(
            {
                "id": question.id,
                "weak": question.weak,
                "expected": list(question.expected),
                "answer": answer,
                "verdict": "hit" if hit else "miss",
                "abstain": abstain,
                "hallucinated": is_hallucinated and not abstain,
            }
        )
    return ProbeReport(
        total=len(questions),
        hits=hits,
        answered=answered,
        hallucinated=hallucinated,
        weak_total=weak_total,
        weak_hits=weak_hits,
        details=details,
    )


def replay_compaction(store: Any) -> tuple[str | None, list[Any], str | None]:
    path = store.branch()
    compaction = None
    for entry in path:
        if entry.type == "compaction":
            compaction = entry
    if compaction is None:
        return None, path, None
    first_kept = compaction.data.get("first_kept_entry_id")
    region: list[Any] = []
    for entry in path:
        if entry.id == first_kept:
            break
        region.append(entry)
    return compaction.data.get("summary", ""), region, first_kept


def split_summary(summary: str) -> tuple[str, str]:
    """把压缩产物拆成 (叙事摘要, 账本块)，用于隔离账本贡献的基线对比。"""
    index = summary.find("<ledger>")
    if index == -1:
        return summary, ""
    return summary[:index].rstrip(), summary[index:]


def _build_provider(args: argparse.Namespace) -> Provider:
    if args.provider == "faux":
        return FauxProvider(lambda messages: CANNED_NARRATIVE)
    return OpenAICompatProvider(
        base_url=args.base_url or os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1"),
        model=args.model or os.environ.get("OPENAI_MODEL", "gpt-4o-mini"),
    )


def main(argv: list[str] | None = None) -> int:
    from .compaction import CompactionSettings, compact
    from .ledger import replay
    from .session import SessionStore

    parser = argparse.ArgumentParser(prog="python -m agent_memory.probe")
    parser.add_argument("session")
    parser.add_argument("--provider", choices=("faux", "openai"), default="faux")
    parser.add_argument("--base-url", default=None)
    parser.add_argument("--model", default=None)
    parser.add_argument("--recompact", action="store_true")
    parser.add_argument("--baseline", action="store_true")
    args = parser.parse_args(argv)

    store = SessionStore(args.session)
    store.load(args.session)
    view = replay(store.fact_records())
    summary, region, _ = replay_compaction(store)
    if args.recompact or summary is None:
        result = compact(store, view, _build_provider(args), CompactionSettings())
        if result is None:
            print("未触发压缩：水位不足或无可压缩区间")
            return 1
        summary, region, _ = replay_compaction(store)
    if args.provider == "faux":
        answer_provider: Provider = FauxProvider(lambda messages: summary)
        mode = "faux 抽取式答题（衡量摘要覆盖度与摘要自身幻觉）"
    else:
        answer_provider = _build_provider(args)
        mode = "真实模型只读摘要答题"
    questions = build_questions(region)
    archive = "\n".join(entry_text(entry) for entry in store.branch())
    report = run_probe(questions, summary, answer_provider, archive)
    payload: dict[str, object] = {
        "mode": mode,
        "questions": report.total,
        "recall": round(report.recall, 4),
        "hallucination_rate": round(report.hallucination_rate, 4),
        "weak_recall": round(report.weak_recall, 4),
        "answered": report.answered,
        "details": report.details,
    }
    if args.baseline:
        narrative, ledger_block = split_summary(summary)
        if args.provider == "faux":
            baseline_provider: Provider = FauxProvider(lambda messages: narrative)
        else:
            baseline_provider = _build_provider(args)
        baseline = run_probe(questions, narrative, baseline_provider, archive)
        payload["baseline"] = {
            "mode": "同一会话、同一叙事，仅移除账本块",
            "ledger_chars": len(ledger_block),
            "recall": round(baseline.recall, 4),
            "hallucination_rate": round(baseline.hallucination_rate, 4),
            "weak_recall": round(baseline.weak_recall, 4),
            "answered": baseline.answered,
            "details": baseline.details,
        }
        payload["ledger_gain"] = {
            "recall": round(report.recall - baseline.recall, 4),
            "hallucination_rate": round(
                report.hallucination_rate - baseline.hallucination_rate, 4
            ),
        }
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
