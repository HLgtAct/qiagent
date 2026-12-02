"""端到端走查：python -m evals.demo

合成 4 条轨迹（正常/工具异常/召回缺失/熔断）→ 指标聚合 →
双向交换判官 → Golden Set Kappa 准入 → 根因归因 → 脱敏回流 →
双 Manifest 门禁下的版本对比。全部确定性输出，无外部模型依赖。
"""

from __future__ import annotations

import asyncio
import tempfile
from pathlib import Path

from tracing import (
    MemorySpanSink,
    SpanExporter,
    SpanRecord,
    init_trace_context,
    new_trace_id,
    set_default_exporter,
    trace_span,
)

from .attribution import attribute_trace, extract_case
from .cases import dump_cases, load_cases
from .judge import ScriptedJudge, golden_set_gate, reliable_pairwise_judge
from .manifest import BenchmarkManifest, SubjectManifest
from .metrics import aggregate, group_traces
from .report import EvaluationReport, PairwiseResult, compare_reports

GOOD_ANSWER = "正确做法分三个步骤，依据是平台退货政策第七条。"
BAD_ANSWER = "我不太清楚。"
RUBRIC = "按正确性与依据充分性比较两个回答"


async def llm_span(sleep: float = 0.01) -> None:
    async with trace_span("llm", "deepseek-chat") as span:
        await asyncio.sleep(sleep)
        span.add_event("gen_ai.first_token")
        span.set_attribute("gen_ai.usage.input_tokens", 800)
        span.set_attribute("gen_ai.usage.output_tokens", 200)


async def make_traces() -> list[list[SpanRecord]]:
    sink = MemorySpanSink()
    exporter = SpanExporter(sink, batch_size=50, flush_interval=0.05)
    set_default_exporter(exporter)
    exporter.start()

    # trace 1：正常链路
    init_trace_context(new_trace_id())
    async with trace_span(
        "agent", "master_agent", **{"qiagent.initial_input": "怎么退货？"}
    ):
        await llm_span()
        async with trace_span("tool", "mcp:query_db"):
            await asyncio.sleep(0.01)
        async with trace_span("retrieval", "rag_search") as span:
            span.set_attribute("rag.rerank_scores", [0.91, 0.85])

    # trace 2：工具异常（初始输入带敏感信息，供回流脱敏演示）
    init_trace_context(new_trace_id())
    try:
        async with trace_span(
            "agent",
            "master_agent",
            **{
                "qiagent.initial_input": (
                    "手机号 13812345678，api_key=sk-abc123def456ghi789，查订单"
                )
            },
        ):
            await llm_span()
            async with trace_span("tool", "mcp:send_mail"):
                raise ValueError("smtp auth failed")
    except ValueError:
        pass

    # trace 3：RAG 召回缺失（工具正常但答案判错）
    init_trace_context(new_trace_id())
    async with trace_span("agent", "master_agent"):
        await llm_span()
        async with trace_span("retrieval", "rag_search") as span:
            span.set_attribute("rag.rerank_scores", [0.21, 0.13])

    # trace 4：规划死循环熔断
    init_trace_context(new_trace_id())
    async with trace_span("agent", "master_agent") as root:
        for _ in range(5):
            await llm_span(0.002)
        root.set_attribute("qiagent.circuit_breaker", "stagnation_detected")

    await exporter.aclose()
    set_default_exporter(None)
    return group_traces(sink.spans)


async def main() -> None:
    traces = await make_traces()

    print("== 1. 确定性指标（4 条合成轨迹） ==")
    metrics = aggregate(traces)
    for key, value in metrics.items():
        print(f"  {key}: {value}")
    print()

    print("== 2. Pairwise 双向交换判官 ==")
    judge = ScriptedJudge()
    win_1 = await reliable_pairwise_judge(
        judge, question="怎么退货？", ans_a=BAD_ANSWER, ans_b=GOOD_ANSWER, rubric=RUBRIC
    )
    win_2 = await reliable_pairwise_judge(
        judge, question="怎么退货？", ans_a=GOOD_ANSWER, ans_b=GOOD_ANSWER, rubric=RUBRIC
    )
    print(f"  质量有差距: winner={win_1}（两轮一致，裁决有效）")
    print(f"  质量相同:   winner={win_2}（位置偏见被交换实验识破，降级平局）")
    print()

    print("== 3. Golden Set Kappa 准入（10 条合成样本） ==")
    pairs = (
        [(BAD_ANSWER, GOOD_ANSWER)] * 5
        + [(GOOD_ANSWER, BAD_ANSWER)] * 4
        + [(GOOD_ANSWER, GOOD_ANSWER)]
    )
    human = ["B"] * 5 + ["A"] * 5
    judge_labels = [
        await reliable_pairwise_judge(
            judge, question="怎么退货？", ans_a=a, ans_b=b, rubric=RUBRIC
        )
        for a, b in pairs
    ]
    kappa, passed = golden_set_gate(judge_labels, human)
    print(f"  判官标注: {judge_labels}")
    print(f"  人工标注: {human}")
    print(f"  kappa={kappa:.4f}  准入(>=0.80): {passed}")
    print()

    print("== 4. Bad Case 根因归因 ==")
    for index, spans in enumerate(traces, start=1):
        result = attribute_trace(spans, judge_lost=index == 3)
        if result is None:
            print(f"  trace{index}: 无失败信号")
        else:
            print(f"  trace{index}: {result.category} @ span={result.span_id}")
            print(f"           证据: {result.evidence}")
    print()

    print("== 5. 脱敏回流提取 ==")
    case = extract_case(traces[1])
    print(f"  回流用例: {case.case_id}")
    print(f"  脱敏后输入: {case.question}")
    print(f"  expected_answer 为空 -> 待人工补标: {case.expected_answer == ''}")
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "reflux.jsonl"
        dump_cases(path, [case])
        print(f"  JSONL 落盘读回: {len(load_cases(path))} 条")
    print()

    print("== 6. 双 Manifest 门禁下的版本对比 ==")
    subject_v1 = SubjectManifest(
        model_name="deepseek-chat",
        temperature=0.0,
        system_prompt_hash="prompt-v1",
        tools_schema_hash="tools-v1",
        rag_config={"top_k": 3},
        enable_best_of_n=False,
        git_commit="demo-commit",
    )
    subject_v2 = subject_v1.model_copy(update={"temperature": 0.7})
    benchmark = BenchmarkManifest(
        dataset_name="synthetic-4",
        dataset_sha256="d" * 64,
        judge_model="scripted-judge-v1",
        rubric_prompt_hash="rubric-v1",
        metric_script_version="metrics-1.0",
    )
    baseline = EvaluationReport(
        subject=subject_v1, benchmark=benchmark, metrics=aggregate(traces[:2])
    )
    candidate = EvaluationReport(
        subject=subject_v2,
        benchmark=benchmark,
        metrics=aggregate(traces[2:]),
        judgments=[
            PairwiseResult(case_id="case-1", winner=win_1),
            PairwiseResult(case_id="case-2", winner=win_2),
        ],
    )
    for spans in traces:
        result = attribute_trace(spans, judge_lost=True)
        if result is not None:
            candidate.add_attribution(result)

    comparison = compare_reports(baseline, candidate)
    print(f"  标尺指纹一致: {comparison['benchmark_fingerprint']}")
    print(f"  被测指纹: {comparison['subject_baseline']} -> {comparison['subject_candidate']}")
    print(f"  候选胜负: {comparison['candidate_outcomes']}  胜率: {comparison['candidate_win_rate']}")
    print(f"  指标差值(候选-基线): {comparison['metric_deltas']}")

    tampered = benchmark.model_copy(update={"dataset_sha256": "e" * 64})
    try:
        compare_reports(baseline, candidate.model_copy(update={"benchmark": tampered}))
    except ValueError as exc:
        print(f"  换尺子被门禁拦截: {exc}")


if __name__ == "__main__":
    asyncio.run(main())