"""进阶评测闭环走查：python -m evals.advanced_demo

覆盖统计检验、判官可靠性验证、多轮仿真故障注入、离线门禁与线上回流。
全部使用确定性桩对象，不依赖外部模型。
"""

from __future__ import annotations

import asyncio
import tempfile
from pathlib import Path

from tracing.models import SpanRecord

from .closed_loop import (
    OnlineMonitor,
    OnlineSample,
    OnlineThresholds,
    append_reflux_cases,
    collect_reflux_cases,
    regression_gate,
)
from .judge import (
    GoldenCase,
    JudgeVerdict,
    ScriptedJudge,
    permuted_pairwise_judge,
    validate_judge_reliability,
)
from .manifest import BenchmarkManifest
from .simulation import (
    CallableEnvironment,
    FaultRule,
    Scenario,
    ScriptedUserSimulator,
    SimulationRunner,
)
from .stats import paired_binary_comparison


class CriterionFirstJudge:
    async def compare(self, *, question: str, first: str, second: str, rubric: str):
        first_criterion = rubric.splitlines()[0].split(". ", 1)[1]
        if first_criterion in first and first_criterion not in second:
            return JudgeVerdict(choice="FIRST")
        if first_criterion in second and first_criterion not in first:
            return JudgeVerdict(choice="SECOND")
        return JudgeVerdict(choice="TIE")


class QualityJudge:
    async def compare(self, *, question: str, first: str, second: str, rubric: str):
        good_first = "正确" in first
        good_second = "正确" in second
        if good_first and not good_second:
            return JudgeVerdict(choice="FIRST")
        if good_second and not good_first:
            return JudgeVerdict(choice="SECOND")
        return JudgeVerdict(choice="TIE")


def order_environment() -> CallableEnvironment:
    def get_order(state):
        return {"status": state["order_status"]}

    def refund(state):
        state["order_status"] = "refunded"
        state["refunds"] += 1
        return {"ok": True}

    return CallableEnvironment(
        {"order_status": "paid", "refunds": 0},
        {"get_order": get_order, "refund": refund},
    )


class NaiveRefundAgent:
    async def respond(self, scenario, message, environment, history):
        try:
            await environment.call_tool("refund")
        except TimeoutError:
            await environment.call_tool("refund")
        return "已退款"


class IdempotentRefundAgent:
    async def respond(self, scenario, message, environment, history):
        try:
            await environment.call_tool("refund")
        except TimeoutError:
            order = await environment.call_tool("get_order")
            if order["status"] != "refunded":
                await environment.call_tool("refund")
        return "已退款"


def failed_trace() -> list[SpanRecord]:
    return [
        SpanRecord(
            trace_id="online-trace-1",
            span_id="root",
            span_type="agent",
            name="master_agent",
            start_time=1.0,
            end_time=2.0,
            attributes={"qiagent.initial_input": "手机号 13812345678，查订单"},
        ),
        SpanRecord(
            trace_id="online-trace-1",
            span_id="tool",
            parent_span_id="root",
            span_type="tool",
            name="mcp:send_mail",
            start_time=1.1,
            end_time=1.5,
            status="ERROR",
            error_message="smtp auth failed",
        ),
    ]


async def main() -> None:
    print("== 1. 置信区间与配对检验 ==")
    baseline = [True] * 60 + [False] * 40
    candidate = [True] * 55 + [False] * 5 + [True] * 15 + [False] * 25
    result = paired_binary_comparison(baseline, candidate)
    print(
        f"  n={result.n} delta={result.delta:.3f} "
        f"CI=[{result.ci_low:.4f}, {result.ci_high:.4f}] "
        f"p={result.p_value:.4f} verdict={result.verdict}"
    )
    print()

    print("== 2. 判官可靠性验证 ==")
    good, bad = "正确步骤与依据", "不知道"
    golden = [GoldenCase(f"c{i}", "q", good, bad, "A") for i in range(3)] + [
        GoldenCase(f"c{i}", "q", bad, good, "B") for i in range(3, 6)
    ]
    report = await validate_judge_reliability(QualityJudge(), golden)
    print(
        f"  kappa={report.kappa:.4f} raw={report.raw_agreement:.4f} "
        f"flip={report.position_flip_rate:.4f} passed={report.passed}"
    )
    biased_golden = [
        GoldenCase("b1", "q", good, "不知道", "A"),
        GoldenCase("b2", "q", good, good, "B"),
    ]
    biased = await validate_judge_reliability(ScriptedJudge(), biased_golden)
    print(
        f"  ScriptedJudge kappa={biased.kappa:.4f} "
        f"flip={biased.position_flip_rate:.4f} passed={biased.passed}"
    )
    permuted = await permuted_pairwise_judge(
        CriterionFirstJudge(),
        question="q",
        ans_a="正确",
        ans_b="依据",
        criteria=("正确", "依据"),
    )
    print(f"  rubric 维度循环置换 + 双向交换结果: {permuted}")
    print()

    print("== 3. 用户模拟 + 故障注入 + 终态校验 ==")
    scenario = Scenario(
        scenario_id="refund",
        expected_state={"order_status": "refunded", "refunds": 1},
        fault_rules=(FaultRule(kind="response_lost", tool="refund", on_call=1),),
    )
    for label, agent in (
        ("naive", NaiveRefundAgent()),
        ("idempotent", IdempotentRefundAgent()),
    ):
        runner = SimulationRunner(
            agent=agent,
            user_simulator=ScriptedUserSimulator(["请退款"]),
            environment_factory=order_environment,
        )
        episode = await runner.run_trial(scenario)
        print(
            f"  {label}: passed={episode.passed} "
            f"final_state={episode.final_state} "
            f"faults={len(episode.injected_faults)}"
        )
    print()

    print("== 4. 离线门禁 + 线上监控 + 失败回流 ==")
    benchmark = BenchmarkManifest(
        dataset_name="demo-suite",
        dataset_sha256="d" * 64,
        judge_model="judge-v1",
        rubric_prompt_hash="rubric-v1",
        metric_script_version="metrics-1.0",
    )
    baseline_outcomes = {f"case-{i}": baseline[i] for i in range(100)}
    candidate_outcomes = {f"case-{i}": candidate[i] for i in range(100)}
    decision = regression_gate(
        baseline_outcomes,
        candidate_outcomes,
        judge_report=report,
        baseline_benchmark=benchmark,
        candidate_benchmark=benchmark,
        require_improvement=True,
    )
    print(f"  regression_gate passed={decision.passed} reasons={decision.reasons}")
    monitor = OnlineMonitor(
        window_size=10,
        thresholds=OnlineThresholds(
            max_error_rate=0.2,
            max_circuit_breaker_rate=0.2,
            max_negative_feedback_rate=0.2,
        ),
    )
    snapshot = monitor.observe(
        OnlineSample(trace_id="online-trace-1", success=False, negative_feedback=True)
    )
    print(f"  online alerts={snapshot.alerts}")
    items = collect_reflux_cases([failed_trace()], failed_trace_ids={"online-trace-1"})
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "reflux.jsonl"
        added = append_reflux_cases(path, items)
        print(
            f"  reflux category={items[0].attribution.category} "
            f"question={items[0].case.question!r} appended={len(added)}"
        )


if __name__ == "__main__":
    asyncio.run(main())
