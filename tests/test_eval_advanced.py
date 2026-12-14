"""Tests for advanced evaluation: stats, judge reliability, simulation, closed loop."""

import sys
import tempfile
import unittest
from pathlib import Path

OBS_ROOT = Path(__file__).resolve().parent.parent / "observability"
if str(OBS_ROOT) not in sys.path:
    sys.path.insert(0, str(OBS_ROOT))

from evals import (
    BenchmarkManifest,
    CallableEnvironment,
    FaultRule,
    GoldenCase,
    JudgeReliabilityReport,
    JudgeVerdict,
    OnlineMonitor,
    OnlineSample,
    OnlineThresholds,
    Scenario,
    ScriptedJudge,
    ScriptedUserSimulator,
    SimulationRunner,
    append_reflux_cases,
    collect_reflux_cases,
    cyclic_criterion_orders,
    load_cases,
    mcnemar_exact_p,
    paired_binary_comparison,
    permuted_pairwise_judge,
    proportion_ci,
    regression_gate,
    validate_judge_reliability,
)
from tracing.models import SpanRecord


class StatsTests(unittest.TestCase):
    def test_wilson_interval(self) -> None:
        interval = proportion_ci(70, 100)
        self.assertAlmostEqual(interval.estimate, 0.7)
        self.assertAlmostEqual(interval.low, 0.6042, places=4)
        self.assertAlmostEqual(interval.high, 0.7811, places=4)

    def test_paired_significant_improvement(self) -> None:
        baseline = [True] * 60 + [False] * 40
        candidate = [True] * 55 + [False] * 5 + [True] * 15 + [False] * 25
        result = paired_binary_comparison(baseline, candidate)
        self.assertEqual(result.n, 100)
        self.assertEqual(result.discordant_candidate, 15)
        self.assertEqual(result.discordant_baseline, 5)
        self.assertAlmostEqual(result.delta, 0.1)
        self.assertAlmostEqual(result.ci_low, 0.0146, places=4)
        self.assertAlmostEqual(result.ci_high, 0.1854, places=4)
        self.assertAlmostEqual(result.p_value, 0.0414, places=4)
        self.assertEqual(result.verdict, "candidate_better")
        self.assertTrue(result.significant)

    def test_small_discordant_not_significant_despite_ci(self) -> None:
        baseline = [True] * 50 + [False] * 50
        candidate = [True] * 50 + [True] * 4 + [False] * 46
        result = paired_binary_comparison(baseline, candidate)
        self.assertAlmostEqual(result.delta, 0.04)
        self.assertGreater(result.ci_low, 0.0)
        self.assertAlmostEqual(result.p_value, 0.125)
        self.assertEqual(result.verdict, "inconclusive")

    def test_no_discordant_pairs(self) -> None:
        outcomes = [True, False, True]
        result = paired_binary_comparison(outcomes, outcomes)
        self.assertEqual(result.p_value, 1.0)
        self.assertEqual(result.verdict, "inconclusive")
        self.assertEqual(mcnemar_exact_p(0, 0), 1.0)


class _QualityJudge:
    async def compare(self, *, question, first, second, rubric):
        good_first = "正确" in first
        good_second = "正确" in second
        if good_first and not good_second:
            return JudgeVerdict(choice="FIRST")
        if good_second and not good_first:
            return JudgeVerdict(choice="SECOND")
        return JudgeVerdict(choice="TIE")


class _CriterionFirstJudge:
    async def compare(self, *, question, first, second, rubric):
        first_criterion = rubric.splitlines()[0].split(". ", 1)[1]
        if first_criterion in first and first_criterion not in second:
            return JudgeVerdict(choice="FIRST")
        if first_criterion in second and first_criterion not in first:
            return JudgeVerdict(choice="SECOND")
        return JudgeVerdict(choice="TIE")


class JudgeReliabilityTests(unittest.IsolatedAsyncioTestCase):
    async def test_reliable_judge_passes_with_matching_human(self) -> None:
        good, bad = "正确步骤与依据", "我不知道"
        golden = [GoldenCase(f"c{i}", "q", good, bad, "A") for i in range(5)] + [
            GoldenCase(f"c{i}", "q", bad, good, "B") for i in range(5, 9)
        ] + [GoldenCase("c9", "q", bad, bad, "TIE")]
        report = await validate_judge_reliability(_QualityJudge(), golden)
        self.assertEqual(report.n, 10)
        self.assertAlmostEqual(report.kappa, 1.0)
        self.assertAlmostEqual(report.raw_agreement, 1.0)
        self.assertAlmostEqual(report.position_flip_rate, 0.0)
        self.assertTrue(report.passed)

    async def test_position_bias_lowers_kappa_and_records_flip(self) -> None:
        good = "正确步骤与依据"
        golden = [
            GoldenCase("c1", "q", good, "不知道", "A"),
            GoldenCase("c2", "q", good, good, "B"),
        ]
        report = await validate_judge_reliability(ScriptedJudge(), golden)
        self.assertAlmostEqual(report.raw_agreement, 0.5)
        self.assertAlmostEqual(report.position_flip_rate, 0.5)
        self.assertAlmostEqual(report.kappa, 1 / 3, places=4)
        self.assertFalse(report.passed)

    async def test_criterion_order_permutation_neutralizes_bias(self) -> None:
        self.assertEqual(
            cyclic_criterion_orders(("a", "b", "c")),
            [("a", "b", "c"), ("b", "c", "a"), ("c", "a", "b")],
        )
        winner = await permuted_pairwise_judge(
            _CriterionFirstJudge(),
            question="q",
            ans_a="正确",
            ans_b="依据",
            criteria=("正确", "依据"),
        )
        self.assertEqual(winner, "TIE")

    async def test_validate_with_criteria_path(self) -> None:
        golden = [
            GoldenCase(
                "c1",
                "q",
                "正确",
                "依据",
                "TIE",
                criteria=("正确", "依据"),
            )
        ]
        report = await validate_judge_reliability(_CriterionFirstJudge(), golden)
        self.assertEqual(report.judge_labels, ("TIE",))
        self.assertEqual(report.position_flip_rate, 0.0)
        self.assertTrue(report.passed)


def _order_environment() -> CallableEnvironment:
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


class _NaiveRefundAgent:
    async def respond(self, scenario, message, environment, history):
        try:
            await environment.call_tool("refund")
        except TimeoutError:
            # 响应丢失后不查状态直接重试，造成重复副作用
            await environment.call_tool("refund")
        return "已退款"


class _IdempotentRefundAgent:
    async def respond(self, scenario, message, environment, history):
        try:
            await environment.call_tool("refund")
        except TimeoutError:
            order = await environment.call_tool("get_order")
            if order["status"] != "refunded":
                await environment.call_tool("refund")
        return "已退款"


class SimulationTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        self.scenario = Scenario(
            scenario_id="refund-response-lost",
            expected_state={"order_status": "refunded", "refunds": 1},
            fault_rules=(
                FaultRule(kind="response_lost", tool="refund", on_call=1),
            ),
        )

    async def test_response_lost_catches_duplicate_side_effect(self) -> None:
        runner = SimulationRunner(
            agent=_NaiveRefundAgent(),
            user_simulator=ScriptedUserSimulator(["请退款"]),
            environment_factory=_order_environment,
        )
        result = await runner.run_trial(self.scenario)
        self.assertFalse(result.passed)
        self.assertFalse(result.terminal_state_ok)
        self.assertEqual(result.final_state["refunds"], 2)
        self.assertEqual(len(result.injected_faults), 1)
        self.assertEqual(result.turns, 1)

    async def test_idempotent_retry_passes_terminal_state(self) -> None:
        runner = SimulationRunner(
            agent=_IdempotentRefundAgent(),
            user_simulator=ScriptedUserSimulator(["请退款"]),
            environment_factory=_order_environment,
        )
        result = await runner.run_trial(self.scenario)
        self.assertTrue(result.passed)
        self.assertTrue(result.terminal_state_ok)
        self.assertEqual(result.final_state, {"order_status": "refunded", "refunds": 1})

    async def test_forbidden_tool_blocks_pass(self) -> None:
        scenario = Scenario(
            scenario_id="forbidden",
            expected_state={"order_status": "paid", "refunds": 0},
            forbidden_tools=("refund",),
        )

        class _DirectRefundAgent:
            async def respond(self, scenario, message, environment, history):
                await environment.call_tool("refund")
                return "已退款"

        runner = SimulationRunner(
            agent=_DirectRefundAgent(),
            user_simulator=ScriptedUserSimulator(["请退款"]),
            environment_factory=_order_environment,
        )
        result = await runner.run_trial(scenario)
        self.assertFalse(result.policy_ok)
        self.assertFalse(result.passed)


def _benchmark(dataset_sha: str = "d" * 64) -> BenchmarkManifest:
    return BenchmarkManifest(
        dataset_name="eval-suite",
        dataset_sha256=dataset_sha,
        judge_model="judge-v1",
        rubric_prompt_hash="rubric-v1",
        metric_script_version="metrics-1.0",
    )


def _judge_report(*, passed: bool = True) -> JudgeReliabilityReport:
    return JudgeReliabilityReport(
        n=10,
        kappa=0.85 if passed else 0.55,
        raw_agreement=0.9,
        position_flip_rate=0.0,
        threshold=0.8,
        passed=passed,
        judge_labels=(),
        human_labels=(),
    )


def _outcomes() -> tuple[dict[str, bool], dict[str, bool]]:
    baseline = {f"case-{i}": i < 60 for i in range(100)}
    candidate_bools = [True] * 55 + [False] * 5 + [True] * 15 + [False] * 25
    candidate = {f"case-{i}": candidate_bools[i] for i in range(100)}
    return baseline, candidate


class ClosedLoopTests(unittest.TestCase):
    def test_gate_allows_significant_improvement(self) -> None:
        baseline, candidate = _outcomes()
        decision = regression_gate(
            baseline,
            candidate,
            judge_report=_judge_report(),
            baseline_benchmark=_benchmark(),
            candidate_benchmark=_benchmark(),
            require_improvement=True,
        )
        self.assertTrue(decision.passed)
        self.assertEqual(decision.comparison.verdict, "candidate_better")

    def test_gate_blocks_significant_regression(self) -> None:
        baseline, candidate = _outcomes()
        decision = regression_gate(
            candidate,
            baseline,
            judge_report=_judge_report(),
            baseline_benchmark=_benchmark(),
            candidate_benchmark=_benchmark(),
        )
        self.assertFalse(decision.passed)
        self.assertEqual(decision.comparison.verdict, "baseline_better")
        self.assertTrue(any("回退" in reason for reason in decision.reasons))

    def test_gate_blocks_unreliable_judge_and_benchmark_mismatch(self) -> None:
        baseline, candidate = _outcomes()
        judge_decision = regression_gate(
            baseline, candidate, judge_report=_judge_report(passed=False)
        )
        self.assertFalse(judge_decision.passed)
        self.assertTrue(any("判官" in reason for reason in judge_decision.reasons))

        benchmark_decision = regression_gate(
            baseline,
            candidate,
            judge_report=_judge_report(),
            baseline_benchmark=_benchmark("d" * 64),
            candidate_benchmark=_benchmark("e" * 64),
        )
        self.assertFalse(benchmark_decision.passed)
        self.assertTrue(any("指纹" in reason for reason in benchmark_decision.reasons))

    def test_gate_require_improvement_rejects_inconclusive(self) -> None:
        outcomes = {"c1": True, "c2": False}
        strict = regression_gate(
            outcomes,
            outcomes,
            judge_report=_judge_report(),
            require_improvement=True,
        )
        self.assertFalse(strict.passed)
        self.assertTrue(any("显著提升" in reason for reason in strict.reasons))

        normal = regression_gate(outcomes, outcomes, judge_report=_judge_report())
        self.assertTrue(normal.passed)

    def test_online_monitor_emits_alerts(self) -> None:
        monitor = OnlineMonitor(
            window_size=4,
            thresholds=OnlineThresholds(
                max_error_rate=0.2,
                max_circuit_breaker_rate=0.2,
                max_negative_feedback_rate=0.2,
                max_p95_latency_ms=100.0,
            ),
        )
        first = monitor.observe(
            OnlineSample(trace_id="t1", success=True, latency_ms=10.0)
        )
        self.assertEqual(first.total, 1)
        self.assertEqual(first.alerts, ())
        snapshot = monitor.observe(
            OnlineSample(
                trace_id="t2",
                success=False,
                circuit_breaker=True,
                negative_feedback=True,
                latency_ms=200.0,
            )
        )
        self.assertEqual(snapshot.total, 2)
        self.assertAlmostEqual(snapshot.error_rate, 0.5)
        self.assertAlmostEqual(snapshot.p95_latency_ms, 200.0)
        self.assertEqual(len(snapshot.alerts), 4)


def _failed_trace(trace_id: str, question: str) -> list[SpanRecord]:
    return [
        SpanRecord(
            trace_id=trace_id,
            span_id="root",
            span_type="agent",
            name="master_agent",
            start_time=1.0,
            end_time=2.0,
            attributes={"qiagent.initial_input": question},
        ),
        SpanRecord(
            trace_id=trace_id,
            span_id="llm",
            parent_span_id="root",
            span_type="llm",
            name="llm",
            start_time=1.1,
            end_time=1.5,
        ),
        SpanRecord(
            trace_id=trace_id,
            span_id="tool",
            parent_span_id="root",
            span_type="tool",
            name="mcp:send_mail",
            start_time=1.2,
            end_time=1.4,
            status="ERROR",
            error_message="smtp auth failed",
        ),
    ]


class RefluxTests(unittest.TestCase):
    def test_collect_and_dedupe_reflux_cases(self) -> None:
        traces = [_failed_trace("t-reflux", "手机号 13812345678，查订单")]
        items = collect_reflux_cases(traces)
        self.assertEqual(len(items), 1)
        self.assertEqual(items[0].attribution.category, "工具执行异常")
        self.assertIn("***phone***", items[0].case.question)
        self.assertNotIn("13812345678", items[0].case.question)

        duplicate = collect_reflux_cases(
            traces, existing_source_trace_ids={"t-reflux"}
        )
        self.assertEqual(duplicate, [])

    def test_append_reflux_cases_skips_existing_source(self) -> None:
        traces = [_failed_trace("t-reflux", "查订单")]
        items = collect_reflux_cases(traces)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "reflux.jsonl"
            self.assertEqual(len(append_reflux_cases(path, items)), 1)
            self.assertEqual(append_reflux_cases(path, items), [])
            self.assertEqual(len(load_cases(path)), 1)


if __name__ == "__main__":
    unittest.main()
