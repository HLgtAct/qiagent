"""QiAgent 评测框架：消费 tracing 落盘的 SpanRecord，打通评测闭环。

模块地图：

* ``manifest``    -- 指纹原语 + Subject/Benchmark 双快照 + 对比门禁
* ``metrics``     -- 确定性工程指标（步数/工具准确率/熔断率/TTFT/P95/Token）
* ``judge``       -- Judge 协议、双向交换去偏、rubric 置换、Kappa 可靠性准入
* ``stats``       -- Wilson 区间、配对差值 CI、精确 McNemar 检验
* ``simulation``  -- 用户模拟、终态校验、故障注入与策略检查
* ``closed_loop`` -- 离线回归门禁、线上监控告警、失败用例脱敏回流
* ``attribution`` -- Bad Case 根因归因 + 脱敏回流提取
* ``classification`` -- 混淆矩阵 + P/R/F1 + MCC + Pass@k 等分类指标族
* ``cases``       -- EvalCase 与 JSONL 读写
* ``report``      -- 评测报告组装 + 版本 Win/Loss/Tie 对比
* ``demo``        -- 端到端走查：``python -m evals.demo``
* ``advanced_demo`` -- 统计/判官可靠性/仿真/闭环走查：``python -m evals.advanced_demo``

当前无待评测 agent：demo 用合成轨迹 + 脚本化假判官验证框架，
真实 agent / 真实判官模型按协议接入即可替换。
"""

from .attribution import Attribution, attribute_trace, extract_case
from .cases import EvalCase, dump_cases, load_cases
from .classification import (
    accuracy,
    balanced_accuracy,
    binary_metrics,
    classification_report,
    confusion_matrix,
    exact_match_rate,
    macro_average,
    micro_average,
    pass_at_k,
    precision_recall_f1,
    weighted_average,
)
from .closed_loop import (
    OnlineMonitor,
    OnlineSample,
    OnlineSnapshot,
    OnlineThresholds,
    RefluxItem,
    RegressionDecision,
    append_reflux_cases,
    collect_reflux_cases,
    regression_gate,
)
from .judge import (
    GoldenCase,
    Judge,
    JudgeReliabilityReport,
    JudgeVerdict,
    ScriptedJudge,
    cohen_kappa,
    cyclic_criterion_orders,
    golden_set_gate,
    permuted_pairwise_judge,
    reliable_pairwise_judge,
    validate_judge_reliability,
)
from .manifest import (
    BenchmarkManifest,
    SubjectManifest,
    assert_comparable,
    canonical_json,
    file_sha256,
    manifest_hash,
    seal,
    sha256_hex,
    verify,
)
from .metrics import TraceMetrics, aggregate, group_traces, measure_trace, percentile
from .report import (
    EvaluationReport,
    PairwiseResult,
    compare_reports,
    outcome_counts,
    win_rate,
)
from .simulation import (
    CallableEnvironment,
    EpisodeResult,
    FaultInjectingEnvironment,
    FaultRule,
    Scenario,
    ScriptedUserSimulator,
    SimulatedAgent,
    SimulationRunner,
    ToolCallRecord,
    ToolEnvironment,
    Turn,
    UserSimulator,
    state_matches,
)
from .stats import (
    ConfidenceInterval,
    PairedBinaryResult,
    mcnemar_exact_p,
    paired_binary_comparison,
    proportion_ci,
)

__all__ = [
    "Attribution",
    "BenchmarkManifest",
    "CallableEnvironment",
    "ConfidenceInterval",
    "EpisodeResult",
    "EvalCase",
    "EvaluationReport",
    "FaultInjectingEnvironment",
    "FaultRule",
    "GoldenCase",
    "Judge",
    "JudgeReliabilityReport",
    "JudgeVerdict",
    "OnlineMonitor",
    "OnlineSample",
    "OnlineSnapshot",
    "OnlineThresholds",
    "PairedBinaryResult",
    "PairwiseResult",
    "RefluxItem",
    "RegressionDecision",
    "Scenario",
    "ScriptedJudge",
    "ScriptedUserSimulator",
    "SimulatedAgent",
    "SimulationRunner",
    "SubjectManifest",
    "ToolCallRecord",
    "ToolEnvironment",
    "TraceMetrics",
    "Turn",
    "UserSimulator",
    "accuracy",
    "aggregate",
    "append_reflux_cases",
    "assert_comparable",
    "attribute_trace",
    "balanced_accuracy",
    "binary_metrics",
    "canonical_json",
    "classification_report",
    "cohen_kappa",
    "collect_reflux_cases",
    "compare_reports",
    "confusion_matrix",
    "cyclic_criterion_orders",
    "dump_cases",
    "exact_match_rate",
    "extract_case",
    "file_sha256",
    "golden_set_gate",
    "group_traces",
    "load_cases",
    "macro_average",
    "manifest_hash",
    "mcnemar_exact_p",
    "measure_trace",
    "micro_average",
    "outcome_counts",
    "paired_binary_comparison",
    "pass_at_k",
    "percentile",
    "permuted_pairwise_judge",
    "precision_recall_f1",
    "proportion_ci",
    "regression_gate",
    "reliable_pairwise_judge",
    "seal",
    "sha256_hex",
    "state_matches",
    "validate_judge_reliability",
    "verify",
    "weighted_average",
    "win_rate",
]