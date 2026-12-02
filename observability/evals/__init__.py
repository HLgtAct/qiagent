"""QiAgent 评测框架：消费 tracing 落盘的 SpanRecord，打通评测闭环。

模块地图：

* ``manifest``    -- 指纹原语 + Subject/Benchmark 双快照 + 对比门禁
* ``metrics``     -- 确定性工程指标（步数/工具准确率/熔断率/TTFT/P95/Token）
* ``judge``       -- Judge 协议、ScriptedJudge、双向交换去偏、Kappa 准入
* ``attribution`` -- Bad Case 根因归因 + 脱敏回流提取
* ``classification`` -- 混淆矩阵 + P/R/F1 + MCC + Pass@k 等分类指标族
* ``cases``       -- EvalCase 与 JSONL 读写
* ``report``      -- 评测报告组装 + 版本 Win/Loss/Tie 对比
* ``demo``        -- 端到端走查：``python -m evals.demo``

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
from .judge import (
    Judge,
    JudgeVerdict,
    ScriptedJudge,
    cohen_kappa,
    golden_set_gate,
    reliable_pairwise_judge,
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

__all__ = [
    "Attribution",
    "BenchmarkManifest",
    "EvalCase",
    "EvaluationReport",
    "Judge",
    "JudgeVerdict",
    "PairwiseResult",
    "ScriptedJudge",
    "SubjectManifest",
    "TraceMetrics",
    "accuracy",
    "aggregate",
    "assert_comparable",
    "attribute_trace",
    "balanced_accuracy",
    "binary_metrics",
    "canonical_json",
    "classification_report",
    "cohen_kappa",
    "compare_reports",
    "confusion_matrix",
    "dump_cases",
    "exact_match_rate",
    "extract_case",
    "file_sha256",
    "golden_set_gate",
    "group_traces",
    "load_cases",
    "macro_average",
    "manifest_hash",
    "measure_trace",
    "micro_average",
    "outcome_counts",
    "pass_at_k",
    "percentile",
    "precision_recall_f1",
    "reliable_pairwise_judge",
    "seal",
    "sha256_hex",
    "verify",
    "weighted_average",
    "win_rate",
]