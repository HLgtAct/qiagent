"""分类指标族：混淆矩阵及其派生指标，纯标准库。

适用评测点（离散标签）：工具选择正确性、路由/意图分类、归因类别
准确率、客观题判定。开放式回答质量走 judge.py，不适用本模块。

口径约定：
* 混淆矩阵行=真实标签、列=预测标签，对角线为判对
* precision = TP/(TP+FP)，recall = TP/(TP+FN)，F1 = 2PR/(P+R)
* 分母为 0 时该指标记 0.0（sklearn zero_division=0 同口径）
* macro=类等权平均，weighted=按 support 加权，micro=全局计数合并
"""

from __future__ import annotations

import math
from typing import Sequence


def confusion_matrix(
    y_true: Sequence[str],
    y_pred: Sequence[str],
    *,
    labels: Sequence[str] | None = None,
) -> tuple[list[str], list[list[int]]]:
    """返回 (标签顺序, 计数矩阵)。labels 缺省时取双方标签并集排序。"""
    if len(y_true) != len(y_pred):
        raise ValueError("y_true 与 y_pred 长度不一致")
    label_order = list(labels) if labels is not None else sorted(set(y_true) | set(y_pred))
    index = {label: i for i, label in enumerate(label_order)}
    size = len(label_order)
    matrix = [[0] * size for _ in range(size)]
    for true, pred in zip(y_true, y_pred):
        if true not in index or pred not in index:
            raise ValueError(f"标签不在 labels 列表内: {true!r} / {pred!r}")
        matrix[index[true]][index[pred]] += 1
    return label_order, matrix


def accuracy(y_true: Sequence[str], y_pred: Sequence[str]) -> float:
    if not y_true:
        raise ValueError("空样本集")
    return sum(1 for t, p in zip(y_true, y_pred) if t == p) / len(y_true)


def precision_recall_f1(
    y_true: Sequence[str],
    y_pred: Sequence[str],
    *,
    labels: Sequence[str] | None = None,
) -> dict[str, dict[str, float]]:
    """逐类输出 precision / recall / f1 / support（support=该类真实样本数）。"""
    label_order, matrix = confusion_matrix(y_true, y_pred, labels=labels)
    result: dict[str, dict[str, float]] = {}
    for i, label in enumerate(label_order):
        tp = matrix[i][i]
        fp = sum(matrix[r][i] for r in range(len(label_order))) - tp
        fn = sum(matrix[i]) - tp
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        result[label] = {
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "support": float(tp + fn),
        }
    return result


def macro_average(per_class: dict[str, dict[str, float]]) -> dict[str, float]:
    if not per_class:
        return {"precision": 0.0, "recall": 0.0, "f1": 0.0}
    n = len(per_class)
    return {
        key: sum(m[key] for m in per_class.values()) / n
        for key in ("precision", "recall", "f1")
    }


def weighted_average(per_class: dict[str, dict[str, float]]) -> dict[str, float]:
    total = sum(m["support"] for m in per_class.values())
    if total == 0:
        return {"precision": 0.0, "recall": 0.0, "f1": 0.0}
    return {
        key: sum(m[key] * m["support"] for m in per_class.values()) / total
        for key in ("precision", "recall", "f1")
    }


def micro_average(
    y_true: Sequence[str], y_pred: Sequence[str]
) -> dict[str, float]:
    """全局计数合并。单标签分类下 micro P=R=F1=accuracy。"""
    _, matrix = confusion_matrix(y_true, y_pred)
    size = len(matrix)
    tp = sum(matrix[i][i] for i in range(size))
    fp = sum(matrix[r][c] for r in range(size) for c in range(size) if r != c)
    fn = fp
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"precision": precision, "recall": recall, "f1": f1}


def balanced_accuracy(y_true: Sequence[str], y_pred: Sequence[str]) -> float:
    """各类 recall 的等权平均，抗类别不平衡。"""
    per_class = precision_recall_f1(y_true, y_pred)
    return macro_average(per_class)["recall"]


def binary_metrics(
    y_true: Sequence[str], y_pred: Sequence[str], *, positive: str
) -> dict[str, float]:
    """二分类专用：TP/FP/FN/TN + 特异度 + MCC。

    MCC 对类别不平衡稳健，取值 [-1, 1]，分母为 0 时记 0.0。
    """
    tp = fp = fn = tn = 0
    for true, pred in zip(y_true, y_pred):
        if true == positive and pred == positive:
            tp += 1
        elif true != positive and pred == positive:
            fp += 1
        elif true == positive and pred != positive:
            fn += 1
        else:
            tn += 1
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    specificity = tn / (tn + fp) if tn + fp else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    denominator = math.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    mcc = (tp * tn - fp * fn) / denominator if denominator else 0.0
    return {
        "tp": float(tp),
        "fp": float(fp),
        "fn": float(fn),
        "tn": float(tn),
        "precision": precision,
        "recall": recall,
        "specificity": specificity,
        "f1": f1,
        "mcc": mcc,
    }


def classification_report(
    y_true: Sequence[str],
    y_pred: Sequence[str],
    *,
    labels: Sequence[str] | None = None,
    digits: int = 4,
) -> str:
    """sklearn classification_report 同构的文本表，可直接贴进评测报告。"""
    per_class = precision_recall_f1(y_true, y_pred, labels=labels)
    header = (
        f"{'label':<16}{'precision':>10}{'recall':>10}"
        f"{'f1':>10}{'support':>10}"
    )
    lines = [header]
    for label, m in per_class.items():
        lines.append(
            f"{label:<16}{m['precision']:>10.{digits}f}{m['recall']:>10.{digits}f}"
            f"{m['f1']:>10.{digits}f}{int(m['support']):>10}"
        )
    acc = accuracy(y_true, y_pred)
    lines.append("")
    lines.append(f"{'accuracy':<16}{'':>10}{'':>10}{acc:>10.{digits}f}{len(y_true):>10}")
    for name, avg in (
        ("macro avg", macro_average(per_class)),
        ("weighted avg", weighted_average(per_class)),
    ):
        lines.append(
            f"{name:<16}{avg['precision']:>10.{digits}f}{avg['recall']:>10.{digits}f}"
            f"{avg['f1']:>10.{digits}f}{len(y_true):>10}"
        )
    return "\n".join(lines)


def pass_at_k(n: int, c: int, k: int) -> float:
    """客观题/代码题 Pass@k 无偏估计：1 - C(n-c, k)/C(n, k)。

    n=候选答案总数，c=其中正确数，k=抽取数。
    用连乘形式避免大组合数溢出；n-c < k 时必中，返回 1.0。
    """
    if not (0 <= c <= n) or not (1 <= k <= n):
        raise ValueError("要求 0<=c<=n 且 1<=k<=n")
    if n - c < k:
        return 1.0
    return 1.0 - math.prod(1.0 - k / i for i in range(n - c + 1, n + 1))


def exact_match_rate(
    predictions: Sequence[str],
    references: Sequence[str],
    *,
    strip: bool = True,
) -> float:
    """客观题精确匹配率（Pass@1 口径），默认仅去首尾空白。"""
    if len(predictions) != len(references):
        raise ValueError("predictions 与 references 长度不一致")
    if not predictions:
        raise ValueError("空样本集")
    matched = 0
    for pred, ref in zip(predictions, references):
        if strip:
            pred, ref = pred.strip(), ref.strip()
        matched += pred == ref
    return matched / len(predictions)