"""评估指标模块。"""

from __future__ import annotations

from typing import Dict, List


def compute_accuracy(predictions: List[str], references: List[str]) -> Dict[str, float]:
    """计算准确率。

    Args:
        predictions: 预测答案列表 (每个是 A/B/C/D/E)
        references: 正确答案列表

    Returns:
        {"accuracy": ..., "correct": ..., "total": ..., "unknown": ...}
    """
    correct = 0
    unknown = 0
    for pred, ref in zip(predictions, references):
        if pred == "?":
            unknown += 1
        elif pred.upper() == ref.upper():
            correct += 1

    total = len(predictions)
    return {
        "accuracy": correct / total if total > 0 else 0.0,
        "correct": correct,
        "total": total,
        "unknown": unknown,
        "unknown_rate": unknown / total if total > 0 else 0.0,
    }


def print_report(metrics: Dict[str, float], strategy_name: str = "") -> None:
    """打印评估报告。"""
    print("\n" + "=" * 60)
    print(f"Evaluation Results{f' — {strategy_name}' if strategy_name else ''}")
    print("=" * 60)
    print(f"  Accuracy:     {metrics['accuracy']:.2%}")
    print(f"  Correct:      {metrics['correct']}/{metrics['total']}")
    print(f"  Unknown:      {metrics['unknown']} ({metrics['unknown_rate']:.2%})")
    print("=" * 60)
