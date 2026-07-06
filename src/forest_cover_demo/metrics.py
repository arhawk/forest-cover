from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Iterable, Sequence


@dataclass(frozen=True)
class ClassificationSummary:
    accuracy: float
    macro_f1: float
    weighted_f1: float
    total: int
    per_class: dict[str, dict[str, float]]
    confusion_matrix: dict[str, dict[str, int]]


def accuracy_score(y_true: Sequence[str], y_pred: Sequence[str]) -> float:
    if not y_true:
        return 0.0
    correct = sum(1 for a, b in zip(y_true, y_pred) if a == b)
    return correct / len(y_true)


def _precision_recall_f1(tp: int, fp: int, fn: int) -> tuple[float, float, float]:
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    if precision + recall == 0:
        f1 = 0.0
    else:
        f1 = 2 * precision * recall / (precision + recall)
    return precision, recall, f1


def classification_summary(y_true: Sequence[str], y_pred: Sequence[str]) -> ClassificationSummary:
    labels = sorted(set(y_true) | set(y_pred))
    total = len(y_true)
    counts = Counter(y_true)
    confusion: dict[str, dict[str, int]] = {label: {other: 0 for other in labels} for label in labels}
    per_class: dict[str, dict[str, float]] = {}
    f1_values = []
    weighted_sum = 0.0

    for truth, pred in zip(y_true, y_pred):
        confusion[truth][pred] += 1

    for label in labels:
        tp = confusion[label][label]
        fp = sum(confusion[other][label] for other in labels if other != label)
        fn = sum(confusion[label][other] for other in labels if other != label)
        precision, recall, f1 = _precision_recall_f1(tp, fp, fn)
        support = counts[label]
        per_class[label] = {
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "support": support,
        }
        f1_values.append(f1)
        weighted_sum += f1 * support

    accuracy = accuracy_score(y_true, y_pred)
    macro_f1 = sum(f1_values) / len(f1_values) if f1_values else 0.0
    weighted_f1 = weighted_sum / total if total else 0.0
    return ClassificationSummary(
        accuracy=accuracy,
        macro_f1=macro_f1,
        weighted_f1=weighted_f1,
        total=total,
        per_class=per_class,
        confusion_matrix=confusion,
    )


def format_summary(summary: ClassificationSummary) -> str:
    lines = [
        f"accuracy: {summary.accuracy:.4f}",
        f"macro_f1: {summary.macro_f1:.4f}",
        f"weighted_f1: {summary.weighted_f1:.4f}",
        f"total: {summary.total}",
    ]
    return "\n".join(lines)

