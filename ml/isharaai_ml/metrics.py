"""Classification metrics shared by alphabet / dynamic evaluation."""
from __future__ import annotations

import csv
from pathlib import Path

import numpy as np


def compute_metrics(y_true, y_pred, labels: list[str]) -> dict:
    """Accuracy, macro P/R/F1, per-class P/R/F1/support, confusion matrix."""
    from sklearn.metrics import (accuracy_score, confusion_matrix,
                                 precision_recall_fscore_support)

    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    idx = list(range(len(labels)))
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=idx, zero_division=0)
    cm = confusion_matrix(y_true, y_pred, labels=idx)
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_precision": float(precision.mean()),
        "macro_recall": float(recall.mean()),
        "macro_f1": float(f1.mean()),
        "num_samples": int(len(y_true)),
        "per_class": {
            labels[i]: {
                "precision": float(precision[i]),
                "recall": float(recall[i]),
                "f1": float(f1[i]),
                "support": int(support[i]),
            }
            for i in idx
        },
        "confusion_matrix": cm.tolist(),
    }


def write_confusion_csv(path: str | Path, labels: list[str],
                        confusion_matrix) -> None:
    """CSV with header row/column of labels; rows=true, cols=predicted."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["true\\pred"] + labels)
        for label, row in zip(labels, confusion_matrix):
            writer.writerow([label] + [int(v) for v in row])
