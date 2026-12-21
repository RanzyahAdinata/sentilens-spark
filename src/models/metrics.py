"""Classification evaluation metrics for 3-class Indonesian E-Commerce Sentiment Analysis."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score

LABELS = [0, 1, 2]
LABEL_NAMES = ["Negatif", "Netral", "Positif"]


def classification_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Compute Accuracy, Weighted-F1, Macro-F1, Precision, and Recall."""
    y_true = np.asarray(y_true, dtype=int)
    y_pred = np.asarray(y_pred, dtype=int)

    return {
        "accuracy_pct": round(float(accuracy_score(y_true, y_pred)) * 100.0, 2),
        "weighted_f1_pct": round(float(f1_score(y_true, y_pred, average="weighted", zero_division=0)) * 100.0, 2),
        "macro_f1_pct": round(float(f1_score(y_true, y_pred, average="macro", zero_division=0)) * 100.0, 2),
        "precision_pct": round(float(precision_score(y_true, y_pred, average="weighted", zero_division=0)) * 100.0, 2),
        "recall_pct": round(float(recall_score(y_true, y_pred, average="weighted", zero_division=0)) * 100.0, 2),
    }


def compute_confusion_dict(y_true: np.ndarray, y_pred: np.ndarray) -> list[list[int]]:
    cm = confusion_matrix(y_true, y_pred, labels=LABELS)
    return cm.tolist()
