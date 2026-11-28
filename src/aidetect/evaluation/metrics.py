"""Classification metrics with FAKE as the positive class."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def compute_metrics(labels: np.ndarray, probs: np.ndarray, threshold: float = 0.5) -> dict[str, float]:
    """Precision, recall, F1 and ROC-AUC (slide 11), plus accuracy and AP."""
    labels = np.asarray(labels).astype(int)
    probs = np.asarray(probs, dtype=float)
    preds = (probs >= threshold).astype(int)
    both_classes = len(np.unique(labels)) == 2
    return {
        "precision": precision_score(labels, preds, zero_division=0),
        "recall": recall_score(labels, preds, zero_division=0),
        "f1": f1_score(labels, preds, zero_division=0),
        "roc_auc": roc_auc_score(labels, probs) if both_classes else float("nan"),
        "accuracy": accuracy_score(labels, preds),
        "average_precision": average_precision_score(labels, probs) if both_classes else float("nan"),
        "n": int(len(labels)),
        "n_fake": int(labels.sum()),
    }


def aggregate_by_group(groups: list[str], labels: np.ndarray, probs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Average frame probabilities per group (e.g. per DFDC video)."""
    df = pd.DataFrame({"group": groups, "label": labels, "prob": probs})
    agg = df.groupby("group").agg(label=("label", "first"), prob=("prob", "mean"))
    return agg["label"].to_numpy(), agg["prob"].to_numpy()
