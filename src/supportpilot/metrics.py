"""Core classification metrics shared by every model.

Key metrics and why:
* macro-F1      – primary metric. All 77 intents matter equally to a customer,
                  so we average F1 per class instead of per example.
* accuracy      – easy to communicate; comparable with published Banking77 results.
* top-3 accuracy– the agent can show alternatives / retrieve 3 articles, so
                  "right answer in top 3" is operationally meaningful.
* ECE           – expected calibration error. The agent escalates to a human
                  when confidence is low, so confidence must be trustworthy.
* log loss      – proper scoring rule, penalises over-confident mistakes.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    log_loss,
    precision_recall_fscore_support,
    precision_score,
    recall_score,
)


def expected_calibration_error(confidences: np.ndarray, correct: np.ndarray, n_bins: int = 15) -> float:
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for lo, hi in zip(bins[:-1], bins[1:], strict=True):
        mask = (confidences > lo) & (confidences <= hi)
        if mask.any():
            ece += mask.mean() * abs(correct[mask].mean() - confidences[mask].mean())
    return float(ece)


def top_k_accuracy(y_true_idx: np.ndarray, probs: np.ndarray, k: int = 3) -> float:
    topk = np.argsort(-probs, axis=1)[:, :k]
    return float(np.mean([t in row for t, row in zip(y_true_idx, topk, strict=True)]))


def classification_metrics(y_true: list[str], probs: np.ndarray, labels: list[str]) -> dict:
    idx = {lab: i for i, lab in enumerate(labels)}
    y_true_idx = np.array([idx[y] for y in y_true])
    y_pred_idx = probs.argmax(axis=1)
    conf = probs.max(axis=1)
    correct = (y_pred_idx == y_true_idx).astype(float)
    eps_probs = np.clip(probs, 1e-12, 1.0)
    eps_probs = eps_probs / eps_probs.sum(axis=1, keepdims=True)
    return {
        "accuracy": float(accuracy_score(y_true_idx, y_pred_idx)),
        "macro_f1": float(f1_score(y_true_idx, y_pred_idx, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_true_idx, y_pred_idx, average="weighted", zero_division=0)),
        "macro_precision": float(precision_score(y_true_idx, y_pred_idx, average="macro", zero_division=0)),
        "macro_recall": float(recall_score(y_true_idx, y_pred_idx, average="macro", zero_division=0)),
        "top3_accuracy": top_k_accuracy(y_true_idx, probs, 3),
        "ece": expected_calibration_error(conf, correct),
        "log_loss": float(log_loss(y_true_idx, eps_probs, labels=range(len(labels)))),
        "mean_confidence": float(conf.mean()),
        "n": int(len(y_true)),
    }


def per_class_report(y_true: list[str], y_pred: list[str], labels: list[str]) -> pd.DataFrame:
    p, r, f, s = precision_recall_fscore_support(y_true, y_pred, labels=labels, zero_division=0)
    return pd.DataFrame({"label": labels, "precision": p, "recall": r, "f1": f, "support": s}).sort_values("f1")


# --------------------------------------------------------------------------- prediction files
def save_predictions(path: str | Path, texts, y_true, probs: np.ndarray, labels: list[str]) -> Path:
    """Common on-disk format so evaluate.py can compare any model."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    pred_idx = probs.argmax(axis=1)
    df = pd.DataFrame(
        {
            "text": list(texts),
            "true": list(y_true),
            "pred": [labels[i] for i in pred_idx],
            "confidence": probs.max(axis=1),
        }
    )
    df.to_csv(path.with_suffix(".csv"), index=False)
    np.save(path.with_suffix(".npy"), probs.astype(np.float32))
    return path.with_suffix(".csv")


def load_predictions(path: str | Path) -> tuple[pd.DataFrame, np.ndarray]:
    path = Path(path)
    return pd.read_csv(path.with_suffix(".csv")), np.load(path.with_suffix(".npy"))
