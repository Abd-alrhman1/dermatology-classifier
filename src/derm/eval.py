"""
Evaluation utilities — the work that distinguishes a portfolio project from
a notebook tutorial.

We compute:
  * Per-class precision / recall / F1
  * Macro-averaged metrics (treats all classes equally — important when the
    rare classes are the dangerous ones)
  * Confusion matrix
  * Melanoma-vs-rest PR-AUC (the clinically critical question)
  * Cohen's kappa (better than accuracy for imbalanced classes)
  * Calibration metrics (ECE, Brier score)
  * Reliability diagram data

This module operates on numpy arrays — model-framework-agnostic. Pass in your
predicted probabilities and true labels, get metrics back.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .data import CLASSES, DANGEROUS_CLASS


# ---------------------------------------------------------------------------
# Top-level metrics
# ---------------------------------------------------------------------------

@dataclass
class ClassificationReport:
    accuracy: float
    macro_precision: float
    macro_recall: float
    macro_f1: float
    cohen_kappa: float
    melanoma_pr_auc: float
    per_class: pd.DataFrame
    confusion_matrix: np.ndarray
    n_samples: int
    classes: list[str] = field(default_factory=lambda: list(CLASSES))

    def summary(self) -> str:
        lines = [
            f"  N samples       : {self.n_samples}",
            f"  Accuracy        : {self.accuracy:.4f}",
            f"  Macro precision : {self.macro_precision:.4f}",
            f"  Macro recall    : {self.macro_recall:.4f}",
            f"  Macro F1        : {self.macro_f1:.4f}",
            f"  Cohen's kappa   : {self.cohen_kappa:.4f}",
            f"  Melanoma PR-AUC : {self.melanoma_pr_auc:.4f}",
        ]
        return "\n".join(lines)


def compute_classification_report(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_proba: np.ndarray,
    classes: list[str] = CLASSES,
) -> ClassificationReport:
    """Build a full classification report.

    Args:
        y_true: (N,) integer class labels
        y_pred: (N,) integer predicted class labels (argmax of y_proba)
        y_proba: (N, num_classes) softmax probabilities
        classes: ordered class names matching label integers
    """
    from sklearn.metrics import (
        accuracy_score,
        average_precision_score,
        cohen_kappa_score,
        confusion_matrix,
        precision_recall_fscore_support,
    )

    n_classes = len(classes)
    accuracy = float(accuracy_score(y_true, y_pred))
    p, r, f, support = precision_recall_fscore_support(
        y_true, y_pred, labels=range(n_classes), zero_division=0
    )
    macro_p = float(np.mean(p))
    macro_r = float(np.mean(r))
    macro_f = float(np.mean(f))
    kappa = float(cohen_kappa_score(y_true, y_pred))

    per_class = pd.DataFrame({
        "class": classes,
        "precision": p,
        "recall": r,
        "f1": f,
        "support": support,
    })

    cm = confusion_matrix(y_true, y_pred, labels=range(n_classes))

    # Melanoma vs rest — the clinically dangerous question
    mel_idx = classes.index(DANGEROUS_CLASS)
    y_true_mel = (y_true == mel_idx).astype(int)
    y_score_mel = y_proba[:, mel_idx]
    mel_pr_auc = float(average_precision_score(y_true_mel, y_score_mel))

    return ClassificationReport(
        accuracy=accuracy,
        macro_precision=macro_p,
        macro_recall=macro_r,
        macro_f1=macro_f,
        cohen_kappa=kappa,
        melanoma_pr_auc=mel_pr_auc,
        per_class=per_class,
        confusion_matrix=cm,
        n_samples=int(len(y_true)),
        classes=classes,
    )


# ---------------------------------------------------------------------------
# Calibration
# ---------------------------------------------------------------------------

def expected_calibration_error(
    y_true: np.ndarray,
    y_proba: np.ndarray,
    *,
    n_bins: int = 15,
) -> float:
    """Expected Calibration Error (ECE) using equal-width binning of confidence.

    For each prediction, we take the model's *confidence* (the predicted
    probability of its top class). We bin these confidences into ``n_bins``
    equal-width bins. In each bin we compute:
      - the mean confidence
      - the empirical accuracy
    ECE is the weighted mean of |confidence - accuracy| across bins.

    Returns:
        ECE in [0, 1]. Lower is better. 0 means perfect calibration.
    """
    confidences = y_proba.max(axis=1)
    predictions = y_proba.argmax(axis=1)
    accuracies = (predictions == y_true).astype(np.float64)

    bin_boundaries = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    for i in range(n_bins):
        lo, hi = bin_boundaries[i], bin_boundaries[i + 1]
        in_bin = (confidences > lo) & (confidences <= hi)
        bin_size = in_bin.sum()
        if bin_size > 0:
            avg_conf = confidences[in_bin].mean()
            avg_acc = accuracies[in_bin].mean()
            ece += (bin_size / n) * abs(avg_conf - avg_acc)
    return float(ece)


def brier_score_multiclass(y_true: np.ndarray, y_proba: np.ndarray) -> float:
    """Multiclass Brier score (lower is better).

    Equals the mean squared error between the predicted probability vector and
    the one-hot label. This is what `sklearn.metrics.brier_score_loss` computes
    for binary; for multiclass we compute it directly.
    """
    n_classes = y_proba.shape[1]
    onehot = np.zeros_like(y_proba)
    onehot[np.arange(len(y_true)), y_true] = 1.0
    return float(np.mean(np.sum((y_proba - onehot) ** 2, axis=1)))


def reliability_diagram_data(
    y_true: np.ndarray,
    y_proba: np.ndarray,
    *,
    n_bins: int = 15,
) -> pd.DataFrame:
    """Return per-bin (avg_confidence, accuracy, count) for plotting."""
    confidences = y_proba.max(axis=1)
    predictions = y_proba.argmax(axis=1)
    accuracies = (predictions == y_true).astype(np.float64)
    bin_boundaries = np.linspace(0, 1, n_bins + 1)
    rows = []
    for i in range(n_bins):
        lo, hi = bin_boundaries[i], bin_boundaries[i + 1]
        in_bin = (confidences > lo) & (confidences <= hi)
        size = int(in_bin.sum())
        if size > 0:
            rows.append({
                "bin_lo": float(lo),
                "bin_hi": float(hi),
                "avg_confidence": float(confidences[in_bin].mean()),
                "accuracy": float(accuracies[in_bin].mean()),
                "count": size,
            })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Subgroup analysis (week 2 work)
# ---------------------------------------------------------------------------

def subgroup_performance(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    subgroups: pd.Series,
) -> pd.DataFrame:
    """Compute accuracy + melanoma-recall per subgroup level.

    Args:
        y_true: integer class labels
        y_pred: integer predictions
        subgroups: pandas Series (same length) with subgroup membership

    Returns:
        DataFrame with one row per subgroup, columns:
            subgroup, n_samples, accuracy, melanoma_n, melanoma_recall
    """
    from sklearn.metrics import accuracy_score
    mel_idx = CLASSES.index(DANGEROUS_CLASS)
    rows = []
    for grp, mask in subgroups.groupby(subgroups).groups.items():
        idx = np.array(mask)
        if len(idx) == 0:
            continue
        sub_true = y_true[idx]
        sub_pred = y_pred[idx]
        acc = float(accuracy_score(sub_true, sub_pred))
        mel_mask = sub_true == mel_idx
        mel_n = int(mel_mask.sum())
        mel_recall = (
            float((sub_pred[mel_mask] == mel_idx).mean()) if mel_n > 0 else float("nan")
        )
        rows.append({
            "subgroup": grp,
            "n_samples": len(idx),
            "accuracy": acc,
            "melanoma_n": mel_n,
            "melanoma_recall": mel_recall,
        })
    return pd.DataFrame(rows).sort_values("n_samples", ascending=False).reset_index(drop=True)
