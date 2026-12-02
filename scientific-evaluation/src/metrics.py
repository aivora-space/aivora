"""Predictive metrics with explicit coverage and undefined-value semantics."""

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score


def divide(a, b):
    return float(a / b) if b else None


def evaluate(y_true, scores, threshold, weights=None):
    y = np.asarray(y_true)
    s = np.asarray(scores, dtype=np.float64)

    if y.ndim != 1 or s.shape != y.shape or not len(y):
        raise ValueError("Invalid prediction dimensions")

    if not np.isin(y, [0, 1]).all():
        raise ValueError("Invalid binary labels")

    if not np.isfinite(threshold) or not 0 <= threshold <= 1:
        raise ValueError("Invalid threshold")

    if np.isinf(s).any():
        raise ValueError("Infinite score")

    w = (
        np.ones(len(y), dtype=np.float64)
        if weights is None
        else np.asarray(weights, dtype=np.float64)
    )

    if w.shape != y.shape or not np.isfinite(w).all():
        raise ValueError("Invalid weights")

    if (w < 0).any() or w.sum() <= 0:
        raise ValueError("Invalid weight domain")

    valid = ~np.isnan(s)

    if ((s[valid] < 0) | (s[valid] > 1)).any():
        raise ValueError("Score outside domain")

    result = {
        "requested": int(len(y)),
        "successful": int(valid.sum()),
        "failed": int((~valid).sum()),
        "coverage": float(w[valid].sum() / w.sum()),
    }

    active = valid & (w > 0)
    y, s, w = y[active], s[active], w[active]

    names = (
        "ap", "roc_auc", "precision", "recall", "specificity",
        "f1", "accuracy", "balanced_accuracy", "brier", "log_loss"
    )

    result.update({name: None for name in names})
    result.update({"tp": 0.0, "tn": 0.0, "fp": 0.0, "fn": 0.0})

    if not len(y):
        return result

    pred = s >= threshold

    tp = float(w[(y == 1) & pred].sum())
    tn = float(w[(y == 0) & ~pred].sum())
    fp = float(w[(y == 0) & pred].sum())
    fn = float(w[(y == 1) & ~pred].sum())

    precision = divide(tp, tp + fp)
    recall = divide(tp, tp + fn)
    specificity = divide(tn, tn + fp)

    result.update(
        tp=tp, tn=tn, fp=fp, fn=fn,
        precision=precision,
        recall=recall,
        specificity=specificity,
        f1=divide(2 * tp, 2 * tp + fp + fn),
        accuracy=divide(tp + tn, w.sum()),
        brier=float(np.average((s - y) ** 2, weights=w)),
    )

    epsilon = np.finfo(np.float64).eps
    clipped = np.clip(s, epsilon, 1 - epsilon)

    result["log_loss"] = float(
        np.average(
            -(y * np.log(clipped) + (1-y) * np.log1p(-clipped)),
            weights=w,
        )
    )

    if recall is not None and specificity is not None:
        result["balanced_accuracy"] = (recall + specificity) / 2

    if np.unique(y).size == 2:
        result["ap"] = float(
            average_precision_score(y, s, sample_weight=w)
        )

        result["roc_auc"] = float(
            roc_auc_score(y, s, sample_weight=w)
        )

    return result
